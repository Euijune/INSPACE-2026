"""GeoVINS† map matching: SuperPoint + LightGlue with PnP, the joint-initialization seed and the matcher process.

One ``GeovinsMatcher`` serves the tracking requests and the SuperPoint + LightGlue part of the seed requests, so the
keyframe links, the persistent track IDs and the set of map-track IDs are shared between them (GeoVINS V3).

- Seed requests (before the geographic initialization): patch registration (``regain.matching.patch``), and when it
  is not accepted, SuperPoint + LightGlue on the optical-perspective map crop (``regain.matching.superpoint``).
- Tracking requests, GeoVINS V3: the map tile of the tile database whose centre is nearest to the estimated camera
  position, rotated so that its x axis is the image x axis projected on the ground (tile size at the native DOP
  resolution); PnP thresholds 3 px (RANSAC) and 2 px (median inlier error) per 1024 px of image width.
- Tracking requests with reprojection: the camera image is reprojected with the VIO pose and the DSM onto a 0.5 m
  heading-aligned ground grid, next to the map window of the same grid with the search radius added on every side
  (``regain.matching.projection``). SuperPoint runs on the grid image, LightGlue matches it to the map window, and the
  matched keypoints go back to the original image pixels through the reprojection map, so the PnP, the map-point
  registration and the absolute-position measurements are those of GeoVINS V3. The PnP thresholds are ground
  distances (1.0 m RANSAC, 2/3 m median) converted to pixels with the reprojection's height above ground,
  max(3 s, tau_R f / h) and max(2 s, tau_M f / h) px (s = width / 1024), never stricter than GeoVINS V3.
- Tracking matcher of the reprojection path: SuperPoint + LightGlue, or ALIKED-N16 + LightGlue (``aliked``): the grid
  image and the map window at twice their resolution (at most 1,024 and 2,048 keypoints), the ALIKED LightGlue for
  the map and for the keyframe links (the same weights as REGAIN's tracking matcher). When the reprojection fails the
  keyframe falls back to SuperPoint on the camera image; a change of feature type restarts the keyframe links.
  Seed requests and joint initialization are the same for both.

Every accepted map inlier keeps a persistent track ID; at most 40 observations per keyframe, half for tracks seen on
the map before and half for new ones.

``serve`` is the matcher process (``multiprocessing`` spawn): it builds the matchers, runs the CUDA kernels once on
noise and then answers one request at a time with the raw BGR pixels of the keyframe. Python 3.6 compatible.
"""
import json
import os
from pathlib import Path
import threading
import time
import traceback

import cv2
import numpy as np

from regain.geometry import heading_axes
from regain.matching.superpoint import CropMatcher, MAX_OBS, MEDIAN_PX, MIN_INLIERS, MIN_MATCHES, RANSAC_PX

MEMORY_FLOOR_BYTES = 100 * 1024 * 1024


class TileGeometry(object):
    """North-up map tiles of the GeoVINS tile database: centres (map ENU) and DOP pixel origins, no retrieval model."""

    def __init__(self, path):
        path = Path(path)
        manifest = json.loads((path / 'manifest.json').read_text())
        self.side_px = int(manifest['tile']['side_px'])
        with np.load(str(path / 'db.npz')) as database:
            self.centres_enu = database['centres_enu'].astype(float)
            self.origins_px = database['origins_px'].astype(int)

    def __len__(self):
        return len(self.origins_px)


class GeovinsMatcher(CropMatcher):
    def __init__(self, surface, calibration, flight_height_m, device='cuda', lightglue_source=None, torch_home=None,
                 tiles=None, projector=None, ground_thresholds_m=(1.0, 2. / 3.), trace=None, aliked=None):
        """``tiles``: ``TileGeometry`` (nearest-tile tracking); ``projector``: ``projection.GroundProjector``
        (reprojection tracking). Exactly one of them is given. ``trace``: text stream for the reprojection rows.
        ``aliked``: ``regain.matching.aliked.AlikedLightGlue`` for the reprojection path's tracking (None: SuperPoint)."""
        CropMatcher.__init__(self, surface, calibration, flight_height_m, device=device,
                             lightglue_source=lightglue_source, torch_home=torch_home)
        if (tiles is None) == (projector is None):
            raise ValueError('tracking needs either the tile geometry or the reprojection')
        if aliked is not None and projector is None:
            raise ValueError('ALIKED tracking needs the reprojection')
        self.aliked = aliked
        self.prev_glue = None
        self.tiles = tiles
        self.projector = projector
        self.ground_thresholds_m = tuple(float(v) for v in ground_thresholds_m)
        self.trace = trace
        self.gsd = abs(surface.dop.transform.a)

    # ---- PnP and keyframe links with the options of the tracking paths -----------------------------------
    def pnp(self, qi, uv, mp, ransac_px=None, median_px=None):
        if len(uv) < MIN_MATCHES:
            return None
        xyz = self.coords(mp)
        valid = np.isfinite(xyz).all(1)
        qi, uv, xyz, mp = qi[valid], uv[valid].astype(np.float64), xyz[valid].astype(np.float64), mp[valid]
        if len(uv) < MIN_MATCHES:
            return None
        ransac_px = RANSAC_PX * self.scale if ransac_px is None else ransac_px
        median_px = MEDIAN_PX * self.scale if median_px is None else median_px
        ok, r, t, ins = cv2.solvePnPRansac(xyz, uv, self.K, None, iterationsCount=500, reprojectionError=ransac_px,
                                           confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or ins is None or len(ins) < MIN_INLIERS:
            return None
        ids = ins[:, 0]
        r, t = cv2.solvePnPRefineLM(xyz[ids], uv[ids], self.K, None, r, t)
        R = cv2.Rodrigues(r)[0]
        pc = -R.T @ t[:, 0]
        err = np.linalg.norm(cv2.projectPoints(xyz[ids], r, t, self.K, None)[0][:, 0] - uv[ids], axis=1)
        if np.median(err) > median_px or ((xyz[ids] @ R.T + t[:, 0])[:, 2] <= 0).any():
            return None
        return dict(count=int(len(ids)), qi=qi[ids], uv=uv[ids], xyz=xyz[ids], mp=mp[ids], R=R, pc=pc,
                    reproj=float(np.median(err)))

    def track(self, f, t, camera_uv=None, glue=None):
        """LightGlue to the previous keyframe; ``camera_uv``: original-image pixels of reprojected keypoints;
        ``glue``: LightGlue of the feature type of ``f`` (default SuperPoint). A new feature type restarts the links."""
        rbd = self.rbd
        glue = self.lg if glue is None else glue
        if self.prev_glue is not glue:
            self.prev = None
        self.prev_glue = glue
        kp = rbd(f)['keypoints'].cpu().numpy() if camera_uv is None else camera_uv
        ids = np.full(len(kp), -1, np.int64)
        links = []
        if self.prev is not None:
            res = rbd(glue({'image0': self.prev['f'], 'image1': f}))
            m = res['matches'].cpu().numpy()
            sc = res['scores'].cpu().numpy()
            for a, b in m[np.argsort(-sc)]:
                new = self.prev['ids'][a] < 0
                if new:
                    self.prev['ids'][a] = self.next_id
                    self.next_id += 1
                ids[b] = self.prev['ids'][a]
                pu, pv = self.prev['kp'][a]
                links.append([int(ids[b]), float(kp[b][0]), float(kp[b][1]), float(pu), float(pv), int(new),
                              int(ids[b] in self.geo_ids)])
        prev_t = self.prev['time'] if self.prev is not None else None
        self.prev = dict(f=f, kp=kp, ids=ids, time=t)
        return dict(previous_time=prev_t, features=links)

    # ---- GeoVINS V3 tracking map input ------------------------------------------------------------------
    def tile_cut(self, centre, R_CtoE, fallback_agl=None):
        """The nearest tile, rotated to the estimated heading (GeoVINS eq. 37 with the pre-aligned map)."""
        c = np.asarray(centre, float)
        R = np.asarray(R_CtoE, float).reshape(3, 3)
        dist = np.linalg.norm(self.tiles.centres_enu - c[:2], axis=1)
        j = int(np.argmin(dist))
        tc = self.tiles.centres_enu[j]
        x0, y0 = (int(v) for v in self.tiles.origins_px[j])
        s = int(self.tiles.side_px)
        zg, agl, source = self.ground_under(c, fallback_agl)
        ux, uy = heading_axes(R)
        g = self.gsd
        corners = np.array([tc + (u - s / 2.) * g * ux + (v - s / 2.) * g * uy for u, v in ((0, 0), (s, 0), (s, s), (0, s))])
        dop = self.surface.enu_to_px(corners)
        H = cv2.getPerspectiveTransform(np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float32), dop.astype(np.float32))
        Hinv = np.linalg.inv(H)
        cut = cv2.warpPerspective(self.mapim, Hinv, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=(0, 0, 0))
        mask = np.zeros(self.mapim.shape[:2], np.uint8)
        mask[max(y0, 0):y0 + s, max(x0, 0):x0 + s] = 255   # the tile square only
        mask = cv2.warpPerspective(mask, Hinv, (s, s), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0)
        cut[mask == 0] = 0
        info = dict(ground_from=source, cut_ground='tile_nearest', tile=j, tile_centre_enu=tc.tolist(),
                    predicted_to_tile_m=float(dist[j]), tile_side_px=s, agl_m=float(agl), ground_z_m=float(zg),
                    cut_wh=[s, s], centre_enu=c.tolist(), crop_x_axis_enu=ux.tolist(),
                    tile_pixel_fraction=float((mask > 0).mean()))
        return cut, H, info

    # ---- reprojection tracking map input ----------------------------------------------------------------
    def reprojected_query(self, job):
        """Reprojection pair, SuperPoint features of the grid image and their original-image pixels."""
        torch = self.torch
        pair = self.projector.project(dict(job, rgb=cv2.cvtColor(job['bgr'], cv2.COLOR_BGR2RGB)), return_remap=True)
        if pair['status'] != 'ok':
            return pair, None, None
        if self.aliked is not None:
            from regain.matching.aliked import _resize_for_features, _tensor
            image, scale = _resize_for_features(pair['query_rgb'], 2.)
            features = self.aliked.query.extract(_tensor(torch, image, self.device), resize=None)
            grid_uv = (self.rbd(features)['keypoints'].cpu().numpy() + .5) / scale - .5
        else:
            gray = cv2.cvtColor(pair['query_rgb'], cv2.COLOR_RGB2GRAY)
            features = self.sp.extract(torch.from_numpy(gray).float()[None].to(self.device) / 255., resize=None)
            grid_uv = self.rbd(features)['keypoints'].cpu().numpy()
        height, width = pair['query_valid'].shape
        x, y = np.floor(grid_uv).astype(int).T
        x = np.clip(x, 0, width - 2)
        y = np.clip(y, 0, height - 2)
        mask = pair['query_valid']
        valid = mask[y, x] & mask[y, x + 1] & mask[y + 1, x] & mask[y + 1, x + 1]
        valid &= (grid_uv[:, 0] >= 0) & (grid_uv[:, 0] < width - 1)
        valid &= (grid_uv[:, 1] >= 0) & (grid_uv[:, 1] < height - 1)
        remap = pair['remap']
        dx, dy = (grid_uv - np.stack((x, y), axis=-1)).T[:, :, None]
        camera_uv = ((1 - dy) * ((1 - dx) * remap[y, x] + dx * remap[y, x + 1])
                     + dy * ((1 - dx) * remap[y + 1, x] + dx * remap[y + 1, x + 1]))
        if not valid.any():
            return pair, None, None
        keep = torch.from_numpy(np.flatnonzero(valid)).to(self.device)
        for name in ('keypoints', 'keypoint_scores', 'descriptors'):
            features[name] = features[name].index_select(1, keep)
        return pair, features, camera_uv[valid]

    def reprojected_cut(self, pair, features, camera_uv):
        """LightGlue between the grid image and the map window; matches inside the valid map window."""
        height, width = pair['map_valid'].shape
        step = pair['gsd_m']
        east_step, north_step = pair['ux'] * step, pair['uy'] * step
        origin = pair['grid_center_xy'] - (width - 1) / 2 * east_step - (height - 1) / 2 * north_step
        p0, px, py = self.surface.enu_to_px([origin, origin + east_step, origin + north_step])
        H = np.array([[px[0] - p0[0], py[0] - p0[0], p0[0]], [px[1] - p0[1], py[1] - p0[1], p0[1]], [0., 0., 1.]])
        if self.aliked is not None:
            qi, mp, count = self.aliked_cut(features, pair['map_rgb'], H)
        else:
            cut = cv2.cvtColor(pair['map_rgb'], cv2.COLOR_RGB2BGR)
            qi, _, mp, count = self.match_cut(features, cut, H)
        if count:
            grid_map = cv2.perspectiveTransform(mp.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
            x, y = np.rint(grid_map).astype(int).T
            valid = pair['map_valid'][np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]
            qi, mp = qi[valid], mp[valid]
        return qi, camera_uv[qi], mp, len(qi)

    def aliked_cut(self, features, map_rgb, H):
        """ALIKED LightGlue between the grid features and the map window: query indices, DOP px, match count."""
        from regain.matching.aliked import _resize_for_features, _tensor
        rbd = self.rbd
        image, scale = _resize_for_features(map_rgb, 2.)
        fm = self.aliked.orthophoto.extract(_tensor(self.torch, image, self.device), resize=None)
        m = rbd(self.aliked.glue({'image0': features, 'image1': fm}))['matches'].cpu().numpy()
        if len(m) == 0:
            return np.zeros(0, int), np.zeros((0, 2)), 0
        window_px = (rbd(fm)['keypoints'][m[:, 1]].cpu().numpy().astype(np.float64) + .5) / scale - .5
        mp = cv2.perspectiveTransform(window_px.reshape(-1, 1, 2), H).reshape(-1, 2)
        return m[:, 0], mp, int(len(m))

    def ground_thresholds(self, agl):
        """PnP thresholds (px) of the reprojection path at height ``agl`` above ground."""
        if agl is None or not agl > 0:
            return None, None
        per_metre = float(self.K[0, 0]) / agl
        ransac_m, median_m = self.ground_thresholds_m
        return max(RANSAC_PX * self.scale, ransac_m * per_metre), max(MEDIAN_PX * self.scale, median_m * per_metre)

    # ---- requests ---------------------------------------------------------------------------------------
    def accept(self, best, links, result):
        """Persistent IDs for the map inliers and the keyframe's map observations (GeoVINS V3)."""
        ids = self.prev['ids']
        geo_before = set(self.geo_ids)
        for q in best['qi']:
            if ids[q] < 0:
                ids[q] = self.next_id
                self.next_id += 1
            self.geo_ids.add(int(ids[q]))
        for link in links['features']:
            if link[0] in self.geo_ids:
                link[6] = 1
        seen_before = np.array([int(ids[q]) in geo_before for q in best['qi']])
        old_idx = [j for j in np.argsort(best['qi']) if seen_before[j]]
        new_idx = [j for j in np.argsort(best['qi']) if not seen_before[j]]
        half = MAX_OBS // 2
        order = old_idx[:max(half, MAX_OBS - len(new_idx))] + new_idx[:max(half, MAX_OBS - len(old_idx))]
        order = order[:MAX_OBS]
        obs = [[int(ids[best['qi'][j]]), float(best['uv'][j][0]), float(best['uv'][j][1])]
               + [float(v) for v in best['xyz'][j]] for j in order]
        R_IE = self.ext[:3, :3].T @ best['R']
        pI = best['pc'] + best['R'].T @ self.ext[:3, 3]
        result.update(accepted=True, inliers=best['count'], reprojection_px=best['reproj'],
                      camera_center=best['pc'].tolist(), R_IE=R_IE.tolist(), pI=pI.tolist(), observations=obs)

    def match(self, job):
        """job: frame, time, gray, bgr, mode ('seed'|'track'), camera_center_enu_m, R_CtoE (9), agl_hint."""
        if job['mode'] == 'seed':
            return CropMatcher.match(self, job)   # optical-perspective crop
        if job['mode'] != 'track':
            raise ValueError('GeoVINS† requests are seed or track')
        torch = self.torch
        tic = time.monotonic()
        result = dict(frame=job['frame'], time=job['time'], mode='track', accepted=False, compute_s=0.)
        with torch.inference_mode():
            pair = features = camera_uv = None
            if self.projector is not None:
                pair, features, camera_uv = self.reprojected_query(job)
            if features is None:
                image = torch.from_numpy(np.ascontiguousarray(job['gray'])).float()[None].to(self.device) / 255.
                features = self.sp.extract(image, resize=1024)
            aliked = self.aliked is not None and camera_uv is not None
            links = self.track(features, job['time'], camera_uv, self.aliked.glue if aliked else None)
            track_s = time.monotonic() - tic
            centre = np.asarray(job['camera_center_enu_m'], float)
            R = np.asarray(job['R_CtoE'], float).reshape(3, 3)
            best = None
            if self.projector is not None:
                agl = pair.get('agl_m')
                ransac_px, median_px = self.ground_thresholds(agl)
                info = dict(kind='track', matches=0, cut_ground='reprojection', status=pair['status'],
                            reason=pair['reason'], agl_m=agl, ransac_px=ransac_px, median_px=median_px)
                if pair['status'] == 'ok':
                    info.update(gsd_m=pair['gsd_m'], margin_px=pair['margin_px'],
                                query_shape=list(pair['query_valid'].shape), map_shape=list(pair['map_valid'].shape))
                if self.aliked is not None:
                    info['matcher'] = 'aliked-n16' if aliked else None
                if camera_uv is not None:
                    qi, uv, mp, info['matches'] = self.reprojected_cut(pair, features, camera_uv)
                    best = self.pnp(qi, uv, mp, ransac_px, median_px)
                if self.trace is not None:
                    row = dict(frame=job['frame'], time=job['time'], accepted=best is not None, **info)
                    if best is not None:
                        row['R_EtoC'] = best['R'].tolist()
                    self.trace.write(json.dumps(row, allow_nan=False) + '\n')
            else:
                cut, H, info = self.tile_cut(centre, R, job.get('agl_hint'))
                qi, uv, mp, n = self.match_cut(features, cut, H)
                info = dict(kind='track', matches=n, **info)
                best = self.pnp(qi, uv, mp)
            if best is not None:
                self.accept(best, links, result)
        result.update(links=links, cuts=[info], compute_s=time.monotonic() - tic, track_s=track_s,
                      geo_tracks=len(self.geo_ids))
        return result

    def reset(self):
        self.prev = None
        self.prev_glue = None
        self.next_id = 10000000
        self.geo_ids = set()


def build(settings, seed_log=None, trace=None):
    """``(matcher, seed)`` of one flight from the matcher-process settings."""
    from regain.matching.patch import PatchMatcher
    from regain.matching.projection import GroundProjector
    from regain.matching.seed import SeedMatcher
    from regain.surface import MapArrays, SurfaceMap
    surface = SurfaceMap(settings['surface'])
    calibration = settings['calibration']
    height = float(settings['flight_height_m'])
    tiles = projector = None
    if settings['reprojection']:
        projector = GroundProjector(MapArrays(surface), calibration, height, settings['search_radius_m'])
    else:
        tiles = TileGeometry(settings['tiles'])
    models = settings['models']
    aliked = None
    if settings.get('tracking_matcher', 'superpoint') == 'aliked':
        if not settings['reprojection']:
            raise ValueError('ALIKED tracking needs the reprojection')
        from regain.matching.aliked import AlikedLightGlue
        aliked = AlikedLightGlue(settings['device'], models['lightglue_source'], models['torch_home'],
                                 models.get('deform_conv_cuda_library'))
    elif settings.get('tracking_matcher', 'superpoint') != 'superpoint':
        raise ValueError('unknown tracking matcher ' + repr(settings['tracking_matcher']))
    matcher = GeovinsMatcher(surface, calibration, height, device=settings['device'],
                             lightglue_source=models['lightglue_source'], torch_home=models['torch_home'],
                             tiles=tiles, projector=projector, ground_thresholds_m=settings['ground_thresholds_m'],
                             trace=trace, aliked=aliked)
    patch = PatchMatcher(surface.config, calibration, height)
    return surface, matcher, SeedMatcher(patch, matcher, log=seed_log)


def warm_up(matcher, calibration):
    """Run SuperPoint and LightGlue once on noise so that the first request does not load the CUDA kernels."""
    torch = matcher.torch
    started = time.monotonic()
    random = np.random.RandomState(0)
    noise = random.rand(int(calibration['height']), int(calibration['width'])).astype(np.float32)
    with torch.inference_mode():
        gray = torch.from_numpy(noise)[None].to(matcher.device)
        query = matcher.sp.extract(gray, resize=1024)
        grid = matcher.sp.extract(gray[:, :300, :500].contiguous(), resize=None)
        reference = matcher.sp_map.extract(gray.expand(3, -1, -1).contiguous(), resize=None)
        matcher.lg({'image0': query, 'image1': reference})
        matcher.lg({'image0': grid, 'image1': query})
        if matcher.aliked is not None:
            from regain.matching.aliked import _tensor
            rgb = (random.rand(600, 1000, 3) * 255).astype(np.uint8)
            grid = matcher.aliked.query.extract(_tensor(torch, rgb, matcher.device), resize=None)
            window = matcher.aliked.orthophoto.extract(_tensor(torch, rgb, matcher.device), resize=None)
            matcher.aliked.glue({'image0': grid, 'image1': window})
        if str(matcher.device).startswith('cuda'):
            torch.cuda.synchronize()
    matcher.reset()
    return time.monotonic() - started


def _watch_memory(stop, floor=MEMORY_FLOOR_BYTES):
    """Stop the matcher process before the board runs out of its unified CPU/GPU memory."""
    import signal
    import sys
    while not stop.wait(.5):
        with open('/proc/meminfo') as stream:
            available = next(int(line.split()[1]) * 1024 for line in stream if line.startswith('MemAvailable:'))
        if available < floor:
            print('matcher stopped: MemAvailable below {} MiB'.format(floor >> 20), file=sys.stderr, flush=True)
            os.kill(os.getpid(), signal.SIGTERM)


def serve(conn, settings):
    """Matcher process. ``settings``: surface, calibration, flight_height_m, device, out, reprojection, tiles,
    search_radius_m, ground_thresholds_m, models (lightglue_source, torch_home, deform_conv_cuda_library),
    tracking_matcher ('superpoint' or 'aliked'), warm_up, empty_cache."""
    stop = threading.Event()
    threading.Thread(target=_watch_memory, args=(stop,), daemon=True).start()
    out = Path(settings['out'])
    streams = []
    surface = matcher = seed = None
    try:
        started = time.monotonic()
        cv2.setNumThreads(1)
        seed_log = (out / 'seed_matches.jsonl').open('x', buffering=1)
        streams.append(seed_log)
        trace = None
        if settings['reprojection']:
            trace = (out / 'reprojection.jsonl').open('x', buffering=1)
            streams.append(trace)
        surface, matcher, seed = build(settings, seed_log, trace)
        info = dict(pid=os.getpid(), load_s=time.monotonic() - started, reprojection=bool(settings['reprojection']),
                    tracking_matcher=settings.get('tracking_matcher', 'superpoint'),
                    tiles=len(matcher.tiles) if matcher.tiles is not None else 0)
        if settings.get('warm_up', True):
            info['warm_up_s'] = warm_up(matcher, settings['calibration'])
        (out / 'matcher_ready.json').write_text(json.dumps(info, indent=2) + '\n')
        conn.send(('ready', None, info))
    except Exception:
        conn.send(('failed', None, traceback.format_exc()))
        stop.set()
        return
    empty_cache = bool(settings.get('empty_cache', True)) and str(settings['device']).startswith('cuda')
    try:
        while True:
            message = conn.recv()
            if message is None:
                break
            index, request, pixels, shape = message
            try:
                bgr = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
                job = dict(request, bgr=bgr, gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                reply = dict(seed(job) if request['mode'] == 'seed' else matcher.match(job))
                if empty_cache:   # cached CUDA blocks are system memory on the Jetson
                    matcher.torch.cuda.empty_cache()
                conn.send(('ok', index, reply))
            except Exception:
                conn.send(('error', index, traceback.format_exc()))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        stop.set()
        for item in (seed, matcher, surface):
            if item is not None:
                item.close()
        for stream in streams:
            stream.close()


class MatcherTimeout(RuntimeError):
    """The matcher process did not answer in time."""


class MatcherClient(object):
    """Host side of the matcher process: one blocking request at a time (called from the request thread)."""

    def __init__(self, conn, timeout_s):
        self.conn = conn
        self.timeout_s = float(timeout_s)
        self.index = 0

    def __call__(self, request, bgr):
        self.index += 1
        index = self.index
        started = time.monotonic()
        self.conn.send((index, request, bgr.tobytes(), bgr.shape))
        while True:
            left = self.timeout_s - (time.monotonic() - started)
            if left <= 0 or not self.conn.poll(left):
                raise MatcherTimeout('matcher reply exceeded {:.0f} s'.format(self.timeout_s))
            status, reply_index, payload = self.conn.recv()
            if reply_index != index:
                continue   # late reply of a request that timed out
            if status != 'ok':
                raise RuntimeError(payload)
            payload['round_trip_s'] = time.monotonic() - started
            return payload

    def close(self, process, wait_s=30.):
        try:
            self.conn.send(None)
        except (OSError, EOFError):
            pass
        process.join(wait_s)
        if process.is_alive():
            process.terminate()
            process.join(5)
