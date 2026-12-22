"""Map-grid photometric registration with PnP for joint-initialization seeds.

The camera frame and the orthophoto are resampled onto one metric ground grid
around the predicted footprint. Distinctive band-pass patches of the projected
query are searched in the orthophoto by normalized cross-correlation (a
coarse pass, then a guided pass under a similarity prior), the matches are
lifted with the DSM and an EPnP RANSAC with LM refinement accepts the pose.
Keyframe links come from forward-backward KLT on the half-resolution frame.
"""
import time

import cv2
import numpy as np

from ..surface import RasterWindow


def project(east, north, up, centre, rotation, K):
    """Project ENU arrays to undistorted image coordinates and return camera depth."""
    x, y, z = east - centre[0], north - centre[1], up - centre[2]
    depth = x * rotation[0, 2] + y * rotation[1, 2] + z * rotation[2, 2]
    denominator = np.where(depth > 1e-3, depth, np.nan)
    u = K[0, 0] * (x * rotation[0, 0] + y * rotation[1, 0] + z * rotation[2, 0]) / denominator + K[0, 2]
    v = K[1, 1] * (x * rotation[0, 1] + y * rotation[1, 1] + z * rotation[2, 1]) / denominator + K[1, 2]
    return u.astype(np.float32), v.astype(np.float32), depth


def detail(image):
    image = image.astype(np.float32, copy=False)
    smooth = cv2.GaussianBlur(image, (0, 0), 0.9)
    coarse = cv2.GaussianBlur(smooth, (0, 0), 3.8)
    return smooth - coarse


def peak_shift(scores, x, y):
    dx = dy = 0.
    if 0 < x < scores.shape[1] - 1:
        left, top, right = scores[y, x - 1:x + 2]
        if top > left and top > right and min(left, right) > -1:
            dx = (left - right) / (2 * (left + right - 2 * top))
    if 0 < y < scores.shape[0] - 1:
        left, top, right = scores[y - 1:y + 2, x]
        if top > left and top > right and min(left, right) > -1:
            dy = (left - right) / (2 * (left + right - 2 * top))
    return dx, dy


def correspondences(query, reference, query_valid, map_valid, radius, half=10, count=90,
                    prior=None, minimum=.42, margin=.055):
    """Spatially spread, distinctive correspondences in one metric grid."""
    width = 2 * half + 1
    kernel = np.ones((width + 4, width + 4), np.uint8)
    wet_query = cv2.erode(query_valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    wet_map = cv2.erode(map_valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not wet_query.any() or not wet_map.any():
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    a = detail(query)
    b = detail(reference)
    corners = cv2.goodFeaturesToTrack(a, count, .012, max(6, half), mask=wet_query, blockSize=7)
    if corners is None:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    q, m, qualities = [], [], []
    h, w = a.shape
    for x, y in corners[:, 0, :].astype(int):
        template = a[y - half:y + half + 1, x - half:x + half + 1]
        if float(template.std()) < .65:
            continue
        px, py = (x, y) if prior is None else np.rint(prior[:, :2] @ [x, y] + prior[:, 2]).astype(int)
        lx, ly = max(0, px - half - radius), max(0, py - half - radius)
        rx, ry = min(w, px + half + radius + 1), min(h, py + half + radius + 1)
        if rx - lx < width or ry - ly < width:
            continue
        scores = cv2.matchTemplate(b[ly:ry, lx:rx], template, cv2.TM_CCOEFF_NORMED)
        supported = wet_map[ly + half:ry - half, lx + half:rx - half]
        scores[supported == 0] = -1.
        _, score, _, (sx, sy) = cv2.minMaxLoc(scores)
        if score < minimum:
            continue
        dx, dy = peak_shift(scores, sx, sy)
        scores[max(0, sy - 3):sy + 4, max(0, sx - 3):sx + 4] = -1.
        if score - float(scores.max()) < margin:
            continue
        q.append((x, y))
        m.append((lx + half + sx + dx, ly + half + sy + dy))
        qualities.append(score)
    return np.asarray(q, float).reshape(-1, 2), np.asarray(m, float).reshape(-1, 2), np.asarray(qualities)


def solve_pose(xyz, uv, K, width, threshold=5.):
    if len(uv) < 12:
        return None
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    uv = np.ascontiguousarray(uv, dtype=np.float64)
    threshold *= width / 1280.
    ok, rvec, t, ids = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=250, reprojectionError=threshold,
                                         confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids) < 12:
        return None
    ids = ids[:, 0]
    rvec, t = cv2.solvePnPRefineLM(xyz[ids], uv[ids], K, None, rvec, t)
    R = cv2.Rodrigues(rvec)[0]
    errors = np.linalg.norm(cv2.projectPoints(xyz[ids], rvec, t, K, None)[0][:, 0] - uv[ids], axis=1)
    reprojection = float(np.median(errors))
    if reprojection > .62 * threshold or ((xyz[ids] @ R.T + t[:, 0])[:, 2] <= 0).any():
        return None
    return dict(count=len(ids), ids=ids, R=R, pc=-R.T @ t[:, 0], reproj=reprojection)


class PatchMatcher(object):
    def __init__(self, surface_config, calibration, flight_height_m, release_pages=False, window_pixel_limit=0):
        """``surface_config`` is a loaded surface description (``surface.load_surface_config``)."""
        data = calibration
        self.K = np.array([[data['fx'], 0, data['cx']], [0, data['fy'], data['cy']], [0, 0, 1.]])
        self.ext = np.asarray(data['T_cam_imu'], dtype=float)
        self.width, self.height = int(data['width']), int(data['height'])
        cfg = surface_config
        self.dop = RasterWindow(cfg['dop_path'], rgb=True, release_pages=release_pages,
                                window_pixel_limit=window_pixel_limit)
        self.dsm = RasterWindow(cfg['dsm_path'], mask_path=cfg.get('building_mask_path'),
                                zero_invalid=cfg.get('invalid_zero', True), release_pages=release_pages,
                                window_pixel_limit=window_pixel_limit)
        self.height_sample = cfg.get('height_sample_offset_pixels', .5)
        self.offset = np.asarray(cfg['offset'])
        self.flight_height_m = float(flight_height_m)
        self.prev = None
        self.next_id = 10000000
        self.geo_ids = set()
        cv2.setNumThreads(1)

    def terrain(self, east, north):
        return self.dsm.sample(east + self.offset[0], north + self.offset[1], self.height_sample) - self.offset[2]

    def localize(self, gray, centre, R, mode, stages):
        tic = time.perf_counter()
        ground = self.terrain(centre[:1], centre[1:2])[0]
        height = centre[2] - ground if np.isfinite(ground) else self.flight_height_m
        if height < 12 or R[2, 2] > -.55:
            return None, {}
        # Footprint bounds from the edge rays, padded so patches may search beyond the predicted view.
        corners = np.array([[u, v] for u in (0., self.width - 1.) for v in (0., self.height - 1.)])
        rays = np.column_stack(((corners - self.K[:2, 2]) / np.diag(self.K)[:2], np.ones(4))) @ R.T
        xy = rays[:, :2] * (height / np.maximum(-rays[:, 2], .25))[:, None]
        xy = np.clip(xy, -2.4 * height, 2.4 * height)
        step = float(np.clip(round(height / self.K[0, 0] * 3.1, 1), .3, 1.1))
        radius_m = 10. if mode in ('track', 'seed') else 28.
        half = 10
        pad = radius_m + (half + 4) * step
        axes = [np.arange(lo - pad, hi + pad + step, step, dtype=np.float64)
                for lo, hi in zip(xy.min(axis=0), xy.max(axis=0))]
        xs, ys = axes[0] + centre[0], axes[1][::-1] + centre[1]
        if max(len(xs), len(ys)) > 1800:
            return None, {}
        x, y = np.meshgrid(xs, ys)
        z = self.terrain(x, y)
        u, v, depth = project(x.astype(np.float32), y.astype(np.float32), z, centre, R, self.K)
        valid = (depth > 0) & (u > 4) & (u < self.width - 5) & (v > 4) & (v < self.height - 5)
        reference = self.dop.sample(x + self.offset[0], y + self.offset[1], .5, grid_step=step)
        map_valid = np.isfinite(reference) & np.isfinite(z)
        reference[~map_valid] = 0
        small = cv2.resize(gray, (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)
        query = cv2.remap(small, np.where(valid, (u - .5) / 2, -2).astype('float32'),
                          np.where(valid, (v - .5) / 2, -2).astype('float32'), cv2.INTER_LINEAR)
        stages['projection'] = time.perf_counter() - tic

        tic = time.perf_counter()
        q, m, quality = correspondences(query, reference, valid, map_valid, int(round(radius_m / step)), half, count=110)
        coarse_pairs = len(q)
        consensus = 0
        if coarse_pairs >= 10:
            transform, inliers = cv2.estimateAffinePartial2D(q, m, method=cv2.RANSAC, ransacReprojThreshold=1.5 / step,
                                                              maxIters=140, confidence=.99)
            consensus = int(inliers.sum()) if inliers is not None else 0
            if consensus >= max(7, .24 * coarse_pairs) and np.linalg.norm(transform[:, :2] - np.eye(2)) < .15:
                q2, m2, quality2 = correspondences(query, reference, valid, map_valid, max(3, round(2.5 / step)), half,
                                                   count=120, prior=transform, minimum=.37, margin=.025)
                if len(q2) >= len(q):
                    q, m, quality = q2, m2, quality2
        stages['patch_search'] = time.perf_counter() - tic
        info = dict(pairs=len(q), coarse_pairs=coarse_pairs, consensus=consensus,
                    step_m=step, search_radius_m=radius_m, valid_fraction=float(valid.mean()))
        if len(q) < 12:
            return None, info

        tic = time.perf_counter()
        qx, qy = q.astype(int).T
        uv = np.stack((u[qy, qx], v[qy, qx]), axis=1)
        e, n = xs[0] + m[:, 0] * step, ys[0] - m[:, 1] * step
        h = self.terrain(e, n)
        finite = np.isfinite(h)
        xyz = np.stack((e[finite], n[finite], h[finite]), axis=1)
        uv, quality = uv[finite], quality[finite]
        fit = solve_pose(xyz, uv, self.K, self.width, threshold=7.)
        if fit is not None:
            ids = fit['ids']
            rotation_cosine = np.clip((np.trace(fit['R'] @ R) - 1.) / 2., -1., 1.)
            innovation_m = np.linalg.norm(fit['pc'][:2] - centre[:2])
            z_change = abs(fit['pc'][2] - centre[2])
            spread_uv = np.std(uv[ids], axis=0)
            info.update(innovation_m=float(innovation_m), z_change_m=float(z_change),
                        angle_deg=float(np.degrees(np.arccos(rotation_cosine))), inlier_median=float(np.median(quality[ids])))
            if (innovation_m > 1.6 * radius_m or z_change > .14 * height
                    or rotation_cosine < .985 or (spread_uv < [50., 35.]).any()):
                fit = None
            else:
                fit.update(uv=uv[ids], xyz=xyz[ids], quality=quality[ids])
        stages['pnp'] = time.perf_counter() - tic
        return fit, info

    def temporal_links(self, image):
        if self.prev is None or not len(self.prev['points']):
            return np.empty((0, 2), dtype=np.float32), np.empty(0, int), []
        previous = self.prev
        kwargs = dict(winSize=(19, 19), maxLevel=3, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 22, .02))
        points, valid, errors = cv2.calcOpticalFlowPyrLK(previous['image'], image, previous['points'], None, **kwargs)
        back, back_valid, _ = cv2.calcOpticalFlowPyrLK(image, previous['image'], points, None, **kwargs)
        points = points.reshape(-1, 2)
        valid = (valid[:, 0] > 0) & (back_valid[:, 0] > 0) & (errors[:, 0] < 24)
        valid &= np.linalg.norm(back.reshape(-1, 2) - previous['points'], axis=1) < 1.1
        ids, links = [], []
        for i in np.flatnonzero(valid):
            pid = int(previous['ids'][i])
            new = pid < 0
            if new:
                pid = self.next_id
                self.next_id += 1
            u, v = points[i] * 2 + .5
            pu, pv = previous['points'][i] * 2 + .5
            ids.append(pid)
            links.append([pid, float(u), float(v), float(pu), float(pv), int(new), int(pid in self.geo_ids)])
        return points[valid], np.array(ids, dtype=int), links

    def match(self, job):
        start = time.perf_counter()
        gray = job['gray']
        centre = np.asarray(job['camera_center_enu_m'], float)
        R = np.asarray(job['R_CtoE'], float).reshape(3, 3)
        small = cv2.resize(gray, (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)
        pts, ids, links = self.temporal_links(small)
        previous_time = self.prev['time'] if self.prev else None
        stages = {'temporal_links': time.perf_counter() - start}
        result = dict(frame=job['frame'], time=job['time'], mode=job['mode'], accepted=False)
        anchors = dict(self.prev['anchors']) if self.prev else {}
        fit, info = self.localize(gray, centre, R, job['mode'], stages)
        tic = time.perf_counter()
        if fit is not None:
            observations, placed = [], []
            free = np.ones(len(pts), dtype=bool)
            for i in np.argsort(-fit['quality']):
                uv, xyz = fit['uv'][i], fit['xyz'][i]
                p = ((uv - .5) / 2).astype(np.float32)
                near = np.flatnonzero(free & (np.linalg.norm(pts - p, axis=1) < 2.5))
                pid = None
                if len(near):
                    j = near[np.argmin(np.linalg.norm(pts[near] - p, axis=1))]
                    test = int(ids[j])
                    if test not in anchors or np.linalg.norm(anchors[test] - xyz) < 2.8:
                        pid = test
                        free[j] = False
                if pid is None:
                    pid = self.next_id
                    self.next_id += 1
                anchors[pid] = xyz
                observations.append([pid, float(uv[0]), float(uv[1])] + [float(v) for v in xyz])
                placed.append(p)
                if len(observations) >= 40:
                    break
            pts = np.concatenate((np.asarray(placed).reshape(-1, 2), pts[free]), axis=0)
            ids = np.r_[[o[0] for o in observations], ids[free]].astype(int)
            self.geo_ids.update(o[0] for o in observations)
            for link in links:
                link[6] = int(link[0] in self.geo_ids)
            result.update(accepted=True, inliers=fit['count'], reprojection_px=fit['reproj'],
                          camera_center=fit['pc'].tolist(), R_IE=(self.ext[:3, :3].T @ fit['R']).tolist(),
                          pI=(fit['pc'] + fit['R'].T @ self.ext[:3, 3]).tolist(), observations=observations)
        pts, ids = pts[:110], ids[:110]
        if len(pts) < 90:
            mask = np.full(small.shape, 255, np.uint8)
            for p in pts:
                cv2.circle(mask, tuple(int(v) for v in p), 8, 0, -1)
            refill = cv2.goodFeaturesToTrack(small, 110 - len(pts), .01, 9, mask=mask, blockSize=5)
            if refill is not None:
                pts = np.concatenate((pts, refill.reshape(-1, 2)), axis=0)
                ids = np.r_[ids, np.full(len(refill), -1, dtype=int)]
        anchors = {pid: anchors[pid] for pid in ids if pid in anchors}
        self.geo_ids = set(anchors)
        self.prev = dict(time=job['time'], image=small, points=np.asarray(pts, np.float32), ids=ids, anchors=anchors)
        stages['pack_observations'] = time.perf_counter() - tic
        result.update(links=dict(previous_time=previous_time, features=links), cuts=[],
                      compute_s=time.perf_counter() - start, track_s=stages['temporal_links'],
                      stages_s=stages, map_grid=info, geo_tracks=len(self.geo_ids))
        return result

    def close(self):
        self.dop.close()
        self.dsm.close()

