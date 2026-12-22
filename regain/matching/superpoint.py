"""SuperPoint + LightGlue matcher on a perspective map crop, with PnP (joint-initialization fallback).

For each keyframe the orthophoto is drawn into a 1024 x 576 image of the
estimated camera view (homography to the horizontal plane at the optical-axis
ground height), restricted to a north-up ground square whose side is the
larger nadir footprint dimension times 1.2. SuperPoint + LightGlue matches the
query to the crop, the matches are lifted with the DSM, and an EPnP RANSAC with
LM refinement accepts the pose. Every accepted map inlier gets a persistent
track ID and the keyframe links to the previous keyframe carry those IDs.
"""
import time

import cv2
import numpy as np

from . import models

RANSAC_PX, MEDIAN_PX, MIN_MATCHES, MIN_INLIERS, MAX_OBS = 3., 2., 12, 12, 40   # at 1024 px detection width
MAP_KEYPOINTS = 2048
CROP_WH = (1024, 576)
AREA_K = 1.2
RAY_STEP_M, RAY_MAX_HORIZONTAL_M = 1.0, 2000.
NORTH_UP = (np.array([1., 0.]), np.array([0., -1.]))


class CropMatcher(object):
    def __init__(self, surface, calibration, flight_height_m, device='cuda', lightglue_source=None, torch_home=None):
        """``surface`` is a ``surface.SurfaceMap``; ``calibration`` holds K, size and ``T_cam_imu``."""
        import torch
        k = calibration
        self.K = np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1.]])
        self.Kinv = np.linalg.inv(self.K)
        self.ext = np.array(k['T_cam_imu'], dtype=float)
        self.width, self.height = int(k['width']), int(k['height'])
        self.scale = self.width / 1024.
        self.device = device
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        cv2.setRNGSeed(42)
        models.use_lightglue(lightglue_source)
        from lightglue import SuperPoint, LightGlue
        from lightglue.utils import rbd
        with models.weights(torch_home, models.SUPERPOINT_WEIGHTS):
            self.sp = SuperPoint(max_num_keypoints=1024).eval().to(device)
            self.sp_map = SuperPoint(max_num_keypoints=MAP_KEYPOINTS).eval().to(device)
            self.lg = LightGlue(features='superpoint').eval().to(device)
        self.torch, self.rbd = torch, rbd
        self.surface = surface
        self.mapim = surface.dop_bgr()
        self.flight_height_m = float(flight_height_m)
        self.prev = None
        self.next_id = 10000000
        self.geo_ids = set()

    def close(self):
        pass

    # ---- geometry -------------------------------------------------------------------------------------
    def terrain_hit(self, c, d):
        """First point where the ray c + s d meets the DSM: (point, kind) or (None, None)."""
        surface = self.surface
        d = np.asarray(d, float) / np.linalg.norm(d)
        if d[2] >= -1e-6:
            return None, None
        s_max = min(RAY_MAX_HORIZONTAL_M / max(np.hypot(d[0], d[1]), 1e-6), (c[2] - surface.dsm_min_up() + 1.) / -d[2])
        s = np.arange(0., s_max + RAY_STEP_M, RAY_STEP_M)
        p = c[None, :] + s[:, None] * d[None, :]
        h = surface.dsm_heights(p[:, :2])
        below = np.isfinite(h) & (p[:, 2] <= h)
        if not below.any():
            return None, None
        i = int(np.argmax(below))
        if i == 0:
            return None, None   # camera at or under the surface
        lo, hi = s[i - 1], s[i]
        for _ in range(30):
            mid = .5 * (lo + hi)
            q = c + mid * d
            hq = surface.dsm_heights(q[None, :2])[0]
            if np.isfinite(hq) and q[2] <= hq:
                hi = mid
            else:
                lo = mid
        q = c + lo * d
        return c + hi * d, ('dsm' if np.isfinite(surface.dsm_heights(q[None, :2])[0]) else 'dsm_edge')

    def ground_under(self, c, fallback_agl):
        """DSM height under the camera and AGL, with the flight-height fallback."""
        zg = self.surface.ground_height(c[0], c[1])
        source = 'dsm'
        if zg is None:
            zg = c[2] - (fallback_agl if fallback_agl is not None else self.flight_height_m)
            source = 'fallback_height'
        agl = c[2] - zg
        if not agl > 1.:
            agl = fallback_agl if fallback_agl is not None else self.flight_height_m
            zg = c[2] - agl
            source = 'fallback_height_agl'
        return zg, agl, source

    def axis_ground(self, c, R, zg):
        """Optical-axis ground point: DSM hit, else the plane at zg, else the point under the camera."""
        d = R @ (self.Kinv @ np.array([self.width / 2., self.height / 2., 1.]))
        hit, kind = self.terrain_hit(c, d)
        if hit is None and d[2] < -1e-6:
            hit = c + (zg - c[2]) / d[2] * d
            kind = 'plane'
        elif hit is None:
            hit = np.array([c[0], c[1], zg])
            kind = 'below_camera'
        return hit, kind

    def crop(self, centre, R_CtoE, fallback_agl=None):
        """Perspective map crop. Returns (crop_bgr, H_crop_to_dop, info)."""
        c = np.asarray(centre, float)
        R = np.asarray(R_CtoE, float).reshape(3, 3)
        zg, agl, source = self.ground_under(c, fallback_agl)
        hit, kind = self.axis_ground(c, R, zg)
        side = max(AREA_K * agl * self.width / self.K[0, 0], AREA_K * agl * self.height / self.K[1, 1])
        w, h = CROP_WH
        s = w / self.width
        Kpi = np.linalg.inv(np.diag([s, s, 1.]) @ self.K)
        zc = hit[2]
        Mg = np.vstack([(zc - c[2]) * R[0] + c[0] * R[2], (zc - c[2]) * R[1] + c[1] * R[2], R[2]]) @ Kpi   # crop px -> ENU
        tr = ~self.surface.dop.transform
        offset = self.surface.offset
        H = (np.array([[tr.a, tr.b, tr.c], [tr.d, tr.e, tr.f], [0, 0, 1.]])
             @ np.array([[1, 0, offset[0]], [0, 1, offset[1]], [0, 0, 1.]]) @ Mg)
        cut = cv2.warpPerspective(self.mapim, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        p = np.stack([u, v, np.ones_like(u)], -1)
        below = (p @ Kpi.T) @ R[2] < -1e-6
        gh = p @ Mg.T
        gxy = gh[..., :2] / np.where(np.abs(gh[..., 2:3]) > 1e-12, gh[..., 2:3], 1e-12)
        ux, uy = NORTH_UP
        ctr = hit[:2]
        rel = gxy - ctr
        keep = below & (np.abs(rel @ ux) <= side / 2) & (np.abs(rel @ uy) <= side / 2)
        cut[~keep] = 0
        region = np.array([ctr + a * side / 2 * ux + b * side / 2 * uy for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        info = dict(ground_from=source, cut_ground='optical_perspective', agl_m=float(agl), ground_z_m=float(zg),
                    cut_wh=[w, h], corners_enu=region.tolist(), centre_enu=c.tolist(), axis_ground=kind,
                    axis_ground_enu=hit.tolist(), plane_up_m=float(zc), ground_w_m=float(side),
                    ground_h_m=float(side), kept_fraction=float(keep.mean()), crop_x_axis_enu=ux.tolist())
        return cut, H, info

    def coords(self, uv):
        xyz, ids = self.surface.lift(uv)
        full = np.full((len(uv), 3), np.nan)
        full[ids] = xyz
        return full

    # ---- matching -------------------------------------------------------------------------------------
    def match_cut(self, fq, cut, H):
        """LightGlue between the query features and the crop: query indices, query uv, DOP px, match count."""
        rbd = self.rbd
        t = self.torch.from_numpy(cv2.cvtColor(cut, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float().to(self.device) / 255.
        fm = self.sp_map.extract(t, resize=None)
        m = rbd(self.lg({'image0': fq, 'image1': fm}))['matches'].cpu().numpy()
        if len(m) == 0:
            return np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2)), 0
        qi = m[:, 0]
        uv = rbd(fq)['keypoints'][qi].cpu().numpy().astype(np.float64)
        kp = rbd(fm)['keypoints'][m[:, 1]].cpu().numpy().astype(np.float64).reshape(-1, 1, 2)
        mp = cv2.perspectiveTransform(kp, H).reshape(-1, 2)
        return qi, uv, mp, int(len(m))

    def pnp(self, qi, uv, mp):
        if len(uv) < MIN_MATCHES:
            return None
        xyz = self.coords(mp)
        valid = np.isfinite(xyz).all(1)
        qi, uv, xyz, mp = qi[valid], uv[valid].astype(np.float64), xyz[valid].astype(np.float64), mp[valid]
        if len(uv) < MIN_MATCHES:
            return None
        ok, r, t, ins = cv2.solvePnPRansac(xyz, uv, self.K, None, iterationsCount=500,
                                           reprojectionError=RANSAC_PX * self.scale, confidence=.999,
                                           flags=cv2.SOLVEPNP_EPNP)
        if not ok or ins is None or len(ins) < MIN_INLIERS:
            return None
        ids = ins[:, 0]
        r, t = cv2.solvePnPRefineLM(xyz[ids], uv[ids], self.K, None, r, t)
        R = cv2.Rodrigues(r)[0]
        pc = -R.T @ t[:, 0]
        err = np.linalg.norm(cv2.projectPoints(xyz[ids], r, t, self.K, None)[0][:, 0] - uv[ids], axis=1)
        if np.median(err) > MEDIAN_PX * self.scale or ((xyz[ids] @ R.T + t[:, 0])[:, 2] <= 0).any():
            return None
        return dict(count=int(len(ids)), qi=qi[ids], uv=uv[ids], xyz=xyz[ids], mp=mp[ids], R=R, pc=pc,
                    reproj=float(np.median(err)))

    def track(self, f, t):
        """LightGlue to the previous keyframe; persistent IDs for every match; geo flag per link."""
        rbd = self.rbd
        kp = rbd(f)['keypoints'].cpu().numpy()
        ids = np.full(len(kp), -1, np.int64)
        links = []
        if self.prev is not None:
            res = rbd(self.lg({'image0': self.prev['f'], 'image1': f}))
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

    def match(self, job):
        """job: frame, time, gray, mode ('seed'|'track'), camera_center_enu_m, R_CtoE (9), agl_hint."""
        tic = time.monotonic()
        gray = job['gray']
        result = dict(frame=job['frame'], time=job['time'], mode=job['mode'], accepted=False, compute_s=0.)
        with self.torch.inference_mode():
            image = self.torch.from_numpy(np.ascontiguousarray(gray)).float()[None].to(self.device) / 255.
            fq = self.sp.extract(image, resize=1024)
            links = self.track(fq, job['time'])
            track_s = time.monotonic() - tic
            centre = np.asarray(job['camera_center_enu_m'], float)
            R = np.asarray(job['R_CtoE'], float).reshape(3, 3)
            cut, H, info = self.crop(centre, R, job.get('agl_hint'))
            qi, uv, mp, n = self.match_cut(fq, cut, H)
            cuts = [dict(kind=job['mode'], matches=n, **info)]
            best = self.pnp(qi, uv, mp)
            if best is not None:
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
                # Half of the observation budget goes to tracks seen on the map before and half to new
                # map tracks (each half fills from the other).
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
        result.update(links=links, cuts=cuts, compute_s=time.monotonic() - tic, track_s=track_s,
                      geo_tracks=len(self.geo_ids))
        return result
