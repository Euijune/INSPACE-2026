"""Heading-aligned ground projection of a camera frame next to the orthophoto window.

The map window and the yaw-zero query share the same physical centre and a
0.5 m cell. In ENU, image x increases along ``ux`` and image y along ``uy``.
The map window adds the search radius on all sides. Any correspondence model
can then fit rigid east/north/yaw candidates on the pair
(``candidates.fit_candidates``).
"""
import cv2
import numpy as np

from ..geometry import heading_axes

GSD_M = 0.5
SEARCH_RADIUS_M = 15.0


def axis_ground(raster, c, R_CtoE, K, wh, fallback_agl):
    """Optical-axis ray against the DSM by fixed-point iteration. Returns point, AGL, ground z."""
    d = R_CtoE @ (np.linalg.inv(K) @ np.array([wh[0] / 2., wh[1] / 2., 1.]))
    zg = float(raster.height(c[0], c[1]))
    if not np.isfinite(zg):
        zg = c[2] - fallback_agl
    if d[2] > -1e-3:
        return np.array([c[0], c[1], zg]), c[2] - zg, zg
    for _ in range(4):
        s = (zg - c[2]) / d[2]
        g = c + s * d
        z2 = float(raster.height(g[0], g[1]))
        if np.isfinite(z2):
            zg = z2
    s = (zg - c[2]) / d[2]
    g = c + s * d
    return g, c[2] - zg, zg


def grid_points(g0, ux, uy, nx, ny, gsd, margin=0):
    """East/north of a heading-aligned grid of (nx + 2 margin) x (ny + 2 margin) cells centred at g0."""
    W = nx + 2 * margin
    H = ny + 2 * margin
    i = (np.arange(W, dtype=np.float64) - (W - 1) / 2.) * gsd
    j = (np.arange(H, dtype=np.float64) - (H - 1) / 2.) * gsd
    I, J = np.meshgrid(i, j)
    return g0[0] + I * ux[0] + J * uy[0], g0[1] + I * ux[1] + J * uy[1]


def ortho_query(image, K, c, R_CtoE, E, N, Z, src_scale, return_remap=False):
    """Camera image (already downscaled by ``src_scale`` from the full-resolution K) sampled at ground points."""
    small = image
    sx, sy = src_scale
    h = int(round(small.shape[0] / sy))
    w = int(round(small.shape[1] / sx))
    X = np.stack([E - c[0], N - c[1], Z - c[2]], -1) @ R_CtoE   # rows: camera-frame points
    Zc = X[..., 2]
    ok = Zc > 1e-3
    Zs = np.where(ok, Zc, 1.)
    u = np.where(ok, K[0, 0] * X[..., 0] / Zs + K[0, 2], -1e6)
    v = np.where(ok, K[1, 1] * X[..., 1] / Zs + K[1, 2], -1e6)
    us = ((u + .5) * sx - .5).astype(np.float32)
    vs = ((v + .5) * sy - .5).astype(np.float32)
    val = cv2.remap(small.astype(np.float32), us, vs, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = ((u >= 1) & (u <= w - 2) & (v >= 1) & (v <= h - 2) & ok).astype(np.float32)
    if return_remap:
        return val, inside, np.stack(((us.astype(float) + .5) / sx - .5, (vs.astype(float) + .5) / sy - .5), axis=-1)
    return val, inside


class GroundProjector(object):
    def __init__(self, arrays, calibration, flight_height_m=100., search_radius_m=SEARCH_RADIUS_M):
        """``arrays`` is a ``surface.MapArrays``; ``calibration`` holds fx, fy, cx, cy, width, height."""
        self.raster = arrays
        cal = calibration
        self.K = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1.]])
        self.Kinv = np.linalg.inv(self.K)
        self.wh = (int(cal['width']), int(cal['height']))
        self.flight_h = float(flight_height_m)
        self.search_radius_m = float(search_radius_m)
        if (not np.isfinite(self.search_radius_m) or self.search_radius_m <= 0
                or not np.isclose(self.search_radius_m / GSD_M, round(self.search_radius_m / GSD_M))):
            raise ValueError('search radius must be a positive multiple of 0.5 m')

    def ground_of_pixels(self, c, R, uv, zg_fallback):
        """DSM intersection of the rays through pixels uv (fixed-point iteration on the local height)."""
        d = (R @ (self.Kinv @ np.c_[uv, np.ones(len(uv))].T)).T
        z = np.full(len(uv), zg_fallback)
        for _ in range(4):
            s = (z - c[2]) / np.minimum(d[:, 2], -1e-3)
            g = c[None, :] + s[:, None] * d
            h = self.raster.height(g[:, 0], g[:, 1])
            z = np.where(np.isfinite(h), h, z)
        s = (z - c[2]) / np.minimum(d[:, 2], -1e-3)
        return c[None, :] + s[:, None] * d

    def footprint_rect(self, c, R, ux, uy, zg, margin_frac=.97):
        """Largest heading-aligned rectangle centred on the footprint centroid inside the image's ground footprint."""
        W, H = self.wh
        e = 2.
        border = np.array([[e, e], [W / 2, e], [W - e, e], [W - e, H / 2], [W - e, H - e], [W / 2, H - e],
                           [e, H - e], [e, H / 2]])
        G = self.ground_of_pixels(c, R, border, zg)[:, :2]
        cen = G[[0, 2, 4, 6]].mean(0)
        P = np.stack([(G - cen) @ ux, (G - cen) @ uy], 1).astype(np.float32).reshape(-1, 1, 2)
        hx = float(np.min(np.abs(P[[3, 7], 0, 0])))
        hy = float(np.min(np.abs(P[[1, 5], 0, 1])))
        f = 1.
        while f > .3:
            corners = [(sx * f * hx, sy * f * hy) for sx in (-1, 1) for sy in (-1, 1)]
            if all(cv2.pointPolygonTest(P, pt, False) >= 0 for pt in corners):
                break
            f -= .05
        return cen, f * hx * margin_frac, f * hy * margin_frac

    def project(self, job, return_remap=False):
        raster = self.raster
        c = np.asarray(job['camera_center_enu_m'], dtype=float)
        rotation = np.asarray(job['R_CtoE'], dtype=float).reshape(3, 3)
        rgb = job.get('rgb')
        if rgb is None:
            rgb = cv2.cvtColor(job['bgr'], cv2.COLOR_BGR2RGB)
        if rgb.dtype != np.uint8 or rgb.shape != (self.wh[1], self.wh[0], 3):
            raise ValueError('expected calibration-sized uint8 RGB image')
        _, agl, fallback_height = axis_ground(raster, c, rotation, self.K, self.wh, self.flight_h)
        if not agl > 5.0:
            return {'status': 'invalid', 'reason': 'agl', 'agl_m': float(agl) if np.isfinite(agl) else None}
        ux, uy = heading_axes(rotation)
        center, hx, hy = self.footprint_rect(c, rotation, ux, uy, fallback_height)
        nx = int(2 * hx / GSD_M) // 2 * 2
        ny = int(2 * hy / GSD_M) // 2 * 2
        if nx < 40 or ny < 24:
            return {'status': 'invalid', 'reason': 'footprint', 'agl_m': float(agl)}
        margin = int(round(self.search_radius_m / GSD_M))
        east, north = grid_points(center, ux, uy, nx, ny, GSD_M)
        height = raster.height(east, north)
        height = np.where(np.isfinite(height), height, fallback_height)
        map_east, map_north = grid_points(center, ux, uy, nx, ny, GSD_M, margin)
        map_u, map_v = raster.dop_coords(map_east, map_north)
        map_valid = cv2.remap(raster.bgr, map_u, map_v, cv2.INTER_NEAREST).max(axis=2) > 0
        if map_valid.mean() < 0.5:
            return {'status': 'invalid', 'reason': 'map_coverage', 'agl_m': float(agl)}
        map_bgr = cv2.remap(raster.bgr, map_u, map_v, cv2.INTER_LINEAR)
        map_rgb = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2RGB)
        width, rows = self.wh
        scale = min(1.0, agl / self.K[0, 0] / GSD_M)
        shape = (max(8, int(round(width * scale))), max(8, int(round(rows * scale))))
        src_scale = (shape[0] / width, shape[1] / rows)
        small_rgb = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA)
        projected = ortho_query(small_rgb, self.K, c, rotation, east, north, height, src_scale,
                                return_remap=return_remap)
        query, mask = projected[0], projected[1]
        pair = {'status': 'ok', 'reason': '', 'agl_m': float(agl), 'query_rgb': np.rint(query).astype(np.uint8),
                'map_rgb': map_rgb, 'query_valid': mask.astype(bool), 'map_valid': map_valid,
                'gsd_m': GSD_M, 'margin_px': margin, 'ux': ux, 'uy': uy,
                'camera_xy': c[:2], 'grid_center_xy': center}
        if return_remap:
            pair['remap'] = projected[2]
        return pair
