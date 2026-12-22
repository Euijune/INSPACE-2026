"""Rigid east/north/yaw candidates from query-to-orthophoto correspondences.

The query and the map window of a projected pair share one heading-aligned
metric grid (see ``projection.py``). Translation modes are seeded from a vote
histogram for each yaw guess, refined by a consensus least-squares fit, and
the most-supported distinct modes are returned with a local least-squares
covariance.
"""
import math

import cv2
import numpy as np

YAW_DEGREES = (-2., -1., 0., 1., 2.)
TOP_K = 3
SUPPRESSION_M = 2.
INLIER_PX = 2.0
MIN_INLIERS = 6


def _rotation(yaw_rad):
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s], [s, c]])


def _axes(pair):
    # Rows are the east/north directions of the horizontal and vertical image axes.
    return np.array([pair['ux'], pair['uy']], dtype=float)


def _radius(pair):
    return float(pair['gsd_m']) * int(pair['margin_px'])


def inside_mask(points, mask):
    height, width = mask.shape
    finite = np.isfinite(points).all(axis=1)
    valid = finite & (points[:, 0] >= 0) & (points[:, 0] <= width - 1)
    valid &= (points[:, 1] >= 0) & (points[:, 1] <= height - 1)
    xy = np.rint(points[valid]).astype(int)
    valid[valid] = mask[xy[:, 1], xy[:, 0]]
    return valid


def points_to_enu(uv, shape, pair):
    """East/north of pair pixels relative to the camera centre."""
    origin = (np.array(shape[::-1]) - 1.) / 2.
    offset = (uv - origin) * float(pair['gsd_m'])
    grid_from_camera = np.asarray(pair['grid_center_xy']) - np.asarray(pair['camera_xy'])
    return offset @ _axes(pair) + grid_from_camera


def _translation_seeds(offsets, axes, radius, step):
    """Strong local translation modes, after removing the current yaw guess."""
    heading = offsets @ axes.T
    finite_region = np.all(np.abs(heading) <= radius + step, axis=1)
    heading = heading[finite_region]
    if len(heading) == 0:
        return []
    extent = radius + step
    bins = 1 + int(np.ceil(2 * extent / step))
    cells = np.floor((heading + extent) / step).astype(int)
    histogram = np.bincount(cells[:, 1] * bins + cells[:, 0], minlength=bins * bins)
    histogram = histogram.reshape(bins, bins).astype(np.float32)
    votes = cv2.boxFilter(histogram, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    seeds = []
    for _ in range(6):
        row, col = np.unravel_index(votes.argmax(), votes.shape)
        if votes[row, col] < 3:
            break
        keep = (np.abs(cells[:, 0] - col) <= 1) & (np.abs(cells[:, 1] - row) <= 1)
        seeds.append(np.median(heading[keep], axis=0) @ axes)
        votes[max(0, row - 1):row + 2, max(0, col - 1):col + 2] = 0
    return seeds


def _update_pose(query, orthophoto):
    """Constrained least-squares yaw and translation for a consensus set."""
    a = query - query.mean(axis=0)
    b = orthophoto - orthophoto.mean(axis=0)
    cross = float(a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0])
    dot = float(np.sum(a * b))
    bound = math.radians(max(YAW_DEGREES))
    angle = float(np.clip(math.atan2(cross, dot), -bound, bound))
    delta = np.mean(orthophoto - query @ _rotation(angle).T, axis=0)
    return angle, delta


def _pose_consensus(query, orthophoto, angle, initial, tolerance, min_inliers):
    delta = initial
    for _ in range(3):
        residual = orthophoto - query @ _rotation(angle).T - delta
        mask = np.sum(residual * residual, axis=1) <= tolerance ** 2
        if np.count_nonzero(mask) < min_inliers:
            return None
        angle, delta = _update_pose(query[mask], orthophoto[mask])
    residual = orthophoto - query @ _rotation(angle).T - delta
    squared = np.sum(residual * residual, axis=1)
    inliers = squared <= tolerance ** 2
    count = int(np.count_nonzero(inliers))
    if count < min_inliers:
        return None
    return {
        'match_covariance': residual_covariance(query[inliers], angle, squared[inliers]),
        'delta_enu': delta.tolist(),
        'yaw_deg': math.degrees(angle),
        'score': count,
        'inliers': count,
        'num_matches': len(query),
        'inlier_rmse_m': float(np.sqrt(np.mean(squared[inliers]))),
    }


def _diverse(candidates):
    distinct = []
    for candidate in candidates:
        delta = np.array(candidate['delta_enu'])
        if all(np.linalg.norm(delta - old['delta_enu']) >= SUPPRESSION_M for old in distinct):
            distinct.append(candidate)
            if len(distinct) == TOP_K:
                break
    return distinct


def fit_candidates(pair, query_uv, map_uv, inlier_px=INLIER_PX, min_inliers=MIN_INLIERS):
    """Distinct rigid-pose consensus modes from any correspondence model."""
    query_uv, map_uv = np.asarray(query_uv, dtype=float), np.asarray(map_uv, dtype=float)
    if query_uv.shape != map_uv.shape or query_uv.ndim != 2 or query_uv.shape[1] != 2:
        raise ValueError('query and map correspondences must have identical Nx2 shapes')
    query_mask = np.asarray(pair['query_valid'], dtype=bool)
    map_mask = np.asarray(pair['map_valid'], dtype=bool)
    valid = inside_mask(query_uv, query_mask) & inside_mask(map_uv, map_mask)
    if np.count_nonzero(valid) < min_inliers:
        return []
    query = points_to_enu(query_uv[valid], query_mask.shape, pair)
    orthophoto = points_to_enu(map_uv[valid], map_mask.shape, pair)
    axes, radius = _axes(pair), _radius(pair)
    tolerance = inlier_px * float(pair['gsd_m'])
    candidates = []
    for yaw_deg in YAW_DEGREES:
        angle = math.radians(yaw_deg)
        offsets = orthophoto - query @ _rotation(angle).T
        for seed in _translation_seeds(offsets, axes, radius, tolerance):
            candidate = _pose_consensus(query, orthophoto, angle, seed, tolerance, min_inliers)
            if candidate is not None and np.all(np.abs(axes @ candidate['delta_enu']) <= radius + 1e-8):
                candidates.append(candidate)
    candidates.sort(key=lambda c: (-c['inliers'], c['inlier_rmse_m']))
    return _diverse(candidates)


def residual_covariance(query_inliers, angle, squared_residuals):
    """Local least-squares covariance (east, north, yaw) at the selected consensus pose."""
    rotated = query_inliers @ _rotation(angle).T
    # The rotational column is Up x R(yaw) q, at the camera origin.
    jacobian = np.zeros((len(rotated), 2, 3))
    jacobian[:, 0, 0] = jacobian[:, 1, 1] = 1.
    jacobian[:, 0, 2] = -rotated[:, 1]
    jacobian[:, 1, 2] = rotated[:, 0]
    design = jacobian.reshape(-1, 3)
    information = design.T @ design
    if np.linalg.matrix_rank(information) < 3:
        # Singular fits stay ranked; the packet builder treats them as untestable.
        return None
    variance = float(np.sum(squared_residuals)) / (2 * len(rotated) - 3)
    cov = variance * np.linalg.solve(information, np.eye(3))
    return ((cov + cov.T) * .5).tolist()
