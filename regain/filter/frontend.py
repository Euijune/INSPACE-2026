"""FAST + KLT visual front end following the OpenVINS monocular KLT tracker.

Per frame, as OpenVINS ``TrackKLT`` (commit 69488123): histogram-equalise the
image; on the previous image drop tracks within 10 px of the border or closer
than ``min_px_dist`` to an earlier track and, when at least min(20, 50 % of
``num_pts``) tracks are missing, add FAST corners (threshold 20) at least
``min_px_dist`` from every track; track them with pyramidal KLT (15 px window,
5 levels); keep those that pass a fundamental-matrix RANSAC on normalised
coordinates and lie inside the image. Differences from OpenVINS: no detection
grid (the strongest FAST responses over the whole image fill the gap) and
every frame is processed.
"""
import cv2
import numpy as np


class Frontend(object):
    def __init__(self, fx, fy, cx, cy, num_pts=150, fast_threshold=20, min_px_dist=8, window=15, max_level=5,
                 histogram=True, edge=10, min_feat_percent=0.5, ransac_px=2.0):
        self.f = np.array([fx, fy], np.float64)
        self.c = np.array([cx, cy], np.float64)
        self.num_pts, self.d, self.edge = int(num_pts), int(min_px_dist), int(edge)
        self.min_feat_percent = float(min_feat_percent)
        self.window, self.max_level, self.histogram = int(window), int(max_level), bool(histogram)
        self.ransac_threshold = float(ransac_px) / float(max(fx, fy))
        self.fast = cv2.FastFeatureDetector_create(threshold=int(fast_threshold), nonmaxSuppression=True)
        self.criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
        self.prev = None
        self.pts = np.empty((0, 2), np.float32)
        self.ids = []
        self.nextid = 1

    def _prepare(self, im):
        return cv2.equalizeHist(im) if self.histogram else im

    def _detect(self, img, pts, ids):
        h, w = img.shape[:2]
        d = self.d
        gw, gh = int(w / d), int(h / d)
        close = np.zeros((gh, gw), bool)
        blocked = np.zeros((h, w), np.uint8)
        keep = []
        for k, (x, y) in enumerate(pts):
            xi, yi = int(x), int(y)
            if xi < self.edge or xi >= w - self.edge or yi < self.edge or yi >= h - self.edge:
                continue
            gx, gy = int(x / d), int(y / d)
            if not (0 <= gx < gw and 0 <= gy < gh) or close[gy, gx]:
                continue
            close[gy, gx] = True
            keep.append(k)
            if xi - d >= 0 and xi + d < w and yi - d >= 0 and yi + d < h:
                cv2.rectangle(blocked, (xi - d, yi - d), (xi + d, yi + d), 255, -1)
        pts = pts[keep].reshape(-1, 2)
        ids = [ids[k] for k in keep]
        need = self.num_pts - len(pts)
        if need < min(20, int(self.min_feat_percent * self.num_pts)):
            return pts, ids
        corners = sorted(self.fast.detect(img, cv2.bitwise_not(blocked)), key=lambda k: k.response, reverse=True)
        new = []
        for kp in corners:
            if len(new) >= need:
                break
            gx, gy = int(kp.pt[0] / d), int(kp.pt[1] / d)
            if not (0 <= gx < gw and 0 <= gy < gh) or close[gy, gx]:
                continue
            close[gy, gx] = True
            new.append(kp.pt)
        if new:
            pts = np.vstack([pts, np.array(new, np.float32)])
            ids = ids + list(range(self.nextid, self.nextid + len(new)))
            self.nextid += len(new)
        return pts.astype(np.float32), ids

    def _match(self, prev, cur, pts):
        if len(pts) < 10:
            return np.zeros(len(pts), bool), pts
        p0 = pts.reshape(-1, 1, 2).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, p0.copy(), winSize=(self.window, self.window),
                                             maxLevel=self.max_level, criteria=self.criteria,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        p1 = p1.reshape(-1, 2)
        _, inlier = cv2.findFundamentalMat((pts - self.c) / self.f, (p1 - self.c) / self.f, cv2.FM_RANSAC,
                                           self.ransac_threshold, 0.999)
        good = inlier[:, 0].astype(bool) if inlier is not None and len(inlier) == len(pts) else np.zeros(len(pts), bool)
        ok = st[:, 0].astype(bool) & good
        h, w = cur.shape[:2]
        ok &= (p1[:, 0] >= 0) & (p1[:, 1] >= 0) & (p1[:, 0].astype(int) < w) & (p1[:, 1].astype(int) < h)
        return ok, p1.astype(np.float32)

    def step(self, im):
        img = self._prepare(im)
        if self.prev is None:
            self.pts, self.ids = self._detect(img, np.empty((0, 2), np.float32), [])
        else:
            pts, ids = self._detect(self.prev, self.pts, list(self.ids))   # top up on the previous image
            ok, moved = self._match(self.prev, img, pts)
            self.pts = moved[ok]
            self.ids = [i for i, g in zip(ids, ok) if g]
        self.prev = img
        return [(i, float(x), float(y)) for i, (x, y) in zip(self.ids, self.pts)]


def link(keyframe_gray, gray, observations):
    """Track map observation pixels from a keyframe to a later frame (forward-backward KLT)."""
    if not observations:
        return []
    pts = np.array([[o[1], o[2]] for o in observations], np.float32).reshape(-1, 1, 2)
    q, st, _ = cv2.calcOpticalFlowPyrLK(keyframe_gray, gray, pts, None, winSize=(31, 31), maxLevel=4)
    if q is None:
        return []
    b, sb, _ = cv2.calcOpticalFlowPyrLK(gray, keyframe_gray, q, None, winSize=(31, 31), maxLevel=4)
    ok = ((st[:, 0] > 0) & (sb[:, 0] > 0) & (np.linalg.norm(b - pts, axis=2)[:, 0] < 1) & (q[:, 0, 0] >= 0)
          & (q[:, 0, 1] >= 0) & (q[:, 0, 0] < gray.shape[1]) & (q[:, 0, 1] < gray.shape[0]))
    return [(o[0], float(p[0][0]), float(p[0][1])) for o, p, g in zip(observations, q, ok) if g]
