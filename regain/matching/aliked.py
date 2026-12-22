"""ALIKED-N16 + LightGlue tracking matcher used by REGAIN after joint initialization.

Each request projects the camera frame to the ground next to the orthophoto
window (``projection.GroundProjector``), matches the two images with
ALIKED-N16 and LightGlue at twice the pair resolution, and fits rigid
east/north/yaw candidates (``candidates.fit_candidates``).
"""
import resource
import time

import cv2
import numpy as np

from . import models
from .candidates import fit_candidates
from .projection import GroundProjector, SEARCH_RADIUS_M


def _tensor(torch, image, device):
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(device).float() / 255.


def _resize_for_features(image, scale):
    height, width = image.shape[:2]
    out_width, out_height = int(round(width * scale)), int(round(height * scale))
    if (out_width, out_height) == (width, height):
        return image, np.ones(2)
    resized = cv2.resize(image, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
    if resized.ndim == 2:
        resized = resized[:, :, None]
    return resized, np.array([out_width / width, out_height / height])


class AlikedLightGlue(object):
    """Correspondences between the projected query and the map window of one pair."""

    def __init__(self, device, lightglue_source, torch_home, deform_conv_cuda_library=None):
        import torch
        models.use_lightglue(lightglue_source)
        from lightglue import ALIKED, LightGlue
        from lightglue.utils import rbd
        if deform_conv_cuda_library:
            torch.ops.load_library(str(deform_conv_cuda_library))
        with models.weights(torch_home, models.ALIKED_WEIGHTS):
            self.query = ALIKED(model_name='aliked-n16', max_num_keypoints=1024).eval().to(device)
            self.orthophoto = ALIKED(model_name='aliked-n16', max_num_keypoints=2048).eval().to(device)
            self.glue = LightGlue(features='aliked').eval().to(device)
        self.torch, self.rbd, self.device = torch, rbd, device

    def correspondences(self, pair):
        with self.torch.no_grad():
            a, sa = _resize_for_features(pair['query_rgb'], 2.)
            b, sb = _resize_for_features(pair['map_rgb'], 2.)
            fa = self.query.extract(_tensor(self.torch, a, self.device), resize=None)
            fb = self.orthophoto.extract(_tensor(self.torch, b, self.device), resize=None)
            assignment = self.rbd(self.glue({'image0': fa, 'image1': fb}))
            ia, ib = assignment['matches'].T
            uv = self.rbd(fa)['keypoints'][ia].cpu().numpy()
            mv = self.rbd(fb)['keypoints'][ib].cpu().numpy()
            return (uv + .5) / sa - .5, (mv + .5) / sb - .5


class TrackingMatcher(object):
    """Callable matcher: request dict (with ``bgr``) to a response with ranked candidates."""

    def __init__(self, arrays, calibration, model, flight_height_m=100., search_radius_m=SEARCH_RADIUS_M):
        self.projector = GroundProjector(arrays, calibration, flight_height_m, search_radius_m)
        self.model = model

    def close(self):
        pass

    def __call__(self, job):
        started = time.monotonic()
        pair = self.projector.project(job)
        projected = time.monotonic()
        response = dict(status=pair['status'], reason=pair['reason'], candidates=[], num_matches=0)
        if pair['status'] == 'ok':
            query, reference = self.model.correspondences(pair)
            response.update(num_matches=len(query), candidates=fit_candidates(pair, query, reference))
        finished = time.monotonic()
        return dict(response, projection_s=projected - started,
                    inference_s=finished - projected if pair['status'] == 'ok' else None,
                    compute_s=finished - started, match_started_mono_s=started,
                    match_finished_mono_s=finished,
                    worker_rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.)
