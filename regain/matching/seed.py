"""Joint-initialization matcher: patch registration first, SuperPoint + LightGlue crop when it fails."""
import json

import cv2
import numpy as np

PATCH_FIRST_ID = 60000000


class SeedMatcher(object):
    def __init__(self, patch, crop, log=None):
        """``patch`` is a ``patch.PatchMatcher``; ``crop`` a ``superpoint.CropMatcher``; ``log`` a text stream."""
        self.patch = patch
        self.patch.next_id = PATCH_FIRST_ID
        self.crop = crop
        self._log = log

    def close(self):
        self.patch.close()

    def __call__(self, job):
        if 'gray' not in job:
            job = dict(job, gray=cv2.cvtColor(job['bgr'], cv2.COLOR_BGR2GRAY))
        patch = self.patch.match(job)
        result = patch
        source = 'patch'
        if not result.get('accepted'):
            result = self.crop.match(job)
            source = 'sp-lg'
        if self._log is not None:
            row = dict(frame=job['frame'], time=job['time'], source=source,
                       accepted=bool(result.get('accepted')), inliers=result.get('inliers'),
                       request_center=np.asarray(job['camera_center_enu_m']).tolist(),
                       compute_s=result.get('compute_s'), patch_accepted=bool(patch.get('accepted')),
                       patch_inliers=patch.get('inliers'),
                       stock_match_counts=[cut.get('matches') for cut in result.get('cuts', [])])
            self._log.write(json.dumps(row, default=float) + '\n')
        return result
