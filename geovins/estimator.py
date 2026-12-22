"""GeoVINS† estimator: the GeoVINS V3 filter host (``regain.filter.estimator.Estimator``) with the GeoVINS request policy.

The filter lifecycle is the shared one: stationary bootstrap at the launch pose, map keyframes (keyframe links ``K``,
map-point packets ``G`` and their KLT bearings ``B``), joint initialization of 3 to 5 accepted seed keyframes with the
IMU, catch-up and the exchange to the initialized session. GeoVINS† differs in the requests:

- Seed requests (until the first geographic initialization) are cut around the known start, the GNSS-fused EKF2
  position at the start of the hold, and not around the last accepted PnP camera centre.
- Their attitude is turned about the up axis by one fixed offset, taken at the first seed request, that brings the
  bootstrap filter's forward axis to the EKF2 heading of the known start.
- There is no map retrieval: a request after five seconds without an accepted match stays a tracking request.

``output`` is the external-vision message of the latest state with an age limit (the PX4 fusion horizon).
Python 3.6 compatible.
"""
import math

import numpy as np

from regain.filter.estimator import Estimator, external_vision
from regain.geometry import heading_offset, quat_to_matrix, rotation_z


class GeovinsEstimator(Estimator):
    def __init__(self, *args, **kwargs):
        Estimator.__init__(self, *args, **kwargs)
        self.seed_yaw = None
        self.seed_yaw_offset = None
        self.last_sent = None
        # External-vision down is minus PX4's altitude when set from the known start (px4_map_origin_altitude_m,
        # the map origin's altitude in PX4's altitude frame; stock PX4 EKF2), otherwise from the launch point.
        self.map_origin_altitude_m = None

    def set_seed(self, position, yaw_enu_rad=None):
        """Known start (map ENU) and its EKF2 heading; installed once."""
        if yaw_enu_rad is not None and not math.isfinite(float(yaw_enu_rad)):
            raise ValueError('finite known-start heading required')
        accepted = Estimator.set_seed(self, position)
        if accepted and yaw_enu_rad is not None:
            self.seed_yaw = float(yaw_enu_rad)
        return accepted

    def search(self, stamp):
        request = Estimator.search(self, stamp)
        if request['mode'] == 'recover':
            request.update(mode='track', recovery=False)
        if request['mode'] != 'seed' or self.geographic_initialized:
            return request
        if self.seed is not None:
            request['camera_center_enu_m'] = self.seed.tolist()
        if self.seed_yaw is not None and self.state is not None and self.reset_counter == 0:
            if self.seed_yaw_offset is None:
                self.seed_yaw_offset = heading_offset(quat_to_matrix(self.state['quaternion_jpl']), self.seed_yaw)
            R = np.asarray(request['R_CtoE'], float).reshape(3, 3)
            request['R_CtoE'] = (rotation_z(self.seed_yaw_offset) @ R).ravel().tolist()
            request['seed_heading_offset_rad'] = self.seed_yaw_offset
        return request

    def output(self, now_us, max_age_us=250000, variance_floor=1e-4):
        """External-vision message of a state not sent before; None when there is nothing new."""
        if self.stopped or self.state is None:
            return None
        identity = (self.reset_counter, self.state['stamp_us'])
        if identity == self.last_sent:
            return None
        result = external_vision(self.state, self.launch, int(now_us), reset_counter=self.reset_counter,
                                 map_origin_altitude_m=self.map_origin_altitude_m,
                                 variance_floor=variance_floor, max_age_us=max_age_us)
        self.last_sent = identity
        return result
