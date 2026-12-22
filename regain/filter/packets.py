"""Geographic pose measurements: ranked candidates to one native ``YB``/``YE`` packet.

A matching response yields up to three rigid east/north/yaw candidates. Each
eligible candidate becomes a measurement of the keyframe camera position and
IMU-forward yaw with ``R = scale * match_covariance + R_extra``. Candidates are
sent best first; the native filter gates each with NIS <= 11.34 and stops at
the first accepted one. ``YE`` closes the packet; when every tested candidate
was rejected the filter applies the selected covariance inflation once.
"""
from itertools import count
import math

import numpy as np

from ..config import validate_observation
from ..geometry import wrap_angle
from ..matching.candidates import MIN_INLIERS


def _ack(send, command, prefix, packet, size):
    ack = send(command)
    fields = ack.split()
    if len(fields) != size or fields[:3] != ['A', prefix, str(packet)]:
        raise RuntimeError('Unexpected native {} acknowledgement: {}'.format(prefix, ack))
    return ack, fields


def send_observations(send, lock, packet, capture_s, observations, allow_inflation=True):
    """One packet transaction. The caller shares ``lock`` with sensor traffic, or uses a single writer.

    Returns ``(end_decision, sent_count, replies)``; ``replies`` holds every
    ``A YB`` line and the final ``A YE`` line.
    """
    replies = []
    sent = 0
    with lock:
        for index, (pose, covariance) in enumerate(observations):
            payload = [capture_s] + list(pose) + list(covariance.ravel())
            line = 'YB {} {}'.format(packet, ' '.join(repr(float(x)) for x in payload))
            ack, fields = _ack(send, line, 'YB', packet, 19)
            if int(fields[3]) != index or fields[4] not in ('accepted', 'rejected', 'missing_clone', 'invalid'):
                raise RuntimeError('Unexpected candidate index or decision in ' + ack)
            replies.append(ack)
            sent += 1
            if fields[4] == 'accepted':
                break
        command = 'YE {}'.format(packet) if allow_inflation else 'YE {} 0'.format(packet)
        end, fields = _ack(send, command, 'YE', packet, 13)
        if not allow_inflation and fields[6] != '0':
            raise RuntimeError('Unexpected inflation during joint initialization catch-up')
        if fields[3] not in ('accepted', 'all_rejected', 'empty', 'untestable'):
            raise RuntimeError('Unexpected end decision in ' + end)
        if int(fields[4]) != sent:
            raise RuntimeError('Native tested-count mismatch in ' + end)
        if fields[11] != '0':
            raise RuntimeError('Expected the reserved yaw-cap field to be zero in ' + end)
        replies.append(end)
    return fields[3], sent, replies


class PacketController(object):
    """Build ranked native observations and record the native decision."""

    def __init__(self, observation, packet_sequence=None):
        config = validate_observation(observation)
        self.scale = config['match_covariance_scale']
        horizontal = config['extra_sigma_en_m']
        yaw = math.radians(config['extra_sigma_yaw_deg'])
        self.extra_cov = np.diag(np.square([horizontal, horizontal, yaw]))
        if 'extra_covariance_enu_yaw' in config:
            self.extra_cov = self.extra_cov + np.asarray(config['extra_covariance_enu_yaw'])
        fixed = config.get('fixed_observation_covariance_enu_yaw')
        self.fixed_cov = np.asarray(fixed) if fixed is not None else None
        self.packet_sequence = count() if packet_sequence is None else packet_sequence

    def apply(self, send, lock, capture_s, request, candidates):
        return self._apply(send, lock, capture_s, request, candidates)

    def apply_catchup(self, session, lock, capture_s, request, candidates):
        """Catch-up packet on a new session: requires the keyframe clone and never inflates."""
        send = session.send
        with lock:
            clone = send('J {!r}'.format(capture_s)).split()
            if clone == ['A', 'J', '0']:
                return dict(decision='expired', accepted=False)
            if len(clone) != 14 or clone[:3] != ['A', 'J', '1']:
                raise RuntimeError('Unexpected keyframe pose response')
            return self._apply(send, lock, capture_s, request, candidates, allow_inflation=False)

    def _apply(self, send, lock, capture_s, request, candidates, allow_inflation=True):
        ranked = sorted((c for c in candidates if c['inliers'] >= MIN_INLIERS),
                        key=lambda c: (-c['inliers'], c.get('inlier_rmse_m', 0.)))
        rows, inliers = [], []
        invalid_covariance_count = 0
        for candidate in ranked:
            offset = np.array(list(candidate['delta_enu']) + [math.radians(candidate['yaw_deg'])])
            covariance = candidate['match_covariance']
            if covariance is None:
                invalid_covariance_count += 1
                continue
            match_cov = np.asarray(covariance, dtype=float)
            if match_cov.shape != (3, 3) or not np.isfinite(match_cov).all():
                invalid_covariance_count += 1
                continue
            calibrated = self.scale * match_cov + self.extra_cov if self.fixed_cov is None else self.fixed_cov
            try:
                np.linalg.cholesky(calibrated)
            except np.linalg.LinAlgError:
                invalid_covariance_count += 1
                continue
            rows.append((offset, calibrated))
            inliers.append(candidate['inliers'])

        eligible_count = len(rows)
        base = np.array(list(request['camera_center_enu_m'][:2]) + [request['imu_yaw_rad']])
        observations = []
        for offset, covariance in rows:
            location = base + offset
            location[2] = wrap_angle(location[2])
            observations.append((location, covariance))
        packet = next(self.packet_sequence)
        decision, sent, replies = send_observations(send, lock, packet, capture_s, observations,
                                                    allow_inflation=allow_inflation)
        accepted_index = sent - 1 if decision == 'accepted' else None
        return dict(packet=packet, decision=decision, accepted=decision == 'accepted',
                    eligible_count=eligible_count, invalid_covariance_count=invalid_covariance_count,
                    observations_sent=sent, accepted_index=accepted_index, native_replies=replies,
                    gate_limited_loss=eligible_count > 0 and decision == 'all_rejected',
                    supply_limited_loss=eligible_count == 0, grid_posterior=None,
                    candidates=ranked,
                    accepted_inliers=inliers[accepted_index] if accepted_index is not None else None,
                    observations=[dict(enu_yaw=z.tolist(), R=cov.tolist()) for z, cov in observations])
