"""Event loops that feed recorded sensors to a ``Host``, and recorded initialization responses.

``logical`` replay delivers every IMU sample and every frame at its recorded
delivery time and applies each matching response at the sampled delay of its
request; results do not depend on the machine's speed. ``realtime`` replay
paces the recording at 1x on the wall clock, matches in a worker thread and
keeps only the latest frame when processing falls behind.
"""
from bisect import bisect_right
import csv
import heapq
import json
import math
import time

import numpy as np

STATE_ATOL = 1e-6
COVARIANCE_ATOL = 1e-7
POSE_FIELDS = frozenset({'R_CtoE', 'camera_center_enu_m', 'imu_yaw_rad', 'agl_hint'})
EXCHANGE_FIELDS = ('swap_event_us', 'previous_frame_s', 'previous_frame_id', 'exchange_frame_us', 'solve_start_s',
                   'imu_s', 'feature_ids', 'next_feature_id', 'last_success', 'request_index', 'delay_seed',
                   'next_request_not_before_s', 'first_tracking')


class ReplayMismatch(ValueError):
    """A replay disagreed with its recorded initialization prefix."""


def _encode(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def serializable(value):
    return json.loads(json.dumps(value, default=_encode))


def request_key(job):
    return serializable({key: val for key, val in job.items() if key not in ('request_mono_s', 'bgr', 'gray')})


def same_request(reference, current):
    if set(reference) != set(current):
        return False
    for key, value in reference.items():
        actual = current[key]
        if key in POSE_FIELDS and value is not None and actual is not None:
            a, b = np.asarray(value, dtype=float), np.asarray(actual, dtype=float)
            if a.shape != b.shape or not np.allclose(a, b, atol=STATE_ATOL, rtol=0):
                return False
        elif value != actual:
            return False
    return True


class RecordedResponses(object):
    """Serve the recorded matching responses of the initialization prefix in order.

    ``matching.json`` holds ``[[request, response], ...]`` for every seed and
    catch-up request up to the filter exchange. Each live request must equal
    the recorded one (pose fields within 1e-6), so all methods of a route
    start tracking from the same initialized state.
    """

    def __init__(self, path):
        self.rows = json.loads(open(str(path)).read())
        self.index = 0

    def call(self, job):
        key = request_key(job)
        if self.index >= len(self.rows):
            raise ReplayMismatch('Unexpected initialization request {}'.format(self.index))
        expected, result = self.rows[self.index]
        if not same_request(expected, key):
            fields = sorted(field for field in set(expected) | set(key)
                            if not same_request({field: expected.get(field)}, {field: key.get(field)}))
            raise ReplayMismatch('Initialization request {} differed in {}'.format(self.index, fields))
        self.index += 1
        return serializable(result)

    def finish(self):
        if self.index != len(self.rows):
            raise ReplayMismatch('Consumed {} of {} recorded initialization responses'.format(self.index, len(self.rows)))

    def install(self, host):
        """Route the host's seed and catch-up matching through the recorded responses until the swap."""
        original_catchup = host.match_catchup

        def seed(job):
            return self.call(job)

        def catchup(request, image):
            return host._match(lambda job: self.call(request), request)

        host.seed_match = seed
        host.match_catchup = catchup
        return original_catchup


class ResponseRecorder(object):
    """Record the seed and catch-up matching responses of a live initialization (``matching.json``).

    The host continues with the JSON round trip of every response, exactly what a later replay with
    ``RecordedResponses`` receives, so the replay can reproduce the filter exchange.
    """

    def __init__(self):
        self.rows = []

    def _call(self, job, compute):
        result = serializable(compute())
        self.rows.append([request_key(job), result])
        return serializable(result)

    def install(self, host):
        seed_match = host.seed_match
        match_catchup = host.match_catchup
        host.seed_match = lambda job: self._call(job, lambda: seed_match(job))
        host.match_catchup = lambda request, image: self._call(request, lambda: match_catchup(request, image))

    def write(self, path):
        with open(str(path), 'x') as stream:
            json.dump(self.rows, stream, allow_nan=False, sort_keys=True)
            stream.write('\n')


def exchange_snapshot(host_state, session):
    """Host fields and the full native state and covariance at the filter exchange (``swap.json``)."""
    host = {key: host_state.get(key) for key in EXCHANGE_FIELDS}
    host.update({key: host_state.get(key) for key in ('delay_position', 'next_sample_s')})
    return dict(host=host, state=session.send('YS'), covariance=session.send('QC'))


def _max_delta(reference, current, head):
    a, b = reference.split(), current.split()
    if a[:head] != b[:head] or len(a) != len(b):
        return None
    first, second = np.asarray(a[head:], dtype=float), np.asarray(b[head:], dtype=float)
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        return None
    return float(np.max(np.abs(first - second), initial=0.))


def compare_exchange(reference, host_state, native_state, covariance):
    """Compare the filter exchange with a recorded one (host fields, full native state and covariance)."""
    recorded = reference['host']
    differences = [key for key in EXCHANGE_FIELDS if key in recorded and recorded[key] != host_state.get(key)]
    state = _max_delta(reference['state'], native_state, 5)
    cov = _max_delta(reference['covariance'], covariance, 4)
    passed = (not differences and state is not None and cov is not None
              and state <= STATE_ATOL and cov <= COVARIANCE_ATOL)
    return dict(passed=passed, host_differences=differences, state_max_abs_delta=state,
                covariance_max_abs_delta=cov, state_atol=STATE_ATOL, covariance_atol=COVARIANCE_ATOL,
                exchange_event_delta_us=host_state['swap_event_us'] - recorded['swap_event_us'])


def replay_logical(host, events, consume):
    """Deliver ``(delivery_us, kind, payload)`` events in order; apply due responses between them."""
    for event in events:
        if host.core.stopped:
            break
        stamp = event[0] / 1e6
        due = host.next_due_event_s
        if due is not None and due <= stamp:
            host.advance(due)
        consume(event, stamp)
    if not host.core.stopped and host.next_due_event_s is not None:
        host.advance(host.next_due_event_s)


def sensor_events(imu, admitted_frames, end_us, lag_us=0):
    """Merge IMU (kind 0) and frame (kind 1) deliveries up to ``end_us``."""
    imu_events = ((int(row[0]), 0, row[1:]) for row in imu if row[1] < end_us)
    deliveries = [item[0] for item in admitted_frames[1:]] + [end_us + lag_us]
    frame_events = ((arrival, 1, (capture, recorded, name, following - arrival))
                    for (arrival, capture, recorded, name), following in zip(admitted_frames, deliveries))
    return heapq.merge(imu_events, frame_events)


def replay_realtime(host, frames, imu, load_frame, writer, sleep_s=.001):
    """Pace a recording at 1x and keep the latest delivered frame while the host is busy.

    ``frames``: ``[capture_us, arrival_us, name]``; ``imu``: rows ``[arrival_us, sample_us, w3, a3]``;
    ``load_frame(name)`` returns a BGR image. Returns delivery statistics.
    """
    arrivals = [row[1] for row in frames]
    origin = time.monotonic() - min(int(imu[0, 0]), arrivals[0]) / 1e6
    host.replay_origin_s = origin
    i = j = dropped = fed = 0
    previous_imu = -math.inf
    pending = None
    while (i < len(imu) or j < len(frames) or pending is not None) and not host.core.stopped:
        now_us = host.replay_time_us()
        while i < len(imu) and imu[i, 0] <= now_us:
            stamp = imu[i, 1] / 1e6
            if stamp > previous_imu:
                host.on_imu([stamp] + list(imu[i, 2:]))
                previous_imu = stamp
                fed += 1
            i += 1
        now_us = host.replay_time_us()
        ready = bisect_right(arrivals, now_us, lo=j)
        if ready > j:
            replaced = ([] if pending is None else [pending]) + frames[j:ready - 1]
            for capture, arrival, _ in replaced:
                writer.writerow((capture, arrival, 0, 0, '', '', '', ''))
            dropped += len(replaced)
            pending = frames[ready - 1]
            j = ready
        native = host.core.native
        if pending is not None and native is not None and pending[0] / 1e6 <= native.last_imu:
            capture, arrival, name = pending
            pending = None
            start = time.monotonic()
            bgr = load_frame(name)
            import cv2
            cv2.setRNGSeed(capture % 2147483647)
            state = host.on_frame(bgr, capture / 1e6, image_path=lambda name=name: load_frame(name))
            xyz = state['position_enu'] if state is not None else ('', '', '')
            writer.writerow((capture, arrival, int(state is not None), int(host.core.geographic_initialized))
                            + tuple(xyz) + (time.monotonic() - start,))
            continue
        if i == len(imu) and j == len(frames):
            if pending is not None:
                writer.writerow(tuple(pending[:2]) + (0, 0, '', '', '', ''))
                dropped += 1
            break
        host.advance()
        time.sleep(sleep_s)
    return dict(dropped_images=dropped, delivered_images=j, fed_imu=fed, delivered_imu=i,
                recording_start_us=frames[0][0], recording_end_us=frames[-1][0], stopped=host.core.stopped,
                reset_counter=host.core.reset_counter, core_errors=list(host.core.errors),
                replay_origin_mono_s=origin)


def open_csv(path, header):
    stream = open(str(path), 'x', buffering=1, newline='')
    writer = csv.writer(stream)
    writer.writerow(header)
    return stream, writer
