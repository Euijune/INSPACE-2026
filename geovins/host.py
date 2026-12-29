"""GeoVINS† host: camera and IMU events to the estimator, one map request at a time, external-vision output.

The flight host of GeoVINS V3 on the Xavier (C270):

- IMU samples arrive on their own thread and wait in an ``ImuIntake``; the sensor thread drains them into the filter
  before each image and whenever it is idle. An image newer than the newest IMU sample waits until the IMU covers it.
- A frame is a map keyframe when no request is outstanding, the known start has arrived and the mission phase allows
  map matching (hold, handover, ROUTE). The request (seed before the geographic initialization, tracking after) goes
  to the matcher process on the request thread; its reply is applied at the next processed image.
- After the geographic initialization every new filter state is sent as external vision (``GeovinsEstimator.output``
  with the output age limit). When the waypoints end (or on a GNSS fallback) the estimator stops and no more ODOMETRY is sent.

Outputs (``out``): ``requests.csv``, ``results.csv``, ``estimates.csv``, ``events.csv``, ``images.csv``.
Python 3.6 compatible.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import threading
import time

import cv2
import numpy as np

HOLD_PHASE = 'ROUTE_AUX_WARMUP'
MAP_PHASES = ('ROUTE_AUX_WARMUP', 'ROUTE_HANDOVER', 'ROUTE')
PHASES = ('WARMUP', 'TAKEOFF', 'ROUTE_AUX_WARMUP', 'ROUTE_HANDOVER', 'ROUTE', 'LAND_EV_WARMUP', 'LAND_HANDOVER', 'LAND',
          'FAILED', 'DONE')
KNOWN_START_POLICY = 'target_altitude_known_start'


class ImuIntake(object):
    """IMU hand-off from the receiving thread to the sensor thread, bounded by age (30 s, the filter's IMU buffer)."""

    def __init__(self, max_age_s=30.):
        self.max_age_s = float(max_age_s)
        self.cond = threading.Condition()
        self.buffer = deque()
        self.received = self.drained = self.discarded = self.max_depth = 0
        self.newest_s = -math.inf

    def put(self, sample):
        with self.cond:
            self.buffer.append(sample)
            self.received += 1
            self.newest_s = max(self.newest_s, float(sample[0]))
            while self.buffer and self.newest_s - float(self.buffer[0][0]) > self.max_age_s:
                self.buffer.popleft()
                self.discarded += 1
            self.max_depth = max(self.max_depth, len(self.buffer))
            self.cond.notify_all()

    def drain(self):
        with self.cond:
            out = list(self.buffer)
            self.buffer.clear()
            self.drained += len(out)
            return out

    def wait(self, timeout_s):
        with self.cond:
            if not self.buffer:
                self.cond.wait(timeout_s)

    def stats(self):
        with self.cond:
            return dict(received=self.received, drained=self.drained, discarded=self.discarded,
                        max_depth=self.max_depth, waiting=len(self.buffer))


def decode_frame(jpeg, grayscale, shape):
    """Camera JPEG to the image the host takes: grayscale (``grayscale``) or BGR, of ``shape`` (height, width)."""
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != tuple(shape):
        raise ValueError('undecodable or wrongly sized camera frame')
    return image


def parse_known_start(payload):
    """Known start (EKF2 position and heading at the hold start); None when it is not a sensor-only seed."""
    try:
        seed = json.loads(payload)
        position = [float(v) for v in seed['position_enu_m']]
        if (seed.get('policy') != KNOWN_START_POLICY or seed.get('truth_derived') is not False or len(position) != 3
                or not all(math.isfinite(v) for v in position)
                or int(seed['timestamp_sample_us']) < int(seed['takeoff_complete_timestamp_us'])):
            return None
        yaw = seed.get('yaw_enu_rad')
        if yaw is not None and not math.isfinite(float(yaw)):
            return None
        return seed
    except (KeyError, TypeError, ValueError):
        return None


class Writer(object):
    """Line-buffered CSV tables of one run (they survive a kill)."""

    TABLES = (('requests', ('frame', 'capture_us', 'submit_sim_us', 'mode', 'phase', 'geographic_initialized',
                            'seed_heading_offset_rad')),
              ('results', ('frame', 'capture_us', 'apply_sim_us', 'mode', 'accepted', 'inliers', 'matches',
                           'compute_s', 'round_trip_s', 'error', 'phase', 'reset_counter', 'geographic_initialized',
                           'initialized', 'position_ok', 'position_rejected', 'init_rejected', 'landmarks',
                           'pI_east_m', 'pI_north_m', 'pI_up_m')),
              ('estimates', ('stamp_us', 'apply_sim_us', 'east_m', 'north_m', 'up_m', 'qx', 'qy', 'qz', 'qw', 've', 'vn',
                             'vu', 'pos_std_max_m', 'reset_counter', 'phase')),
              ('images', ('sample_us', 'deliver_us', 'process_sim_us', 'host_s', 'keyframe')),
              ('events', ('sim_us', 'kind', 'detail')))

    def __init__(self, out):
        self.files, self.writers = {}, {}
        for name, head in self.TABLES:
            stream = (out / (name + '.csv')).open('x', newline='', buffering=1)
            self.files[name] = stream
            self.writers[name] = csv.writer(stream)
            self.writers[name].writerow(head)

    def row(self, name, values):
        self.writers[name].writerow(values)

    def close(self):
        for stream in self.files.values():
            stream.close()


class GeovinsHost(object):
    def __init__(self, core, client, out, clock, stop_phases, max_age_us=250000, variance_floor=1e-4, send=None):
        """``core``: ``GeovinsEstimator``; ``client``: callable(request, bgr) -> matcher reply;
        ``clock``: simulation clock (us); ``send``: callable(ev) for every external-vision output."""
        self.core = core
        self.client = client
        self.out = out
        self.now_us = clock
        self.stop_phases = tuple(stop_phases)
        self.max_age_us = int(max_age_us)
        self.variance_floor = float(variance_floor)
        self.send = send
        self.table = Writer(out)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.keyframe = None
        self.latestgray = None
        self.pending = None
        self.failed = False
        self.error = None
        self.phase = 'WARMUP'
        self.known = None
        self.last_ev_stamp = 0
        self.stopped_recorded = False
        self.initialized_us = None
        self.intake = ImuIntake()
        self.fed = 0
        self.counts = dict(requests=0, seed_requests=0, track_requests=0, seed_accepted=0, track_accepted=0,
                           ev=0, matcher_errors=0)

    def row(self, name, values):
        self.table.row(name, values)

    def fail(self, exc):
        self.failed = True
        self.error = repr(exc)
        self.row('events', [self.now_us(), 'host_failure', self.error])

    # ---- events -----------------------------------------------------------------------------------------
    def on_mission_event(self, payload):
        try:
            event = json.loads(payload)
        except ValueError:
            return
        if not isinstance(event, dict) or event.get('event') != 'state' or event.get('state') not in PHASES:
            return
        self.phase = str(event['state'])
        self.core.holding = self.phase == HOLD_PHASE
        self.row('events', [self.now_us(), 'phase', self.phase])
        if self.phase in self.stop_phases and not self.stopped_recorded:
            self.stopped_recorded = True
            self.core.stop()
            self.row('events', [self.now_us(), 'estimator_stopped', self.phase])

    def on_seed(self, payload):
        if self.known is not None:
            return
        seed = parse_known_start(payload)
        if seed is None:
            self.row('events', [self.now_us(), 'known_start_rejected', payload[:400]])
            return
        self.known = seed
        self.core.set_seed(seed['position_enu_m'], seed.get('yaw_enu_rad'))
        # External-vision height in PX4's altitude frame (geovins/estimator.py), when the known start gives it.
        origin_altitude = seed.get('px4_map_origin_altitude_m')
        if origin_altitude is not None and math.isfinite(float(origin_altitude)):
            self.core.map_origin_altitude_m = float(origin_altitude)
        evidence = {k: seed.get(k) for k in ('position_enu_m', 'yaw_enu_rad', 'source', 'truth_derived',
                                             'height_source', 'px4_map_origin_altitude_m',
                                             'pre_route_source', 'gnss_seed', 'capture_phase', 'timestamp_sample_us')}
        self.row('events', [self.now_us(), 'known_start', json.dumps(evidence)])

    # ---- IMU (receiving thread) and its drain (sensor thread) --------------------------------------------
    def on_imu(self, sample):
        if not self.failed and not self.core.stopped:
            self.intake.put(sample)

    def feed_imu(self):
        for sample in self.intake.drain():
            if self.failed or self.core.stopped:
                return
            try:
                self.core.add_imu(sample)
            except Exception as exc:
                self.fail(exc)
                return
            self.fed += 1

    def covered(self, frame):
        return self.core.native is not None and frame[0] / 1e6 <= self.core.native.last_imu

    def idle(self):
        self.feed_imu()
        if self.pending is not None and not self.failed and self.covered(self.pending):
            frame, self.pending = self.pending, None
            self.process_image(frame)

    def on_image(self, frame):
        """frame = (capture_us, deliver_us, image[, jpeg]): image is BGR, or grayscale with the camera JPEG as fourth
        element (the board decodes every frame in grayscale and only map keyframes in color, from the JPEG)."""
        if self.failed or self.core.stopped:
            return
        self.feed_imu()
        if not self.covered(frame):
            self.pending = frame
            return
        self.pending = None
        self.process_image(frame)

    # ---- one image --------------------------------------------------------------------------------------
    def apply_result(self):
        future, self.future = self.future, None
        frame, stamp, keygray, request = self.keyframe
        self.keyframe = None
        try:
            reply = future.result()
            if reply['frame'] != frame or reply['time'] != stamp:
                raise ValueError('matcher capture identity mismatch')
            row = self.core.map_result(reply, keygray, self.latestgray, request=request)
            accepted = bool(reply.get('accepted'))
            if accepted:
                self.counts['seed_accepted' if reply.get('mode') == 'seed' else 'track_accepted'] += 1
            native = row.get('map_reply') or {}
            pI = reply.get('pI') or [None] * 3
            matches = max([c.get('matches') or 0 for c in reply.get('cuts') or []] or [0])
            self.row('results', [frame, int(round(stamp * 1e6)), self.now_us(), reply.get('mode'), int(accepted),
                                 reply.get('inliers'), matches, '%.4f' % reply.get('compute_s', float('nan')),
                                 '%.4f' % reply.get('round_trip_s', float('nan')), '', self.phase,
                                 self.core.reset_counter, int(self.core.geographic_initialized),
                                 native.get('initialized'), native.get('position_ok'), native.get('position_rejected'),
                                 native.get('init_rejected'), native.get('landmarks')] + list(pI))
        except Exception as exc:
            self.counts['matcher_errors'] += 1
            self.row('results', [frame, int(round(stamp * 1e6)), self.now_us(), request['mode'], 0, '', '', '', '',
                                 repr(exc)[:300], self.phase, self.core.reset_counter,
                                 int(self.core.geographic_initialized), '', '', '', '', '', '', '', ''])

    def match_request(self, request, bgr, jpeg):
        """Matcher call on the request thread; a grayscale frame's color image is decoded here, for keyframes only."""
        if bgr is None:
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('undecodable keyframe JPEG')
        return self.client(request, bgr)

    def process_image(self, frame):
        if self.phase in self.stop_phases or self.core.stopped:
            return
        started = time.monotonic()
        selected = False
        try:
            capture_us, _, image = frame[:3]
            jpeg = frame[3] if len(frame) > 3 else None
            stamp = capture_us / 1e6
            if image.ndim == 3:
                bgr, gray = image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                bgr, gray = None, image
            if self.future is not None and self.future.done():
                self.apply_result()
            selected = self.future is None and self.core.seed is not None and self.phase in MAP_PHASES
            was_initialized = self.core.geographic_initialized
            state = self.core.frame(stamp, gray, keyframe=selected)
            if not was_initialized and self.core.geographic_initialized and self.initialized_us is None:
                self.initialized_us = self.now_us()
                self.row('events', [self.initialized_us, 'geographic_initialization',
                                    json.dumps(dict(stamp_us=int(state['stamp_us']) if state else None,
                                                    attempts=self.core.init_attempts,
                                                    reset_counter=self.core.reset_counter))])
            if state is None:
                return
            self.latestgray = gray
            if selected:
                request = dict(self.core.search(stamp), frame=int(state['frame']), time=float(stamp))
                self.keyframe = (state['frame'], stamp, gray.copy(), request)
                self.row('requests', [state['frame'], capture_us, self.now_us(), request['mode'], self.phase,
                                      int(self.core.geographic_initialized),
                                      request.get('seed_heading_offset_rad', '')])
                self.counts['requests'] += 1
                self.counts['seed_requests' if request['mode'] == 'seed' else 'track_requests'] += 1
                self.future = self.pool.submit(self.match_request, request, bgr, jpeg)
            if not self.core.geographic_initialized and self.core.reset_counter == 0:
                return
            if state['stamp_us'] <= self.last_ev_stamp:
                return
            now = self.now_us()
            try:
                ev = self.core.output(now, max_age_us=self.max_age_us, variance_floor=self.variance_floor)
            except ValueError as exc:
                self.error = str(exc)
                return
            if ev is None:
                return
            P = np.asarray(state['covariance'])
            q, p, v = state['quaternion_jpl'], state['position_enu'], state['velocity_enu']
            self.row('estimates', [state['stamp_us'], now, p[0], p[1], p[2], q[0], q[1], q[2], q[3], v[0], v[1], v[2],
                                   float(np.sqrt(np.max(np.linalg.eigvalsh(P[3:6, 3:6])))), ev['reset_counter'],
                                   self.phase])
            self.last_ev_stamp = ev['timestamp_sample']
            self.counts['ev'] += 1
            if self.send is not None:
                self.send(ev)
        except Exception as exc:
            self.fail(exc)
        finally:
            self.row('images', [frame[0], frame[1], self.now_us(), '%.4f' % (time.monotonic() - started),
                                int(selected)])

    def finish(self, timeout_s):
        """Let an outstanding matcher call end (its reply is not applied)."""
        if self.future is not None:
            try:
                self.future.result(timeout=timeout_s)
            except Exception:
                pass

    def close(self):
        self.pool.shutdown(wait=False)
        try:
            self.core.stopped = True
            self.core.close()
        finally:
            self.table.close()
