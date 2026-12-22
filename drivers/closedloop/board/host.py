#!/usr/bin/env python3
"""Board host of a closed-loop flight: the REGAIN estimator on the Jetson Xavier NX, fed live by the desktop relay.

Started on the board by ``drivers/closedloop/board/run_host.sh`` (which the desktop relay calls over ssh) as::

    host.py --flight FLIGHT.json --out DIR [--device cuda]

``FLIGHT.json`` is written by the desktop relay: route, comparison method, flight height, camera
calibration, launch pose (the EKF2 origin) and the link settings of ``configs/closedloop/flight.json``.

1. A matcher process (``matcher.py``) loads the reference map, ALIKED + LightGlue (tracking) and the
   patch / SuperPoint + LightGlue seed matchers and runs their CUDA kernels once.
2. The host listens on the control and image ports, prints ``READY control=<port> image=<port>`` and
   accepts the desktop. The desktop's configuration must name the same flight.
3. Threads: the control reader puts IMU samples into an intake queue and mission events and the known
   start into an event queue; the image reader keeps only the newest complete camera frame.
   The main thread drains the IMU into the host (which applies a finished matcher reply at the next
   sample), applies the events, processes the newest frame once the IMU covers it and sends every new
   external-vision output back to the desktop.

Joint initialization may start and commit only during the GNSS hold, from the hold start given by the
known start up to ``initialization_timeout_s`` later. Right after the filter exchange the native filter
switches to the comparison method (``YM``) and keyframes go to the tracking matcher.

Outputs in ``--out``: ``flight.json`` (copy), ``timing.jsonl`` (every request, response, packet with the
native replies, initialization and link event), ``frames.csv``, ``ev.csv``, ``seed_matches.jsonl``,
``matcher_ready.json``, ``filter/`` (native sessions and joint-initialization attempts), ``summary.json``.

Python 3.6 compatible.
"""
import argparse
from collections import Counter, deque
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import link  # noqa: E402
from regain import config, paths  # noqa: E402

HOLD_PHASE = 'ROUTE_AUX_WARMUP'
MAP_PHASES = (HOLD_PHASE, 'ROUTE_HANDOVER', 'ROUTE')


def _encode(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


class SimClock(object):
    """Board estimate of the desktop simulation clock.

    Every IMU message carries the desktop's simulation clock at sending. The board's estimate is the newest
    such stamp of the last 0.1 s advanced by the board's monotonic clock, so a late message cannot hold it back.
    """

    def __init__(self, window_s=0.1):
        self.lock = threading.Lock()
        self.samples = deque()
        self.window_s = window_s
        self.offset_us = None
        self.first = self.last = None

    def sync(self, sim_us):
        mono = time.monotonic()
        with self.lock:
            self.samples.append((mono, sim_us - mono * 1e6))
            while mono - self.samples[0][0] > self.window_s:
                self.samples.popleft()
            self.offset_us = max(sample[1] for sample in self.samples)
            if self.first is None:
                self.first = (mono, sim_us)
            self.last = (mono, sim_us)

    def __call__(self):
        with self.lock:
            offset = self.offset_us
        return 0 if offset is None else int(time.monotonic() * 1e6 + offset)

    def origin_s(self):
        """Monotonic time of simulation zero (``Host.replay_origin_s``)."""
        with self.lock:
            return None if self.offset_us is None else -self.offset_us / 1e6

    def real_time_factor(self):
        with self.lock:
            if self.first is None or self.last[0] <= self.first[0]:
                return None
            return (self.last[1] - self.first[1]) / 1e6 / (self.last[0] - self.first[0])


class ImuIntake(object):
    """IMU hand-off from the control reader to the main thread, bounded by age."""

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
            self.newest_s = max(self.newest_s, sample[0])
            while self.buffer and self.newest_s - self.buffer[0][0] > self.max_age_s:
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


class Recorder(object):
    """Thread-safe ``timing.jsonl`` writer that also counts the packet outcomes."""

    def __init__(self, path, clock):
        self.stream = Path(path).open('x', buffering=1)
        self.lock = threading.Lock()
        self.clock = clock
        self.decisions = Counter()
        self.seed = Counter()
        self.inflations = 0
        self.catchup = Counter()

    def __call__(self, row):
        kind = row.get('type')
        if kind == 'map_response':
            if row.get('mode') == 'seed':
                self.seed['accepted' if row.get('accepted') else 'rejected'] += 1
            elif 'decision' in row:
                self.decisions[row['decision']] += 1
                replies = row.get('native_replies') or []
                if replies and replies[-1].split()[:2] == ['A', 'YE'] and replies[-1].split()[6] != '0':
                    self.inflations += 1
        elif kind == 'catchup_response':
            self.catchup[row.get('decision', 'unknown')] += 1
        line = json.dumps(dict(row, board_sim_us=self.clock()), default=_encode)
        with self.lock:
            self.stream.write(line + '\n')

    def counts(self):
        return dict(tracking=dict(self.decisions), inflations=self.inflations, seed=dict(self.seed),
                    catchup=dict(self.catchup))

    def close(self):
        with self.lock:
            self.stream.close()


def decode_jpeg(data):
    import cv2
    import numpy as np
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('undecodable camera JPEG')
    return bgr


def regain_route(route_id):
    """The REGAIN route settings (surface, feature depth) of a simulation route ID."""
    catalog = config.load_routes()
    for name, entry in catalog['routes'].items():
        if entry['route_id'] == route_id:
            return config.route_settings(name)
    raise ValueError('no REGAIN route for route ID ' + str(route_id))


def matcher_settings(flight, route, out, device):
    from regain.matching import models
    settings = models.load_settings(flight.get('matchers'))
    library = paths.build() / 'lib' / 'deform_conv2d_cuda.so'
    if 'deform_conv_cuda_library' not in settings and library.is_file():
        settings['deform_conv_cuda_library'] = str(library)
    observation = config.load_observation(flight.get('observation'))
    return dict(surface=str(route['surface']), calibration=flight['calibration'],
                flight_height_m=float(flight['flight_height_m']), search_radius_m=observation['search_radius_m'],
                device=device, out=str(out), preload=bool(flight['link'].get('preload_cuda', True)),
                matcher_settings=settings)


def start_matcher(settings, timeout_s):
    import matcher
    context = mp.get_context('spawn')
    parent, child = context.Pipe()
    process = context.Process(target=matcher.serve, args=(child, settings), name='regain-matcher', daemon=True)
    process.start()
    deadline = time.monotonic() + timeout_s
    while not parent.poll(1.):
        if not process.is_alive():
            raise RuntimeError('matcher process exited with code {} before it was ready'.format(process.exitcode))
        if time.monotonic() > deadline:
            process.terminate()
            raise RuntimeError('matcher process was not ready within {:.0f} s'.format(timeout_s))
    status, _, info = parent.recv()
    if status != 'ready':
        process.join(5)
        raise RuntimeError('matcher process failed:\n' + str(info))
    return process, parent, info


def listen(address, port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((address, port))
    server.listen(1)
    return server


class BoardFlight(object):
    def __init__(self, flight, out, device):
        from regain.filter.estimator import Estimator, JointOptions
        from regain.filter.session import SessionSettings, method_arguments
        from regain.host import Host
        self.flight = flight
        self.out = out
        self.settings = flight['link']
        self.clock = SimClock()
        self.record = Recorder(out / 'timing.jsonl', self.clock)
        self.route = regain_route(flight['route_id'])
        self.operator = config.method_operator(flight['method'])
        observation = config.load_observation(flight.get('observation'))
        filter_settings = config.read_json(paths.config_path('regain/filter.json'))
        joint = JointOptions.from_dict(config.joint_settings())
        cal = flight['calibration']
        session = SessionSettings(
            max_depth=cal['fi_max_dist'], max_track=filter_settings['max_track'],
            pixel_sigma=filter_settings['pixel_sigma_per_1024_px'] * cal['width'] / 1024,
            landmark_cap=filter_settings['landmark_cap'], min_observations=filter_settings['min_observations'],
            slam_cap=filter_settings['slam_cap'], slam_delay_s=filter_settings['slam_delay_s'],
            slam_in_update=filter_settings['slam_in_update'], msckf_min_obs=filter_settings['msckf_min_obs'],
            msckf_cap=filter_settings['msckf_cap'],
            native_args=method_arguments(config.horizontal_cap_m(observation), 'none'),
            quiet=not self.settings.get('native_logs', False))
        if not os.access(str(session.binary), os.X_OK):
            raise FileNotFoundError('native filter not built: {}'.format(session.binary))
        if joint.binary is None and not os.access(str(paths.binary('joint_init')), os.X_OK):
            raise FileNotFoundError('joint_init not built: {}'.format(paths.binary('joint_init')))
        self.launch = [float(v) for v in flight['launch_position_map_m']]
        # EV down is minus PX4's altitude (stock PX4 EKF2) once the known start gives the map origin altitude in
        # PX4's altitude frame (px4_map_origin_altitude_m); before that, and without it, it is from the launch point.
        self.map_origin_altitude_m = None
        settings = matcher_settings(flight, self.route, out, device)
        started = time.monotonic()
        self.matcher_process, self.matcher_conn, self.matcher_info = start_matcher(
            settings, float(self.settings.get('matcher_ready_timeout_s', 240)))
        self.record(dict(type='matcher_ready', load_wall_s=time.monotonic() - started, **self.matcher_info))
        import matcher
        self.client = matcher.MatcherClient(self.matcher_conn, self.settings['matcher_timeout_s'], self.record)
        self.core = Estimator(out / 'filter', cal, self.launch, float(flight['launch_yaw_enu_rad']), session, joint)
        self.host = Host(self.core, self.client.track, self.client.seed, cal['T_cam_imu'], observation, self.record,
                         method=self.operator, clock=time.monotonic, catchup=bool(self.settings['catchup_tracking']),
                         request_wait_s=float(self.settings.get('request_wait_s', 0.)))
        self.phase = None
        self.window = None
        self.init_failed = None
        self.failed = None
        self.stop_phases = tuple(self.settings['stop_phases'])
        self.max_age_us = int(round(self.settings['output_max_age_ms'] * 1000))
        self.variance_floor = float(self.settings.get('variance_floor', 1e-4))
        self.last_sent = None
        self.counts = Counter()
        self.intake = ImuIntake()
        self.events = deque()
        self.slot = [None]
        self.slot_lock = threading.Lock()
        self.done = threading.Event()
        self.link_errors = []
        self.link_ms = deque(maxlen=200000)
        self.wait_ms = deque(maxlen=200000)
        self.process_ms = deque(maxlen=200000)
        self.previous_imu = -math.inf
        frames = (out / 'frames.csv').open('x', buffering=1, newline='')
        self.frames_stream = frames
        self.frames = csv.writer(frames)
        self.frames.writerow(('capture_us', 'desktop_send_sim_us', 'board_arrival_sim_us', 'process_start_sim_us',
                              'process_s', 'processed', 'geographic_initialized', 'phase', 'e', 'n', 'u'))
        ev = (out / 'ev.csv').open('x', buffering=1, newline='')
        self.ev_stream = ev
        self.ev = csv.writer(ev)
        self.ev.writerow(('timestamp_sample_us', 'board_now_us', 'age_us', 'reset_counter', 'e', 'n', 'u',
                          'position_std_max_m'))

    # ---- desktop link ---------------------------------------------------------------------------------
    def accept(self):
        address = self.settings.get('listen_address', '0.0.0.0')
        servers = [listen(address, int(self.settings['control_port'])),
                   listen(address, int(self.settings['image_port']))]
        print('READY control={} image={}'.format(self.settings['control_port'], self.settings['image_port']),
              flush=True)
        try:
            for server in servers:
                server.settimeout(float(self.settings.get('accept_timeout_s', 300)))
            self.control, peer = servers[0].accept()
            self.control.settimeout(None)
            self.control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.image, _ = servers[1].accept()
            self.image.settimeout(None)
            self.image.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        finally:
            for server in servers:
                server.close()
        self.send_lock = threading.Lock()
        kind, payload = link.recv(self.control)
        if kind != b'C':
            raise RuntimeError('configuration message expected')
        desktop = json.loads(payload.decode())
        problems = []
        if desktop.get('tag') != self.flight['tag']:
            problems.append('flight tag differs')
        if desktop.get('image_codec') != link.IMAGE_CODEC:
            problems.append('image codec differs')
        self.record(dict(type='desktop_connected', peer=list(peer), desktop=desktop, problems=problems))
        if problems:
            self.send(b'X', dict(error='configuration mismatch', problems=problems))
            raise RuntimeError('configuration mismatch: ' + '; '.join(problems))
        self.send(b'R', dict(matcher=self.matcher_info, image_codec=link.IMAGE_CODEC, method=self.flight['method'],
                             operator=self.operator, python=sys.version.split()[0]))

    def send(self, kind, value):
        with self.send_lock:
            link.send_json(self.control, kind, value)

    def control_reader(self):
        try:
            while True:
                kind, payload = link.recv(self.control)
                if kind == b'I':
                    values = link.IMU.unpack(payload)
                    self.clock.sync(values[0])
                    self.intake.put([values[1] / 1e6] + list(values[2:]))
                elif kind in (b'P', b'S'):
                    text = payload.decode()
                    if kind == b'S' and self.map_origin_altitude_m is None:
                        try:
                            value = json.loads(text).get('px4_map_origin_altitude_m')
                            if value is not None and math.isfinite(float(value)):
                                self.map_origin_altitude_m = float(value)
                                self.record(dict(type='ev_height_reference', px4_map_origin_altitude_m=float(value)))
                        except (TypeError, ValueError, AttributeError):
                            pass
                    self.events.append((kind, text))
                elif kind == b'E':
                    self.record(dict(type='end_of_flight'))
                    break
        except Exception as error:
            if not self.done.is_set():
                self.link_errors.append('control: ' + repr(error))
        finally:
            self.done.set()

    def image_reader(self):
        try:
            while not self.done.is_set():
                capture_us, sent_us, jpeg, _ = link.receive_frame(self.image)
                arrival = self.clock()
                bgr = decode_jpeg(jpeg)
                self.link_ms.append((arrival - sent_us) / 1e3)
                with self.slot_lock:
                    if self.slot[0] is not None:
                        self.counts['image_replaced'] += 1
                    self.slot[0] = (capture_us, sent_us, arrival, jpeg, bgr)
                self.counts['image_received'] += 1
        except Exception as error:
            if not self.done.is_set():
                self.link_errors.append('image: ' + repr(error))

    # ---- events -------------------------------------------------------------------------------------------
    def on_event(self, kind, text):
        from regain.host import JointWindow
        if kind == b'P':
            event = json.loads(text)
            if event.get('event') != 'state':
                return
            self.phase = event['state']
            self.core.holding = self.phase == HOLD_PHASE
            self.record(dict(type='phase', phase=self.phase, receipt_sim_us=event.get('receipt_sim_us')))
            if self.phase in self.stop_phases and not self.core.stopped:
                self.core.stop()
                self.record(dict(type='estimator_stopped', phase=self.phase))
            return
        seed = json.loads(text)
        if self.host.seed is not None:
            return
        if seed.get('capture_phase') != HOLD_PHASE:
            raise ValueError('the known start must come from the GNSS hold')
        self.host.start(seed, holding=self.phase == HOLD_PHASE)
        start_us = int(seed['phase_boundary_sim_us'])
        limit_us = int(round(float(self.settings['initialization_timeout_s']) * 1e6))
        self.window = JointWindow(start_us, start_us + limit_us, self.host.replay_time_us, lambda stamp: self.phase,
                                  self.record, inflight_limit_us=limit_us, latest_us=self.host.replay_time_us)
        self.host.install_joint_window(self.window)

    # ---- frames -------------------------------------------------------------------------------------------
    def allow_map(self, now_us):
        if self.host.seed is None or self.phase not in MAP_PHASES or self.init_failed:
            return False
        return self.core.geographic_initialized or self.window.admits(now_us, self.phase)

    def process(self, frame):
        capture_us, sent_us, arrival_us, jpeg, bgr = frame
        start_us = self.clock()
        started = time.perf_counter()
        self.wait_ms.append((start_us - arrival_us) / 1e3)
        state = self.host.on_frame(bgr, capture_us / 1e6, allow_map=self.allow_map(start_us),
                                   image_path=lambda data=jpeg: decode_jpeg(data))
        elapsed = time.perf_counter() - started
        self.process_ms.append(elapsed * 1e3)
        self.counts['image_processed'] += 1
        xyz = tuple(state['position_enu']) if state is not None else ('', '', '')
        self.frames.writerow((capture_us, sent_us, arrival_us, start_us, round(elapsed, 5), int(state is not None),
                              int(self.core.geographic_initialized), self.phase) + xyz)
        if state is not None:
            self.output()

    def output(self):
        from regain.filter.estimator import external_vision
        core = self.core
        if not core.geographic_initialized or core.stopped or core.state is None:
            return
        state = core.state
        identity = (core.reset_counter, int(state['stamp_us']))
        if identity == self.last_sent:
            return
        now = self.clock()
        try:
            ev = external_vision(state, self.launch, now, reset_counter=core.reset_counter,
                                 variance_floor=self.variance_floor, max_age_us=self.max_age_us,
                                 map_origin_altitude_m=self.map_origin_altitude_m)
        except ValueError as error:
            self.counts['ev_not_sent_age'] += 1
            self.record(dict(type='ev_not_sent', reason=str(error), stamp_us=identity[1], board_now_us=now))
            return
        self.last_sent = identity
        ev.pop('native_covariance_ned_frd_9x9', None)
        self.send(b'V', dict(ev=ev, board_now_us=now, frame=int(state['frame']),
                             position_enu=state['position_enu'].tolist()))
        self.counts['ev_sent'] += 1
        p = state['position_enu']
        std = math.sqrt(max(ev['position_variance']))
        self.ev.writerow((ev['timestamp_sample'], now, ev['age_us'], ev['reset_counter'], p[0], p[1], p[2], std))

    def status(self, force=False):
        now = time.monotonic()
        core = self.core
        state = core.state
        value = dict(stamp_us=int(state['stamp_us']) if state is not None else 0,
                     geographic_initialized=bool(core.geographic_initialized), reset_counter=int(core.reset_counter),
                     matcher_busy=self.host.pending is not None, failed=self.failed is not None, error=self.failed,
                     initialization_failed=self.init_failed, stopped=bool(core.stopped), phase=self.phase,
                     last_sent=list(self.last_sent) if self.last_sent else None,
                     joint_error=core.errors[-1] if core.errors else None)
        if force or value != self._status or now - self._status_time >= 0.1:
            self.send(b'Q', dict(value, board_now_us=self.clock()))
            self._status, self._status_time = value, now

    # ---- main loop ------------------------------------------------------------------------------------------
    def feed_imu(self):
        from regain.host import InitializationFailed
        for sample in self.intake.drain():
            if sample[0] <= self.previous_imu:
                self.counts['imu_out_of_order'] += 1
                continue
            self.previous_imu = sample[0]
            try:
                self.host.on_imu(sample)
                self.counts['imu_fed'] += 1
            except InitializationFailed as error:
                self.initialization_failed(error)
                return

    def initialization_failed(self, error):
        if self.init_failed is None:
            self.init_failed = str(error)
            self.record(dict(type='initialization_failure', reason=str(error), errors=list(self.core.errors),
                             **self.window.evidence(self.core, self.host.replay_time_us())))
            self.core.stop()
            self.send(b'X', dict(error='initialization_failed', detail=str(error)))

    def covered(self, frame):
        native = self.core.native
        return native is not None and frame[0] / 1e6 <= native.last_imu

    def run(self):
        from regain.host import InitializationFailed
        self._status, self._status_time = None, 0.
        readers = [threading.Thread(target=self.control_reader, name='control', daemon=True),
                   threading.Thread(target=self.image_reader, name='image', daemon=True)]
        for thread in readers:
            thread.start()
        pending = None
        wall0 = time.monotonic()
        try:
            while not self.done.is_set():
                origin = self.clock.origin_s()
                if origin is not None:
                    self.host.replay_origin_s = origin
                if not self.core.stopped:
                    self.feed_imu()
                while self.events:
                    self.on_event(*self.events.popleft())
                with self.slot_lock:
                    frame, self.slot[0] = self.slot[0], None
                if frame is not None:
                    if pending is not None:
                        self.counts['image_replaced_pending'] += 1
                    pending = frame
                if pending is not None and (self.core.stopped or self.core.native is None):
                    self.counts['image_skipped'] += 1
                    pending = None
                processed = pending is not None and self.covered(pending)
                if processed:
                    frame, pending = pending, None
                    try:
                        self.process(frame)
                    except InitializationFailed as error:
                        self.initialization_failed(error)
                self.status()
                if not processed:
                    self.intake.wait(0.002)
        except Exception:
            self.failed = traceback.format_exc()
            self.record(dict(type='host_failure', error=self.failed))
            try:
                self.send(b'X', dict(error='host_failure', detail=self.failed[-2000:]))
            except OSError:
                pass
        self.wall_s = time.monotonic() - wall0
        self.done.set()

    def close(self):
        catchup = self.host.catchup
        if catchup is not None:
            catchup.end()
        self.core.close_replay()
        self.host.close()
        self.client.close(self.matcher_process)
        self.core.close()
        for sock in (getattr(self, 'control', None), getattr(self, 'image', None)):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self.frames_stream.close()
        self.ev_stream.close()

    def summary(self):
        import numpy as np

        def stats(values):
            data = np.asarray(values, float)
            if not len(data):
                return None
            return dict(median=float(np.median(data)), p95=float(np.percentile(data, 95)), max=float(data.max()),
                        count=int(len(data)))

        initialization = self.host.initialization
        return dict(route_id=self.flight['route_id'], method=self.flight['method'], operator=self.operator,
                    tag=self.flight['tag'], wall_s=getattr(self, 'wall_s', None),
                    real_time_factor=self.clock.real_time_factor(), initialized=bool(self.core.geographic_initialized),
                    initialization=initialization, exchange=self.host.exchange, initialization_failed=self.init_failed,
                    joint_attempts=self.core.init_attempts, core_errors=list(self.core.errors), failed=self.failed,
                    requests=self.host.request_index, outcomes=self.record.counts(),
                    matcher_failures=self.client.failures, counts=dict(self.counts), imu=self.intake.stats(),
                    image_link_ms=stats(self.link_ms), image_wait_ms=stats(self.wait_ms),
                    image_process_ms=stats(self.process_ms), link_errors=self.link_errors, matcher=self.matcher_info,
                    platform=dict(python=sys.version.split()[0], host=os.uname()[1], machine=os.uname()[4]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--flight', type=Path, required=True, help='flight settings written by the desktop relay')
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    parser.add_argument('--device', default='cuda', help='torch device of the matchers')
    args = parser.parse_args(argv)
    flight = json.loads(args.flight.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / 'flight.json').write_text(json.dumps(flight, indent=2) + '\n')
    import cv2
    cv2.setNumThreads(1)
    board = None
    status = 1
    try:
        board = BoardFlight(flight, out, args.device)
        board.accept()
        board.run()
        status = 0 if board.failed is None else 1
    except Exception:
        text = traceback.format_exc()
        print(text, file=sys.stderr, flush=True)
        (out / 'failure.txt').write_text(text)
    finally:
        if board is not None:
            try:
                board.close()
            finally:
                summary = board.summary()
                (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=_encode) + '\n')
                board.record.close()
                print(json.dumps(dict(outcomes=summary['outcomes'], initialized=summary['initialized'],
                                      failed=summary['failed'] is not None), default=_encode), flush=True)
    return status


if __name__ == '__main__':
    sys.exit(main())
