"""Host that drives the estimator from camera and IMU events and schedules map requests.

One host serves the open-loop replay, the AerialVL replay and the closed-loop
flight host. All entry points run on one thread (the sensor thread).

- Before the geographic initialization, keyframes go to the seed matcher
  (patch registration, then SuperPoint + LightGlue) and accepted results feed
  the estimator's joint-initialization window. In a recording, requests are
  only issued during the hold phase (``JointWindow``).
- After the swap to the initialized session the inflation method is selected
  (``YM``) and keyframes go to the ALIKED tracking matcher; each response
  becomes one geographic pose packet (``filter.packets``).
- One request is outstanding at a time. In logical replay the response is
  applied at the sampled delay of its request number (``config.DelaySequence``);
  in real time, as soon as the matcher thread finishes.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from threading import RLock
import time

import cv2
import numpy as np

from .catchup import CatchupTracking
from .config import DelayBranch
from .filter.estimator import InlineExecutor
from .filter.packets import PacketController
from .geometry import rotation_z, wrap_angle
from .recording import HOLD_PHASE, MAP_PHASES


class InitializationFailed(RuntimeError):
    """The estimator did not complete joint initialization during the hold."""


def parse_start(start):
    """A sensor-only start position (map ENU) and ENU IMU heading."""
    if isinstance(start, (str, bytes)):
        start = json.loads(start)
    if start.get('truth_derived') is not False:
        raise ValueError('The start must be marked truth_derived=false')
    position = np.asarray(start['position_enu_m'], dtype=float)
    yaw = float(start['yaw_enu_rad'])
    if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(yaw):
        raise ValueError('The start requires a finite position and heading')
    if start.get('pre_route_source', 'gnss') != 'gnss':
        raise ValueError('The start must come from the GNSS phase')
    seed = dict(truth_derived=False, position_enu_m=position.tolist(), yaw_enu_rad=wrap_angle(yaw),
                pre_route_source='gnss')
    for key in ('capture_phase', 'timestamp_sample_us', 'phase_boundary_sim_us', 'gnss_seed', 'source', 'yaw_source'):
        if key in start:
            seed[key] = start[key]
    return seed


def start_boundary_us(seed):
    return max(seed.get('timestamp_sample_us', -math.inf), seed.get('phase_boundary_sim_us', -math.inf))


class JointWindow(object):
    """Joint initialization may start and commit only during the recorded hold.

    An initialization already running at the end of the hold may still
    commit up to ``inflight_limit_us`` after the hold start.
    """

    def __init__(self, start_us, end_us, now_us, phase_at, record, inflight_limit_us=90000000, latest_us=None):
        self.start_us = start_us
        self.end_us = end_us
        self.now_us = now_us
        self.latest_us = latest_us or now_us
        self.phase_at = phase_at
        self.record = record
        self.inflight_limit_us = inflight_limit_us
        self.completed_us = None
        self.completing = False
        self.on_commit = None

    def admits(self, stamp_us, phase):
        return self.completing or (phase == HOLD_PHASE and self.start_us <= stamp_us < self.end_us)

    def _admits_now(self):
        now = self.now_us()
        return self.admits(now, self.phase_at(now))

    def pending_after_hold(self, core):
        if self.inflight_limit_us is None:
            return False
        now = self.latest_us()
        return (self.end_us <= now < self.start_us + self.inflight_limit_us
                and (core.init_future is not None or core.replay_future is not None))

    def allows_start(self):
        return self._admits_now()

    def finish(self, core, run):
        self.completing = self.pending_after_hold(core)
        try:
            if core.geographic_initialized or not self._admits_now():
                return
            run()
            if not core.geographic_initialized:
                return
            stamp = self.now_us()
            if not self.admits(stamp, self.phase_at(stamp)):
                core.geographic_initialized = False
                core.stopped = True
                self.record(dict(type='initialization_failure', reason='joint_commit_crossed_hold_end',
                                 **self.evidence(core, stamp)))
                return
            self.completed_us = stamp
            if self.on_commit is not None:
                self.on_commit(self.evidence(core, stamp))
        finally:
            self.completing = False

    def require(self, core):
        """Raise when the hold ended without a completed initialization (and none is still finishing)."""
        if self.pending_after_hold(core):
            return
        if self.latest_us() >= self.end_us and self.completed_us is None:
            raise InitializationFailed('Recorded hold ended before joint initialization completed')

    def evidence(self, core, stamp_us):
        return dict(hold_start_us=self.start_us, hold_end_us=self.end_us,
                    joint_attempts=getattr(core, 'init_attempts', 0), completed_us=self.completed_us,
                    completion_from_hold_s=((self.completed_us - self.start_us) / 1e6
                                            if self.completed_us is not None else None),
                    observed_us=stamp_us)


def prepare_search(host, result, stamp_s=None, frame_id=None):
    """Add the IMU yaw; seed requests use the EKF2 start position and heading."""
    request = dict(result)
    extrinsics = host.extrinsics
    R = np.asarray(request['R_CtoE'], dtype=float).reshape(3, 3)
    rotation = R @ extrinsics[:3, :3]
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    if request['mode'] == 'seed':
        seed = host.seed
        if host.seed_yaw_offset is None:
            host.seed_yaw_offset = wrap_angle(seed['yaw_enu_rad'] - yaw)
        correction = host.seed_yaw_offset
        R = rotation_z(correction) @ R
        yaw = wrap_angle(yaw + correction)
        request.update(camera_center_enu_m=seed['position_enu_m'], R_CtoE=R.ravel().tolist())
    request['imu_yaw_rad'] = yaw
    if frame_id is not None:
        request.update(capture_s=stamp_s, frame_id=frame_id, seq=frame_id, sim_time_s=stamp_s)
    return request


class Host(object):
    """Recording-neutral driver around the estimator.

    ``record(row)`` receives every event as a JSON-serializable dict
    (``map_request``, ``map_response``, ``catchup_*``, ``initialization_*``).
    """

    def __init__(self, core, track_match, seed_match, extrinsics, observation, record, method='none',
                 delay=None, logical=False, clock=time.monotonic, recorded_phases=None, catchup=True,
                 inflight_limit_us=90000000, request_wait_s=0.):
        if not math.isfinite(request_wait_s) or request_wait_s < 0:
            raise ValueError('Request-thread wait must be nonnegative')
        if (delay is not None or logical) and request_wait_s:
            raise ValueError('Logical scheduling already determines the request completion time')
        self.core, self.match, self.seed_match = core, track_match, seed_match
        self.extrinsics = np.asarray(extrinsics, dtype=float)
        self.method = method
        self.packet = PacketController(observation)
        self.record = record
        self.delay, self.clock = delay, clock
        self.logical = logical or delay is not None
        self.pool = None if self.logical else ThreadPoolExecutor(max_workers=1)
        self.request_wait_s = request_wait_s
        self.lock = RLock()
        self.pending = None
        self.seed = None
        self.seed_yaw_offset = None
        self.request_index = 0
        self.now_s = -math.inf
        self.next_request_not_before_s = -math.inf
        self.recorded_phases = recorded_phases
        self.replay_origin_s = None
        self.sensor_us = 0
        self.latest_gray = None
        self.exchange = None
        self.initialization = None
        self.swap_listener = None     # optional callback(session, state, solve_start_s) at the swap
        self.catchup = None
        self.catchup_pool = None
        core.pool = InlineExecutor() if self.logical else core.pool
        core.catchup_finished = self._on_swap
        core.on_initialized = self._on_initialized
        if catchup:
            packet = PacketController(observation, packet_sequence=self.packet.packet_sequence)
            self.catchup_pool = InlineExecutor() if self.logical else self.pool
            self.catchup = CatchupTracking(
                lambda: self.now_s, self.record,
                lambda: self.pending is None and self.now_s >= self.next_request_not_before_s,
                self._submit_catchup, self._catchup_done, self._catchup_result,
                lambda session, item, result: packet.apply_catchup(session, self.lock, item[1], item[3],
                                                                   result['candidates']))
            core.catchup_tracking = self.catchup
        self.joint_window = None
        if recorded_phases is not None:
            self.joint_window = JointWindow(recorded_phases.hold_us, recorded_phases.hold_end_us, self.replay_time_us,
                                            recorded_phases.at, self.record, inflight_limit_us,
                                            latest_us=lambda: max(self.replay_time_us(), self.sensor_us))
            self.joint_window.on_commit = self._on_initialized
            core.joint_gate = self.joint_window

    # ---- initialization and swap --------------------------------------------------------------------
    def _on_swap(self, session, state, solve_start_s):
        """Called after the catch-up, immediately before the initialized session replaces the bootstrap one."""
        stamp = self.replay_time_us()
        self.exchange = dict(swap_event_us=stamp, previous_frame_s=session.last_frame,
                             previous_frame_id=session.last_frame_id, exchange_frame_us=self.sensor_us,
                             solve_start_s=solve_start_s, imu_s=session.last_imu,
                             feature_ids=list(self.core.frontend.ids), next_feature_id=self.core.frontend.nextid,
                             last_success=self.core.last_success, request_index=self.request_index,
                             delay_seed=self.delay.seed if self.delay is not None else None,
                             delay_position=self.request_index,
                             next_sample_s=self.delay.at(self.request_index) if self.delay is not None else None,
                             next_request_not_before_s=(self.next_request_not_before_s
                                                        if math.isfinite(self.next_request_not_before_s) else None),
                             first_tracking=self.core.first_tracking_after_catchup,
                             pending=self.pending is not None,
                             catchup_pending=self.catchup is not None and self.catchup.pending is not None)
        if isinstance(self.delay, DelayBranch):
            # Requests from here on take their delays from the tracking schedule.
            self.delay.start(self.request_index)
        self.record(dict(type='catchup_completed', capture_s=session.last_frame, solve_start_s=solve_start_s,
                         swap_event_s=stamp / 1e6, swap_frame_us=self.sensor_us, swap_wall_mono_s=self.clock()))
        if self.swap_listener is not None:
            self.swap_listener(session, state, solve_start_s)

    def _on_initialized(self, evidence):
        self.core.native.select_method(self.method)
        state = self.core.state
        self.initialization = dict(evidence, method=self.method, event_us=self.replay_time_us(),
                                   capture_us=state['stamp_us'] if state is not None else None,
                                   position_enu_m=state['position_enu'].tolist() if state is not None else None)
        self.record(dict(type='initialization_complete', **self.initialization))

    # ---- catch-up requests --------------------------------------------------------------------------
    def _catchup_search(self, state, stamp_s):
        centre, rotation = self.core.camera_pose(state)
        if abs(state['stamp_us'] / 1e6 - stamp_s) > 0.5e-6:
            raise ValueError('Catch-up pose must belong to the requested image')
        return prepare_search(self, dict(mode='track', recovery=False, estimate_age_s=0.,
                                         camera_center_enu_m=centre.tolist(), R_CtoE=rotation.ravel().tolist(),
                                         agl_hint=None), stamp_s, int(state['frame']))

    def _submit_catchup(self, state, capture_s, image):
        request = self._catchup_search(state, capture_s)
        index = self.request_index
        self.request_index += 1
        request.update(request_index=index, request_mono_s=self.clock())
        timing = self.delay.capture_timing(index, 'track') if self.delay else None
        if timing is None:
            age, gap = (self.delay.at(index) if self.delay else 0.), 0.
            due = self.now_s + age
        else:
            age, gap = timing
            # A buffered image has already waited for the new filter; that cannot replace the matcher latency.
            matcher_s = max(0., age - self.delay.frame_delivery_lag_s)
            due = max(capture_s + age, self.now_s + matcher_s)
        self.record(dict(type='catchup_request', request_index=index, capture_s=capture_s,
                         request_event_s=self.now_s, due_event_s=due, mode='track',
                         camera_center_enu_m=request['camera_center_enu_m']))
        return index, capture_s, (due, gap), request, self.catchup_pool.submit(self.match_catchup, request, image)

    def match_catchup(self, request, image):
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        else:
            bgr = image() if callable(image) else image
        if bgr is None:
            raise ValueError('Unreadable catch-up image')
        return self._match(self.match, dict(request, bgr=bgr, time=request['capture_s'], frame=request['frame_id']))

    def _catchup_done(self, item):
        return self.now_s >= item[2][0] and item[-1].done()

    def _catchup_result(self, item):
        self.next_request_not_before_s = self.now_s + item[2][1]
        result = item[-1].result()
        if ('frame' in result and result['frame'] != item[3]['frame_id']
                or 'time' in result and float(result['time']) != item[1]):
            raise ValueError('Catch-up response belongs to a different capture')
        return result

    # ---- clock ---------------------------------------------------------------------------------------
    def replay_time_us(self):
        if self.logical and math.isfinite(self.now_s):
            return int(round(self.now_s * 1e6))
        if self.replay_origin_s is not None:
            return int(round((self.clock() - self.replay_origin_s) * 1e6))
        return self.sensor_us

    def install_joint_window(self, window):
        """Gate joint initialization with ``window`` (a ``JointWindow``) built after construction.

        Used by live hosts, whose hold start is known only when the known start arrives; a recording's
        window is installed by the constructor.
        """
        window.on_commit = self._on_initialized
        self.joint_window = window
        self.core.joint_gate = window

    def require_hold_initialization(self):
        if self.joint_window is not None:
            self.joint_window.require(self.core)

    def start(self, seed, holding=True):
        """Install the sensor-only start used by the seed requests.

        ``holding``: the vehicle hovers in place (zero-velocity prior for joint windows captured entirely
        while holding); a recording's phase clock overrides it frame by frame.
        """
        self.seed = parse_start(seed)
        if self.core.set_seed(self.seed['position_enu_m']) is False:
            raise RuntimeError('A start has already been installed')
        self.core.holding = bool(holding)
        self.record(dict(type='ekf2_start', map_version='v3', **self.seed))

    @property
    def next_due_event_s(self):
        if not self.logical or self.pending is None or self.pending[4] == 0.:
            return None
        return self.pending[3]

    def joint_seed_batch_closed(self):
        return (self.core.geographic_initialized or self.core.init_future is not None
                or self.core.replay_future is not None)

    def _match(self, worker, job):
        if self.request_wait_s:
            time.sleep(self.request_wait_s)
        started = self.clock()
        result = dict(worker(job))
        finished = self.clock()
        result.setdefault('match_started_mono_s', started)
        result.setdefault('match_finished_mono_s', finished)
        result.setdefault('compute_s', finished - started)
        result['available_mono_s'] = finished
        return result

    # ---- responses -----------------------------------------------------------------------------------
    def advance(self, event_s=None, frame_capture_s=None):
        """Move the host clock and apply the outstanding response when it is due."""
        now = self.clock() if event_s is None else float(event_s)
        if not math.isfinite(now) or now < self.now_s:
            raise ValueError('Event times must be finite and monotonic')
        self.now_s = now
        self.require_hold_initialization()
        if self.pending is None:
            return None
        request, gray, issued, due, sample, reply = self.pending
        if self.logical:
            if sample == 0.:
                if frame_capture_s is None or frame_capture_s <= request['capture_s']:
                    return None
            elif now < due:
                return None
        elif not reply.done():
            return None
        self.pending = None
        capture_timing = self.delay.capture_timing(request['request_index'], request['mode']) if self.delay else None
        if capture_timing is not None:
            self.next_request_not_before_s = now + capture_timing[1]
        result = reply if self.logical else reply.result()
        if ('frame' in result and result['frame'] != request['frame_id']
                or 'time' in result and float(result['time']) != request['capture_s']):
            raise ValueError('Matcher response belongs to a different capture')
        apply_start = self.clock()
        frame_applied = dict(apply_frame_capture_s=frame_capture_s) if sample == 0. else {}
        if request['mode'] == 'seed':
            if self.joint_window is not None and not self.joint_window.admits(
                    self.replay_time_us(), self.joint_window.phase_at(self.replay_time_us())):
                row = dict(accepted=False, reason='initialization_window_closed')
                row.update(frame_applied)
                return self._record_response(request, issued, due, sample, result, row, apply_start)
            if self.joint_seed_batch_closed():
                row = dict(accepted=False, reason='joint_seed_batch_closed')
                row.update(frame_applied)
                return self._record_response(request, issued, due, sample, result, row, apply_start)
            holding = self.core.holding
            try:
                if self.recorded_phases is not None:
                    self.core.holding = self.recorded_phases.at(int(round(request['capture_s'] * 1e6))) == HOLD_PHASE
                row = self.core.map_result(result, gray, self.latest_gray, request=request)
            finally:
                self.core.holding = holding
            row.update(frame_applied)
            return self._record_response(request, issued, due, sample, result, row, apply_start)
        if not self.core.geographic_initialized:
            raise RuntimeError('A tracking update requires a completed joint initialization')
        with self.lock:
            row = self.packet.apply(self.core.native.send, self.lock, request['capture_s'], request,
                                    result['candidates'])
            if row['accepted']:
                self.core.last_success = request['capture_s']
        row.update(frame_applied)
        return self._record_response(request, issued, due, sample, result, row, apply_start)

    def _record_response(self, request, issued, due, sample, result, row, apply_start):
        event = dict(row)
        sequence = self.delay.sequence(request['request_index']) if isinstance(self.delay, DelayBranch) else self.delay
        event.update(type='map_response', map_version='v3', truth_derived=False,
                     mode=request['mode'], request_index=request['request_index'],
                     capture_s=request['capture_s'], request_event_s=issued,
                     capture_phase=(self.recorded_phases.at(int(round(request['capture_s'] * 1e6)))
                                    if self.recorded_phases else None),
                     request_mono_s=request['request_mono_s'], apply_event_s=self.now_s,
                     due_event_s=due, delay_seed=sequence.seed if sequence is not None else None,
                     external_compute_s=sample, apply_mono_s=apply_start, apply_finished_mono_s=self.clock(),
                     available_mono_s=result['available_mono_s'],
                     request_to_available_s=(None if self.logical else
                                             result['available_mono_s'] - request['request_mono_s']),
                     computation={key: result.get(key) for key in (
                         'reason', 'compute_s', 'match_started_mono_s', 'match_finished_mono_s',
                         'projection_s', 'num_matches', 'inference_s', 'worker_rss_peak_mib')})
        if self.delay is not None and self.delay.closed_loop is not None:
            event.update(delay_schedule='closed_loop_capture', next_request_not_before_s=self.next_request_not_before_s)
        self.record(event)
        return event

    # ---- sensors -------------------------------------------------------------------------------------
    def on_imu(self, sample, event_s=None):
        if self.logical and event_s is None:
            raise ValueError('Use the recording delivery time for logical replay')
        self.sensor_us = int(round(sample[0] * 1e6))
        self.advance(event_s)
        with self.lock:
            return self.core.add_imu(sample)

    def on_frame(self, bgr, capture_s, event_s=None, allow_map=True, image_path=None):
        if self.logical and event_s is None:
            event_s = capture_s
        self.sensor_us = int(round(capture_s * 1e6))
        self.advance(event_s, frame_capture_s=capture_s)
        if self.core.stopped:
            return None
        if self.recorded_phases is not None:
            capture_us = int(round(capture_s * 1e6))
            phase = self.recorded_phases.at(capture_us)
            if self.seed is None and capture_us >= self.recorded_phases.seed_us:
                self.start(self.recorded_phases.seed)
            self.core.holding = phase == HOLD_PHASE
            allow_map = allow_map and phase in MAP_PHASES and self.seed is not None
            if not self.core.geographic_initialized:
                allow_map = allow_map and phase == HOLD_PHASE and self.joint_window.admits(
                    self.replay_time_us(), self.recorded_phases.at(self.replay_time_us()))
            else:
                # A delayed queued camera frame must not issue before the EKF2 seed.
                allow_map = allow_map and capture_us >= self.recorded_phases.seed_us
        if self.seed is None and allow_map:
            raise RuntimeError('Install the start before allowing any map request')
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('Expected a uint8 BGR frame')
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.latest_gray = gray
        seed_stamp = start_boundary_us(self.seed) if self.seed else -math.inf
        issue = (allow_map and capture_s * 1e6 >= seed_stamp and self.pending is None
                 and self.now_s >= self.next_request_not_before_s)
        if not self.core.geographic_initialized and self.joint_seed_batch_closed():
            issue = False
        with self.lock:
            if self.catchup is not None and not self.core.geographic_initialized and allow_map:
                self.catchup.save_image(capture_s, image_path if image_path is not None else bgr)
            if self.catchup is not None and self.catchup.blocks_requests():
                issue = False
            state = self.core.frame(capture_s, gray, keyframe=issue)
            if self.catchup is not None and self.catchup.blocks_requests():
                issue = False
            self.require_hold_initialization()
            if state is None or not issue:
                return state
            request = prepare_search(self, self.core.search(capture_s), capture_s, int(state['frame']))
        if request['mode'] == 'seed' and self.joint_seed_batch_closed():
            return state
        worker = self.seed_match if request['mode'] == 'seed' else self.match
        if worker is None:
            raise RuntimeError('No matcher for {} requests'.format(request['mode']))
        request.update(request_index=self.request_index, request_mono_s=self.clock())
        job = dict(request, bgr=np.array(bgr, copy=True, order='C'), time=capture_s, frame=int(state['frame']))
        issued = self.now_s
        sample = self.delay.at(self.request_index) if self.delay is not None else (0. if self.logical else None)
        capture_timing = self.delay.capture_timing(self.request_index, request['mode']) if self.delay else None
        self.record(dict(type='map_request', map_version='v3', truth_derived=False, mode=request['mode'],
                         request_index=self.request_index, capture_s=capture_s, request_event_s=issued,
                         request_mono_s=request['request_mono_s'],
                         camera_center_enu_m=request['camera_center_enu_m'],
                         estimate_age_s=request.get('estimate_age_s'),
                         capture_phase=(self.recorded_phases.at(int(round(capture_s * 1e6)))
                                        if self.recorded_phases else None)))
        self.request_index += 1
        if capture_timing is None:
            due = issued + sample if self.logical and sample > 0. else None
        else:
            sample = capture_timing[0]
            due = max(issued, capture_s + sample)
        reply = self._match(worker, job) if self.logical else self.pool.submit(self._match, worker, job)
        self.pending = request, gray, issued, due, sample, reply
        return state

    def close(self):
        if self.catchup_pool is not None and self.catchup_pool is not self.pool:
            self.catchup_pool.shutdown(wait=True)
        if self.pool is not None:
            self.pool.shutdown(wait=True)
