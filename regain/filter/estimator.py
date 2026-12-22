"""Estimator around the native filter: bootstrap, visual front end, map keyframes, joint initialization and catch-up.

Lifecycle:

1. ``add_imu`` buffers IMU. After two stationary seconds a bootstrap session
   starts at the known start position and heading (``bootstrap/``). It
   receives frames without features until the geographic initialization.
2. Map keyframe results (``map_result``) bring keyframe links (``K``),
   map landmark observations (``G``) and their KLT bearings (``B``). Accepted
   seed keyframes are collected in a window.
3. Five seconds after the first accepted keyframe, 3 to 5 keyframes are
   solved jointly (``joint_init.solve``, in ``joint_NNN/``).
4. A new session starts from the solution, re-plays the buffered events after
   the window end (catch-up, during which ``CatchupTracking`` may issue
   tracking requests on saved images), and replaces the bootstrap session.
   From then on the host sends geographic pose packets (``packets.py``).

All calls happen on one thread. ``executor`` runs the joint solve and the
catch-up: an ``InlineExecutor`` in logical replay (results available at the
logical time they were started), a one-worker thread pool in real time.
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np

from .. import joint_init
from ..geometry import camera_pose, quat_to_matrix, rotation_z
from .bootstrap import stationary_initial_state, write_bootstrap
from .frontend import Frontend, link
from .session import NativeSession

RECOVERY_GAP_S = 5.
RESULT_WAIT_S = 3.
EVENT_HISTORY_S = 30.
IMU_HISTORY_S = 30.


class InlineExecutor(object):
    """Run a submitted function immediately and return its finished future."""

    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True):
        pass


class JointOptions(object):
    """Joint-initialization window rules and priors (``configs/regain/joint_init.json``)."""

    def __init__(self, min_keyframes=3, max_span_s=10., window_s=5., max_keyframes=5, hold_velocity_prior=0.1,
                 bias_prior=(0.05, 0.10), refeed_imu_s=0.5, binary=None):
        self.min_keyframes = max(2, int(min_keyframes))
        self.max_span_s = float(max_span_s)
        self.window_s = float(window_s)
        self.max_keyframes = int(max_keyframes)
        self.hold_velocity_prior = float(hold_velocity_prior) if hold_velocity_prior else None
        self.bias_prior = tuple(float(v) for v in bias_prior) if bias_prior else None
        self.refeed_imu_s = float(refeed_imu_s) if refeed_imu_s else None
        self.binary = binary

    @classmethod
    def from_dict(cls, data):
        keys = ('min_keyframes', 'max_span_s', 'window_s', 'max_keyframes', 'hold_velocity_prior', 'bias_prior',
                'refeed_imu_s')
        return cls(**{key: data[key] for key in keys if key in data})


class Estimator(object):
    def __init__(self, directory, cal, launch, yaw, session_settings, joint=None, executor=None,
                 moving_start=False):
        """``cal``: calibration with ``fi_max_dist``, ``T_cam_imu``, ``imu_noise``, ``gravity_m_s2``, ``map_prior_sigma_m``.

        ``launch``/``yaw``: known start position (map ENU) and IMU heading for the bootstrap session.
        ``moving_start``: skip the stationary-IMU check (records that start in flight).
        """
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cal = cal
        self.launch = np.asarray(launch, float)
        self.yaw = float(yaw)
        self.session_settings = session_settings
        self.joint = joint or JointOptions()
        self.moving_start = bool(moving_start)
        self.pool = executor if executor is not None else ThreadPoolExecutor(max_workers=1)
        self.frontend = Frontend(cal['fx'], cal['fy'], cal['cx'], cal['cy'])
        self.native = None
        self.imu = deque()
        self.events = deque()
        self.state = None
        self.frame_id = 0
        self.reset_counter = 0
        self.last_success = None
        self.last_reference = None
        self.last_map = None
        self.seed = None
        self.geographic_initialized = False
        self.holding = False
        self.window = []
        self.init_future = None
        self.replay_future = None
        self.replay_anchor = None
        self.init_directory = None
        self.init_attempts = 0
        self.joint_solve_start_s = None
        self.errors = []
        self.stopped = False
        self.first_tracking_after_catchup = False
        self.recent = deque(maxlen=64)
        # Hooks installed by the host.
        self.joint_gate = None           # host.JointWindow: allows_start(), finish(estimator, run)
        self.catchup_tracking = None     # catchup.CatchupTracking
        self.catchup_finished = None     # callback(new_session, state, solve_start_s) before the swap
        self.on_initialized = None       # callback(evidence) after the swap when no joint gate is installed

    # ---- sessions ------------------------------------------------------------------------------------
    def _session(self, directory):
        return NativeSession(directory, self.session_settings)

    def add_imu(self, sample):
        if self.stopped:
            return False
        x = np.asarray(sample, float)
        if x.shape != (7,) or not np.isfinite(x).all() or (self.imu and x[0] <= self.imu[-1][0]):
            return False
        self.imu.append(x.tolist())
        while self.imu and x[0] - self.imu[0][0] > IMU_HISTORY_S:
            self.imu.popleft()
        if self.native:
            self.native.imu(x)
        elif self.imu[-1][0] - self.imu[0][0] >= 2:
            try:
                extra = dict(accel_threshold=1e9) if self.moving_start else {}
                state = stationary_initial_state(self.imu, self.launch, self.yaw, gravity=self.cal['gravity_m_s2'],
                                                 **extra)
            except ValueError:
                return False
            directory = self.directory / 'bootstrap'
            write_bootstrap(directory, self.cal, state)
            self.native = self._session(directory)
            for row in self.imu:
                self.native.imu(row)
        return True

    def set_seed(self, position):
        """Known start for the seed requests (installed once)."""
        if self.seed is not None:
            return False
        p = np.asarray(position, float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError('finite known start required')
        self.seed = p.copy()
        return True

    # ---- event history and replay ----------------------------------------------------------------------
    def _event(self, event):
        self.events.append(event)
        cutoff = self.native.last_frame - EVENT_HISTORY_S
        while self.events and self.events[0][1] < cutoff:
            self.events.popleft()
        if self.reset_counter == 0 and not self.geographic_initialized:
            if event[0] != 'F':
                return None
            fid, tracks, keyframe = event[2]
            return self.native.frame(fid, event[1], [], keyframe=keyframe)
        return self._apply(self.native, event)

    @staticmethod
    def _apply(native, event):
        op, t, data = event
        if op == 'F':
            return native.frame(data[0], t, data[1], keyframe=data[2])
        if op == 'G':
            return native.map_update(t, data)
        if op == 'B':
            return native.bearing_update(t, data)
        if op == 'K':
            return native.keyframe_links(t, data[0], data[1])
        return None

    def frame(self, stamp, gray, keyframe=False):
        if self.stopped or not self.native or stamp > self.native.last_imu or stamp <= self.native.last_frame:
            return None
        self.maybe_start_joint(stamp)
        self.finish_joint()
        tracks = self.frontend.step(gray)
        fid = self.frame_id
        self.frame_id += 1
        self.state = self._event(('F', stamp, (fid, tracks, keyframe)))
        if self.last_map is not None:
            keyframe_gray, observations = self.last_map
            tracked = link(keyframe_gray, gray, observations)
            if tracked:
                self._event(('B', stamp, tracked))
            self.last_map = (gray.copy(), tracked)
        return self.state

    # ---- map requests ----------------------------------------------------------------------------------
    def camera_pose(self, state=None):
        """Estimated camera centre (ENU) and ``R_CtoE`` of a state (latest by default; no extrapolation)."""
        state = self.state if state is None else state
        return camera_pose(state['position_enu'], state['quaternion_jpl'], self.cal['T_cam_imu'])

    def search(self, stamp):
        """Mode and pose of the next map request."""
        if self.state is None:
            centre = self.launch.copy()
            R_CtoE = rotation_z(self.yaw) @ np.diag([1., -1., -1.])
        else:
            centre, R_CtoE = self.camera_pose()
        recovery = (self.geographic_initialized and self.last_success is not None
                    and stamp - self.last_success > RECOVERY_GAP_S)
        if not self.geographic_initialized:
            mode = 'seed'
            if self.last_reference is not None:
                centre = np.asarray(self.last_reference['camera_center'], float)
            elif self.seed is not None:
                centre = self.seed.copy()
        elif recovery and not self.first_tracking_after_catchup:
            mode = 'recover'
        else:
            mode = 'track'
            recovery = False
            self.first_tracking_after_catchup = False
        age = max(0, stamp - self.state['stamp_us'] / 1e6) if self.state is not None else 999.
        return dict(mode=mode, camera_center_enu_m=centre.tolist(), R_CtoE=R_CtoE.ravel().tolist(),
                    recovery=bool(recovery), agl_hint=None, estimate_age_s=age)

    def map_result(self, result, keygray, latestgray, request=None):
        """Apply a seed (map landmark) result: keyframe links, landmarks, bearings; collect joint keyframes."""
        t = float(result['time'])
        links = result.get('links', {})
        row = dict(time=t, mode=result.get('mode'), accepted=bool(result.get('accepted')), reinit=False)
        if links.get('previous_time') is not None and links.get('features'):
            row['links_reply'] = self._event(('K', t, (float(links['previous_time']), links['features'])))
        self.recent.append(row)
        if not result.get('accepted'):
            return row
        self.last_success = t
        if 'camera_center' in result:
            self.last_reference = result
        row['map_reply'] = self._event(('G', t, result['observations']))
        tracked = link(keygray, latestgray, result['observations'])
        if tracked:
            self._event(('B', self.native.last_frame, tracked))
        self.last_map = (latestgray.copy(), tracked)
        if not self.geographic_initialized:
            result['_holding'] = bool(self.holding)
            self.window.append(result)
        return row

    # ---- joint initialization --------------------------------------------------------------------------
    def maybe_start_joint(self, stamp):
        """Five seconds after the first accepted keyframe, solve 3..5 of them (waiting up to the span limit)."""
        if self.joint_gate is not None and (self.geographic_initialized or not self.joint_gate.allows_start()):
            return
        if self.geographic_initialized or self.init_future is not None or self.replay_future is not None:
            return
        options = self.joint
        while self.window and stamp - float(self.window[0]['time']) >= options.window_s:
            start = float(self.window[0]['time'])
            span = [r for r in self.window if float(r['time']) - start <= options.window_s]
            if len(span) < options.min_keyframes and options.max_span_s > options.window_s:
                span = [r for r in self.window if float(r['time']) - start <= options.max_span_s]
                if len(span) < options.min_keyframes and stamp - start < options.max_span_s + RESULT_WAIT_S:
                    return
            if len(span) < options.min_keyframes:
                self.window = self.window[1:]
                continue
            pick = sorted(set(int(round(x)) for x in np.linspace(0, len(span) - 1,
                                                                   min(options.max_keyframes, len(span)))))
            selected = [{k: v for k, v in span[j].items() if k in ('frame', 'time', 'R_IE', 'pI', 'observations')}
                        for j in pick]
            held = all(span[j].get('_holding') for j in pick)
            self.init_directory = self.directory / 'joint_{:03d}'.format(self.init_attempts)
            self.init_attempts += 1
            self.init_future = self.pool.submit(
                joint_init.solve, self.init_directory, self.cal, selected, np.array(self.imu),
                options.hold_velocity_prior if held else None, options.bias_prior, options.binary)
            self.joint_solve_start_s = self.imu[-1][0]
            self.window = []
            return

    def _apply_catchup(self, session, event):
        tracking = self.catchup_tracking
        if tracking is None:
            return self._apply(session, event)
        tracking.advance(session)
        op, stamp, data = event
        if op != 'F':
            return self._apply(session, event)
        image = tracking.before_frame(stamp)
        fid, tracks, keyframe = data
        state = session.frame(fid, stamp, tracks, keyframe=keyframe or image is not None)
        tracking.after_frame(session, state, stamp, image)
        return state

    def _replay_session(self, directory, imu, replay):
        new = self._session(directory)
        try:
            for row in imu:
                new.imu(row)
            state = None
            if self.catchup_tracking is not None:
                self.catchup_tracking.attach(new)
            for event in replay:
                reply = self._apply_catchup(new, event)
                if event[0] == 'F':
                    state = reply
            return new, state
        except Exception:
            new.close()
            raise

    def finish_joint(self):
        """Advance a running joint solve or catch-up; publish the initialized session when it is ready."""
        if self.joint_gate is not None:
            self.joint_gate.finish(self, self._finish_joint)
            return
        before = self.geographic_initialized
        self._finish_joint()
        if not before and self.geographic_initialized and self.on_initialized is not None:
            self.on_initialized({})

    def _finish_joint(self):
        tracking = self.catchup_tracking
        if self.init_future is not None and self.init_future.done():
            future, self.init_future = self.init_future, None
            try:
                summary = future.result()
                endpoint = float(summary['endpoint_time'])
                replay = [e for e in self.events if (e[0] == 'F' and e[1] >= endpoint) or (e[0] != 'F' and e[1] > endpoint)]
                if (not replay or replay[0][0] != 'F' or abs(replay[0][1] - endpoint) > 1e-8
                        or self.imu[0][0] > endpoint):
                    raise RuntimeError('joint replay window expired')
                self.replay_anchor = self.events[-1]
                margin = self.joint.refeed_imu_s
                imu = list(self.imu) if margin is None else [row for row in self.imu if row[0] >= endpoint - margin]
                if tracking is not None:
                    tracking.begin(endpoint, self.joint_solve_start_s)
                self.replay_future = self.pool.submit(self._replay_session, self.init_directory, imu, replay)
            except Exception as exc:
                if tracking is not None:
                    tracking.end()
                self.errors.append(repr(exc))
        future = self.replay_future
        if future is None or not future.done():
            return
        new = None
        try:
            new, state = future.result()
            events = list(self.events)
            anchor = next((i for i, e in enumerate(events) if e is self.replay_anchor), None)
            if anchor is None or self.imu[0][0] > new.last_imu:
                raise RuntimeError('joint catchup window expired')
            for row in self.imu:
                if row[0] > new.last_imu:
                    new.imu(row)
            for event in events[anchor + 1:]:
                reply = self._apply_catchup(new, event)
                if event[0] == 'F':
                    state = reply
            if tracking is not None:
                tracking.commit(new)
                self.last_success = tracking.last_success
                self.first_tracking_after_catchup = True
            self.replay_future = None
            if self.catchup_finished is not None:
                self.catchup_finished(new, state, self.joint_solve_start_s)
            old, self.native, self.state = self.native, new, state
            new = None
            self.reset_counter = (self.reset_counter + 1) % 256
            self.geographic_initialized = True
            self.window = []
            old.close()
        except Exception as exc:
            self.replay_future = None
            if new is not None:
                new.close()
            if tracking is not None:
                tracking.end()
            self.errors.append(repr(exc))

    # ---- lifecycle -------------------------------------------------------------------------------------
    def stop(self):
        """No more matching, filtering or output (landing handover)."""
        self.stopped = True

    def close_replay(self):
        future, self.replay_future = self.replay_future, None
        if future is None or future.cancel():
            return

        def close_unpublished(done):
            if done.exception() is None:
                session, _ = done.result()
                if session is not self.native:
                    session.close()

        future.add_done_callback(close_unpublished)

    def close(self):
        self.close_replay()
        self.pool.shutdown(wait=False)
        if self.native:
            self.native.close()


NED_FROM_ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.]])
FRD_FROM_FLU = np.diag([1., -1., -1.])


def _matrix_to_quat_wxyz(R):
    """Hamilton quaternion [w, x, y, z] of a rotation matrix (Shepperd's method)."""
    trace = np.trace(R)
    if trace > 0:
        s = 2. * math.sqrt(trace + 1.)
        q = [.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2. * math.sqrt(1. + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, .25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2. * math.sqrt(1. + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, .25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2. * math.sqrt(1. + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, .25 * s]
    q = np.asarray(q)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def external_vision(state, launch_enu, now_us, reset_counter=0, variance_floor=1e-4, max_age_us=150000,
                    map_origin_altitude_m=None):
    """PX4 external-vision message fields (NED position, FRD attitude, variances).

    North and east are measured from the launch point (the EKF2 origin). Down is measured from the launch point
    when ``map_origin_altitude_m`` is None; otherwise it is minus the altitude above mean sea level
    (map up + altitude of the map origin), the height reference the stock PX4 EKF2 uses when external vision
    becomes its height reference (``EKF2_HGT_REF`` = vision).
    """
    from .session import roundoff_psd
    stamp = state['stamp_us']
    if stamp > now_us or now_us - stamp > max_age_us:
        raise ValueError('stale/future native posterior')
    if not 0 <= int(reset_counter) <= 255:
        raise ValueError('uint8 session reset counter required')
    origin = np.asarray(launch_enu, float)
    P = state['covariance']
    body_to_map = quat_to_matrix(state['quaternion_jpl'])
    q = _matrix_to_quat_wxyz(NED_FROM_ENU @ body_to_map @ FRD_FROM_FLU)
    J = np.zeros((9, 15))
    J[:3, 3:6] = NED_FROM_ENU
    J[3:6, :3] = FRD_FROM_FLU
    J[6:, 6:9] = NED_FROM_ENU
    C = roundoff_psd(J @ P @ J.T, 'EV position/body attitude/velocity')
    native = np.diag(C)
    sent = np.maximum(native, variance_floor)
    position = NED_FROM_ENU @ (state['position_enu'] - origin)
    if map_origin_altitude_m is not None:
        position[2] = -(float(state['position_enu'][2]) + float(map_origin_altitude_m))
    return dict(timestamp_sample=stamp, position=position.tolist(),
                q=q.tolist(), velocity=(NED_FROM_ENU @ state['velocity_enu']).tolist(),
                position_variance=sent[:3].tolist(), orientation_variance=sent[3:6].tolist(),
                velocity_variance=sent[6:].tolist(), native_covariance_ned_frd_9x9=C.tolist(),
                variance_floor_applied=(native < variance_floor).tolist(), reset_counter=int(reset_counter),
                pose_frame='POSE_FRAME_NED', velocity_frame='VELOCITY_FRAME_NED', age_us=now_us - stamp,
                source='regain_native_posterior')
