"""Recording bundle: the sensor inputs a replay may use, and the scoring references kept apart.

Layout of a recording directory::

    release.json            {"accepted": true, "split": ..., "map_version": "v3", ...}
    input/
      bundle.json           route_id, camera, route_start_us, route_end_us, flight_height_m, launch pose
      calibration.json      fx, fy, cx, cy, width, height, T_cam_imu, imu_noise, gravity_m_s2
      frames.json           [[capture_us, arrival_us, "frames/<capture_us>.jpg"], ...]
      frames/               JPEG camera frames (or a tar archive with a byte-offset index)
      imu.npy               float64 N x 8: arrival_us, sample_us, wx, wy, wz, ax, ay, az
      phases.json           [[receipt_us, "<mission state event JSON>"], ...]
      hold_start_ekf2.json  GNSS-fused EKF2 position and heading at the start of the hold (sensor-only)
    scoring/
      ground_truth.csv      simulator poses; used only after the replay for scoring
    exchange/               (optional) recorded matching responses of the initialization prefix

The replay never reads ``scoring/``.
"""
from bisect import bisect_left, bisect_right
import json
import tarfile
from pathlib import Path

import numpy as np

HOLD_PHASE = 'ROUTE_AUX_WARMUP'
MAP_PHASES = (HOLD_PHASE, 'ROUTE_HANDOVER', 'ROUTE')
JOINT_WAIT_US = 5000000


def read_json(path):
    return json.loads(Path(path).read_text())


class RecordedPhases(object):
    """Mission phase clock and the GNSS-fused hold start of a recording."""

    def __init__(self, input_dir):
        root = Path(input_dir)
        self.seed = read_json(root / 'hold_start_ekf2.json')
        if self.seed.get('capture_phase') != HOLD_PHASE or self.seed.get('truth_derived') is not False:
            raise ValueError('Replay requires the sensor-only EKF2 hold start')
        self.times = []
        self.states = []
        for stamp, payload in read_json(root / 'phases.json'):
            state = json.loads(payload)['state']
            if self.times and stamp < self.times[-1]:
                raise ValueError('Recorded phase timestamps must be ordered')
            self.times.append(stamp)
            self.states.append(state)
        hold_index = self.states.index(HOLD_PHASE)
        self.hold_us = self.times[hold_index]
        self.hold_end_us = next(stamp for stamp, phase in zip(self.times[hold_index + 1:], self.states[hold_index + 1:])
                                if phase != HOLD_PHASE)
        self.route_us = self.times[self.states.index('ROUTE')]
        self.seed_us = max(self.hold_us, self.seed['phase_boundary_sim_us'], self.seed['timestamp_sample_us'])
        if not self.hold_us <= self.seed_us < self.hold_end_us:
            raise ValueError('Recorded EKF2 hold seed must precede ROUTE')
        stamps = [stamp for stamp, _, _ in read_json(root / 'frames.json')
                  if self.seed_us <= stamp < self.hold_end_us and self.at(stamp) == HOLD_PHASE]
        self.eligible_frame_count = len(stamps)
        self.first_eligible_frame_us = min(stamps) if stamps else None

    def at(self, capture_us):
        index = bisect_right(self.times, capture_us) - 1
        return self.states[index] if index >= 0 else None

    def evidence(self):
        return dict(hold_phase_us=self.hold_us, route_phase_us=self.route_us, hold_end_us=self.hold_end_us,
                    eligible_hold_us=self.hold_end_us - self.seed_us, eligible_hold_frames=self.eligible_frame_count,
                    first_eligible_hold_frame_us=self.first_eligible_frame_us)

    def require_joint_window(self):
        """Reject recordings whose hold cannot complete a joint initialization."""
        first = self.first_eligible_frame_us
        if self.eligible_frame_count < 3 or first + JOINT_WAIT_US >= self.hold_end_us:
            raise ValueError(
                'Recorded hold cannot initialize before ROUTE: {} usable frames, {:.3f} s after EKF2 seed. '
                'Joint initialization needs at least three keyframes and waits 5 s from the first success.'
                .format(self.eligible_frame_count, (self.hold_end_us - self.seed_us) / 1e6))


class FrameSource(object):
    """JPEG bytes of the recorded frames from ``input/frames/`` or from a tar archive with an index.

    The index maps a member name (``<capture_us>.jpg``) to ``[offset, size]`` in the archive.
    """

    def __init__(self, input_dir, archive=None, index=None):
        self.root = Path(input_dir).resolve()
        self.frames_root = (self.root / 'frames').resolve()
        self.archive = None
        self.index = None
        if archive is not None:
            self.archive = open(str(archive), 'rb')
            if index is not None:
                self.index = read_json(index)
            else:
                with tarfile.open(str(archive)) as tar:
                    self.index = {member.name: [member.offset_data, member.size] for member in tar.getmembers()}

    def path(self, name):
        path = (self.root / name).resolve()
        if self.frames_root not in path.parents or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError('Unsafe frame path: ' + name)
        return path

    def read(self, name):
        path = self.path(name)
        if self.archive is None:
            return path.read_bytes()
        offset, size = self.index[path.name]
        self.archive.seek(offset)
        return self.archive.read(size)

    def image(self, name, cv2):
        data = np.frombuffer(self.read(name), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def close(self):
        if self.archive is not None:
            self.archive.close()


class Recording(object):
    """Read-only view of one recording directory."""

    def __init__(self, path, archive=None, index=None):
        self.path = Path(path).resolve()
        self.input = (self.path / 'input').resolve()
        self.release = read_json(self.path / 'release.json') if (self.path / 'release.json').is_file() else {}
        self.bundle = read_json(self.input / 'bundle.json')
        self.calibration = read_json(self.input / 'calibration.json')
        self.frames = read_json(self.input / 'frames.json')
        self.imu = np.load(str(self.input / 'imu.npy'), mmap_mode='r', allow_pickle=False)
        if self.imu.ndim != 2 or self.imu.shape[1] != 8:
            raise ValueError('Invalid IMU array')
        if (any(a[1] > b[1] or a[0] >= b[0] for a, b in zip(self.frames, self.frames[1:]))
                or np.any(np.diff(self.imu[:, 0]) < 0) or np.any(np.diff(self.imu[:, 1]) < 0)):
            raise ValueError('Unordered sensor recording')
        self.phases = RecordedPhases(self.input)
        self.frame_source = FrameSource(self.input, archive, index)

    @property
    def route_start_us(self):
        return self.bundle['route_start_us']

    @property
    def route_end_us(self):
        return self.bundle['route_end_us']

    @property
    def ground_truth(self):
        return self.path / 'scoring' / 'ground_truth.csv'

    @property
    def exchange(self):
        """Recorded initialization exchange (matching responses of the prefix), when present."""
        candidates = [self.path / 'exchange']
        if self.release.get('attempt'):
            candidates.append(self.path / self.release['attempt'] / 'exchange')
        for candidate in candidates:
            if (candidate / 'common' / 'matching.json').is_file():
                return candidate
        return None

    def check(self, map_version=None):
        """Consistency of the release, the phases and the ROUTE interval."""
        if self.release and self.release.get('accepted') is not True:
            raise ValueError('Recording was not released')
        if map_version is not None and self.bundle.get('map_version') != map_version:
            raise ValueError('Recording map version {} differs from {}'.format(self.bundle.get('map_version'), map_version))
        seed = self.phases.seed
        if (seed.get('gnss_fused') is not True or seed.get('pre_route_source') != 'gnss'
                or seed.get('source') != 'px4_ekf2_global_position' or seed.get('yaw_source') != 'px4_ekf2_heading'):
            raise ValueError('Hold start must be the GNSS-fused EKF2 position and heading')
        # The phase receipt truncates the simulator clock while the bundle rounds it.
        if (self.route_end_us <= self.phases.route_us
                or abs(self.phases.route_us - self.route_start_us) > 1):
            raise ValueError('Inconsistent recorded ROUTE interval')
        self.phases.require_joint_window()

    def close(self):
        self.frame_source.close()


def ready_frames(frames, imu, end_us, frame_delivery_lag_us=0):
    """Frames delivered once IMU covers their capture time (and after the camera delivery lag)."""
    stamp = [row[1] for row in imu]
    ready = []
    for capture, arrival, name in frames:
        if capture >= end_us:
            continue
        index = bisect_left(stamp, capture)
        if index == len(stamp) or stamp[index] >= end_us:
            continue
        delivery = max(arrival + frame_delivery_lag_us, int(imu[index][0]))
        if delivery < end_us + frame_delivery_lag_us:
            ready.append((delivery, capture, arrival, name))
    return ready


def read_event_records(path):
    """Mission events written by the simulator's supervisor.

    A ``.csv`` record file holds one JSON object per row flattened to leaf paths (column = JSON list of
    keys, cell = JSON value, ``_extra`` = fields added after the header); a ``.jsonl`` file one object per line.
    """
    import csv
    path = Path(path)
    with path.open(newline='', encoding='utf-8') as stream:
        if path.suffix == '.jsonl':
            for line in stream:
                if line.strip():
                    yield json.loads(line)
            return
        for row in csv.DictReader(stream):
            extra = json.loads(row.pop('_extra', '') or '{}')
            values = {key: json.loads(value) for key, value in row.items() if value not in ('', None)}
            values.update(extra)
            result = {}
            for column, value in values.items():
                keys = json.loads(column) if column.startswith('[') else [column]
                node = result
                for key in keys[:-1]:
                    node = node.setdefault(key, {})
                node[keys[-1]] = value
            yield result


def _csv_rows(path):
    import csv
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def recording_calibration(info, camera):
    """``calibration.json`` of a recording: CameraInfo intrinsics with the camera-IMU settings."""
    k = info['k']
    return dict(fx=k[0], fy=k[4], cx=k[2], cy=k[5], width=info['width'], height=info['height'],
                distortion_coeffs=info['d'], T_cam_imu=camera['T_cam_imu'], imu_noise=camera['imu_noise'],
                time_offset_cam_imu_s=camera['time_offset_cam_imu_s'], gravity_m_s2=camera['gravity_m_s2'])


def export_bundle(runtime, sensors, input_dir, camera, map_version='v3'):
    """Write the replay bundle of a recording flight into ``input_dir``.

    ``runtime``: the flight's run folder (``mission/`` from the simulator supervisor); ``sensors``: the
    sensor recorder's folder (camera.csv, frames/, imu.csv, camera_info.json, recorder.json); ``camera``:
    ``configs/regain/c270_camera.json``. The frames folder is moved, not copied.
    """
    runtime, sensors, input_dir = Path(runtime), Path(sensors), Path(input_dir)
    mission = runtime / 'mission'
    flight = read_json(mission / 'flight.json')
    result = read_json(mission / 'mission_result.json')
    recorder = read_json(sensors / 'recorder.json')
    if recorder.get('errors') or not recorder.get('clean_shutdown'):
        raise ValueError('Sensor recorder reported errors or did not shut down cleanly: {}'.format(recorder))
    info = read_json(sensors / 'camera_info.json')
    if (info['width'], info['height']) != (camera['width'], camera['height']):
        raise ValueError('CameraInfo differs from the camera settings')
    events = list(read_event_records(mission / 'native_mission_events.csv'))
    phase_rows = [event for event in events if event.get('event') == 'state']
    phase_us = {}
    for event in phase_rows:
        phase_us.setdefault(event['state'], event['receipt_sim_us'])
    if 'ROUTE' not in phase_us or 'ROUTE_AUX_WARMUP' not in phase_us:
        raise ValueError('The flight did not reach ROUTE after a hold')
    hold = {key: value for key, value in read_json(mission / 'hold_start_ekf2.json').items() if key != 'gnss_seed'}
    if hold.get('truth_derived') is not False or hold.get('capture_phase') != HOLD_PHASE:
        raise ValueError('Expected the sensor-only EKF2 start of the hold')
    cam = _csv_rows(sensors / 'camera.csv')
    imu = _csv_rows(sensors / 'imu.csv')
    if len(cam) != recorder['frames_written']:
        raise ValueError('camera.csv and the recorder disagree about the written frames')
    stamps = [int(row['timestamp_sample_us']) for row in cam]
    imu_data = np.array([[float(row[k]) for k in ('receipt_sim_us', 'timestamp_sample_us', 'gx', 'gy', 'gz',
                                                   'ax', 'ay', 'az')] for row in imu], dtype=float).reshape(-1, 8)
    if any(b <= a for a, b in zip(stamps, stamps[1:])) or np.any(np.diff(imu_data[:, 1]) <= 0):
        raise ValueError('Camera or IMU samples are not strictly ordered')
    order = np.argsort(imu_data[:, 0], kind='stable')
    if np.any(order != np.arange(len(order))):
        raise ValueError('IMU receipt times are not ordered')
    route_end_s = result.get('route_finished_sim_s')
    if route_end_s is None:
        raise ValueError('The flight has no ROUTE end')
    input_dir.mkdir(parents=True)
    (sensors / 'frames').rename(input_dir / 'frames')

    def write(name, payload):
        with (input_dir / name).open('x') as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write('\n')

    write('calibration.json', recording_calibration(info, camera))
    write('camera_info.json', info)
    write('hold_start_ekf2.json', hold)
    if (mission / 'route_start_ekf2.json').is_file():
        write('route_start_ekf2.json', {key: value for key, value in read_json(mission / 'route_start_ekf2.json').items()
                                        if key != 'gnss_seed'})
    write('frames.json', [[stamp, stamp, row['path']] for stamp, row in zip(stamps, cam)])
    write('phases.json', [[event['receipt_sim_us'], json.dumps(event)] for event in phase_rows])
    np.save(str(input_dir / 'imu.npy'), imu_data, allow_pickle=False)
    hold_end = next(stamp for state, stamp in ((e['state'], e['receipt_sim_us']) for e in phase_rows)
                    if stamp > phase_us['ROUTE_AUX_WARMUP'] and state != HOLD_PHASE)
    bundle = dict(schema_version='regain-recording-1', route_name=flight.get('route_key'), route_id=flight['route_id'],
                  camera='c270', camera_profile=flight.get('camera_profile'), map_version=map_version,
                  frame_format='mjpeg_jpeg_files', frames_root='.',
                  route_start_us=phase_us['ROUTE'], route_end_us=int(round(route_end_s * 1e6)),
                  route_started_sim_s=result.get('route_started_sim_s'),
                  launch_position_map_m=hold['position_enu_m'], launch_yaw_enu_rad=hold['yaw_enu_rad'],
                  flight_height_m=flight['altitude_m'], seed_phase=HOLD_PHASE,
                  hold_start_us=phase_us['ROUTE_AUX_WARMUP'], hold_end_us=hold_end,
                  counts=dict(frames=len(cam), imu=len(imu), phases=len(phase_rows)),
                  mission=dict(passed=result.get('passed'), final_state=result.get('final_state'),
                               failure=result.get('failure'), cutoff_exercised=result.get('cutoff_exercised')),
                  truth_derived=False)
    write('bundle.json', bundle)
    return bundle
