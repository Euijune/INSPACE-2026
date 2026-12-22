#!/usr/bin/env python3
"""Route-estimator hook of a recording flight: run REGAIN's joint initialization live during the GNSS hold.

Started by ``sim/launch/launch_route.py`` as ``live_exchange.py RUN_DIR`` (``--route-estimator``). The
launcher's ROS 2 interpreter has no PyTorch, so the script re-executes itself under ``$REGAIN_PYTHON``.

It reads the sensor recorder's growing ``RUN_DIR/sensors/{imu.csv, camera.csv, frames/}`` with exactly the
delivery rule of the open-loop replay (IMU at its receipt time, a frame once IMU covers it, plus the camera
delivery lag of the delay schedule), runs the host in logical time with the initialization delay schedule,
and stops at the filter exchange. It then writes

- ``RUN_DIR/exchange/``: ``swap.json`` (host state, native state and covariance at the exchange),
  ``common/matching.json`` (every matching response of the initialization), ``timing.jsonl``,
  ``seed_matches.jsonl`` and ``filter/``;
- the hold-release file named in ``mission/flight.json`` with ``swap_event_us``, so the supervisor starts
  ROUTE 0.84 s after the moment a closed-loop flight would have handed over.

A replay of the recording with the recorded responses reproduces this exchange. Environment:
``REGAIN_PYTHON`` (interpreter with PyTorch), ``REGAIN_DEVICE`` (default ``cuda``),
``REGAIN_ESTIMATOR_READY`` (readiness marker, set by the launcher).
"""
import os
import sys


def _reexec():
    target = os.environ.get('REGAIN_PYTHON')
    if target and os.path.realpath(sys.executable) != os.path.realpath(target):
        # The ROS 2 paths are not needed and must not shadow the PyTorch environment.
        environment = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
        os.execve(target, [target, os.path.abspath(__file__)] + sys.argv[1:], environment)


if __name__ == '__main__':
    _reexec()

import csv  # noqa: E402
from collections import deque  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from regain import config, paths  # noqa: E402
from regain.recording import HOLD_PHASE, recording_calibration  # noqa: E402

HOLD_LIMIT_US = 90000000
IMU_FIELDS = ('timestamp_sample_us', 'gx', 'gy', 'gz', 'ax', 'ay', 'az')
STOP = []


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    staged = path.with_name(path.name + '.staged')
    staged.write_text(json.dumps(value, indent=2, allow_nan=False, default=float) + '\n')
    staged.rename(path)


def wait_file(path, stop, poll=.05):
    while not Path(path).is_file():
        if stop():
            raise TimeoutError('stopped while waiting for ' + str(path))
        time.sleep(poll)
    return Path(path)


def tail_rows(path, stop):
    """CSV rows of a file that is still being written (complete lines only)."""
    wait_file(path, stop)
    with Path(path).open(newline='') as stream:
        header = None
        pending = ''
        while not stop():
            line = stream.readline()
            if not line:
                time.sleep(.003)
                continue
            pending += line
            if not pending.endswith('\n'):
                continue
            row, pending = next(csv.reader([pending])), ''
            if header is None:
                header = row
                continue
            yield dict(zip(header, row))


def live_events(sensors, lag_us, stop):
    """IMU (kind 0) and frames (kind 1) in delivery order, with the replay's IMU-coverage rule."""
    imus = iter(tail_rows(sensors / 'imu.csv', stop))
    pending = deque()
    coverage = None
    last_receipt = None

    def buffer():
        item = next(imus)
        receipt, sample = int(item['receipt_sim_us']), int(item['timestamp_sample_us'])
        pending.append((receipt, sample, item))
        return receipt, sample

    for camera in tail_rows(sensors / 'camera.csv', stop):
        capture = int(camera['timestamp_sample_us'])
        try:
            while coverage is None or coverage[1] < capture:
                coverage = next(((a, b) for a, b, _ in pending if b >= capture), None) or buffer()
                last_receipt = pending[-1][0]
            delivery = max(capture + lag_us, coverage[0])
            while last_receipt <= delivery:
                last_receipt, _ = buffer()
        except StopIteration:
            return
        while pending and pending[0][0] <= delivery:
            receipt, _, item = pending.popleft()
            yield receipt, 0, tuple(float(item[key]) for key in IMU_FIELDS)
        yield delivery, 1, (capture, sensors / camera['path'])


class LivePhases(object):
    """Phase clock of a live hold: the hold lasts at most 90 s from the EKF2 hold start."""

    def __init__(self, seed):
        if (seed.get('capture_phase') != HOLD_PHASE or seed.get('truth_derived') is not False
                or seed.get('gnss_fused') is not True or seed.get('pre_route_source') != 'gnss'
                or seed.get('source') != 'px4_ekf2_global_position' or seed.get('yaw_source') != 'px4_ekf2_heading'):
            raise ValueError('Expected the GNSS-fused EKF2 start of the hold')
        self.seed = seed
        self.hold_us = seed['phase_boundary_sim_us']
        self.seed_us = max(self.hold_us, seed['timestamp_sample_us'])
        self.hold_end_us = self.hold_us + HOLD_LIMIT_US

    def at(self, stamp):
        return HOLD_PHASE if self.hold_us <= stamp < self.hold_end_us else None


def run(run_dir):
    import cv2

    from regain.filter.estimator import Estimator, JointOptions
    from regain.filter.session import SessionSettings, method_arguments
    from regain.host import Host
    from regain.matching import build_matchers, models
    from regain.replay import ResponseRecorder, exchange_snapshot
    from regain.surface import SurfaceMap

    mission, sensors, out = run_dir / 'mission', run_dir / 'sensors', run_dir / 'exchange'
    out.mkdir()
    (out / 'common').mkdir()
    ready = Path(os.environ.get('REGAIN_ESTIMATOR_READY', str(run_dir / 'estimator_ready.json')))
    write(ready, dict(estimator='regain_live_exchange', ready_unix_s=time.time()))

    def stopping():
        return bool(STOP) or (mission / 'mission_result.json').exists()

    flight = read(mission / 'flight.json')
    if not flight.get('hold_release'):
        raise ValueError('The live exchange needs a recording flight with --hold-release')
    release = Path(flight['hold_release'])
    route = config.route_settings(flight['route_key'])
    camera = read(paths.config_path('regain/c270_camera.json'))
    observation = config.load_observation()
    filter_settings = config.read_json(paths.config_path('regain/filter.json'))
    joint = JointOptions.from_dict(config.joint_settings())
    delay = config.DelaySequence.from_file(config.delay_file('7411'))
    lag_us = int(round(delay.frame_delivery_lag_s * 1e6))
    info = read(wait_file(sensors / 'camera_info.json', stopping))
    calibration = dict(recording_calibration(info, camera), fi_max_dist=route['feature_depth_m'],
                       map_prior_sigma_m=filter_settings['map_prior_sigma_m'])
    session = SessionSettings(
        max_depth=calibration['fi_max_dist'], max_track=filter_settings['max_track'],
        pixel_sigma=filter_settings['pixel_sigma_per_1024_px'] * calibration['width'] / 1024,
        landmark_cap=filter_settings['landmark_cap'], min_observations=filter_settings['min_observations'],
        slam_cap=filter_settings['slam_cap'], slam_delay_s=filter_settings['slam_delay_s'],
        slam_in_update=filter_settings['slam_in_update'], msckf_min_obs=filter_settings['msckf_min_obs'],
        msckf_cap=filter_settings['msckf_cap'],
        native_args=method_arguments(config.horizontal_cap_m(observation), 'none'))
    cv2.setNumThreads(1)
    surface = SurfaceMap(route['surface'])
    timing = (out / 'timing.jsonl').open('x', buffering=1)
    seed_log = (out / 'seed_matches.jsonl').open('x', buffering=1)

    def record(row):
        timing.write(json.dumps(row, default=float, allow_nan=False) + '\n')

    track, seed_match = build_matchers(surface, calibration, flight['altitude_m'],
                                       device=os.environ.get('REGAIN_DEVICE', 'cuda'),
                                       settings=models.load_settings(), seed_log=seed_log,
                                       search_radius_m=observation['search_radius_m'])
    hold_seed = {key: value for key, value in read(wait_file(mission / 'hold_start_ekf2.json', stopping)).items()
                 if key != 'gnss_seed'}
    phases = LivePhases(hold_seed)
    core = Estimator(out / 'filter', calibration, hold_seed['position_enu_m'], hold_seed['yaw_enu_rad'], session, joint)
    host = Host(core, track, seed_match, calibration['T_cam_imu'], observation, record, method='none',
                delay=delay, logical=True, recorded_phases=phases)
    responses = ResponseRecorder()
    responses.install(host)

    def at_swap(new_session, state, solve_start_s):
        write(out / 'swap.json', exchange_snapshot(host.exchange, new_session))
        responses.write(out / 'common' / 'matching.json')

    host.swap_listener = at_swap
    status = dict(status='no_exchange')
    try:
        previous_imu = -1.
        for stamp, kind, payload in live_events(sensors, lag_us, stopping):
            if stamp >= phases.hold_end_us:
                raise TimeoutError('No filter exchange within the hold limit')
            due = host.next_due_event_s
            if due is not None and due <= stamp / 1e6:
                host.advance(due)
            if kind == 0:
                if payload[0] > previous_imu:
                    host.on_imu([payload[0] / 1e6] + list(payload[1:]), event_s=stamp / 1e6)
                    previous_imu = payload[0]
                continue
            capture, image = payload
            bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (calibration['height'], calibration['width']):
                raise ValueError('Invalid JPEG at {} us'.format(capture))
            cv2.setRNGSeed(capture % 2147483647)
            host.on_frame(bgr, capture / 1e6, event_s=stamp / 1e6,
                          image_path=lambda image=image: cv2.imread(str(image), cv2.IMREAD_COLOR))
            if core.geographic_initialized:
                exchange = dict(swap_event_us=host.exchange['swap_event_us'],
                                exchange_frame_us=host.exchange['exchange_frame_us'])
                write(release, exchange)
                status = dict(status='exchanged', observed_frame_us=capture, **exchange)
                break
    except Exception as error:
        status = dict(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        status.update(errors=core.errors, init_attempts=core.init_attempts,
                      initialization=host.initialization)
        write(out / 'status.json', status)
        host.close()
        core.close()
        for item in (track, seed_match):
            if item is not None:
                item.close()
        surface.close()
        timing.close()
        seed_log.close()
    return status


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        return 0 if len(sys.argv) == 2 else 2
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.append(True))
    run_dir = Path(sys.argv[1]).resolve()
    try:
        run(run_dir)
    except Exception:
        traceback.print_exc()
    # Stay alive until the launcher ends the flight, as the route-estimator contract expects.
    while not STOP:
        time.sleep(.2)
    return 0


if __name__ == '__main__':
    sys.exit(main())
