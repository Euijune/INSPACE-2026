#!/usr/bin/env python3
"""Replay one AerialVL real-flight record (TD_02, TD_06, TD_07) at 1x with one comparison method.

The record is paced on the wall clock: IMU samples are delivered at their
recorded arrival times, the matcher runs in a worker thread, and when frame
processing falls behind only the latest delivered frame is processed. The
estimator starts once from the GNSS position and PX4 heading at the first
frame and receives nothing else from the reference; joint initialization may
happen at any time. The comparison method is selected after initialization.

Inputs (``--record td07`` resolves both under ``$REGAIN_DATA/aerialvl/td07``):
``bundle/`` (bundle.json, calibration.json, frames.json, imu.npy, seed.json,
worker_config.json) and ``export/`` (frames/, dop_025m.tif, dsm_050m.tif,
gnss_enu.csv). Outputs in ``--out``: ``inputs.json``, ``timing.jsonl``,
``frames.csv``, ``seed_matches.jsonl``, ``filter/``, ``summary.json`` and, with
``--score``, ``score.json`` (RMSE against the record's GNSS solution, update
gaps and packet outcomes).
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from regain import config, paths  # noqa: E402

RECORDS = ('td02', 'td06', 'td07')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False, default=float)
        stream.write('\n')


def load_inputs(bundle, export):
    """Validated bundle contents with paths relocated to the local export."""
    meta = read(bundle / 'bundle.json')
    worker = read(bundle / 'worker_config.json')
    calibration = read(bundle / 'calibration.json')
    frames = read(bundle / 'frames.json')
    seed = json.loads(read(bundle / 'seed.json')['payload'])
    route = meta['route_id']
    if route.endswith('_full'):
        route = route[:-len('_full')]
    if not route.startswith(RECORDS):
        raise ValueError('Unexpected TD record {}'.format(meta['route_id']))
    # The bundle schema marks every start as truth-derived; check the actual TD sources instead.
    if (not seed['source'].startswith('gnss_position_at_first_frame (')
            or seed['yaw_source'] != 'px4_pose_body_x_axis_at_first_frame'
            or seed['continuous_truth_correction'] is not False or seed['applied_once'] is not True
            or seed['position_enu_m'] != meta['launch_position_map_m']
            or seed['timestamp_sample_us'] != frames[0][0] or meta['start']['sample_us'] != frames[0][0]):
        raise ValueError('TD bundle does not specify a one-time GNSS/PX4 start')
    yaw = meta['launch_yaw_enu_rad']
    if yaw != meta['start']['yaw_enu_rad'] or not math.isfinite(yaw):
        raise ValueError('Missing TD start heading')
    start = dict(position_enu_m=seed['position_enu_m'], yaw_enu_rad=yaw, timestamp_sample_us=seed['timestamp_sample_us'],
                 source=seed['source'], yaw_source=seed['yaw_source'], pre_route_source='gnss', truth_derived=False)
    offset = worker['map_enu_to_raster_offset_m']
    surface = dict(dop_path=str(export / Path(worker['dop']).name), dsm_path=str(export / Path(worker['dsm']).name),
                   offset=[offset[k] for k in ('east', 'north', 'up')],
                   invalid_zero=worker['height_validity']['invalid_zero'],
                   height_sample_offset_pixels=worker['height_sample_offset_pixels'])
    for key in ('dop_path', 'dsm_path'):
        if not Path(surface[key]).is_file():
            raise FileNotFoundError(surface[key])
    return meta, worker, calibration, frames, start, surface


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--record', choices=RECORDS, help='record name under $REGAIN_DATA/aerialvl/')
    parser.add_argument('--bundle', type=Path, help='bundle directory (overrides --record)')
    parser.add_argument('--export', type=Path, help='export directory with frames/, rasters and gnss_enu.csv')
    parser.add_argument('--method', required=True,
                        help='comparison method: {} (or a native operator)'.format(', '.join(config.METHODS)))
    parser.add_argument('--out', type=Path, required=True, help='new run directory')
    parser.add_argument('--seconds', type=float, help='replay only this many seconds of the record')
    parser.add_argument('--observation', help='observation settings (default configs/regain/observation.json)')
    parser.add_argument('--stationary-start', action='store_true',
                        help='require two stationary IMU seconds before the pre-initialization filter starts '
                             '(off by default: the records start in flight)')
    parser.add_argument('--device', default='cuda', help='torch device for the matchers')
    parser.add_argument('--score', action='store_true', help='score against the record GNSS afterwards')
    parser.add_argument('--check', action='store_true', help='check the inputs and exit')
    args = parser.parse_args(argv)
    if args.bundle is None and args.record is None:
        parser.error('give --record or --bundle')
    return args


def main(argv=None):
    args = parse_args(argv)
    import cv2
    import numpy as np

    base = paths.data() / 'aerialvl' / (args.record or '')
    bundle = args.bundle or base / 'bundle'
    export = args.export or base / 'export'
    meta, worker, calibration, frames, start, surface_config = load_inputs(bundle, export)
    imu = np.load(str(bundle / 'imu.npy'), mmap_mode='r', allow_pickle=False)
    if not (imu.ndim == 2 and imu.shape[1] == 8 and len(imu) and np.isfinite(imu).all()
            and np.all(np.diff(imu[:, 0]) >= 0)
            and all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(frames, frames[1:]))):
        raise ValueError('Invalid TD sensor timing')
    if args.seconds is not None:
        stop_us = frames[0][0] + int(round(args.seconds * 1e6))
        frames = [row for row in frames if row[0] < stop_us]
        imu = imu[imu[:, 1] < stop_us]
    frames_root = export.resolve()

    def load_frame(name):
        path = (frames_root / name).resolve()
        if frames_root not in path.parents or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError('Invalid TD image path: ' + name)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (calibration['height'], calibration['width']):
            raise ValueError('TD image differs from its camera calibration: ' + name)
        return image

    from regain.surface import SurfaceMap
    surface = SurfaceMap(surface_config)
    if args.check:
        try:
            x, y = (~surface.dop.transform) * tuple(np.asarray(start['position_enu_m'][:2]) + surface.offset[:2])
            if not (0 <= x < surface.dop.width and 0 <= y < surface.dop.height):
                raise ValueError('TD GNSS start is outside the orthophoto')
            load_frame(frames[0][2])
        finally:
            surface.close()
        print(meta['route_id'], len(frames), len(imu), 'start, camera, IMU and rasters checked')
        return 0

    from regain.filter.estimator import Estimator, JointOptions
    from regain.filter.session import SessionSettings, method_arguments
    from regain.host import Host
    from regain.matching import build_matchers, models
    from regain.replay import replay_realtime

    operator = config.method_operator(args.method)
    observation = config.load_observation(args.observation)
    filter_settings = config.read_json(paths.config_path('regain/filter.json'))
    joint = JointOptions.from_dict(config.joint_settings())
    calibration = dict(calibration)
    calibration.setdefault('map_prior_sigma_m', filter_settings['map_prior_sigma_m'])
    session = SessionSettings(
        max_depth=calibration['fi_max_dist'], max_track=filter_settings['max_track'],
        pixel_sigma=filter_settings['pixel_sigma_per_1024_px'] * calibration['width'] / 1024,
        landmark_cap=filter_settings['landmark_cap'], min_observations=filter_settings['min_observations'],
        slam_cap=filter_settings['slam_cap'], slam_delay_s=filter_settings['slam_delay_s'],
        slam_in_update=filter_settings['slam_in_update'], msckf_min_obs=filter_settings['msckf_min_obs'],
        msckf_cap=filter_settings['msckf_cap'],
        native_args=method_arguments(config.horizontal_cap_m(observation), 'none'))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    write(out / 'inputs.json', dict(record=meta['route_id'], seed=start, method=args.method, operator=operator,
                                    map_version=worker.get('map_version'), observation=observation,
                                    feature_depth_m=calibration['fi_max_dist'], joint=vars(joint),
                                    moving_start=not args.stationary_start, seconds=args.seconds))
    timing = (out / 'timing.jsonl').open('x', buffering=1)
    seed_log = (out / 'seed_matches.jsonl').open('x', buffering=1)
    frame_log = (out / 'frames.csv').open('x', buffering=1, newline='')
    writer = csv.writer(frame_log)
    writer.writerow(('capture_us', 'delivery_us', 'processed', 'geographic_initialized', 'e', 'n', 'u', 'host_s'))

    def record(row):
        timing.write(json.dumps(row, default=float, allow_nan=False) + '\n')

    track, seed_match = build_matchers(surface, calibration, worker['flight_height_m'], device=args.device,
                                       settings=models.load_settings(), seed_log=seed_log,
                                       search_radius_m=observation['search_radius_m'])
    core = Estimator(out / 'filter', calibration, start['position_enu_m'], start['yaw_enu_rad'], session, joint,
                     moving_start=not args.stationary_start)
    host = Host(core, track, seed_match, calibration['T_cam_imu'], observation, record, method=operator,
                logical=False)
    summary = None
    try:
        host.start(start, holding=False)
        summary = replay_realtime(host, frames, imu, load_frame, writer)
        summary.update(initialization=host.initialization or {}, init_attempts=core.init_attempts)
        write(out / 'summary.json', summary)
        if not host.initialization or summary['stopped'] or summary['reset_counter'] != 1:
            raise RuntimeError('TD replay did not complete one joint initialization and stay initialized')
    finally:
        host.close()
        core.close()
        for item in (track, seed_match):
            if item is not None:
                item.close()
        surface.close()
        for stream in (timing, seed_log, frame_log):
            stream.close()
    if args.score:
        from regain.scoring import score_against_positions
        init = summary['initialization']
        metrics, _ = score_against_positions(out, export / 'gnss_enu.csv', init['event_us'] / 1e6,
                                             frames[-1][0] / 1e6, origin_s=summary['replay_origin_mono_s'])
        metrics.update(init_time_s=init['event_us'] / 1e6 - frames[0][0] / 1e6,
                       dropped_images=summary['dropped_images'], core_errors=summary['core_errors'])
        write(out / 'score.json', metrics)
    return 0


if __name__ == '__main__':
    sys.exit(main())
