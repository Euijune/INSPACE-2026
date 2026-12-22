#!/usr/bin/env python3
"""Replay one simulation recording with one comparison method and one delay schedule.

The replay feeds only the recorded camera frames, IMU, mission phases and the
GNSS-fused EKF2 hold start to the REGAIN host, in logical time: every matching
response is applied at the sampled delay of its request number, so the result
does not depend on the speed of this machine. Joint initialization runs during
the recorded hold. By default the initialization prefix re-uses the matching
responses recorded with the recording (so every method of a route starts
tracking from the same initialized state); ``--live-init`` matches them again.

Outputs in ``--out``: ``run.json`` (settings), ``timing.jsonl`` (every request,
response and packet with the native replies), ``frames.csv`` (estimate per
frame), ``filter/`` (native sessions, ``joint_*/native_states.csv``),
``exchange.json`` (state at the filter exchange), ``initialization.json``,
``core_status.json``, ``complete.json``; with ``--score`` also ``score.json``,
``intervals.csv`` and ``candidates.csv`` (scored against the recording's
ground truth after the replay).
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from regain import config, paths  # noqa: E402
from regain.recording import Recording, ready_frames  # noqa: E402
from regain.replay import (RecordedResponses, ReplayMismatch, compare_exchange, replay_logical,  # noqa: E402
                           sensor_events)


def write_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False, default=float)
        stream.write('\n')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--route', required=True, help='route name in configs/regain/routes.json (e.g. KHU_R5)')
    parser.add_argument('--method', required=True,
                        help='comparison method: {} (or a native operator)'.format(', '.join(config.METHODS)))
    parser.add_argument('--delay', default='7411', help='delay schedule after the filter exchange (7411, 7412, 7413 or a file)')
    parser.add_argument('--prefix-delay', default='7411', help='delay schedule of the initialization prefix')
    parser.add_argument('--out', type=Path, required=True, help='new run directory')
    parser.add_argument('--recording', type=Path, help='recording directory (default: $REGAIN_DATA/<route recording>)')
    parser.add_argument('--frames-archive', type=Path, help='read frames from this tar archive instead of input/frames')
    parser.add_argument('--frames-index', type=Path, help='byte-offset index of --frames-archive')
    parser.add_argument('--observation', help='observation settings (default configs/regain/observation.json)')
    parser.add_argument('--live-init', action='store_true', help='match the initialization prefix live')
    parser.add_argument('--strict-init', action='store_true',
                        help='fail when the filter exchange differs from the recorded one')
    parser.add_argument('--route-seconds', type=float,
                        help='stop delivering sensors this many seconds after ROUTE starts (short runs)')
    parser.add_argument('--device', default='cuda', help='torch device for the matchers')
    parser.add_argument('--score', action='store_true', help='score against the recording ground truth afterwards')
    parser.add_argument('--input-log', action='store_true', help='log every native command (native_input.log)')
    return parser.parse_args(argv)


def run(args):
    import cv2
    import numpy as np

    from regain.filter.estimator import Estimator, JointOptions
    from regain.filter.session import SessionSettings, method_arguments
    from regain.host import Host, InitializationFailed
    from regain.matching import build_matchers, models
    from regain.surface import SurfaceMap

    route = config.route_settings(args.route)
    operator = config.method_operator(args.method)
    recording_dir = args.recording or paths.data_path(route['recording'])
    recording = Recording(recording_dir, archive=args.frames_archive, index=args.frames_index)
    recording.check(map_version='v3')
    bundle = recording.bundle
    if bundle['route_id'] != route['route_id']:
        raise ValueError('Recording route {} differs from {}'.format(bundle['route_id'], route['route_id']))
    observation = config.load_observation(args.observation)
    prefix = config.DelaySequence.from_file(config.delay_file(args.prefix_delay))
    suffix = config.DelaySequence.from_file(config.delay_file(args.delay))
    delay = config.DelayBranch(prefix, suffix)
    filter_settings = config.read_json(paths.config_path('regain/filter.json'))
    joint = JointOptions.from_dict(config.joint_settings())
    exchange_dir = None if args.live_init else recording.exchange
    if not args.live_init and exchange_dir is None:
        raise ValueError('The recording has no recorded initialization exchange; use --live-init')

    phases = recording.phases
    end_us = recording.route_end_us
    if args.route_seconds is not None:
        end_us = min(end_us, phases.route_us + int(round(args.route_seconds * 1e6)))

    calibration = dict(recording.calibration, fi_max_dist=route['feature_depth_m'],
                       map_prior_sigma_m=filter_settings['map_prior_sigma_m'])
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    session = SessionSettings(
        max_depth=calibration['fi_max_dist'], max_track=filter_settings['max_track'],
        pixel_sigma=filter_settings['pixel_sigma_per_1024_px'] * calibration['width'] / 1024,
        landmark_cap=filter_settings['landmark_cap'], min_observations=filter_settings['min_observations'],
        slam_cap=filter_settings['slam_cap'], slam_delay_s=filter_settings['slam_delay_s'],
        slam_in_update=filter_settings['slam_in_update'], msckf_min_obs=filter_settings['msckf_min_obs'],
        msckf_cap=filter_settings['msckf_cap'],
        native_args=method_arguments(config.horizontal_cap_m(observation), 'none'), input_log=args.input_log)
    if not os.access(str(session.binary), os.X_OK):
        raise FileNotFoundError('native filter not built: {}'.format(session.binary))
    seed = phases.seed
    write_json(out / 'run.json', dict(
        route=args.route, route_id=route['route_id'], method=args.method, operator=operator,
        delay_seed=suffix.seed, prefix_delay_seed=prefix.seed, map_version='v3', truth_derived=False,
        initialization='live' if args.live_init else 'recorded', observation=observation,
        feature_depth_m=calibration['fi_max_dist'], joint=vars(joint), filter=filter_settings,
        route_start_us=phases.route_us, route_end_us=recording.route_end_us, replay_end_us=end_us,
        seed=seed, recording=str(recording.path), phases=phases.evidence()))

    surface = SurfaceMap(route['surface'])
    seed_log = (out / 'seed_matches.jsonl').open('x', buffering=1)
    timing = (out / 'timing.jsonl').open('x', buffering=1)
    frame_log = (out / 'frames.csv').open('x', buffering=1, newline='')
    writer = csv.writer(frame_log)
    writer.writerow(('capture_us', 'recorded_delivery_us', 'delivery_us', 'wall_mono_s', 'processed',
                     'geographic_initialized', 'e', 'n', 'u'))

    def record(row):
        timing.write(json.dumps(row, default=float, allow_nan=False) + '\n')

    started = time.monotonic()
    track, seed_match = build_matchers(surface, calibration, bundle['flight_height_m'], device=args.device,
                                       settings=models.load_settings(), seed_log=seed_log,
                                       search_radius_m=observation['search_radius_m'], seeding=args.live_init)
    core = Estimator(out / 'filter', calibration, seed['position_enu_m'], seed['yaw_enu_rad'], session, joint)
    host = Host(core, track, seed_match, calibration['T_cam_imu'], observation, record, method=operator,
                delay=delay, logical=True, recorded_phases=phases)
    responses = None
    if exchange_dir is not None:
        responses = RecordedResponses(exchange_dir / 'common' / 'matching.json')
        responses.install(host)
    exchange_report = {}

    def at_swap(session_, state, solve_start_s):
        if responses is not None:
            responses.finish()
            host.seed_match = seed_match
        recorded = exchange_dir or recording.exchange
        reference = recorded / 'swap.json' if recorded is not None else None
        if reference is not None and reference.is_file():
            report = compare_exchange(json.loads(reference.read_text()), host.exchange,
                                      session_.send('YS'), session_.send('QC'))
            exchange_report.update(report)
            if args.strict_init and not report['passed']:
                raise ReplayMismatch('Filter exchange differs from the recording: {}'.format(report))

    host.swap_listener = at_swap
    lag_us = int(round(delay.frame_delivery_lag_s * 1e6))
    admitted = ready_frames(recording.frames, recording.imu, end_us, frame_delivery_lag_us=lag_us)
    previous_imu = [-math.inf]
    stage_samples = {}

    def consume(event, clock):
        arrival, kind, payload = event
        if kind == 0:
            stamp = payload[0] / 1e6
            if stamp > previous_imu[0]:
                host.on_imu([stamp] + list(payload[1:]), event_s=clock)
                previous_imu[0] = stamp
            return
        capture, recorded, name, _ = payload
        bgr = recording.frame_source.image(name, cv2)
        if bgr is None or bgr.shape[:2] != (calibration['height'], calibration['width']):
            raise ValueError('Bad camera frame: ' + name)
        # Workers skipped by a recorded prefix must not change the random stream of later frames.
        cv2.setRNGSeed(capture % 2147483647)
        state = host.on_frame(bgr, capture / 1e6, event_s=clock, allow_map=not lag_us or arrival < end_us,
                              image_path=lambda name=name: recording.frame_source.image(name, cv2))
        if state is not None and core.geographic_initialized:
            stage = 'route' if capture >= phases.route_us else 'completion'
            if stage not in stage_samples:
                stage_samples[stage] = dict(capture_s=capture / 1e6, position_enu=state['position_enu'].tolist(),
                                            velocity_enu=state['velocity_enu'].tolist(),
                                            quaternion_jpl=state['quaternion_jpl'].tolist())
        xyz = tuple(state['position_enu']) if state is not None else ('', '', '')
        writer.writerow((capture, recorded, arrival, time.monotonic(), int(state is not None),
                         int(core.geographic_initialized)) + xyz)

    status = 'complete'
    try:
        replay_logical(host, sensor_events(recording.imu, admitted, end_us, lag_us), consume)
        if host.joint_window.completed_us is None:
            raise InitializationFailed('Recorded hold ended before joint initialization completed')
        if core.stopped or not core.geographic_initialized:
            raise RuntimeError('Replay filter ended early or did not complete joint initialization')
    except InitializationFailed as error:
        status = 'initialization_failed'
        write_json(out / 'initialization.json', dict(status=status, reason=str(error), errors=core.errors,
                                                     **host.joint_window.evidence(core, host.replay_time_us())))
        raise
    except Exception:
        status = 'failed'
        raise
    finally:
        write_json(out / 'core_status.json', dict(status=status, initialized=core.geographic_initialized,
                                                  errors=core.errors, requests=host.request_index,
                                                  stopped=core.stopped, last_event_us=host.replay_time_us()))
        if host.exchange is not None:
            write_json(out / 'exchange.json', dict(host.exchange, recorded_comparison=exchange_report or None))
        host.close()
        core.close()
        for item in (track, seed_match):
            if item is not None:
                item.close()
        surface.close()
        recording.close()
        for stream in (seed_log, timing, frame_log):
            stream.close()
    write_json(out / 'initialization.json', dict(status='initialized', **host.initialization))
    write_json(out / 'stage_samples.json', stage_samples)
    write_json(out / 'complete.json', dict(wall_s=time.monotonic() - started,
                                           host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.,
                                           max_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.))
    if args.score:
        score(out, recording, calibration, phases.route_us / 1e6, end_us / 1e6)
    return 0


def score(out, recording, calibration, begin_s, end_s):
    from regain.scoring import score_run
    summary, interval_rows, candidate_rows = score_run(out, recording.ground_truth, calibration, begin_s, end_s)
    write_json(out / 'score.json', summary)
    for name, rows in (('intervals.csv', interval_rows), ('candidates.csv', candidate_rows)):
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (out / name).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main(argv=None):
    args = parse_args(argv)
    from regain.host import InitializationFailed
    try:
        return run(args)
    except InitializationFailed as error:
        print(str(error), file=sys.stderr)
        return 3


if __name__ == '__main__':
    sys.exit(main())
