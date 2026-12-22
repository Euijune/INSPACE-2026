#!/usr/bin/env python3
"""Fly one closed-loop route in Gazebo with the REGAIN estimator on the Jetson Xavier NX, then score it.

Runs ``sim/launch/launch_route.py --mode closed-loop`` with ``drivers/closedloop/relay.py`` as the route
estimator and ``sim/launch/record_truth.py`` as the scoring recorder, in a shell that sourced
``sim/launch/env.sh`` (``PX4_ROOT``, ``PX4_BUILD``, ``XRCE_AGENT`` as for any simulation flight; ``REGAIN_BOARD``
and ``REGAIN_BOARD_SSH_OPTIONS`` for the board). The launcher takes the desktop Gazebo lock; the board host
takes the board lock.

``--score DIR`` scores an existing flight folder instead of flying. Scoring reads the simulator truth only
after the flight: the published external-vision positions (``runtime/estimator/ev.csv``, NED from the
launch point) are compared with ``scoring/ground_truth.csv`` at their sample times over ROUTE.

Outputs in ``--out``: ``runtime/`` (launcher run folder; ``runtime/estimator/`` holds the relay and board
outputs), ``scoring/`` (truth and GNSS records), ``fly_command.json``, ``score.json``.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from regain import config, paths  # noqa: E402


def read_json(path):
    return json.loads(Path(path).read_text())


def read_events(path):
    from regain_sim.record_io import read_records
    return list(read_records(path))


def _rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def score(out):
    """Closed-loop summary of one flight folder (``runtime/`` and ``scoring/``)."""
    import numpy as np
    out = Path(out)
    runtime, scoring = out / 'runtime', out / 'scoring'
    estimator = runtime / 'estimator'
    mission = read_json(runtime / 'mission' / 'mission_result.json')
    launch_result = read_json(runtime / 'launch_result.json') if (runtime / 'launch_result.json').is_file() else {}
    events = read_events(runtime / 'mission' / 'native_mission_events.csv')
    phases = {}
    for event in events:
        if event.get('event') == 'state':
            phases.setdefault(event['state'], event['sim_time_s'])
    switch = next((event.get('switch') for event in events if event.get('event') == 'route_switch'), None)
    flight = read_json(estimator / 'board_flight.json')
    relay = read_json(estimator / 'relay_summary.json') if (estimator / 'relay_summary.json').is_file() else {}
    board_summary = estimator / 'board' / 'host' / 'summary.json'
    board = read_json(board_summary) if board_summary.is_file() else {}

    launch = np.asarray(flight['launch_position_map_m'], float)
    published = [row for row in _rows(estimator / 'ev.csv') if row['published'] == '1']
    stamps = np.array([int(row['timestamp_sample_us']) for row in published], dtype=np.int64)
    ned = np.array([[float(row[key]) for key in ('north_m', 'east_m', 'down_m')] for row in published]).reshape(-1, 3)
    estimate = launch + np.c_[ned[:, 1], ned[:, 0], -ned[:, 2]] if len(ned) else np.empty((0, 3))
    if len(ned) and flight.get('map_origin_altitude_m') is not None:
        estimate[:, 2] = -ned[:, 2] - float(flight['map_origin_altitude_m'])  # EV down = -(map up + origin altitude)
    latency_ms = np.array([int(row['desktop_receive_us']) - int(row['timestamp_sample_us']) for row in published],
                          float) / 1e3
    truth_rows = _rows(scoring / 'ground_truth.csv')
    truth_t = np.array([int(row['timestamp_sample_us']) for row in truth_rows], dtype=np.int64)
    truth = np.array([[float(row[key]) for key in ('east_m', 'north_m', 'up_m')] for row in truth_rows]).reshape(-1, 3)

    begin, end = mission.get('route_started_sim_s'), mission.get('route_finished_sim_s')
    result = dict(route=flight.get('route_key'), route_id=flight['route_id'], method=flight['method'],
                  passed=mission.get('passed'), final_state=mission.get('final_state'), failure=mission.get('failure'),
                  waypoints='{}/{}'.format(mission.get('waypoints_completed'), mission.get('waypoints_total')),
                  phase_start_sim_s={key: round(value, 3) for key, value in phases.items()},
                  route_start_sim_s=begin, route_end_sim_s=end, route_elapsed_sim_s=mission.get('route_elapsed_sim_s'),
                  ev_published=int(len(published)))
    initialization = board.get('initialization') or {}
    hold = phases.get('ROUTE_AUX_WARMUP')
    result['initialization'] = dict(
        completed=bool(initialization), completion_from_hold_s=initialization.get('completion_from_hold_s'),
        joint_attempts=board.get('joint_attempts'), exchange_sim_s=(board.get('exchange') or {}).get('swap_event_us', 0) / 1e6
        if board.get('exchange') else None, failure=board.get('initialization_failed'))
    if switch is not None:
        result['handover'] = dict(started_sim_s=switch.get('started_sim_s'), ev_fused_sim_s=switch.get('ev_fused_sim_s'),
                                  after_hold_start_s=(switch['ev_fused_sim_s'] - hold
                                                      if hold is not None and switch.get('ev_fused_sim_s') else None))
    if begin is not None and end is not None and len(stamps) and len(truth_t) > 1:
        window = (stamps >= begin * 1e6) & (stamps <= end * 1e6) & (stamps >= truth_t[0]) & (stamps <= truth_t[-1])
        if window.any():
            t = stamps[window].astype(float)
            reference = np.stack([np.interp(t, truth_t.astype(float), truth[:, axis]) for axis in range(3)], 1)
            error = estimate[window] - reference
            horizontal = np.linalg.norm(error[:, :2], axis=1)
            gaps = np.diff(np.r_[begin * 1e6, t, end * 1e6]) / 1e6
            result['route_error'] = dict(
                samples=int(window.sum()), rmse_2d_m=float(np.sqrt(np.mean(horizontal ** 2))),
                rmse_3d_m=float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))), max_2d_m=float(horizontal.max()),
                final_2d_m=float(horizontal[-1]), mean_up_error_m=float(error[:, 2].mean()),
                longest_output_gap_s=float(gaps.max()))
    if len(latency_ms):
        result['end_to_end_latency_ms'] = dict(median=float(np.median(latency_ms)),
                                               p95=float(np.percentile(latency_ms, 95)), max=float(latency_ms.max()))
    result['outcomes'] = board.get('outcomes')
    result['board'] = dict(failed=board.get('failed'), real_time_factor=board.get('real_time_factor'),
                           image_link_ms=board.get('image_link_ms'), image_process_ms=board.get('image_process_ms'),
                           image_wait_ms=board.get('image_wait_ms'), counts=board.get('counts'),
                           matcher_failures=board.get('matcher_failures'), link_errors=board.get('link_errors'),
                           core_errors=board.get('core_errors'))
    leftover = estimator / 'board' / 'leftover.txt'
    result['processes'] = dict(launcher=launch_result.get('processes'),
                               board_exit_status=relay.get('board_exit_status'),
                               board_session_leftover=leftover.read_text().strip() if leftover.is_file() else None,
                               board_processes_after=relay.get('board_processes_after'))
    result['relay'] = dict(failed=relay.get('failed'), counts=relay.get('counts'))
    return result


def fly(args):
    out = args.out or paths.runs() / 'closedloop' / args.route / '{}-{}'.format(args.method, time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(ROOT / 'sim' / 'launch' / 'launch_route.py'), '--route', args.route,
               '--mode', 'closed-loop', '--run-dir', str(out / 'runtime'), '--score-dir', str(out / 'scoring'),
               '--route-estimator', str(ROOT / 'drivers' / 'closedloop' / 'relay.py'),
               '--sensor-recorder', str(ROOT / 'sim' / 'launch' / 'record_truth.py'),
               '--timeout-s', str(args.timeout_s)]
    if args.route_cutoff_s is not None:
        command += ['--route-cutoff-s', str(args.route_cutoff_s)]
    environment = dict(os.environ, REGAIN_CLOSEDLOOP_METHOD=args.method)
    (out / 'fly_command.json').write_text(json.dumps(dict(command=command, method=args.method), indent=2) + '\n')
    with (out / 'launch.log').open('x') as log:
        code = subprocess.call(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    return out, code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--route', help='route key in configs/sim/routes.json (e.g. KHU_R1)')
    parser.add_argument('--method', default=read_json(paths.configs() / 'closedloop' / 'flight.json')['method'],
                        help='comparison method ({})'.format(', '.join(config.METHODS)))
    parser.add_argument('--out', type=Path, help='new flight folder (default $REGAIN_RUNS/closedloop/<route>/<method>-<time>)')
    parser.add_argument('--route-cutoff-s', type=float, help='end ROUTE after this many simulation seconds (tests)')
    parser.add_argument('--timeout-s', type=float, default=3000., help='wall-clock limit of the flight')
    parser.add_argument('--score', type=Path, metavar='FLIGHT', help='score an existing flight folder and exit')
    args = parser.parse_args(argv)
    config.method_operator(args.method)
    if args.score is not None:
        result = score(args.score)
        (args.score / 'score.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
        print(json.dumps(result, indent=2, default=str))
        return 0
    if args.route is None:
        parser.error('--route is required for a flight')
    out, code = fly(args)
    result = dict(launcher_status=code)
    try:
        result.update(score(out))
    except (OSError, ValueError, KeyError) as error:
        result['score_error'] = repr(error)
    (out / 'score.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    print(json.dumps(result, indent=2, default=str))
    return 0 if code == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
