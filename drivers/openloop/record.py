#!/usr/bin/env python3
"""Record one simulation route for open-loop replay, or check an existing recording.

The vehicle takes off and holds on GNSS. Beside the simulator, REGAIN runs live on the recorded camera and
IMU stream (``live_exchange.py``, the route estimator of the flight) until its joint initialization reaches
the filter exchange; ROUTE starts 0.84 s after that moment (hold limit 90 s), so the recorded hold is the
one a closed-loop flight would have flown. GNSS stays fused by EKF2 in every phase. A replay only reads the
camera, the IMU, the phase clock and the EKF2 hold start; the ground truth stays in ``scoring/``.

The flight runs through ``sim/launch/launch_route.py --mode recording`` with:

- ``--route-estimator drivers/openloop/live_exchange.py`` (re-executed under ``$REGAIN_PYTHON``),
- ``--sensor-recorder drivers/openloop/sensor_recorder.py`` (JPEG frames and IMU into ``runtime/sensors``),
- ``--sensor-recorder sim/launch/record_truth.py`` (ground truth into ``scoring/``),
- ``--hold-release runtime/exchange/swap_release.json``.

Afterwards the bundle is exported (``regain.recording.export_bundle``) and checked. Output folder::

    release.json  input/  exchange/  scoring/  runtime/

Environment: the simulator's (``PX4_ROOT``, optionally ``PX4_BUILD``, ``XRCE_AGENT``; see
docs/simulation.md) and ``REGAIN_PYTHON``, a Python with PyTorch for the live estimator (default: this
interpreter). The launcher takes the desktop Gazebo lock itself.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from regain import config, paths  # noqa: E402
from regain.recording import Recording, export_bundle  # noqa: E402


def check(path, route=None):
    recording = Recording(path)
    try:
        recording.check(map_version='v3')
        if route is not None and recording.bundle['route_id'] != config.route_settings(route)['route_id']:
            raise ValueError('Recording route {} differs from {}'.format(recording.bundle['route_id'], route))
        phases = recording.phases
        summary = dict(route_id=recording.bundle['route_id'], frames=len(recording.frames), imu=len(recording.imu),
                       hold_start_s=phases.hold_us / 1e6, hold_end_s=phases.hold_end_us / 1e6,
                       route_start_s=phases.route_us / 1e6, route_end_s=recording.route_end_us / 1e6,
                       phases=[[t / 1e6, state] for t, state in zip(phases.times, phases.states)],
                       eligible_hold_frames=phases.eligible_frame_count,
                       recorded_exchange=str(recording.exchange) if recording.exchange else None,
                       ground_truth=recording.ground_truth.is_file())
    finally:
        recording.close()
    return summary


def interpreter_with_torch():
    candidate = os.environ.get('REGAIN_PYTHON') or sys.executable
    code = subprocess.call([candidate, '-c', 'import torch, cv2, scipy'], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    if code != 0:
        raise SystemExit('Set REGAIN_PYTHON to a Python with PyTorch, OpenCV and SciPy for the live estimator')
    return candidate


def fly(args):
    out = args.out
    run_dir, score_dir = out / 'runtime', out / 'scoring'
    out.mkdir(parents=True, exist_ok=False)
    release = run_dir / 'exchange' / 'swap_release.json'
    launch = [str(ROOT / 'sim/launch/launch_route.py'), '--route', args.route, '--mode', 'recording',
              '--run-dir', str(run_dir), '--score-dir', str(score_dir), '--hold-release', str(release),
              '--route-estimator', str(ROOT / 'drivers/openloop/live_exchange.py'),
              '--sensor-recorder', str(ROOT / 'drivers/openloop/sensor_recorder.py'),
              '--sensor-recorder', str(ROOT / 'sim/launch/record_truth.py')]
    if args.seed is not None:
        launch += ['--seed', str(args.seed)]
    if args.route_cutoff_s is not None:
        launch += ['--route-cutoff-s', str(args.route_cutoff_s)]
    if args.timeout_s is not None:
        launch += ['--timeout-s', str(args.timeout_s)]
    command = 'source {} && exec python3 {}'.format(shlex.quote(str(ROOT / 'sim/launch/env.sh')),
                                                     ' '.join(shlex.quote(item) for item in launch))
    environment = dict(os.environ, REGAIN_PYTHON=interpreter_with_torch(), REGAIN_DEVICE=args.device)
    (out / 'record_command.json').write_text(json.dumps(dict(command=command, started_unix_s=time.time()),
                                                        indent=2) + '\n')
    with (out / 'launch.log').open('x') as log:
        code = subprocess.call(['bash', '-c', command], env=environment, stdout=log, stderr=subprocess.STDOUT)
    live = json.loads((run_dir / 'exchange' / 'status.json').read_text()) \
        if (run_dir / 'exchange' / 'status.json').is_file() else dict(status='missing')
    mission = json.loads((run_dir / 'mission' / 'mission_result.json').read_text())
    flown = mission.get('final_state') == 'DONE' and mission.get('failure') is None
    if code != 0 or not flown or live.get('status') != 'exchanged':
        raise SystemExit('Recording failed: launcher {}, mission {} / {}, live exchange {}; see {}'.format(
            code, mission.get('final_state'), mission.get('failure'), live.get('status'), out / 'launch.log'))
    camera = json.loads(paths.config_path('regain/c270_camera.json').read_text())
    export_bundle(run_dir, run_dir / 'sensors', out / 'input', camera)
    (run_dir / 'exchange').rename(out / 'exchange')
    (out / 'release.json').write_text(json.dumps(dict(
        accepted=True, map_version='v3', recording_revision='exchange_linked',
        split=config.route_settings(args.route).get('role'), route_cutoff_s=args.route_cutoff_s,
        mission_passed=mission.get('passed'), swap_event_us=live['swap_event_us']), indent=2) + '\n')
    return check(out, args.route)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--route', help='route name in configs/regain/routes.json (and configs/sim/routes.json)')
    parser.add_argument('--out', type=Path, help='new recording folder (default $REGAIN_RUNS/recordings/<route>_<time>)')
    parser.add_argument('--seed', type=int, help='GNSS error seed (default: the route default)')
    parser.add_argument('--route-cutoff-s', type=float, help='end ROUTE after this many simulation seconds (short tests)')
    parser.add_argument('--timeout-s', type=float, help='wall-clock limit of the flight (launcher default 4500 s)')
    parser.add_argument('--device', default='cuda', help='torch device of the live estimator')
    parser.add_argument('--check', type=Path, metavar='RECORDING', help='validate an existing recording and exit')
    args = parser.parse_args(argv)
    if args.check is not None:
        print(json.dumps(check(args.check, args.route), indent=2))
        return 0
    if args.route is None:
        parser.error('--route is required for a recording flight')
    args.out = args.out or paths.runs() / 'recordings' / '{}_{}'.format(args.route, time.strftime('%Y%m%d_%H%M%S'))
    print(json.dumps(fly(args), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
