#!/usr/bin/env python3
"""Fly one closed-loop GeoVINS† route: Gazebo + PX4 SITL on the desktop, the GeoVINS† estimator on the Xavier NX.

Runs ``sim/launch/launch_route.py --mode closed-loop`` with ``geovins/relay.py`` as the route estimator and the
simulator truth recorder, then scores the flight (``geovins.score.score_flight``: mission outcome, initialization
time, ROUTE tracking requests and PnP acceptances, map-packet decisions and inflations, 2D/3D RMSE of the estimates
over ROUTE, processes left on the board). Run it in a shell that sourced ``sim/launch/env.sh``.

Outputs in ``--out``: ``runtime/`` (simulator run folder; the relay's ``geovins/`` and the board's ``board/``),
``scoring/`` (truth, never an estimator input), ``geovins_flight.json`` and ``score.json``.

Example:
  python3 geovins/fly.py --route KHU_R1 --configuration reprojection_regain --out $REGAIN_RUNS/geovins/KHU_R1_g3
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from regain import paths  # noqa: E402
from geovins import config, score  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--route', required=True, help='route key in configs/sim/routes.json (e.g. KHU_R1)')
    parser.add_argument('--configuration', required=True, choices=sorted(config.configurations()))
    parser.add_argument('--out', type=Path, required=True, help='new flight folder')
    parser.add_argument('--board', default=None, help='ssh target of the Xavier (default $REGAIN_BOARD)')
    parser.add_argument('--board-root', default=None, help='repository copy on the board (default $REGAIN_BOARD_ROOT)')
    parser.add_argument('--route-cutoff-s', type=float, default=None, help='end ROUTE after S simulation seconds (tests)')
    parser.add_argument('--timeout-s', type=float, default=None, help='wall-clock limit of the whole flight')
    parser.add_argument('--gnss-fallback-at-route-s', type=float, default=None,
                        help='test: fall back to GNSS this many simulation seconds into the waypoints')
    parser.add_argument('--ev-watchdog-s', type=float, default=None,
                        help='fall back to GNSS when the newest estimator output is older than this (waypoints)')
    parser.add_argument('--lock-held', action='store_true', help='the caller holds the Gazebo lock')
    parser.add_argument('--score-only', action='store_true', help='only score an existing flight folder')
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.score_only:
        out.mkdir(parents=True, exist_ok=False)
        settings = dict(configuration=args.configuration, board=args.board or paths.board(),
                        board_root=args.board_root or paths.board_root(), route=args.route)
        (out / 'geovins_flight.json').write_text(json.dumps(settings, indent=2) + '\n')
        command = [sys.executable, str(ROOT / 'sim/launch/launch_route.py'), '--route', args.route,
                   '--mode', 'closed-loop', '--run-dir', str(out / 'runtime'), '--score-dir', str(out / 'scoring'),
                   '--route-estimator', str(HERE / 'relay.py'),
                   '--sensor-recorder', str(ROOT / 'sim/launch/record_truth.py')]
        if args.route_cutoff_s is not None:
            command += ['--route-cutoff-s', str(args.route_cutoff_s)]
        if args.timeout_s is not None:
            command += ['--timeout-s', str(args.timeout_s)]
        if args.gnss_fallback_at_route_s is not None:
            command += ['--gnss-fallback-at-route-s', str(args.gnss_fallback_at_route_s)]
        if args.ev_watchdog_s is not None:
            command += ['--ev-watchdog-s', str(args.ev_watchdog_s)]
        if args.lock_held:
            command.append('--lock-held')
        status = subprocess.call(command, env=dict(os.environ, GEOVINS_FLIGHT=str(out / 'geovins_flight.json')))
    else:
        status = None
    summary = score.score_flight(out)
    summary.update(configuration=args.configuration, route=args.route, launcher_exit=status)
    (out / 'score.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    print(json.dumps(summary, indent=2, default=str))
    return status or 0


if __name__ == '__main__':
    sys.exit(main())
