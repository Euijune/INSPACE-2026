#!/usr/bin/env python3
"""Replay a recorded GeoVINS† filter session with identical inputs, with the REGAIN map-packet inflation off and/or on.

A flight records every line its geographically initialized filter session received (``native_input.log``, written when
the session logs its input) together with the session's command line (``native_argv.json``), its start state
(``init/``) and its configuration (``native_config.txt``). This entry point feeds that input unchanged to
``native_geovins`` (IMU, frames, keyframe links, map packets, bearings): the map packets are the ones the flight
produced, so the replay is open loop. With ``--inflation on`` the filter adds q B B^T along the shared horizontal
translation after every map packet whose registration and absolute-position tests were all rejected.

SOURCE is a session folder (``.../geovins_native/joint_NNN``) or a run folder; for a run folder the last joint session
with an input log is used. ``--truth`` (simulator ``ground_truth.csv``) and ``--window-s`` add the 2D/3D RMSE of the
filter positions. Outputs: OUT/<off|on>/{native_states.csv, native.stdout, native.stderr, regain_map_packets.csv,
summary.json} and OUT/comparison.json.

Example:
  python3 geovins/replay.py RUN/board/run OUT --inflation both --truth RUN/scoring/ground_truth.csv --window-s 44.5 157.8
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from regain import paths  # noqa: E402
from geovins import score  # noqa: E402

# The child gets only the REGAIN map-packet switches of this replay.
NATIVE_SWITCHES = ('GEOVINS_REGAIN_INFLATION', 'GEOVINS_PACKET_TRACE', 'GAZEBO_ALIGNED_GEOVINS_', 'H56_', 'H51C_')


def find_session(source):
    source = Path(source)
    if (source / 'native_input.log').is_file():
        return source
    candidates = sorted(p.parent for p in source.rglob('joint_*/native_input.log'))
    if not candidates:
        raise FileNotFoundError('no joint session with native_input.log under ' + str(source))
    return candidates[-1]


def replay(session, out, inflation, binary):
    """Run one replay; returns the filter's DONE line."""
    out.mkdir(parents=True, exist_ok=False)
    argv = json.loads((session / 'native_argv.json').read_text())
    shutil.copy(str(session / 'native_config.txt'), str(out / 'native_config.txt'))
    command = [str(binary), str(out), str(session / 'init'), str(out / 'native_states.csv')] + argv[4:]
    (out / 'native_argv.json').write_text(json.dumps(command) + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(NATIVE_SWITCHES)}
    env.update(GEOVINS_PACKET_TRACE='1', GEOVINS_REGAIN_INFLATION='1' if inflation else '0', OMP_NUM_THREADS='1')
    with (session / 'native_input.log').open('rb') as feed, (out / 'native.stdout').open('wb') as reply, \
            (out / 'native.stderr').open('wb') as errors:
        status = subprocess.call(command, stdin=feed, stdout=reply, stderr=errors, env=env)
    if status:
        raise RuntimeError('native filter exit {} in {}'.format(status, out))
    done = [line for line in (out / 'native.stdout').read_text().splitlines() if line.startswith('DONE ')]
    return done[-1] if done else ''


def summarize(out, done, truth=None, window=None):
    begin, end = window if window else (None, None)
    summary = dict(done={kv.split('=')[0]: kv.split('=')[1] for kv in done.split()[1:]})
    summary['packets'] = score.packet_summary(out / 'regain_map_packets.csv', begin, end)
    summary['packets_whole_session'] = score.packet_summary(out / 'regain_map_packets.csv')
    if truth is not None:
        times, xyz = score.native_states(out / 'native_states.csv')
        summary['position'] = score.position_error(times, xyz, truth, begin, end)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='recorded session folder or run folder')
    parser.add_argument('out', type=Path, help='output folder (created)')
    parser.add_argument('--inflation', choices=('off', 'on', 'both'), default='both')
    parser.add_argument('--binary', type=Path, default=None, help='native filter (default build/<arch>/bin/native_geovins)')
    parser.add_argument('--truth', type=Path, help='simulator ground_truth.csv for the position error')
    parser.add_argument('--window-s', type=float, nargs=2, metavar=('BEGIN', 'END'),
                        help='scoring window in simulation seconds (e.g. the ROUTE start and end)')
    args = parser.parse_args()
    session = find_session(args.source)
    binary = args.binary or paths.binary('native_geovins')
    args.out.mkdir(parents=True, exist_ok=True)
    methods = ('off', 'on') if args.inflation == 'both' else (args.inflation,)
    results = dict(session=str(session), binary=str(binary), window_s=args.window_s)
    for method in methods:
        done = replay(session, args.out / method, method == 'on', binary)
        results[method] = summarize(args.out / method, done, args.truth, args.window_s)
    (args.out / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    for method in methods:
        p = results[method]['packets']
        line = '{}: packets {} tested {} registrations {}/{} positions {}/{} all-rejected {} inflations {} longest run {}'.format(
            method, p['packets'], p['tested_packets'], p['registration_accepted'], p['registration_rejected'],
            p['position_accepted'], p['position_rejected'], p['all_rejected_packets'], p['inflations'],
            p['longest_all_rejected_run'])
        if 'position' in results[method]:
            line += ' rmse2d {}'.format(results[method]['position']['rmse_2d_m'])
        print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
