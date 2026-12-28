#!/usr/bin/env python3
"""Replay a recorded closed-loop GeoVINS† filter session with the IMU input swapped, everything else unchanged.

The closed loop feeds the filter PX4's HIGHRES_IMU (board ``imu.csv``): PX4 integrates the Gazebo samples
trapezoidally, so each message is the mean of the newest and the previous Gazebo sample stamped with the newest
sample's time, and some messages never reach the board. This replay rewrites only the ``I`` lines of the session's
``native_input.log`` and feeds it to ``native_geovins`` as ``geovins/replay.py`` does (frames, keyframe links, map
packets and bearings are those of the flight: open loop). Variants:

  board            the recorded input unchanged (reproduction)
  board_shift      board values, time stamps moved back by half a sample (``--shift-us``, default 2000 us)
  gazebo_same      the Gazebo sample at each board time stamp (no smoothing; the board's missing samples stay missing)
  gazebo_full      every Gazebo sample (250 Hz, no gaps, no smoothing)
  gazebo_smoothed  the mean of the Gazebo sample at each board time stamp and the one before (PX4's trapezoidal
                   smoothing without its bias subtraction)
  board_offset     board values minus their constant per-axis difference to ``gazebo_smoothed`` over the session
                   (removes a steady bias left in or put into the board IMU, keeps everything else)
  mix_gyro_gazebo  smoothed Gazebo gyro with the board accelerometer
  mix_accel_gazebo board gyro with the smoothed Gazebo accelerometer

The Gazebo IMU (``scoring/gazebo_imu.csv``, body FLU like the filter input) is a scoring record; using it as filter
input is a diagnostic of the IMU path only and never feeds a flight.

Usage: python3 geovins/replay_imu.py RUN OUT [--variants ...] [--inflation on|off]
  RUN  a closed-loop flight folder (runtime/board/run, scoring/, score.json)
Outputs: OUT/<variant>/{native_states.csv, summary.json, ...}, OUT/summary.json (2D RMSE per variant on the ROUTE
window of score.json).
"""
import argparse
import bisect
import csv
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from regain import paths  # noqa: E402
from geovins import replay as base  # noqa: E402

VARIANTS = ('board', 'board_shift', 'gazebo_same', 'gazebo_full', 'gazebo_smoothed', 'board_offset',
            'mix_gyro_gazebo', 'mix_accel_gazebo')


def read_gazebo(path):
    times, values = [], []
    with open(str(path)) as stream:
        for row in csv.DictReader(stream):
            times.append(int(row['timestamp_sample_us']))
            values.append([row[k] for k in ('gx', 'gy', 'gz', 'ax', 'ay', 'az')])
    order = sorted(range(len(times)), key=times.__getitem__)
    return [times[i] for i in order], [values[i] for i in order]


def imu_line(t_us, values):
    return 'I {} {}\n'.format(repr(t_us / 1e6), ' '.join(str(v) for v in values))


def smoothed(gz_t, gz_v, t_us):
    i = bisect.bisect_left(gz_t, t_us)
    if i < 1 or i >= len(gz_t) or gz_t[i] != t_us:
        return None
    return [(float(a) + float(b)) / 2. for a, b in zip(gz_v[i], gz_v[i - 1])]


def board_offset(lines, gz_t, gz_v):
    """Per-axis mean of board minus smoothed Gazebo over the session's I lines."""
    total, count = [0.] * 6, 0
    for line in lines:
        if line.startswith('I '):
            fields = line.split()
            ref = smoothed(gz_t, gz_v, int(round(float(fields[1]) * 1e6)))
            if ref is not None:
                total = [s + float(b) - r for s, b, r in zip(total, fields[2:8], ref)]
                count += 1
    return [s / max(count, 1) for s in total]


def rewrite(lines, variant, gz_t, gz_v, shift_us, offset=None):
    """The input log with its I lines replaced; other lines keep their place in the stream."""
    out = []
    previous_us = None
    missing = 0
    for line in lines:
        if not line.startswith('I '):
            out.append(line)
            continue
        fields = line.split()
        t_us = int(round(float(fields[1]) * 1e6))
        if variant == 'board':
            out.append(line)
        elif variant == 'board_shift':
            out.append(imu_line(t_us - shift_us, fields[2:8]))
        elif variant == 'gazebo_smoothed':
            ref = smoothed(gz_t, gz_v, t_us)
            if ref is None:
                missing += 1
                out.append(line)
            else:
                out.append(imu_line(t_us, ref))
        elif variant in ('mix_gyro_gazebo', 'mix_accel_gazebo'):
            ref = smoothed(gz_t, gz_v, t_us)
            if ref is None:
                missing += 1
                out.append(line)
            else:
                board = [float(v) for v in fields[2:8]]
                mixed = ref[:3] + board[3:] if variant == 'mix_gyro_gazebo' else board[:3] + ref[3:]
                out.append(imu_line(t_us, mixed))
        elif variant == 'board_offset':
            out.append(imu_line(t_us, [float(b) - o for b, o in zip(fields[2:8], offset)]))
        elif variant == 'gazebo_same':
            i = bisect.bisect_left(gz_t, t_us)
            if i < len(gz_t) and gz_t[i] == t_us:
                out.append(imu_line(t_us, gz_v[i]))
            else:
                missing += 1
                out.append(line)
        else:   # gazebo_full: the Gazebo samples in (previous board time, this board time]
            lo = bisect.bisect_right(gz_t, previous_us) if previous_us is not None else bisect.bisect_left(gz_t, t_us)
            hi = bisect.bisect_right(gz_t, t_us)
            if hi <= lo:
                missing += 1
                out.append(line)
            for i in range(lo, hi):
                out.append(imu_line(gz_t[i], gz_v[i]))
        previous_us = t_us
    return out, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--inflation', choices=('on', 'off'), default='on')
    parser.add_argument('--shift-us', type=int, default=2000)
    parser.add_argument('--binary', type=Path, default=None)
    args = parser.parse_args()

    score = json.loads((args.run / 'score.json').read_text())
    window = score['route_window_s']
    truth = args.run / 'scoring' / 'ground_truth.csv'
    session = base.find_session(args.run / 'runtime' / 'board' / 'run' / 'filter')
    lines = (session / 'native_input.log').read_text().splitlines(True)
    gz_t, gz_v = read_gazebo(args.run / 'scoring' / 'gazebo_imu.csv')
    binary = args.binary or paths.binary('native_geovins')
    args.out.mkdir(parents=True, exist_ok=True)
    results = dict(run=str(args.run), session=str(session), window_s=window, inflation=args.inflation,
                   flight_rmse_2d_m=(score.get('route_position') or {}).get('rmse_2d_m'), variants={})
    for variant in args.variants:
        feed = args.out / 'sessions' / variant
        feed.mkdir(parents=True, exist_ok=False)
        offset = board_offset(lines, gz_t, gz_v) if variant == 'board_offset' else None
        if offset is not None:
            results['board_offset_gx_gy_gz_ax_ay_az'] = offset
        rewritten, missing = rewrite(lines, variant, gz_t, gz_v, args.shift_us, offset)
        (feed / 'native_input.log').write_text(''.join(rewritten))
        for name in ('native_argv.json', 'native_config.txt'):
            (feed / name).write_text((session / name).read_text())
        os.symlink(str((session / 'init').resolve()), str(feed / 'init'))
        done = base.replay(feed, args.out / variant, args.inflation == 'on', binary)
        summary = base.summarize(args.out / variant, done, truth, window)
        position = summary.get('position') or {}
        results['variants'][variant] = dict(
            imu_lines=sum(1 for line in rewritten if line.startswith('I ')), unmatched_board_samples=missing,
            rmse_2d_m=position.get('rmse_2d_m'), max_2d_m=position.get('max_2d_m'),
            registrations=[summary['packets'].get('registration_accepted'), summary['packets'].get('registration_rejected')])
        print(variant, json.dumps(results['variants'][variant]))
    (args.out / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
