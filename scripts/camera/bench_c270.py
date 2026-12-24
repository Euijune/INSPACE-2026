#!/usr/bin/env python3
"""Bench check of the C270 on the board: frame rate, frame intervals, driver-to-application delay, JPEG decode time.

Opens the camera with OpenCV's V4L2 backend in MJPG at the requested size and rate, keeps the frames as JPEG bytes
(no conversion in the driver loop) and decodes every frame with OpenCV to time the decode. Frame times are the V4L2
buffer timestamps (CAP_PROP_POS_MSEC, CLOCK_MONOTONIC in ms); the application time is time.monotonic() right after the
grab. The camera controls (v4l2-ctl --list-ctrls) are recorded before and after; controls given with --set are applied
for this run only (they reset when the camera is unplugged). Python 3.6 compatible.

Usage: bench_c270.py [--device /dev/video0] [--width 1280] [--height 720] [--fps 30] [--seconds 60]
                     [--set exposure_auto_priority=0 ...] [--out result.json]
"""
import argparse
import json
import subprocess
import time

import numpy as np
import cv2


def controls(device):
    out = subprocess.run(['v4l2-ctl', '-d', device, '--list-ctrls'], stdout=subprocess.PIPE,
                         universal_newlines=True).stdout
    values = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) > 2 and 'value=' in line:
            values[parts[0]] = int(line.split('value=')[1].split()[0])
    return values


def stats(values):
    a = np.asarray(values, float)
    if not len(a):
        return None
    return dict(n=int(len(a)), mean=float(a.mean()), std=float(a.std()), min=float(a.min()),
                p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--device', default='/dev/video0')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=float, default=30.)
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--set', nargs='*', default=[], help='v4l2 controls name=value for this run')
    ap.add_argument('--out')
    args = ap.parse_args()
    for item in args.set:
        subprocess.run(['v4l2-ctl', '-d', args.device, '--set-ctrl', item], check=True)
    before = controls(args.device)
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)   # raw JPEG bytes
    if not cap.isOpened():
        raise SystemExit('camera did not open')
    stamps, delays, decode_ms, sizes, means = [], [], [], [], []
    shape = None
    started = time.monotonic()
    while time.monotonic() - started < args.seconds:
        if not cap.grab():
            continue
        app = time.monotonic()
        stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1e3
        ok, raw = cap.retrieve()
        if not ok or raw is None:
            continue
        data = np.asarray(raw).reshape(-1)
        tic = time.perf_counter()
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        decode_ms.append((time.perf_counter() - tic) * 1e3)
        if image is None:
            continue
        shape = list(image.shape)
        stamps.append(stamp)
        delays.append((app - stamp) * 1e3)
        sizes.append(len(data) / 1024.)
        means.append(float(image.mean()))
    cap.release()
    after = controls(args.device)
    stamps = np.asarray(stamps)
    intervals = np.diff(stamps) * 1e3
    nominal = 1e3 / args.fps
    result = dict(
        device=args.device, requested=dict(width=args.width, height=args.height, fps=args.fps, format='MJPG'),
        decoded_shape=shape, seconds=args.seconds, frames=int(len(stamps)),
        rate_hz=float((len(stamps) - 1) / (stamps[-1] - stamps[0])) if len(stamps) > 1 else None,
        interval_ms=stats(intervals), intervals_over_1_5x=int((intervals > 1.5 * nominal).sum()),
        driver_to_app_ms=stats(delays), decode_ms=stats(decode_ms), jpeg_kib=stats(sizes),
        image_mean=stats(means), controls_before=before, controls_after=after, set=args.set)
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, 'w') as stream:
            stream.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
