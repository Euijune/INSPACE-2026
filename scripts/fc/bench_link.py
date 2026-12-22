#!/usr/bin/env python3
"""Bench check of the MAVLink link to PX4 (a flight controller on USB/UART, or PX4 SITL over UDP).

Requests HIGHRES_IMU at ``--imu-rate`` with MAV_CMD_SET_MESSAGE_INTERVAL (runtime only: nothing is stored on the
FC, and the default rate is restored at the end), answers PX4's TIMESYNC requests and measures the clock offset with
its own, and reports the IMU rate, gaps, jitter, the barometer fields and the arrival delay of the IMU samples.
With ``--odometry`` it also sends a synthetic external-vision ODOMETRY stream at 10 Hz (EKF2 fuses it only if
EKF2_EV_CTRL enables it, which this tool never changes) and, with ``--shell``, reads ``vehicle_visual_odometry`` and
``timesync_status`` over the MAVLink shell to check what PX4 received and how it converted the capture time.
PX4 converts ODOMETRY times only after 500 low-latency TIMESYNC answers (50 s at its 10 Hz), so run at least 60 s
for that check.

Usage:
  scripts/fc/bench_link.py --device udpin:0.0.0.0:14540 --seconds 70 --odometry --shell        # PX4 SITL
  scripts/fc/bench_link.py --device /dev/serial/by-id/usb-...-if00 --baud 921600 --seconds 30   # FC (read side)
Prints one JSON report (also written to ``--out``).
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from regain.px4_mavlink import (MSG_HIGHRES_IMU, MSG_TIMESYNC, Px4Link, StreamStats, local_us)  # noqa: E402

SHELL_FIELDS = ('timestamp', 'timestamp_sample', 'position', 'q', 'velocity', 'position_variance',
                'orientation_variance', 'velocity_variance', 'reset_counter', 'quality', 'pose_frame',
                'velocity_frame', 'estimated_offset', 'observed_offset', 'round_trip_time')


def synthetic_ev(t_s, reset_counter=0):
    """A slow circle at 80 m height, heading along the track; variances like a healthy estimate."""
    yaw = 0.2 * t_s
    return dict(position=[20. * math.cos(0.2 * t_s), 20. * math.sin(0.2 * t_s), -80.],
                q=[math.cos(yaw / 2.), 0., 0., math.sin(yaw / 2.)],
                velocity=[-4. * math.sin(0.2 * t_s), 4. * math.cos(0.2 * t_s), 0.],
                position_variance=[0.25, 0.25, 1.0], orientation_variance=[0.001, 0.001, 0.01],
                velocity_variance=[0.04, 0.04, 0.09], reset_counter=reset_counter, quality=100)


def parse_listener(text):
    values = {}
    for line in text.splitlines():
        match = re.match(r'\s*(\w+): (.*)$', line)
        if match and match.group(1) in SHELL_FIELDS:
            raw = match.group(2).strip()
            numbers = re.findall(r'-?\d+\.?\d*(?:e-?\d+)?', raw.split('(')[0])
            values[match.group(1)] = [float(x) for x in numbers] if raw.startswith('[') else (
                float(numbers[0]) if numbers else raw)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--device', required=True)
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--imu-rate', type=float, default=250.)
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--odometry', action='store_true', help='send a synthetic ODOMETRY stream at 10 Hz')
    parser.add_argument('--odometry-delay-ms', type=float, default=50.,
                        help='age of the synthetic capture time when it is sent')
    parser.add_argument('--shell', action='store_true', help='read vehicle_visual_odometry and timesync_status')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    link = Px4Link(args.device, baud=args.baud)
    heartbeat = link.wait_heartbeat()
    link.set_message_interval(MSG_HIGHRES_IMU, args.imu_rate)
    link.set_message_interval(MSG_TIMESYNC, 10.)
    imu = StreamStats(args.imu_rate)
    delays, baro = [], []

    def on_imu(sample):
        imu.add(sample['fc_time_us'])
        delays.append((local_us() - sample['time_us']) / 1e3)
        if 'pressure_pa' in sample:
            baro.append(sample)

    link.on_imu(on_imu)
    start = time.monotonic()
    next_sync = next_odom = start
    sent = []
    while time.monotonic() - start < args.seconds:
        now = time.monotonic()
        if now >= next_sync:
            link.send_timesync_request()
            next_sync = now + 0.1
        if args.odometry and now >= next_odom and link.timesync.offset_us is not None:
            capture = local_us() - int(args.odometry_delay_ms * 1000)
            ev = synthetic_ev(now - start)
            link.send_odometry(ev, capture)
            sent.append(dict(capture_local_us=capture, sent_local_us=local_us(), ev=ev))
            next_odom = now + 0.1
        link.service(timeout_s=0.002)

    report = dict(device=args.device, autopilot=heartbeat.autopilot, seconds=args.seconds,
                  requested_imu_hz=args.imu_rate, imu=imu.summary(), imu_without_timesync=link.imu_without_sync,
                  timesync=link.timesync.summary(), fc_timesync_requests_answered=link.fc_timesync_answered,
                  messages=dict(sorted(link.counts.items())))
    if delays:
        ordered = sorted(delays)
        report['imu_arrival_delay_ms'] = dict(median=ordered[len(ordered) // 2],
                                              p95=ordered[int(0.95 * (len(ordered) - 1))], max=ordered[-1])
    if baro:
        report['baro'] = dict(samples=len(baro), rate_hz=len(baro) / args.seconds,
                              pressure_pa=baro[-1]['pressure_pa'], pressure_alt_m=baro[-1]['pressure_alt_m'],
                              temperature_c=baro[-1]['temperature_c'])
    if args.odometry:
        report['odometry_sent'] = len(sent)
    if args.shell:
        odom_text = link.shell('listener vehicle_visual_odometry -n 1')
        sync_text = link.shell('listener timesync_status -n 1')
        odom, sync = parse_listener(odom_text), parse_listener(sync_text)
        report['px4_vehicle_visual_odometry'] = odom
        report['px4_timesync_status'] = sync
        offset = link.timesync.offset_us
        if sent and isinstance(odom.get('timestamp_sample'), float) and offset is not None:
            # match the received sample with the sent one by position
            best = min(sent, key=lambda s: sum((a - b) ** 2 for a, b in zip(s['ev']['position'],
                                                                              odom.get('position', [0, 0, 0]))))
            expected_fc = best['capture_local_us'] + offset
            report['odometry_check'] = dict(
                matched_position=best['ev']['position'], px4_position=odom.get('position'),
                px4_timestamp_sample_minus_expected_capture_ms=(odom['timestamp_sample'] - expected_fc) / 1e3,
                px4_timestamp_minus_timestamp_sample_ms=(odom['timestamp'] - odom['timestamp_sample']) / 1e3
                if isinstance(odom.get('timestamp'), float) else None,
                variances_px4=dict(position=odom.get('position_variance'), orientation=odom.get('orientation_variance'),
                                   velocity=odom.get('velocity_variance')),
                px4_offset_minus_ours_us=(sync['estimated_offset'] - offset)
                if isinstance(sync.get('estimated_offset'), float) else None)
    link.set_message_interval(MSG_HIGHRES_IMU, 0)   # back to the link's default
    link.set_message_interval(MSG_TIMESYNC, 0)
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        args.out.write_text(text + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
