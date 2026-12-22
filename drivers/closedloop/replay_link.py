#!/usr/bin/env python3
"""Check the board host without the simulator: replay a recording to it over the flight link in real time.

Starts the board host for the recording's route exactly as the relay does (same flight settings, ssh start,
READY handshake, links), then sends the recording's IMU, mission phases, EKF2 hold start and camera JPEGs at
their recorded times (1x, newest frame whenever the image link is free) and collects the board's
external-vision outputs. Nothing is published to PX4: the board estimate never feeds back into the flight,
so this is an open-loop test of the board host, its timing and its link.

The recording's ground truth is read only after the replay, to report the 2D error of the outputs over the
replayed part of ROUTE.

Usage: ``replay_link.py --recording DIR --out DIR [--method REGAIN] [--route-seconds 60]``
(desktop Python with NumPy; ``REGAIN_BOARD`` / ``REGAIN_BOARD_SSH_OPTIONS`` select the board).
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import link  # noqa: E402
from regain import config, paths  # noqa: E402
from relay import Board, read_json  # noqa: E402


def board_flight(recording, method, tag, settings):
    """Board flight settings for a recording (calibration, route, launch point = the EKF2 hold start)."""
    bundle = read_json(recording / 'input' / 'bundle.json')
    calibration = read_json(recording / 'input' / 'calibration.json')
    filter_settings = read_json(paths.configs() / 'regain' / 'filter.json')
    route = next(config.route_settings(name) for name, entry in config.load_routes()['routes'].items()
                 if entry['route_id'] == bundle['route_id'])
    calibration = dict(calibration, fi_max_dist=float(route['feature_depth_m']),
                       map_prior_sigma_m=filter_settings['map_prior_sigma_m'])
    seed = read_json(recording / 'input' / 'hold_start_ekf2.json')
    return dict(tag=tag, method=method, operator=config.method_operator(method), route_key=route['name'],
                route_id=bundle['route_id'], regain_route=route['name'], flight_height_m=float(bundle['flight_height_m']),
                calibration=calibration, launch_position_map_m=seed['position_enu_m'],
                launch_yaw_enu_rad=float(seed['yaw_enu_rad']), image_codec=link.IMAGE_CODEC, link=settings,
                mode='link-replay', truth_derived=False)


def main(argv=None):
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recording', type=Path, required=True, help='recording folder (input/, scoring/)')
    parser.add_argument('--out', type=Path, required=True, help='new output folder')
    parser.add_argument('--method', default='REGAIN', help='comparison method')
    parser.add_argument('--route-seconds', type=float, default=60., help='seconds of ROUTE to replay')
    parser.add_argument('--start-s', type=float, help='first recorded second to send (default: recording start)')
    parser.add_argument('--config', type=Path, default=paths.configs() / 'closedloop' / 'flight.json')
    parser.add_argument('--board', default=paths.board())
    parser.add_argument('--board-ssh-options', default=os.environ.get('REGAIN_BOARD_SSH_OPTIONS', ''))
    parser.add_argument('--board-root', default=paths.board_root())
    args = parser.parse_args(argv)
    settings = read_json(args.config)['link']
    recording = args.recording.resolve()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = recording / 'input'
    bundle = read_json(inputs / 'bundle.json')
    tag = '{}-replay-{}-{}'.format(time.strftime('%Y%m%d-%H%M%S'), bundle['route_id'], args.method)
    flight = board_flight(recording, args.method, tag, settings)
    (out / 'board_flight.json').write_text(json.dumps(flight, indent=2) + '\n')
    board = Board(args.board, args.board_ssh_options, args.board_root)
    run = 'closedloop/' + tag
    board.run('mkdir -p "$REGAIN_RUNS"/{0} && cat > "$REGAIN_RUNS"/{0}/flight.json'.format(run),
              data=json.dumps(flight).encode(), timeout=30)
    log = (out / 'board_host.log').open('x', buffering=1)
    process = subprocess.Popen(board.ssh() + [board.shell('exec drivers/closedloop/board/run_host.sh {} {} {}'.format(
        shlex.quote(run), int(settings['board_wall_limit_s']), int(settings['board_lock_wait_s'])))],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
    ready = threading.Event()

    def board_output():
        for line in process.stdout:
            log.write(line)
            if line.startswith('READY '):
                ready.set()

    threading.Thread(target=board_output, daemon=True).start()
    started = time.monotonic()
    while not ready.wait(.2):
        if process.poll() is not None or time.monotonic() - started > settings['board_ready_timeout_s']:
            raise RuntimeError('board host did not become ready; see ' + str(out / 'board_host.log'))
    address = board.address()
    control = socket.create_connection((address, int(settings['control_port'])), timeout=10)
    control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    image = socket.create_connection((address, int(settings['image_port'])), timeout=10)
    control.settimeout(None)
    image.settimeout(None)
    lock = threading.Lock()

    def send(kind, raw):
        with lock:
            link.send(control, kind, raw)

    send(b'C', json.dumps(dict(tag=tag, image_codec=link.IMAGE_CODEC)).encode())
    kind, payload = link.recv(control)
    if kind != b'R':
        raise RuntimeError('board refused: ' + payload.decode())
    ready_s = time.monotonic() - started

    imu = np.load(str(inputs / 'imu.npy'))
    frames = read_json(inputs / 'frames.json')
    phases = read_json(inputs / 'phases.json')
    seed = read_json(inputs / 'hold_start_ekf2.json')
    first_us = int(args.start_s * 1e6) if args.start_s is not None else int(min(imu[0, 0], frames[0][1]))
    end_us = int(bundle['route_start_us'] + args.route_seconds * 1e6)
    events = [(int(row[0]), 0, ('I', row)) for row in imu if first_us <= row[0] <= end_us]
    events += [(int(stamp), 1, ('P', text)) for stamp, text in phases if stamp <= end_us]
    seed_us = max(int(seed['timestamp_sample_us']), int(seed['phase_boundary_sim_us']))
    events.append((seed_us, 2, ('S', json.dumps(seed))))
    frame_events = [(int(arrival), 3, ('F', (int(capture), name))) for capture, arrival, name in frames
                    if first_us <= arrival <= end_us]
    events = sorted(events + frame_events, key=lambda e: (e[0], e[1]))
    latest = [None]
    condition = threading.Condition()
    done = threading.Event()
    counts = dict(frames_sent=0, frames_skipped=0, ev=0)
    outputs = []

    def sender():
        while not done.is_set():
            with condition:
                while latest[0] is None and not done.is_set():
                    condition.wait(.2)
                item, latest[0] = latest[0], None
            if item is None:
                continue
            capture, name, now_us = item
            jpeg = (inputs / name).read_bytes()
            link.send_frame(image, jpeg, capture, now_us, 0.)
            counts['frames_sent'] += 1

    def reader():
        try:
            while True:
                kind, payload = link.recv(control)
                message = json.loads(payload.decode())
                if kind == b'V':
                    outputs.append((message['ev'], message['board_now_us'], clock()))
                    counts['ev'] += 1
                elif kind == b'X':
                    print('board failure: ' + json.dumps(message)[:1000], file=sys.stderr, flush=True)
        except Exception:
            pass

    origin = [None]

    def clock():
        return int(first_us + (time.monotonic() - origin[0]) * 1e6) if origin[0] is not None else first_us

    threading.Thread(target=sender, daemon=True).start()
    threading.Thread(target=reader, daemon=True).start()
    origin[0] = time.monotonic()
    for stamp, _, (kind, data) in events:
        delay = (stamp - clock()) / 1e6
        if delay > 0:
            time.sleep(delay)
        if kind == 'I':
            send(b'I', link.IMU.pack(clock(), int(data[1]), *[float(v) for v in data[2:8]]))
        elif kind in ('P', 'S'):
            send(kind.encode(), data.encode())
        else:
            with condition:
                if latest[0] is not None:
                    counts['frames_skipped'] += 1
                latest[0] = data + (clock(),)
                condition.notify()
    done.set()
    send(b'E', b'')
    process.wait(timeout=float(settings['finish_timeout_s']) + 30)
    archive = subprocess.run(board.ssh() + [board.shell('tar -C "$REGAIN_RUNS"/{} -cf - .'.format(shlex.quote(run)))],
                             stdout=subprocess.PIPE, timeout=60, check=True)
    (out / 'board').mkdir()
    subprocess.run(['tar', '-xf', '-', '-C', str(out / 'board')], input=archive.stdout, check=True)

    with (out / 'ev.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('timestamp_sample_us', 'board_now_us', 'desktop_receive_us', 'north_m', 'east_m', 'down_m'))
        for ev, board_now, received in outputs:
            writer.writerow((ev['timestamp_sample'], board_now, received) + tuple(ev['position']))
    summary = dict(tag=tag, board_ready_wall_s=ready_s, board_exit_status=process.returncode, counts=counts)
    host_summary = out / 'board' / 'host' / 'summary.json'
    if host_summary.is_file():
        host = read_json(host_summary)
        summary.update(initialization=host.get('initialization'), outcomes=host.get('outcomes'),
                       failed=host.get('failed'), image_process_ms=host.get('image_process_ms'),
                       image_wait_ms=host.get('image_wait_ms'), image_link_ms=host.get('image_link_ms'))
    truth_file = recording / 'scoring' / 'ground_truth.csv'
    if outputs and truth_file.is_file():
        truth = np.genfromtxt(str(truth_file), delimiter=',', names=True)
        launch = np.asarray(flight['launch_position_map_m'], float)
        stamps = np.array([ev['timestamp_sample'] for ev, _, _ in outputs], float)
        position = np.array([ev['position'] for ev, _, _ in outputs], float)
        east, north = launch[0] + position[:, 1], launch[1] + position[:, 0]
        route = stamps >= bundle['route_start_us']
        if route.any():
            error = np.hypot(east - np.interp(stamps, truth['timestamp_sample_us'], truth['east_m']),
                             north - np.interp(stamps, truth['timestamp_sample_us'], truth['north_m']))[route]
            summary['route_rmse_2d_m'] = float(np.sqrt(np.mean(error ** 2)))
            summary['route_outputs'] = int(route.sum())
        latency = np.array([received - ev['timestamp_sample'] for ev, _, received in outputs], float) / 1e3
        summary['output_latency_ms'] = dict(median=float(np.median(latency)), p95=float(np.percentile(latency, 95)))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    print(json.dumps(summary, indent=2, default=str))
    return 0 if process.returncode == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
