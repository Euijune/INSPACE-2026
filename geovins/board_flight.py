#!/usr/bin/env python3
"""Board side of a closed-loop GeoVINS† flight on the Jetson Xavier NX, fed live by the desktop relay.

Started by ``geovins/board/run_flight.sh`` (which the desktop relay calls over ssh) as::

    board_flight.py --flight FLIGHT.json --out DIR [--device cuda]

``FLIGHT.json`` is written by the desktop relay: configuration (reprojection, inflation), route, flight height,
C270 calibration, launch pose (the EKF2 origin) and the link settings of ``configs/geovins/flight.json``.

1. The matcher process (``geovins.matcher.serve``) loads the map, SuperPoint + LightGlue and the patch matcher.
2. The host listens on the control and image ports, prints ``READY control=<port> image=<port>`` and accepts the
   desktop, whose configuration message must name the same flight (wire format: ``drivers/closedloop/link.py``).
3. Threads: the control reader hands IMU samples to the host's intake and queues mission events and the known start;
   the image reader keeps only the newest complete camera frame (keep-last-1). The main thread drains the IMU into the
   filter, applies the events, processes the newest frame once the IMU covers it and sends every new external-vision
   output (``V``) and a status (``Q``, at least every 0.1 s) to the desktop.

The board's simulation clock is the newest desktop clock stamp of the IMU messages of the last 0.1 s advanced by the
board's monotonic clock. Outputs in ``--out``: the host tables (``geovins.host``), ``filter/`` (native sessions,
joint initialization), ``matcher_ready.json``, ``seed_matches.jsonl``, ``reprojection.jsonl``, ``summary.json``.
Python 3.6 compatible.
"""
import argparse
from collections import deque
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'drivers' / 'closedloop'))

import link  # noqa: E402  (drivers/closedloop/link.py: wire format shared with the REGAIN closed loop)
from regain import paths  # noqa: E402
from geovins import config  # noqa: E402


class SimClock(object):
    """Board estimate of the desktop simulation clock (newest IMU send stamp of the last 0.1 s, advanced locally)."""

    def __init__(self, window_s=0.1):
        self.lock = threading.Lock()
        self.samples = deque()
        self.window_s = window_s
        self.offset_us = None
        self.first = self.last = None

    def sync(self, sim_us):
        mono = time.monotonic()
        with self.lock:
            self.samples.append((mono, sim_us - mono * 1e6))
            while mono - self.samples[0][0] > self.window_s:
                self.samples.popleft()
            self.offset_us = max(sample[1] for sample in self.samples)
            if self.first is None:
                self.first = (mono, sim_us)
            self.last = (mono, sim_us)

    def __call__(self):
        with self.lock:
            offset = self.offset_us
        return 0 if offset is None else int(time.monotonic() * 1e6 + offset)

    def real_time_factor(self):
        with self.lock:
            if self.first is None or self.last[0] <= self.first[0]:
                return None
            return (self.last[1] - self.first[1]) / 1e6 / (self.last[0] - self.first[0])


def listen(address, port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((address, port))
    server.listen(1)
    return server


def session_settings(flight, out):
    from regain.filter.session import SessionSettings
    native = config.filter_settings()['native']
    cal = flight['calibration']
    environment = dict(GEOVINS_PACKET_TRACE='1', GEOVINS_REGAIN_INFLATION='1' if flight['inflation'] else '0')
    return SessionSettings(
        binary=paths.binary('native_geovins'), max_depth=cal['fi_max_dist'], max_track=native['max_track'],
        pixel_sigma=native['pixel_sigma_per_1024_px'] * cal['width'] / 1024, landmark_cap=native['landmark_cap'],
        min_observations=native['min_observations'], slam_cap=native['slam_cap'], slam_delay_s=native['slam_delay_s'],
        slam_in_update=native['slam_in_update'], msckf_min_obs=native['msckf_min_obs'], msckf_cap=native['msckf_cap'],
        input_log=bool(flight['link'].get('native_input_log', True)), environment=environment)


def matcher_settings(flight, out, device):
    from regain.matching import models
    settings = config.filter_settings()['matcher']['reprojection']
    model_settings = models.load_settings()
    library = paths.build() / 'lib' / 'deform_conv2d_cuda.so'   # ALIKED's CUDA kernel on the board (scripts/board/build.sh)
    if 'deform_conv_cuda_library' not in model_settings and library.is_file():
        model_settings['deform_conv_cuda_library'] = str(library)
    return dict(surface=str(paths.config_path(flight['surface'])), calibration=flight['calibration'],
                flight_height_m=float(flight['flight_height_m']), device=device, out=str(out),
                reprojection=bool(flight['reprojection']), tiles=str(paths.data_path(flight['tiles'])),
                search_radius_m=float(settings['search_radius_m']),
                ground_thresholds_m=[settings['pnp_ransac_ground_m'], settings['pnp_median_ground_m']],
                tracking_matcher=flight.get('tracking_matcher', 'superpoint'),
                models=model_settings, warm_up=True, empty_cache=True)


def start_matcher(settings, timeout_s):
    from geovins import matcher
    context = mp.get_context('spawn')
    parent, child = context.Pipe()
    process = context.Process(target=matcher.serve, args=(child, settings), name='geovins-matcher', daemon=True)
    process.start()
    if not parent.poll(timeout_s):
        process.terminate()
        raise RuntimeError('matcher process was not ready within {:.0f} s'.format(timeout_s))
    status, _, info = parent.recv()
    if status != 'ready':
        process.join(5)
        raise RuntimeError('matcher process failed:\n' + str(info))
    return process, parent, info


def run(flight, out, device):
    from regain.filter.estimator import JointOptions
    from geovins.estimator import GeovinsEstimator
    from geovins.host import GeovinsHost
    from geovins.matcher import MatcherClient
    settings = flight['link']
    started = time.monotonic()
    process, conn, info = start_matcher(matcher_settings(flight, out, device), 300.)
    info['ready_wall_s'] = time.monotonic() - started
    client = MatcherClient(conn, settings['matcher_timeout_s'])
    session = session_settings(flight, out)
    if not os.access(str(session.binary), os.X_OK) or not os.access(str(paths.binary('joint_init')), os.X_OK):
        raise FileNotFoundError('native_geovins or joint_init is not built in ' + str(paths.build() / 'bin'))
    joint = JointOptions.from_dict(config.filter_settings()['joint_init'])
    cal = flight['calibration']
    core = GeovinsEstimator(out / 'filter', cal, flight['launch_position_map_m'], float(flight['launch_yaw_enu_rad']),
                            session, joint)
    core.map_origin_altitude_m = flight.get('map_origin_altitude_m')
    clock = SimClock()
    send_lock = threading.Lock()
    control = image = None

    def send_ev(ev):
        with send_lock:
            link.send_json(control, b'V', dict(ev=ev, board_now_us=clock()))

    host = GeovinsHost(core, client, out, clock, settings['stop_phases'], int(settings['output_max_age_ms']) * 1000,
                       float(settings.get('variance_floor', 1e-4)), send=send_ev)
    servers = [listen(settings['listen_address'], int(settings['control_port'])),
               listen(settings['listen_address'], int(settings['image_port']))]
    print('READY control={} image={}'.format(settings['control_port'], settings['image_port']), flush=True)
    try:
        for server in servers:
            server.settimeout(float(settings['accept_timeout_s']))
        control, peer = servers[0].accept()
        control.settimeout(None)
        control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        image, _ = servers[1].accept()
        image.settimeout(None)
        image.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    finally:
        for server in servers:
            server.close()
    kind, payload = link.recv(control)
    desktop = json.loads(payload.decode()) if kind == b'C' else {}
    problems = [] if kind == b'C' else ['configuration message expected']
    if desktop.get('flight_id') != flight['flight_id']:
        problems.append('desktop names another flight')
    (out / 'desktop_configuration.json').write_text(json.dumps(dict(desktop, peer=list(peer), problems=problems),
                                                               indent=2) + '\n')
    if problems:
        link.send_json(control, b'X', dict(error='configuration mismatch', problems=problems))
        raise RuntimeError('; '.join(problems))
    link.send_json(control, b'R', dict(matcher=info, configuration=flight['configuration'],
                                       native=str(session.binary), image_codec=link.IMAGE_CODEC))

    done = threading.Event()
    events = deque()
    errors = []
    counts = dict(imu=0, image_received=0, image_replaced=0, image_taken=0)
    slot = [None]
    slot_lock = threading.Lock()

    def control_reader():
        try:
            while True:
                kind, payload = link.recv(control)
                if kind == b'I':
                    values = link.IMU.unpack(payload)
                    clock.sync(values[0])
                    host.on_imu([values[1] / 1e6] + list(values[2:]))
                    counts['imu'] += 1
                elif kind in (b'P', b'S'):
                    events.append((kind, payload.decode()))
                elif kind == b'E':
                    break
        except Exception as exc:   # a closed connection ends the flight
            errors.append('control: ' + repr(exc))
        finally:
            done.set()

    def image_reader():
        import cv2
        import numpy as np
        try:
            while not done.is_set():
                capture_us, sent_us, jpeg, _ = link.receive_frame(image)
                bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != (cal['height'], cal['width']):
                    raise ValueError('undecodable or wrongly sized camera frame')
                with slot_lock:
                    if slot[0] is not None:
                        counts['image_replaced'] += 1
                    slot[0] = (capture_us, clock(), bgr)
                counts['image_received'] += 1
        except Exception as exc:
            if not done.wait(1.):   # the desktop closes the image connection right after the end message
                errors.append('image: ' + repr(exc))

    sent = dict(status=None, time=0., failure=False)

    def report():
        core_state = core.state
        status = (int(core_state['stamp_us']) if core_state is not None else 0, bool(core.geographic_initialized),
                  int(core.reset_counter), host.future is not None, bool(host.failed), host.error,
                  core.errors[-1] if core.errors else None, list(core.last_sent) if core.last_sent else None,
                  bool(core.stopped))
        now = time.monotonic()
        if status != sent['status'] or now - sent['time'] >= .1:
            names = ('stamp_us', 'geographic_initialized', 'reset_counter', 'matcher_busy', 'failed', 'error',
                     'joint_error', 'last_sent', 'stopped')
            with send_lock:
                link.send_json(control, b'Q', dict(zip(names, status), board_now_us=clock(),
                                                   init_attempts=core.init_attempts))
            sent.update(status=status, time=now)
        if host.failed and not sent['failure']:
            with send_lock:
                link.send_json(control, b'X', dict(error=host.error))
            sent['failure'] = True

    threads = [threading.Thread(target=control_reader, name='control_reader', daemon=True),
               threading.Thread(target=image_reader, name='image_reader', daemon=True)]
    wall0 = time.monotonic()
    for thread in threads:
        thread.start()
    try:
        while not done.is_set():
            host.idle()
            while events:
                kind, text = events.popleft()
                (host.on_mission_event if kind == b'P' else host.on_seed)(text)
            with slot_lock:
                frame, slot[0] = slot[0], None
            if frame is not None:
                counts['image_taken'] += 1
                host.on_image(frame)
            report()
            if frame is None:
                host.intake.wait(0.002)
    except Exception as exc:
        errors.append('host loop: ' + repr(exc))
        try:
            with send_lock:
                link.send_json(control, b'X', dict(error=repr(exc)))
        except OSError:
            pass
    done.set()
    host.finish(float(settings['matcher_timeout_s']))
    summary = dict(flight_id=flight['flight_id'], configuration=flight['configuration'], route_id=flight['route_id'],
                   device=device, wall_s=time.monotonic() - wall0, matcher=info, link=counts,
                   real_time_factor=clock.real_time_factor(), max_output_age_ms=settings['output_max_age_ms'],
                   imu=dict(host.intake.stats(), fed_to_filter=host.fed), host=host.counts,
                   initialized_sim_us=host.initialized_us, link_errors=errors, failed=host.failed, error=host.error,
                   reset_counter=core.reset_counter, init_attempts=core.init_attempts, core_errors=list(core.errors),
                   seed_heading_offset_rad=core.seed_yaw_offset,
                   platform=dict(python=sys.version.split()[0], host=os.uname()[1], machine=os.uname()[4]))
    host.close()
    client.close(process)
    for sock in (control, image):
        try:
            sock.close()
        except OSError:
            pass
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if host.failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--flight', type=Path, required=True, help='flight settings written by the desktop relay')
    parser.add_argument('--out', type=Path, required=True, help='output folder (created)')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    flight = json.loads(args.flight.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'flight.json').write_text(json.dumps(flight, indent=2) + '\n')
    return run(flight, args.out.resolve(), args.device)


if __name__ == '__main__':
    sys.exit(main())
