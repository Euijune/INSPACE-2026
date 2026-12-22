#!/usr/bin/env python3
"""Desktop relay of a closed-loop flight: the route estimator that runs REGAIN on the Jetson Xavier NX.

Started by ``sim/launch/launch_route.py`` as ``relay.py RUN_DIR`` (``--route-estimator``) in a shell that
sourced ``sim/launch/env.sh``. Options not given on the command line come from environment variables, so
the launcher's ``EXE RUN_DIR`` call needs no extra arguments.

1. Builds the board flight settings from the run folder (``mission/flight.json``,
   ``mission/environment_resolution.json``, ``gz_models/camera_profile.json``) and
   ``configs/regain/c270_camera.json``: route, method, flight height, camera calibration and the launch
   point (the EKF2 origin, also the origin of the external-vision position).
2. Uploads them and starts ``drivers/closedloop/board/run_host.sh`` on the board over ssh; once the board
   prints ``READY`` (matchers loaded), connects the control and image links and writes the readiness marker.
3. Forwards every IMU sample with the desktop simulation clock, the mission events and the known start,
   and sends the newest camera frame as a C270-style JPEG whenever the image link is free.
4. Publishes every external-vision output of the board on ``/fmu/in/vehicle_visual_odometry`` and a health
   message on ``/regain/estimator/health`` (after each output and at 10 Hz). Outputs stop at the landing
   handover.
5. On SIGINT: ends the flight on the board, waits for the board host, copies its outputs to
   ``RUN_DIR/estimator/board/`` and checks that no board process of the flight is left.

Outputs in ``RUN_DIR/estimator/``: ``board_flight.json`` (settings sent to the board), ``board_host.log``
(board stdout/stderr), ``ev.csv`` (every board output with its simulation times), ``camera.csv`` (frames sent),
``board/`` (the board host's outputs), ``relay_summary.json``.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shlex
import signal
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

HOLD_PHASE = 'ROUTE_AUX_WARMUP'


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, exclusive=True):
    path = Path(path)
    staged = path.with_name(path.name + '.staged')
    staged.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    if exclusive and path.exists():
        raise FileExistsError(path)
    staged.replace(path)


# ---- board access --------------------------------------------------------------------------------------
class Board(object):
    """ssh access to the board (``REGAIN_BOARD``, ``REGAIN_BOARD_SSH_OPTIONS``, ``REGAIN_BOARD_ROOT``)."""

    def __init__(self, target, options, root):
        self.target = target
        self.options = shlex.split(options or '')
        self.root = root

    def ssh(self, *extra):
        return (['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=10',
                 '-o', 'ServerAliveCountMax=3'] + self.options + list(extra) + [self.target])

    def address(self):
        """Network address of the board for the TCP links (ssh aliases resolved with ``ssh -G``)."""
        result = subprocess.run(['ssh', '-G'] + self.options + [self.target], stdout=subprocess.PIPE,
                                universal_newlines=True, check=True, timeout=10)
        for line in result.stdout.splitlines():
            key, _, value = line.partition(' ')
            if key == 'hostname':
                return value.strip()
        return self.target.rpartition('@')[2]

    def shell(self, command):
        """Command line run on the board inside the repository copy with the board environment."""
        return 'cd {} && source scripts/board/env.sh && {}'.format(self.root, command)

    def run(self, command, data=None, timeout=60, check=True):
        return subprocess.run(self.ssh() + [self.shell(command)], input=data, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout, check=check)


# ---- camera ------------------------------------------------------------------------------------------------
class JpegEncoder(object):
    """C270 MJPEG quantization tables and chroma subsampling (``configs/regain/c270_camera.json``)."""

    def __init__(self, camera):
        jpeg = camera['jpeg']
        self.tables = [jpeg['luma_table'], jpeg['chroma_table']]
        self.subsampling = int(jpeg['subsampling'])
        self.size = (int(camera['width']), int(camera['height']))

    def __call__(self, msg):
        import numpy as np
        from PIL import Image
        if (msg.width, msg.height) != self.size or msg.encoding not in ('rgb8', 'bgr8'):
            raise ValueError('unexpected camera image {}x{} {}'.format(msg.width, msg.height, msg.encoding))
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        rgb = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            rgb = rgb[:, :, ::-1]
        output = io.BytesIO()
        Image.fromarray(rgb).save(output, format='JPEG', qtables=self.tables, subsampling=self.subsampling,
                                  optimize=False)
        return output.getvalue()


def flight_settings(run_dir, method, tag, link_settings):
    """Everything the board host needs about this flight."""
    from regain.recording import recording_calibration
    mission = Path(run_dir) / 'mission'
    flight = read_json(mission / 'flight.json')
    environment = read_json(mission / 'environment_resolution.json')
    profile = read_json(Path(run_dir) / 'gz_models' / 'camera_profile.json')
    camera = read_json(paths.configs() / 'regain' / 'c270_camera.json')
    filter_settings = read_json(paths.configs() / 'regain' / 'filter.json')
    route = next((config.route_settings(name) for name, entry in config.load_routes()['routes'].items()
                  if entry['route_id'] == flight['route_id']), None)
    if route is None:
        raise ValueError('no REGAIN route for ' + flight['route_id'])
    pinhole = profile['pinhole']
    width, height = int(profile['width']), int(profile['height'])
    info = dict(k=[pinhole['fx'], 0., pinhole['cx'], 0., pinhole['fy'], pinhole['cy'], 0., 0., 1.], width=width,
                height=height, d=[0.] * 5)
    calibration = dict(recording_calibration(info, camera), fi_max_dist=float(route['feature_depth_m']),
                       map_prior_sigma_m=filter_settings['map_prior_sigma_m'])
    return dict(tag=tag, method=method, operator=config.method_operator(method), route_key=flight.get('route_key'),
                route_id=flight['route_id'], regain_route=route['name'], flight_height_m=float(flight['altitude_m']),
                calibration=calibration, launch_position_map_m=list(environment['spawn_enu_m']),
                map_origin_altitude_m=float(environment['origin'][2]),
                launch_yaw_enu_rad=float(environment['initial_yaw_enu_rad']), image_codec=link.IMAGE_CODEC,
                link=link_settings, mode=flight['mode'], truth_derived=False)


# ---- relay --------------------------------------------------------------------------------------------------
class Relay(object):
    def __init__(self, args):
        self.args = args
        self.run_dir = args.run_dir.resolve()
        self.out = self.run_dir / 'estimator'
        self.out.mkdir(exist_ok=False)
        settings = read_json(args.config)
        self.settings = settings['link']
        self.method = args.method or settings['method']
        flight = read_json(self.run_dir / 'mission' / 'flight.json')
        if flight['mode'] != 'closed-loop':
            raise ValueError('the relay runs closed-loop flights only')
        stamp = time.strftime('%Y%m%d-%H%M%S')
        self.tag = '{}-{}-{}'.format(stamp, flight.get('route_key') or flight['route_id'], self.method)
        self.board = Board(args.board, args.board_ssh_options, args.board_root)
        self.board_run = 'closedloop/' + self.tag
        self.flight = flight_settings(self.run_dir, self.method, self.tag, self.settings)
        write_json(self.out / 'board_flight.json', self.flight)
        self.camera = read_json(paths.configs() / 'regain' / 'c270_camera.json')
        self.encoder = JpegEncoder(self.camera)
        self.stop_phases = tuple(self.settings['stop_phases'])
        self.health_max_age_us = int(round(self.settings['health_max_age_ms'] * 1000))
        self.stopping = threading.Event()
        self.failed = None
        self.phase = None
        self.board_status = {}
        self.board_initialized = False
        self.last_ev_stamp = 0
        self.reset_counter = 0
        self.counts = dict(imu=0, image_seen=0, image_sent=0, image_skipped=0, ev_received=0, ev_published=0,
                           ev_not_published=0, health=0)
        self.latest = None
        self.frame_ready = threading.Condition()
        self.send_lock = threading.Lock()
        self.process = None
        self.control = self.image = None
        self.node = None
        self.ev_latency_us = []
        self.started = time.monotonic()

    # ---- board start ------------------------------------------------------------------------------------
    def start_board(self):
        folder = '"$REGAIN_RUNS"/' + self.board_run
        self.board.run('mkdir -p {0} && cat > {0}/flight.json'.format(folder),
                       data=json.dumps(self.flight, indent=2).encode(), timeout=30)
        command = 'exec drivers/closedloop/board/run_host.sh {} {} {} {}'.format(
            shlex.quote(self.board_run), int(self.settings['board_wall_limit_s']),
            int(self.settings['board_lock_wait_s']), shlex.quote(self.args.device))
        self.log = (self.out / 'board_host.log').open('x', buffering=1)
        self.process = subprocess.Popen(self.board.ssh() + [self.board.shell(command)], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                                        bufsize=1, start_new_session=True)
        ready = threading.Event()

        def read_board_output():
            for line in self.process.stdout:
                self.log.write(line)
                if line.startswith('READY '):
                    ready.set()

        threading.Thread(target=read_board_output, name='board-output', daemon=True).start()
        deadline = time.monotonic() + float(self.settings['board_ready_timeout_s'])
        while not ready.wait(0.2):
            if self.process.poll() is not None:
                raise RuntimeError('board host exited before it was ready (status {}); see {}'.format(
                    self.process.returncode, self.out / 'board_host.log'))
            if time.monotonic() > deadline or self.stopping.is_set():
                raise TimeoutError('board host was not ready in time')
        address = self.board.address()
        self.control = socket.create_connection((address, int(self.settings['control_port'])), timeout=10)
        self.control.settimeout(None)
        self.control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.image = socket.create_connection((address, int(self.settings['image_port'])), timeout=10)
        self.image.settimeout(None)
        self.image.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        self.send(b'C', dict(tag=self.tag, image_codec=link.IMAGE_CODEC, method=self.method,
                             route_id=self.flight['route_id']))
        kind, payload = link.recv(self.control)
        answer = json.loads(payload.decode())
        if kind != b'R':
            raise RuntimeError('board refused the flight: {}'.format(answer))
        write_json(self.out / 'board_ready.json', dict(board=self.board.target, address=address, tag=self.tag,
                                                       ready=answer, ready_wall_s=time.monotonic() - self.started))

    def send(self, kind, value=None, raw=None):
        with self.send_lock:
            if raw is not None:
                link.send(self.control, kind, raw)
            else:
                link.send_json(self.control, kind, value)

    # ---- ROS side -----------------------------------------------------------------------------------------------
    def start_node(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from px4_msgs.msg import VehicleOdometry
        from sensor_msgs.msg import CameraInfo, Image, Imu
        from std_msgs.msg import String
        from regain_sim.topics import (CAMERA_IMAGE, CAMERA_INFO, ESTIMATOR_HEALTH, IMU, KNOWN_START,
                                       MISSION_EVENTS, PX4_VISUAL_ODOMETRY, known_start_qos, mission_event_qos)
        self.VehicleOdometry, self.String = VehicleOdometry, String
        node = Node('regain_closedloop_relay', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.node = node
        self.ev_publisher = node.create_publisher(VehicleOdometry, PX4_VISUAL_ODOMETRY, 10)
        self.health_publisher = node.create_publisher(String, ESTIMATOR_HEALTH, 10)
        camera_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(Image, CAMERA_IMAGE, self.on_image, camera_qos)
        node.create_subscription(CameraInfo, CAMERA_INFO, self.on_camera_info, camera_qos)
        node.create_subscription(Imu, IMU, self.on_imu, qos_profile_sensor_data)
        node.create_subscription(String, MISSION_EVENTS, self.on_mission_event, mission_event_qos())
        node.create_subscription(String, KNOWN_START, self.on_known_start, known_start_qos())
        node.create_timer(0.1, self.health)
        self.known_start_sent = False
        self.camera_checked = False
        return node

    def now_us(self):
        return self.node.get_clock().now().nanoseconds // 1000

    def fail(self, reason):
        if self.failed is None:
            self.failed = str(reason)
            print('relay failure: ' + self.failed, file=sys.stderr, flush=True)
            if self.node is not None:
                self.health()

    def on_imu(self, msg):
        if self.failed is not None or self.stopping.is_set():
            return
        stamp = msg.header.stamp
        w, a = msg.angular_velocity, msg.linear_acceleration
        try:
            self.send(b'I', raw=link.IMU.pack(self.now_us(), int(stamp.sec) * 1000000 + int(stamp.nanosec) // 1000,
                                              w.x, w.y, w.z, a.x, a.y, a.z))
            self.counts['imu'] += 1
        except OSError as error:
            self.fail('control link: ' + repr(error))

    def on_camera_info(self, msg):
        if self.camera_checked:
            return
        self.camera_checked = True
        cal = self.flight['calibration']
        expected = [cal['fx'], cal['fy'], cal['cx'], cal['cy']]
        actual = [msg.k[0], msg.k[4], msg.k[2], msg.k[5]]
        if ([msg.width, msg.height] != [cal['width'], cal['height']]
                or max(abs(x - y) for x, y in zip(actual, expected)) > 1e-5):
            self.fail('CameraInfo {} {}x{} differs from the calibration sent to the board'.format(
                actual, msg.width, msg.height))

    def on_image(self, msg):
        if self.failed is not None or self.stopping.is_set() or self.phase in self.stop_phases:
            return
        self.counts['image_seen'] += 1
        with self.frame_ready:
            if self.latest is not None:
                self.counts['image_skipped'] += 1
            self.latest = msg
            self.frame_ready.notify()

    def send_frames(self):
        """The newest frame not sent yet, one at a time (keep-last-1 across the link)."""
        stream = (self.out / 'camera.csv').open('x', buffering=1, newline='')
        writer = csv.writer(stream)
        writer.writerow(('capture_us', 'send_sim_us', 'jpeg_bytes', 'encode_s', 'send_s'))
        try:
            while not self.stopping.is_set():
                with self.frame_ready:
                    while self.latest is None and not self.stopping.is_set():
                        self.frame_ready.wait(0.5)
                    if self.stopping.is_set():
                        return
                    msg, self.latest = self.latest, None
                capture_us = int(msg.header.stamp.sec) * 1000000 + int(msg.header.stamp.nanosec) // 1000
                started = time.perf_counter()
                jpeg = self.encoder(msg)
                encoded = time.perf_counter()
                sent_us = self.now_us()
                link.send_frame(self.image, jpeg, capture_us, sent_us, encoded - started)
                self.counts['image_sent'] += 1
                writer.writerow((capture_us, sent_us, len(jpeg), round(encoded - started, 5),
                                 round(time.perf_counter() - encoded, 5)))
        except Exception as error:
            if not self.stopping.is_set():
                self.fail('image link: ' + repr(error))
        finally:
            stream.close()

    def on_known_start(self, msg):
        if self.known_start_sent:
            return
        self.known_start_sent = True
        try:
            self.send(b'S', raw=msg.data.encode())
        except OSError as error:
            self.fail('control link: ' + repr(error))

    def on_mission_event(self, msg):
        try:
            event = json.loads(msg.data)
        except ValueError:
            return
        if event.get('event') == 'state':
            self.phase = event.get('state')
        try:
            self.send(b'P', raw=msg.data.encode())
        except OSError as error:
            if self.phase not in self.stop_phases:
                self.fail('control link: ' + repr(error))

    # ---- board -> desktop -------------------------------------------------------------------------------------
    def read_board(self):
        stream = (self.out / 'ev.csv').open('x', buffering=1, newline='')
        writer = csv.writer(stream)
        writer.writerow(('timestamp_sample_us', 'board_now_us', 'desktop_receive_us', 'published', 'reason',
                         'reset_counter', 'north_m', 'east_m', 'down_m', 'position_variance_max_m2'))
        try:
            while True:
                kind, payload = link.recv(self.control)
                message = json.loads(payload.decode())
                if kind == b'V':
                    self.on_ev(message, writer)
                elif kind == b'Q':
                    self.board_status = message
                    self.board_initialized = bool(message.get('geographic_initialized'))
                    if message.get('failed') and self.failed is None:
                        self.fail('board host failed: {}'.format(message.get('error')))
                elif kind == b'X':
                    self.board_status = dict(self.board_status, failure=message)
                    if self.phase not in self.stop_phases:
                        self.fail('board: {}'.format(json.dumps(message)[:2000]))
        except Exception as error:
            if not self.stopping.is_set() and self.phase not in self.stop_phases:
                self.fail('control link: ' + repr(error))
        finally:
            stream.close()

    def on_ev(self, message, writer):
        now = self.now_us()
        ev = message['ev']
        stamp = int(ev['timestamp_sample'])
        self.counts['ev_received'] += 1
        reason = ''
        if self.failed is not None:
            reason = 'failed'
        elif self.phase in self.stop_phases:
            reason = 'stopped'
        elif stamp <= self.last_ev_stamp:
            reason = 'not_newer'
        if not reason:
            msg = self.VehicleOdometry()
            msg.timestamp = now
            msg.timestamp_sample = stamp
            msg.pose_frame = self.VehicleOdometry.POSE_FRAME_NED
            msg.velocity_frame = self.VehicleOdometry.VELOCITY_FRAME_NED
            msg.position = [float(v) for v in ev['position']]
            msg.q = [float(v) for v in ev['q']]
            msg.velocity = [float(v) for v in ev['velocity']]
            msg.angular_velocity = [math.nan] * 3
            msg.position_variance = [float(v) for v in ev['position_variance']]
            msg.orientation_variance = [float(v) for v in ev['orientation_variance']]
            msg.velocity_variance = [float(v) for v in ev['velocity_variance']]
            msg.reset_counter = int(ev['reset_counter'])
            msg.quality = 100
            self.ev_publisher.publish(msg)
            self.last_ev_stamp = stamp
            self.reset_counter = int(ev['reset_counter'])
            self.board_initialized = True
            self.counts['ev_published'] += 1
            self.ev_latency_us.append(now - stamp)
            self.health()
        else:
            self.counts['ev_not_published'] += 1
        position = ev['position']
        writer.writerow((stamp, message.get('board_now_us'), now, int(not reason), reason, ev['reset_counter'],
                         position[0], position[1], position[2], max(ev['position_variance'])))

    def health(self):
        now = self.now_us()
        stamp = self.last_ev_stamp
        age = now - stamp if stamp else -1
        ready = (stamp > 0 and 0 <= age <= self.health_max_age_us and self.failed is None
                 and self.board_initialized and self.phase not in self.stop_phases)
        status = self.board_status
        payload = dict(source='regain_xavier', method=self.method, geographic_initialized=bool(self.board_initialized),
                       ready=bool(ready), accepted=bool(ready), timestamp_sample_us=int(stamp), receipt_sim_us=int(now),
                       state_age_us=int(age), reset_counter=int(self.reset_counter), phase=self.phase,
                       failed=self.failed is not None, error=self.failed, matcher_busy=bool(status.get('matcher_busy')),
                       board_stamp_us=status.get('stamp_us'), joint_error=status.get('joint_error'))
        self.health_publisher.publish(self.String(data=json.dumps(payload)))
        self.counts['health'] += 1

    # ---- lifecycle ----------------------------------------------------------------------------------------------
    def ready_marker(self):
        marker = Path(os.environ.get('REGAIN_ESTIMATOR_READY') or self.run_dir / 'estimator_ready.json')
        write_json(marker, dict(estimator='regain_closedloop_relay', tag=self.tag, method=self.method,
                                board=self.board.target, ready_unix_s=time.time()), exclusive=False)

    def finish(self):
        """End the flight on the board, collect its outputs and check for leftover board processes."""
        self.stopping.set()
        with self.frame_ready:
            self.frame_ready.notify_all()
        report = dict(tag=self.tag, board_run=self.board_run)
        if self.control is not None:
            try:
                self.send(b'E')
            except OSError:
                pass
        if self.process is not None:
            try:
                self.process.wait(timeout=float(self.settings['finish_timeout_s']))
            except subprocess.TimeoutExpired:
                report['board_host_killed'] = True
                self.board.run('pkill -TERM -f {} || true'.format(shlex.quote('runs/closedloop/' + self.tag)),
                               timeout=20, check=False)
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            report['board_exit_status'] = self.process.returncode
        for sock in (self.control, self.image):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        if self.process is not None:
            target = self.out / 'board'
            target.mkdir(exist_ok=True)
            archive = subprocess.run(self.board.ssh() + [self.board.shell(
                'tar -C "$REGAIN_RUNS"/{} -cf - .'.format(shlex.quote(self.board_run)))],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=40)
            if archive.returncode == 0:
                subprocess.run(['tar', '-xf', '-', '-C', str(target)], input=archive.stdout, check=True)
                report['board_outputs'] = str(target)
            else:
                report['board_outputs_error'] = archive.stderr.decode(errors='replace')[-500:]
            leftover = self.board.run(
                'pgrep -af "[d]rivers/closedloop/board/host.py|[n]ative_regain|[j]oint_init" || true',
                timeout=20, check=False)
            report['board_processes_after'] = leftover.stdout.decode(errors='replace').strip().splitlines()
        return report

    def summary(self, report):
        import numpy as np
        latency = np.asarray(self.ev_latency_us, float) / 1e3
        board = {}
        path = self.out / 'board' / 'host' / 'summary.json'
        if path.is_file():
            board = read_json(path)
        report.update(method=self.method, failed=self.failed, counts=self.counts, phase=self.phase,
                      end_to_end_latency_ms=(dict(median=float(np.median(latency)),
                                                  p95=float(np.percentile(latency, 95)),
                                                  max=float(latency.max())) if len(latency) else None),
                      board_initialization=board.get('initialization'), board_outcomes=board.get('outcomes'),
                      board_failed=board.get('failed'), wall_s=time.monotonic() - self.started)
        write_json(self.out / 'relay_summary.json', report, exclusive=False)
        return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path, help='flight run folder created by the simulator launcher')
    parser.add_argument('--method', default=os.environ.get('REGAIN_CLOSEDLOOP_METHOD'),
                        help='comparison method ({}; default $REGAIN_CLOSEDLOOP_METHOD or the config)'.format(
                            ', '.join(config.METHODS)))
    parser.add_argument('--config', type=Path,
                        default=Path(os.environ.get('REGAIN_CLOSEDLOOP_CONFIG')
                                     or paths.configs() / 'closedloop' / 'flight.json'),
                        help='closed-loop settings (default $REGAIN_CLOSEDLOOP_CONFIG or configs/closedloop/flight.json)')
    parser.add_argument('--board', default=paths.board(), help='ssh target of the board (default $REGAIN_BOARD)')
    parser.add_argument('--board-ssh-options', default=os.environ.get('REGAIN_BOARD_SSH_OPTIONS', ''),
                        help='extra ssh options (default $REGAIN_BOARD_SSH_OPTIONS)')
    parser.add_argument('--board-root', default=paths.board_root(),
                        help='repository copy on the board (default $REGAIN_BOARD_ROOT or ~/REGAIN)')
    parser.add_argument('--device', default=os.environ.get('REGAIN_BOARD_DEVICE', 'cuda'),
                        help='torch device of the board matchers')
    args = parser.parse_args(argv)
    if args.method is not None:
        config.method_operator(args.method)
    return args


def main(argv=None):
    args = parse_args(argv)
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    relay = Relay(args)

    def interrupt(signum, frame):
        relay.stopping.set()

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    status = 0
    report = {}
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        relay.start_board()
        node = relay.start_node()
        threading.Thread(target=relay.read_board, name='board-reader', daemon=True).start()
        threading.Thread(target=relay.send_frames, name='frame-sender', daemon=True).start()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        relay.ready_marker()
        while not relay.stopping.is_set():
            executor.spin_once(timeout_sec=0.1)
    except Exception as error:
        status = 1
        relay.fail(repr(error))
    finally:
        try:
            report = relay.finish()
        except Exception as error:
            report = dict(finish_error=repr(error))
            status = 1
        report = relay.summary(report)
        if relay.node is not None:
            relay.node.destroy_node()
        rclpy.try_shutdown()
    print(json.dumps(dict(tag=relay.tag, failed=report.get('failed'), latency=report.get('end_to_end_latency_ms'),
                          board_outcomes=report.get('board_outcomes')), default=str), flush=True)
    return status


if __name__ == '__main__':
    sys.exit(main())
