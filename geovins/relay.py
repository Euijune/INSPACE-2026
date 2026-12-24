#!/usr/bin/env python3
"""Route estimator of a closed-loop GeoVINS† flight: the desktop end of the GeoVINS† host on the Jetson Xavier NX.

Started by ``sim/launch/launch_route.py --route-estimator geovins/relay.py`` as ``relay.py RUN_DIR`` (see
``docs/simulation.md``). The flight settings come from the JSON file named by ``GEOVINS_FLIGHT`` (written by
``geovins/fly.py``): configuration, board ssh target and board repository root.

1. From ``RUN_DIR/mission/{flight,environment_resolution}.json`` and ``RUN_DIR/gz_models/camera_profile.json`` it
   writes the board flight file: configuration switches, route, flight height, C270 calibration, map surface, tile
   geometry, launch pose (the EKF2 origin) and the link settings of ``configs/geovins/flight.json``.
   The flight file also carries the mission supervisor's arguments and input files (``RUN_DIR/mission/
   supervisor_arguments.json``): the board runs the mission (``sim/mission/px4_supervisor.py``).
2. It starts ``geovins/board/run_flight.sh`` on the board over ssh, waits for the host's ``READY`` line, connects the
   control and image connections (``drivers/closedloop/link.py``) and writes ``RUN_DIR/estimator_ready.json`` with
   ``mission_supervisor: estimator`` once the board accepted the flight; the launcher then starts no supervisor.
3. The board talks to PX4 over MAVLink only (IMU, TIMESYNC, external vision, mission, parameters). The desktop sends
   only camera frames: the newest Gazebo frame not yet sent, JPEG-encoded with the C270 tables, whenever the image
   connection is free (a stand-in for the C270 on the board). It republishes the board's mission events on
   ``/regain/mission/events`` for the GNSS bridge and the recorders, mirrors the landing deadline
   (``landing_cleanup.json``) and the result (``mission_result.json``) into ``RUN_DIR/mission/``.
4. On SIGINT it ends the link, waits for the board host, copies the board outputs to ``RUN_DIR/board/`` and the
   board's mission records to ``RUN_DIR/mission/``.

Desktop outputs: ``RUN_DIR/geovins/{flight.json, link.json}``, ``RUN_DIR/board/``, ``RUN_DIR/mission/``.
"""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'drivers' / 'closedloop'))

import link  # noqa: E402
from regain import paths  # noqa: E402
from geovins import config  # noqa: E402

SSH_OPTIONS = ('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=10',
               '-o', 'ServerAliveCountMax=3')
READY_MARKER = 'estimator_ready.json'


def ssh(board, command, check=True, timeout=30, **kwargs):
    return subprocess.run(['ssh'] + list(SSH_OPTIONS) + [board, command], check=check, timeout=timeout,
                          universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)


def board_address(board):
    """IP address of the board (resolves an ssh host alias)."""
    output = subprocess.run(['ssh', '-G', board], universal_newlines=True, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL).stdout
    host = next((line.split()[1] for line in output.splitlines() if line.startswith('hostname ')), board.split('@')[-1])
    return socket.gethostbyname(host)


def jpeg_encoder():
    """The C270 MJPEG encoder of the open-loop recorder (quantization tables and chroma of a real C270)."""
    spec = importlib.util.spec_from_file_location('regain_sensor_recorder',
                                                  str(ROOT / 'drivers/openloop/sensor_recorder.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    camera = config.read_json(paths.config_path('regain/c270_camera.json'))
    tables = [camera['jpeg']['luma_table'], camera['jpeg']['chroma_table']]
    subsampling = camera['jpeg']['subsampling']
    expected = (camera['width'], camera['height'])

    def encode(msg):
        return module.encode_jpeg(msg.data, msg.width, msg.height, msg.step, msg.encoding, tables, subsampling,
                                  expected)
    return encode


def flight_settings(run_dir, settings):
    """Board flight file of this flight."""
    mission = config.read_json(run_dir / 'mission/flight.json')
    resolution = config.read_json(run_dir / 'mission/environment_resolution.json')
    camera = config.read_json(run_dir / 'gz_models/camera_profile.json')
    if mission['mode'] != 'closed-loop':
        raise ValueError('GeoVINS† flies closed-loop flights only')
    chosen = config.configuration(settings['configuration'])
    route = config.route_by_id(mission['route_id'])
    filter_settings = config.filter_settings()
    calibration = config.calibration(camera['pinhole'], camera['width'], camera['height'], route['feature_depth_m'],
                                     filter_settings['native']['map_prior_sigma_m'])
    surface = Path(route['surface']).relative_to(paths.configs())
    return dict(flight_id=uuid.uuid4().hex, configuration=chosen['name'], thesis_name=chosen['thesis_name'],
                reprojection=bool(chosen['reprojection']), inflation=bool(chosen['inflation']),
                tracking_matcher=chosen.get('tracking_matcher', 'superpoint'),
                route_key=mission.get('route_key'), route_id=mission['route_id'], region=route['region'],
                flight_height_m=float(mission['altitude_m']), calibration=calibration, surface=str(surface),
                tiles='geovins/tiles/' + mission['route_id'],
                launch_position_map_m=[float(v) for v in resolution['spawn_enu_m']],
                launch_yaw_enu_rad=float(resolution['initial_yaw_enu_rad']),
                link=config.flight_settings()['link'], px4=config.flight_settings()['px4'],
                supervisor=supervisor_settings(run_dir), truth_derived=False)


SUPERVISOR_FILES = ('--route-manifest', '--environment-resolution', '--px4-config', '--profile')


def supervisor_settings(run_dir):
    """The launcher's supervisor arguments and the text of the files they name (sent to the board)."""
    arguments = config.read_json(run_dir / 'mission/supervisor_arguments.json')
    files = {flag: Path(arguments[arguments.index(flag) + 1]).read_text()
             for flag in SUPERVISOR_FILES if flag in arguments}
    return dict(arguments=arguments, files=files)


class Relay(object):
    def __init__(self, run_dir, settings):
        self.run_dir = run_dir
        self.out = run_dir / 'geovins'
        self.out.mkdir()
        self.board = settings.get('board') or paths.board()
        self.board_root = settings.get('board_root') or paths.board_root()
        self.flight = flight_settings(run_dir, settings)
        (self.out / 'flight.json').write_text(json.dumps(self.flight, indent=2) + '\n')
        self.link_settings = self.flight['link']
        self.tag = time.strftime('%Y%m%d-%H%M%S') + '-' + self.flight['configuration'] + '-' + self.flight['flight_id'][:8]
        self.board_out = None   # set by start_board once the board root is resolved
        self.process = None
        self.control = self.image = None
        self.closing = False
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.frame_ready = threading.Condition()
        self.latest = None
        self.counts = dict(image_seen=0, image_sent=0, image_skipped=0, mission_events=0, mission_result=False)
        self.status = dict(stamp_us=0, geographic_initialized=False, reset_counter=0, matcher_busy=False,
                           failed=False, error=None, joint_error=None, stopped=False, mission_state=None)
        self.phase = 'WARMUP'
        self.failed = None
        self.ready = None

    # ---- board process ------------------------------------------------------------------------------
    def start_board(self):
        # The board root may start with '~'; resolve it on the board so that every later path can be quoted.
        root = ssh(self.board, 'cd {} && pwd -P'.format(self.board_root)).stdout.strip().splitlines()[-1]
        self.board_root = root
        self.board_out = '{}/runs/geovins/{}'.format(root, self.tag)
        remote_flight = self.board_out + '/flight_settings.json'
        ssh(self.board, 'mkdir -p {}'.format(shlex.quote(self.board_out)))
        subprocess.run(['ssh'] + list(SSH_OPTIONS) + [self.board, 'cat > ' + shlex.quote(remote_flight)],
                       input=json.dumps(self.flight, indent=2).encode(), check=True, timeout=30)
        command = 'cd {} && geovins/board/run_flight.sh {} {} {}'.format(
            shlex.quote(self.board_root), shlex.quote(remote_flight), shlex.quote(self.board_out),
            int(self.link_settings['board_wall_limit_s']))
        self.board_log = (self.out / 'board_launch.log').open('x')
        self.process = subprocess.Popen(['ssh'] + list(SSH_OPTIONS) + [self.board, command], stdin=subprocess.DEVNULL,
                                        stdout=self.board_log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + float(self.link_settings['board_ready_timeout_s'])
        log = shlex.quote(self.board_out + '/flight.log')
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError('board flight exited before it was ready; see ' + str(self.out))
            if ssh(self.board, 'grep -q "^READY control=" {}'.format(log), check=False).returncode == 0:
                return
            time.sleep(1)
        raise TimeoutError('board host was not ready within {} s'.format(self.link_settings['board_ready_timeout_s']))

    def connect(self):
        address = board_address(self.board)
        sockets = []
        for port in (self.link_settings['control_port'], self.link_settings['image_port']):
            sock = socket.create_connection((address, int(port)), timeout=10)
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sockets.append(sock)
        self.control, self.image = sockets
        self.image.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        link.send_json(self.control, b'C', dict(flight_id=self.flight['flight_id'], route_id=self.flight['route_id'],
                                                configuration=self.flight['configuration']))
        kind, payload = link.recv(self.control)
        message = json.loads(payload.decode())
        if kind != b'R':
            raise RuntimeError('board refused the flight: {}'.format(message))
        self.ready = dict(message, board=self.board, address=address, board_out=self.board_out)

    def finish_board(self):
        """Wait for the board host, then copy its outputs to RUN_DIR/board."""
        result = dict()
        if self.process is not None:
            try:
                self.process.wait(timeout=float(self.link_settings['finish_timeout_s']))
            except subprocess.TimeoutExpired:
                ssh(self.board, "pkill -TERM -f '[b]oard_flight.py --flight {}' || true".format(self.board_out),
                    check=False)
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            result['board_exit'] = self.process.returncode
            self.board_log.close()
        left = ssh(self.board, 'pgrep -af "[b]oard_flight[.]py|[n]ative_geovins|[j]oint_init" || true', check=False)
        result['board_processes_after'] = left.stdout.strip().splitlines()
        if self.board_out is None:
            return result
        book = self.run_dir / 'board'
        book.mkdir(exist_ok=True)
        transfer = subprocess.run(['ssh'] + list(SSH_OPTIONS) + [self.board, 'tar -C {} -cf - .'.format(
            shlex.quote(self.board_out))], stdout=subprocess.PIPE, timeout=300)
        if transfer.returncode == 0:
            subprocess.run(['tar', '-xf', '-', '-C', str(book)], input=transfer.stdout, check=True)
        result['board_outputs_copied'] = transfer.returncode == 0
        board_mission = book / 'run' / 'mission'
        mission = self.run_dir / 'mission'
        if board_mission.is_dir():   # the board supervisor's records, where the desktop supervisor wrote them
            for path in sorted(board_mission.iterdir()):
                target = mission / path.name
                if path.is_file() and not target.exists():
                    shutil.copyfile(str(path), str(target))
        return result

    # ---- desktop -> board ---------------------------------------------------------------------------
    def send(self, kind, payload=b''):
        with self.send_lock:
            link.send(self.control, kind, payload)

    def send_frames(self, encode, now_us):
        try:
            while True:
                with self.frame_ready:
                    while self.latest is None and not self.closing:
                        self.frame_ready.wait(.5)
                    if self.closing:
                        return
                    msg, self.latest = self.latest, None
                capture_us = int(msg.header.stamp.sec) * 1000000 + int(msg.header.stamp.nanosec) // 1000
                started = time.perf_counter()
                jpeg = encode(msg)
                link.send_frame(self.image, jpeg, capture_us, now_us(), time.perf_counter() - started)
                self.counts['image_sent'] += 1
        except Exception as exc:
            if not self.closing:
                self.failed = 'frame sender: ' + repr(exc)

    def end(self):
        self.closing = True
        with self.frame_ready:
            self.frame_ready.notify_all()
        try:
            self.send(b'E')
        except (OSError, AttributeError):
            pass
        for sock in (self.control, self.image):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass


def write_atomic(path, text):
    staged = path.with_name(path.name + '.tmp')
    staged.write_text(text)
    staged.replace(path)


def run_node(relay):
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from regain_sim import topics

    try:   # the relay handles SIGINT itself (end of the flight)
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init(args=[])
    node = Node('geovins_relay', parameter_overrides=[Parameter('use_sim_time', value=True)])

    def now_us():
        return node.get_clock().now().nanoseconds // 1000

    settings = relay.link_settings
    stop_phases = tuple(settings['stop_phases'])
    mission_dir = relay.run_dir / 'mission'
    event_pub = node.create_publisher(String, topics.MISSION_EVENTS, topics.mission_event_qos())
    status_rows = (relay.out / 'board_status.jsonl').open('x', buffering=1)

    def read_board():
        try:
            while True:
                kind, payload = link.recv(relay.control)
                if kind == b'M':
                    text = payload.decode()
                    event = json.loads(text)
                    if event.get('event') == 'state':
                        relay.phase = str(event.get('state'))
                    event_pub.publish(String(data=text))
                    relay.counts['mission_events'] += 1
                    continue
                message = json.loads(payload.decode()) if payload else {}
                if kind == b'Q':
                    with relay.lock:
                        relay.status.update({k: message.get(k) for k in relay.status})
                    status_rows.write(json.dumps(dict(message, desktop_sim_us=now_us()), default=str) + '\n')
                elif kind == b'G':
                    write_atomic(mission_dir / 'landing_cleanup.json', json.dumps(dict(
                        deadline_monotonic_s=time.monotonic() + float(message['remaining_wall_s']),
                        source='board')) + '\n')
                elif kind == b'D':
                    write_atomic(mission_dir / 'mission_result.json', json.dumps(message, indent=2) + '\n')
                    relay.counts['mission_result'] = True
                elif kind == b'X':
                    relay.failed = 'board: ' + json.dumps(message)[:500]
                    node.get_logger().error(relay.failed)
        except Exception as exc:
            if not relay.closing:
                relay.failed = relay.failed or 'board link: ' + repr(exc)

    def on_image(msg):
        if relay.closing or relay.phase in stop_phases:
            return
        relay.counts['image_seen'] += 1
        with relay.frame_ready:
            if relay.latest is not None:
                relay.counts['image_skipped'] += 1
            relay.latest = msg
            relay.frame_ready.notify()

    node.create_subscription(Image, topics.CAMERA_IMAGE, on_image, qos_profile_sensor_data)
    threading.Thread(target=read_board, name='board_reader', daemon=True).start()
    threading.Thread(target=relay.send_frames, args=(jpeg_encoder(), now_us), name='frame_sender', daemon=True).start()
    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.append(True))
    marker = relay.run_dir / READY_MARKER
    staged = relay.run_dir / (READY_MARKER + '.tmp')
    staged.write_text(json.dumps(dict(estimator='geovins', configuration=relay.flight['configuration'],
                                      mission_supervisor='estimator', board=relay.ready,
                                      px4_mavlink=dict(host=relay.ready['address'],
                                                       remote_port=relay.flight['px4']['board_port'],
                                                       local_port=relay.flight['px4']['desktop_port'],
                                                       imu_rate_hz=relay.flight['px4']['imu_rate_hz'])),
                                 indent=2) + '\n')
    staged.replace(marker)
    try:
        while not stopping and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        relay.end()
        status_rows.close()
        node.destroy_node()
        rclpy.shutdown()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    source = os.environ.get('GEOVINS_FLIGHT')
    settings = config.read_json(source) if source else dict(configuration=os.environ.get('GEOVINS_CONFIGURATION',
                                                                                         'reprojection_regain'))
    relay = Relay(run_dir, settings)
    result = dict(configuration=relay.flight['configuration'], board=relay.board)
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # until the node is spinning
    try:
        relay.start_board()
        relay.connect()
        run_node(relay)
    except BaseException as error:
        result['error'] = repr(error)
        relay.end()
        raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        result.update(counts=relay.counts, failed=relay.failed, board_out=relay.board_out)
        try:
            result.update(relay.finish_board())
        finally:
            (relay.out / 'link.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
