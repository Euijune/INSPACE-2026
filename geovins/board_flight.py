#!/usr/bin/env python3
"""Board side of a closed-loop GeoVINS† flight on the Jetson Xavier NX: estimator host and mission supervisor in one
process that owns the board's one MAVLink link to PX4 (UDP to PX4 SITL now, TELEM2 on the flight controller later).

Started by ``geovins/board/run_flight.sh`` (which the desktop relay calls over ssh) as::

    board_flight.py --flight FLIGHT.json --out DIR [--device cuda]

``FLIGHT.json`` is written by the desktop relay: configuration (reprojection, inflation), route, flight height,
C270 calibration, launch pose (the EKF2 origin), the link settings of ``configs/geovins/flight.json`` and the mission
supervisor's arguments and input files.

1. The matcher process (``geovins.matcher.serve``) loads the map, SuperPoint + LightGlue and the patch matcher.
2. The PX4 link listens on UDP ``px4.board_port`` for PX4's External Vision instance. HIGHRES_IMU (250 Hz, body FRD,
   EKF2 biases removed) becomes the estimator IMU in body FLU (``regain.px4_mavlink.imu_flu``); TIMESYNC requests are
   answered and sent; every external-vision output goes to PX4 as ODOMETRY, stamped with its capture time in the
   board clock; the mission supervisor (``sim/mission/px4_supervisor.py``) reads the rest of PX4's messages and
   sends the mission, commands and parameters on the same link.
3. The host listens on the control and image ports, prints ``READY control=<port> image=<port>`` and accepts the
   desktop, whose configuration message must name the same flight (wire format: ``geovins/link.py``).
   The desktop sends only camera frames (a stand-in for the C270); the board sends back the mission events (``M``),
   the landing deadline after an abort (``G``), the mission result (``D``) and its status (``Q``).
4. Threads: the PX4 reader, the image reader (keeps the newest JPEG and does not decode it) and the control reader.
   The main thread feeds PX4 messages to the supervisor, ticks it every 50 ms, drains the IMU into the filter, decodes
   the newest frame (grayscale unless ``link.decode_grayscale`` is false), processes it once the IMU covers it and sends
   external vision until the waypoints end or a GNSS fallback.

Clock: PX4's time (HIGHRES_IMU ``time_usec``), which in SITL lockstep is the simulation time of the camera stamps.
Outputs in ``--out``: the host tables (``geovins.host``), ``filter/``, ``mission/`` (supervisor records),
``mission_inputs/``, ``ev.csv`` (external vision sent to PX4), ``summary.json`` (with the IMU rate and gaps and the
TIMESYNC fit). Python 3.6 compatible.
"""
import argparse
from collections import deque
import json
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

from regain import paths  # noqa: E402
from geovins import config, link  # noqa: E402


class SimClock(object):
    """Board estimate of PX4's clock, the simulation time in SITL lockstep (newest HIGHRES_IMU sample time of the last
    0.1 s, advanced by the board's monotonic clock)."""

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


class SupervisorIO(object):
    """What the mission supervisor needs from the board process: events and the known start go to the host and to the
    desktop, the estimator health and the newest external-vision position come from the host."""

    def __init__(self, host, core, clock, send_desktop, health_age_us):
        self.host, self.core, self.clock = host, core, clock
        self.send_desktop = send_desktop
        self.health_age_us = health_age_us
        self.published = None          # (timestamp_sample_us, north, east) of the newest EV sent to PX4
        self.events = 0

    def publish_event(self, text):
        self.events += 1
        self.host.on_mission_event(text)
        self.send_desktop(b'M', text)

    def publish_progress(self, text):
        pass

    def publish_known_start(self, seed):
        self.host.on_seed(json.dumps(seed, allow_nan=False))

    def health(self):
        state = self.core.state
        stamp = int(state['stamp_us']) if state is not None else 0
        now = self.clock()
        age = now - stamp if stamp else -1
        ready = stamp > 0 and 0 <= age <= self.health_age_us and not self.host.failed
        published = self.published[0] if self.published else None
        return dict(ready=bool(ready), accepted=bool(ready and published == stamp), timestamp_sample_us=stamp,
                    state_age_us=age, geographic_initialized=bool(self.core.geographic_initialized),
                    failed=bool(self.host.failed))

    def latest_ev(self):
        return self.published


def supervisor_options(flight, out):
    """Options of the mission supervisor: the launcher's arguments (``supervisor_arguments.json``) with its input files
    (sent inside the flight file) written to ``out/mission_inputs``."""
    sys.path[:0] = [str(ROOT / 'sim' / 'mission'), str(ROOT / 'sim' / 'ros2_ws' / 'src' / 'regain_sim')]
    import px4_supervisor
    supervisor = flight['supervisor']
    inputs = out / 'mission_inputs'
    inputs.mkdir()
    args = list(supervisor['arguments'][2:])          # drop the interpreter and the desktop script path
    for flag, text in sorted(supervisor['files'].items()):
        path = inputs / Path(args[args.index(flag) + 1]).name
        path.write_text(text)
        args[args.index(flag) + 1] = str(path)
    args[args.index('--output') + 1] = str(out / 'mission' / 'mission_result.json')
    opt, rest = px4_supervisor.parse_arguments(args)
    if rest or opt.mode != 'closed-loop':
        raise ValueError('the board supervisor flies closed-loop flights only: {} {}'.format(opt.mode, rest))
    return px4_supervisor, opt


def run(flight, out, device):
    from regain.filter.estimator import JointOptions
    from regain.px4_mavlink import Px4Link, StreamStats, imu_flu, local_us
    from geovins.estimator import GeovinsEstimator
    from geovins import host as host_module
    from geovins.host import GeovinsHost
    from geovins.matcher import MatcherClient
    settings = flight['link']
    px4_settings = flight['px4']
    decode_gray = bool(settings.get('decode_grayscale', True))
    started = time.monotonic()
    process, conn, info = start_matcher(matcher_settings(flight, out, device), 300.)
    info['ready_wall_s'] = time.monotonic() - started
    client = MatcherClient(conn, settings['matcher_timeout_s'])
    session = session_settings(flight, out)
    if not os.access(str(session.binary), os.X_OK) or not os.access(str(paths.binary('joint_init')), os.X_OK):
        raise FileNotFoundError('native_geovins or joint_init is not built in ' + str(paths.build() / 'bin'))
    joint = JointOptions.from_dict(config.filter_settings()['joint_init'])
    cal = flight['calibration']
    frame_shape = (int(cal['height']), int(cal['width']))
    core = GeovinsEstimator(out / 'filter', cal, flight['launch_position_map_m'], float(flight['launch_yaw_enu_rad']),
                            session, joint)
    clock = SimClock()
    send_lock = threading.Lock()
    control = image = None
    stop_phases = tuple(settings['stop_phases'])
    counts = dict(imu=0, image_received=0, image_replaced=0, image_taken=0, ev_sent=0, ev_dropped_phase=0,
                  ev_dropped_order=0, ev_without_timesync=0, mavlink_rx=0)

    # ---- PX4 link (the board's one MAVLink port) ----
    supervisor_module, sup_opt = supervisor_options(flight, out)
    from regain_sim.mission_transport import NativeMissionTransport
    # One identity on the link: the mission protocol answers the sender's ids (those of the mission transport).
    imu_time = px4_settings.get('imu_time', 'fc')
    # SITL (imu_time 'fc'): the board clock answered in TIMESYNC is its estimate of PX4's (lockstep) clock.
    px4 = Px4Link('udpin:0.0.0.0:{}'.format(int(px4_settings['board_port'])),
                  source_system=NativeMissionTransport.SOURCE_SYSTEM,
                  source_component=NativeMissionTransport.SOURCE_COMPONENT, imu_time=imu_time,
                  clock_us=clock if imu_time == 'fc' else None,
                  imu_bias_tau_s=(float(px4_settings['imu_bias_tau_s']['accel']),
                                  float(px4_settings['imu_bias_tau_s']['gyro'])))
    link_lock = threading.Lock()
    raw_write = px4.mav.write

    def locked_write(buf):
        with link_lock:
            return raw_write(buf)
    px4.mav.write = locked_write
    imu_stats = StreamStats(float(px4_settings['imu_rate_hz']))
    (out / 'mission').mkdir()
    transport = NativeMissionTransport(connection=px4.mav)
    ev_log = (out / 'ev.csv').open('x', buffering=1)
    ev_log.write('timestamp_sample_us,board_now_us,px4_now_us,time_usec_sent,reset_counter,north_m,east_m,down_m,'
                 'position_variance_max_m2\n')

    pending_desktop = []

    def send_desktop(kind, text):
        payload = text.encode() if isinstance(text, str) else text
        if control is None:                 # before the desktop connects: keep in order, sent after the handshake
            pending_desktop.append((kind, payload))
            return
        try:
            with send_lock:
                link.send(control, kind, payload)
        except OSError:
            pass

    io = None
    phase = ['WARMUP']

    def send_ev(ev):
        stamp = int(ev['timestamp_sample'])
        if host.failed or phase[0] in stop_phases:
            counts['ev_dropped_phase'] += 1
            return
        if io.published is not None and stamp <= io.published[0]:
            counts['ev_dropped_order'] += 1
            return
        # SITL: the TIMESYNC clock is PX4's own, so the capture time goes out as it is.
        capture_local = stamp if px4.imu_time == 'fc' else px4.timesync.fc_to_local_us(stamp)
        if capture_local is None:
            counts['ev_without_timesync'] += 1
            capture_local = local_us()
        px4.send_odometry(ev, capture_local)
        io.published = (stamp, float(ev['position'][0]), float(ev['position'][1]))
        counts['ev_sent'] += 1
        position = ev['position']
        ev_log.write('{},{},{},{},{},{},{},{},{}\n'.format(stamp, clock(), px4_now[0], capture_local,
                                                         ev['reset_counter'], position[0], position[1], position[2],
                                                         max(ev['position_variance'])))

    host = GeovinsHost(core, client, out, clock, settings['stop_phases'], int(settings['output_max_age_ms']) * 1000,
                       float(settings.get('variance_floor', 1e-4)), send=send_ev)
    io = SupervisorIO(host, core, clock, send_desktop, int(settings['health_max_age_ms']) * 1000)
    supervisor = supervisor_module.MissionSupervisor(sup_opt, transport, io)
    px4_now = [0]

    imu_log = (out / 'imu.csv').open('x', buffering=1 << 16)
    # body FLU as fed to the filter; bias_*: EKF2's accelerometer bias, gbias_*: its gyro bias, both put back onto
    # HIGHRES_IMU (FRD)
    imu_log.write('fc_time_us,gx,gy,gz,ax,ay,az,bias_x,bias_y,bias_z,gbias_x,gbias_y,gbias_z\n')

    def on_imu(sample):
        imu_stats.add(sample['fc_time_us'])
        flu = imu_flu(sample)
        bias = list(sample['accel_bias_frd'] or (float('nan'),) * 3) + list(sample['gyro_bias_frd'] or (float('nan'),) * 3)
        imu_log.write('{},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.4g},{:.4g},{:.4g},{:.4g},{:.4g},{:.4g}\n'.format(
            sample['fc_time_us'], *(list(flu[1:]) + bias)))
        px4_now[0] = max(px4_now[0], sample['fc_time_us'])
        clock.sync(sample['fc_time_us'])
        host.on_imu(flu)
        counts['imu'] += 1
    px4.on_imu(on_imu)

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
    with send_lock:
        for kind, payload in pending_desktop:
            link.send(control, kind, payload)
    del pending_desktop[:]

    done = threading.Event()
    rx = deque()
    errors = []
    slot = [None]
    slot_lock = threading.Lock()

    def control_reader():
        try:
            while True:
                kind, payload = link.recv(control)
                if kind == b'E':
                    break
        except Exception as exc:   # a closed connection ends the flight
            errors.append('control: ' + repr(exc))
        finally:
            done.set()

    def px4_reader():
        def keep(msg):
            counts['mavlink_rx'] += 1
            rx.append(msg)
        try:
            while not done.is_set():
                px4.service(timeout_s=0.05, handler=keep)
        except Exception as exc:
            errors.append('px4 link: ' + repr(exc))
            done.set()

    def image_reader():
        # Keep only the newest JPEG: the reader never decodes, so it keeps up with 30 frames per second and no
        # backlog builds in the socket buffers; the main thread decodes the frame it takes (about 10 per second).
        try:
            while not done.is_set():
                capture_us, sent_us, jpeg, _ = link.receive_frame(image)
                with slot_lock:
                    if slot[0] is not None:
                        counts['image_replaced'] += 1
                    slot[0] = (capture_us, clock(), jpeg)
                counts['image_received'] += 1
        except Exception as exc:
            if not done.wait(1.):   # the desktop closes the image connection right after the end message
                errors.append('image: ' + repr(exc))

    sent = dict(status=None, time=0., failure=False, result=False, cleanup=False)

    def report():
        core_state = core.state
        status = (int(core_state['stamp_us']) if core_state is not None else 0, bool(core.geographic_initialized),
                  int(core.reset_counter), host.future is not None, bool(host.failed), host.error,
                  core.errors[-1] if core.errors else None, list(core.last_sent) if core.last_sent else None,
                  bool(core.stopped), supervisor.machine.state)
        now = time.monotonic()
        if status != sent['status'] or now - sent['time'] >= .1:
            names = ('stamp_us', 'geographic_initialized', 'reset_counter', 'matcher_busy', 'failed', 'error',
                     'joint_error', 'last_sent', 'stopped', 'mission_state')
            with send_lock:
                link.send_json(control, b'Q', dict(zip(names, status), board_now_us=clock(),
                                                   init_attempts=core.init_attempts, px4_now_us=px4_now[0]))
            sent.update(status=status, time=now)
        if host.failed and not sent['failure']:
            with send_lock:
                link.send_json(control, b'X', dict(error=host.error))
            sent['failure'] = True
        if supervisor.cleanup_deadline is not None and not sent['cleanup']:
            with send_lock:
                link.send_json(control, b'G', dict(remaining_wall_s=supervisor.cleanup_deadline - time.monotonic()))
            sent['cleanup'] = True
        if supervisor.finished and not sent['result']:
            result = supervisor.finish()
            with send_lock:
                link.send_json(control, b'D', result)
            sent['result'] = True

    threads = [threading.Thread(target=control_reader, name='control_reader', daemon=True),
               threading.Thread(target=image_reader, name='image_reader', daemon=True),
               threading.Thread(target=px4_reader, name='px4_reader', daemon=True)]
    wall0 = time.monotonic()
    for thread in threads:
        thread.start()
    next_tick = next_sync = next_streams = 0.
    streams_until = None   # request the streams every 2 s until 20 s after PX4's first heartbeat
    try:
        while not done.is_set():
            while rx:
                supervisor.on_mavlink(rx.popleft())
            now = time.monotonic()
            if now >= next_sync:
                px4.send_timesync_request()
                next_sync = now + 1. / float(px4_settings['timesync_hz'])
            if streams_until is None and px4.counts.get('HEARTBEAT'):
                streams_until = now + 20.
            if now >= next_streams and (streams_until is None or now < streams_until):
                for message_name, rate in sorted(supervisor_module.STREAMS.items()):
                    px4.set_message_interval(getattr(px4.mavutil.mavlink, 'MAVLINK_MSG_ID_' + message_name), rate)
                for imu_message in ('HIGHRES_IMU', 'SCALED_IMU'):
                    px4.set_message_interval(getattr(px4.mavutil.mavlink, 'MAVLINK_MSG_ID_' + imu_message),
                                             float(px4_settings['imu_rate_hz']))
                next_streams = now + 2.
            if now >= next_tick:
                supervisor.tick()
                phase[0] = supervisor.machine.state
                next_tick = now + .05
            host.idle()
            with slot_lock:
                frame, slot[0] = slot[0], None
            if frame is not None and (host.failed or core.stopped):
                frame = None   # nothing to estimate any more: do not decode
            if frame is not None:
                counts['image_taken'] += 1
                capture_us, deliver_us, jpeg = frame
                # grayscale (8 ms on the Xavier against 18 ms in color, bench/jpeg_decode_2026-12-24); the host decodes
                # the JPEG in color only for map keyframes (link.decode_grayscale false: color, as in the thesis flights)
                host.on_image((capture_us, deliver_us, host_module.decode_frame(jpeg, decode_gray, frame_shape), jpeg))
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
    if not sent['result']:
        try:
            supervisor.finish()
        except Exception as exc:
            errors.append('supervisor finish: ' + repr(exc))
    host.finish(float(settings['matcher_timeout_s']))
    ev_log.close()
    imu_log.close()
    summary = dict(flight_id=flight['flight_id'], decode_grayscale=decode_gray, configuration=flight['configuration'], route_id=flight['route_id'],
                   device=device, wall_s=time.monotonic() - wall0, matcher=info, link=counts,
                   px4_link=dict(imu=imu_stats.summary(), timesync=px4.timesync.summary(),
                                 fc_timesync_requests_answered=px4.fc_timesync_answered,
                                 imu_without_timesync=px4.imu_without_sync, messages=dict(px4.counts),
                                 imu_bias_restore=dict(tau_s=list(px4.imu_bias.tau_s), paired=px4.imu_bias.paired,
                                                       unpaired=px4.imu_bias.unpaired,
                                                       scaled_lag_ms=px4.imu_bias.lag_ms),
                                 # MAVLink sequence gaps: packets PX4 sent that the board never received
                                 packets_received=int(getattr(px4.mav, 'mav_count', 0)),
                                 packets_lost=int(getattr(px4.mav, 'mav_loss', 0))),
                   real_time_factor=clock.real_time_factor(), max_output_age_ms=settings['output_max_age_ms'],
                   imu=dict(host.intake.stats(), fed_to_filter=host.fed), host=host.counts,
                   initialized_sim_us=host.initialized_us, link_errors=errors, failed=host.failed, error=host.error,
                   reset_counter=core.reset_counter, init_attempts=core.init_attempts, core_errors=list(core.errors),
                   seed_heading_offset_rad=core.seed_yaw_offset, mission=supervisor.result_payload,
                   platform=dict(python=sys.version.split()[0], host=os.uname()[1], machine=os.uname()[4]))
    host.close()
    client.close(process)
    for sock in (control, image):
        try:
            sock.close()
        except OSError:
            pass
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    print(json.dumps(summary, indent=2, default=str), flush=True)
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
