#!/usr/bin/env python3
"""PX4 native-mission supervisor of one SITL flight. It uploads and observes missions and switches EKF2 sources;
it never generates control setpoints.

Phases (``regain_sim.route.MissionStateMachine``):

WARMUP            GNSS EKF2 profile confirmed, EKF origin set to the launch point, mission uploaded, then
                  takeoff and arm once PX4 telemetry has been ready for 2 s.
TAKEOFF           PX4 AUTO_TAKEOFF to ``--altitude`` above PX4's launch altitude, then AUTO_LOITER.
ROUTE_AUX_WARMUP  GNSS hold. The EKF2 hold-start seed is written and published once.
                  closed-loop: wait until the route estimator reports a geographically initialized, accepted
                  estimate (``--initialization-timeout-s`` from the hold start).
                  recording: wait ``--hold-s`` or the ``--hold-release`` event.
ROUTE_HANDOVER    closed-loop: EKF2 GNSS off, external vision on (position, height, velocity, yaw) and confirmed
                  fused. recording: GNSS stays on.
ROUTE             PX4 AUTO_MISSION through every waypoint (15 m acceptance radius); ROUTE start seed written.
LAND_EV_WARMUP    closed-loop: GNSS back on beside external vision until EKF2 fuses it.
LAND_HANDOVER     closed-loop: external vision off, GNSS height.
LAND              PX4 AUTO_LAND (never RTL) until touchdown and disarm; then DONE.

Outputs beside ``--output`` (``mission_result.json``): ``native_mission.json`` (uploaded mission),
``native_mission_events.csv`` (every event, also published on the mission-event topic),
``native_progress.csv`` (PX4 MAVLink mission messages), ``hold_start_ekf2.json``, ``route_start_ekf2.json``,
``landing_cleanup.json`` (wall deadline of a landing after an abort) and, with ``--hold-release``,
``route_schedule.json``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
import numbers
from pathlib import Path
import time

from hold_release import HOLD_LIMIT_US, HoldRelease
import profiles
from route_seed import capture as capture_gnss_seed
from regain_sim.readiness import WarmupReadiness, local_position_ready
from regain_sim.record_io import RecordWriter
from regain_sim.route import MissionStateMachine, load_route
from regain_sim.topics import (ESTIMATOR_HEALTH, KNOWN_START, MISSION_EVENTS, MISSION_PROGRESS,
                               known_start_qos, mission_event_qos)

MODES = ('recording', 'closed-loop')
# /clock reaches this node on a different path than PX4 messages stamped in the same Gazebo step, so now() can
# read one or two 4 ms steps behind a PX4 publication stamp.
PX4_CLOCK_SKEW_TOLERANCE_S = 0.008
# EKF2 took 10-90 s to start fusing the landing GNSS beside external vision.
LANDING_GNSS_TIMEOUT_S = 150.
# Wall-clock budget of a landing that follows an abort.
LANDING_CLEANUP_S = 260.
MISSION_ALTITUDE_COMMANDS = (16, 17)  # MAV_CMD_NAV_WAYPOINT, MAV_CMD_NAV_LOITER_UNLIM


def estimator_route_ready(payload, *, now_s, receipt_s):
    """Health message of the route estimator: initialized, ready, accepted and fresh in simulation time."""
    if not isinstance(payload, dict) or not all(payload.get(k) is True for k in
                                                ('geographic_initialized', 'ready', 'accepted')):
        return False
    stamp = payload.get('timestamp_sample_us')
    return (isinstance(stamp, (int, float)) and math.isfinite(stamp)
            and -PX4_CLOCK_SKEW_TOLERANCE_S <= now_s-stamp/1e6 <= .15
            and 0 <= now_s-receipt_s <= .5)


def gnss_fusion_ready(flags):
    """WARMUP readiness: GNSS position fused, no external-vision position, not dead reckoning."""
    return (bool(flags.get('cs_gnss_pos')) and not flags.get('cs_ev_pos', False)
            and not flags.get('cs_inertial_dead_reckoning', True))


def gnss_ground_position_ready(message, flags):
    """Ground readiness on GNSS and the magnetometer. EKF2 reports heading_good_for_control only after the in-flight
    magnetometer alignment, so on the ground its yaw-alignment flag stands in."""
    return (all(bool(getattr(message, name, False)) for name in ('xy_valid', 'z_valid', 'v_xy_valid', 'v_z_valid'))
            and not bool(getattr(message, 'dead_reckoning', True))
            and all(math.isfinite(float(getattr(message, name, math.nan)))
                    for name in ('x', 'y', 'z', 'vx', 'vy', 'vz', 'heading'))
            and bool(flags.get('cs_yaw_align')))


EV_CTRL_FLAGS = ((1, 'cs_ev_pos'), (2, 'cs_ev_hgt'), (4, 'cs_ev_vel'), (8, 'cs_ev_yaw'))


def route_switch_done(flags, ev_ctrl=15):
    """ROUTE_HANDOVER complete: EKF2 fuses every external-vision component enabled in EKF2_EV_CTRL (bit 0 horizontal
    position, 1 height, 2 velocity, 3 yaw) and no GNSS position."""
    wanted = [name for bit, name in EV_CTRL_FLAGS if int(ev_ctrl) & bit]
    return all(flags.get(k) for k in wanted) and not flags.get('cs_gnss_pos', True)


def retarget_mission_altitude(items, altitude_m):
    """Copy of the mission items with every navigation item at altitude_m (AMSL as PX4 sees it)."""
    altitude = float(altitude_m)
    if not math.isfinite(altitude):
        raise ValueError('mission altitude must be finite')
    return tuple(replace(item, z=altitude) if int(item.command) in MISSION_ALTITUDE_COMMANDS else item
                 for item in items)


class NativeProgress:
    def __init__(self, waypoint_sequences):
        self.waypoint_sequences = tuple(waypoint_sequences)
        self.reached_sequences = set()
        self.current_sequence = None

    def current(self, sequence):
        self.current_sequence = int(sequence)

    def reached(self, sequence):
        sequence = int(sequence)
        if sequence not in self.waypoint_sequences or sequence in self.reached_sequences:
            return False
        self.reached_sequences.add(sequence)
        return True

    @property
    def completed(self):
        return len(self.reached_sequences)

    @property
    def route_complete(self):
        if not self.waypoint_sequences:
            return False
        # Reached notifications are one-shot MAVLink messages. A missing middle notification must not hold ROUTE
        # open after the last waypoint was acknowledged and PX4 advanced to the following hold item.
        return (self.completed == len(self.waypoint_sequences) or
                (self.waypoint_sequences[-1] in self.reached_sequences and
                 self.current_sequence == self.waypoint_sequences[-1] + 1))


def origin_matches(local, origin):
    if local is None or not local.ref_timestamp:
        return False
    return all(math.isfinite(float(a)) and abs(float(a)-b) <= tolerance
               for a, b, tolerance in zip((local.ref_lat, local.ref_lon, local.ref_alt),
                                           origin, (2e-6, 2e-6, 1.0)))


def encode_event(payload):
    def numeric(value):
        if isinstance(value, numbers.Real):
            return float(value)
        raise TypeError(f'unsupported event value: {type(value).__name__}')
    return json.dumps(payload, default=numeric, allow_nan=False)


def failure_phase(current, *, armed):
    return 'LAND' if armed and current != 'LAND' else 'FAILED'


def landing_ready(*, landed, armed, received_sim_s, now_sim_s):
    return bool(landed and not armed and 0 <= now_sim_s-received_sim_s <= 2.5)


def touchdown_observed(message, *, armed):
    """PX4 reports landed while still armed before it auto-disarms on the ground. The land detector also reports
    landed for any disarmed vehicle, so a disarm in the air (kill, termination) must not count as a landing."""
    if not armed or message is None:
        return False
    return bool(getattr(message, 'landed', False) or getattr(message, 'maybe_landed', False)
                or getattr(message, 'ground_contact', False))


def mission_passed(state, failure, route_complete):
    return bool(state == 'DONE' and failure is None and route_complete)


def json_safe(value):
    """Replace non-finite floats with null so the file is strict JSON."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--route-manifest', type=Path, required=True)
    parser.add_argument('--environment-resolution', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='mission_result.json path')
    parser.add_argument('--px4-config', type=Path, required=True, help='configs/sim/px4.json')
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--gnss-seed', type=int, required=True)
    parser.add_argument('--profile', type=Path, help='frozen speed and altitude profile replacing the ROUTE')
    parser.add_argument('--altitude', type=float, required=True, help='takeoff and hold height above launch [m]')
    parser.add_argument('--speed', type=float, default=10.)
    parser.add_argument('--arrival-radius', type=float, default=15.)
    parser.add_argument('--warmup-timeout', type=float, default=60.)
    parser.add_argument('--warmup-dwell', type=float, default=2.)
    parser.add_argument('--handover-timeout', type=float, default=15.)
    parser.add_argument('--initialization-timeout-s', type=float, default=90.)
    parser.add_argument('--takeoff-timeout', type=float, default=180.)
    parser.add_argument('--route-timeout', type=float, default=1200.)
    parser.add_argument('--landing-timeout', type=float, default=240.)
    parser.add_argument('--scenario-watchdog', type=float, default=4200., help='wall-clock limit [s]')
    parser.add_argument('--hold-s', type=float, help='recording: GNSS hold duration in simulation seconds')
    parser.add_argument('--hold-release', type=Path,
                        help='recording: hold until this JSON file reports swap_event_us (see hold_release.py)')
    parser.add_argument('--route-cutoff-s', type=float, help='end ROUTE early (integration tests only)')
    parser.add_argument('--gnss-fallback-at-route-s', type=float,
                        help='closed-loop test: fall back to GNSS this many simulation seconds into ROUTE')
    parser.add_argument('--ev-watchdog-s', type=float,
                        help='closed-loop: fall back to GNSS when the newest estimator output is older than this during '
                             'ROUTE (default: off)')
    opt, ros_args = parser.parse_known_args(args)
    if opt.mode != 'recording' and (opt.hold_s is not None or opt.hold_release is not None):
        parser.error('--hold-s and --hold-release are recording options')
    if opt.hold_s is not None and (opt.hold_release is not None or not math.isfinite(opt.hold_s) or opt.hold_s < 0):
        parser.error('--hold-s must be finite, nonnegative and not combined with --hold-release')
    if opt.route_cutoff_s is not None and (not math.isfinite(opt.route_cutoff_s) or opt.route_cutoff_s <= 0):
        parser.error('route cutoff must be finite and positive')
    for name in ('gnss_fallback_at_route_s', 'ev_watchdog_s'):
        value = getattr(opt, name)
        if value is not None and (opt.mode != 'closed-loop' or not math.isfinite(value) or value <= 0):
            parser.error('--' + name.replace('_', '-') + ' must be finite and positive, in closed-loop flights')
    return opt, ros_args


def main(args=None):
    opt, ros_args = parse_arguments(args)
    gnss_only = opt.mode == 'recording'
    px4_config = json.loads(opt.px4_config.read_text())
    ekf2 = px4_config['ekf2_profiles']
    gnss_params = ekf2['gnss']
    route_params = ekf2['route_external_vision']
    landing_params = {'LAND_EV_WARMUP': ekf2['landing_overlap'], 'LAND_HANDOVER': ekf2['landing_gnss']}
    geofence = px4_config.get('geofence')

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from px4_msgs.msg import (EstimatorStatusFlags, VehicleGlobalPosition, VehicleLandDetected,
                              VehicleLocalPosition, VehicleOdometry, VehicleStatus)
    from regain_sim.geodesy import GeodeticOrigin, GeodeticPoint, Wgs84Converter
    from regain_sim.mission_transport import NativeMissionTransport
    from regain_sim.native_mission import MissionHorizontalReference, build_mission

    env = json.loads(opt.environment_resolution.read_text())
    map_origin = tuple(env['origin'])
    spawn = tuple(env['spawn_enu_m'])
    converter = Wgs84Converter(GeodeticOrigin(*map_origin))
    launch_global = converter.enu_to_geodetic(spawn)
    # The EKF origin is the launch point; mission waypoints are projected about it.
    ekf_origin = (launch_global.latitude_deg, launch_global.longitude_deg, launch_global.altitude_m)
    route = load_route(opt.route_manifest, altitude_m=opt.altitude, speed_m_s=opt.speed)
    profile_points = profiles.load_profile(opt.profile, route.route_id) if opt.profile else None
    map_anchor = spawn[:2]

    def plan_at(ref_lat, ref_lon):
        reference = MissionHorizontalReference(ref_lat, ref_lon, *map_anchor)
        if profile_points is not None:
            return profiles.build_profile_mission(route, profile_points, map_origin, spawn[2],
                                                  opt.arrival_radius, reference)
        return build_mission(route, map_origin, spawn[2], altitude_m=opt.altitude, speed_m_s=opt.speed,
                             arrival_radius_m=opt.arrival_radius, horizontal_reference=reference)

    plan = plan_at(*ekf_origin[:2])
    # Geofence around the launch point (GF_MAX_HOR_DIST, GF_MAX_VER_DIST): the farthest route point plus a margin.
    fence_params = None
    if geofence is not None and opt.mode == 'closed-loop':
        farthest = max(math.hypot(x-spawn[0], y-spawn[1]) for x, y in route.absolute_waypoints_enu_m)
        fence_params = dict(GF_MAX_HOR_DIST=round(farthest+float(geofence['horizontal_margin_m']), 1),
                            GF_MAX_VER_DIST=round(opt.altitude+float(geofence['vertical_margin_m']), 1))
    output_dir = opt.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    class Supervisor(Node):
        def __init__(self):
            super().__init__('regain_mission_supervisor')
            self.machine = MissionStateMachine()
            self.progress = NativeProgress(plan.waypoint_sequences)
            self.transport = NativeMissionTransport(port=int(px4_config['mavlink_mission_port']))
            self.started = time.monotonic()
            self.phase_started = 0.
            self.finished = False
            self.cleanup_deadline = None
            self.cleanup_published = False
            self.status = self.local = self.odom = self.landed = self.global_position = None
            self.status_received = self.odom_received = 0.
            self.landed_received = -math.inf
            self.landed_since = None
            self.landed_armed_seen = False
            self.failsafe_in_land = False
            self.native_message_errors = 0
            self.flags = {}
            self.flags_received = -math.inf
            self.health = None
            self.health_received = -math.inf
            self.anchored = False
            self.upload_started = False
            self.origin_confirmed = False
            self.last_command = {}
            self.takeoff_dwell = None
            self.mission_started = False
            self.mission_command_time = None
            self.launch_altitude_px4 = None
            self.altitude_history = []   # (sim_time_s, alt) of valid vehicle_global_position samples
            self.mission_items = plan.items
            self.mission_altitude_amsl = None
            self.warmup = WarmupReadiness(dwell_s=opt.warmup_dwell, timeout_s=opt.warmup_timeout)
            self.int_param_requested = {}
            self.param_confirmations = []
            self.gnss_params_emitted = False
            self.route_switch = None
            self.landing_gnss_confirmed_s = None
            self.landing_ev_off_emitted = False
            self.reset_counters = None
            self.estimate_resets = []
            self.hold_seed = None
            self.route_seed = None
            self.cutoff_exercised = False
            self.fallback = None
            self.fence_confirmed = fence_params is None
            self.ev_fresh_sim = None
            self.release = (HoldRelease(opt.hold_release, output_dir / 'route_schedule.json')
                            if opt.hold_release is not None else None)
            self.known_start = self.create_publisher(String, KNOWN_START, known_start_qos())
            self.events = self.create_publisher(String, MISSION_EVENTS, mission_event_qos())
            self.native_events = self.create_publisher(String, MISSION_PROGRESS, 10)
            self.event_file = output_dir/'native_mission_events.csv'
            self.native_file = output_dir/'native_progress.csv'
            self.write_mission('requested', plan.horizontal_reference, plan.items)
            for cls, topic, callback in (
                    (VehicleOdometry, 'vehicle_odometry', self.on_odom),
                    (VehicleLocalPosition, 'vehicle_local_position_v1', self.on_local),
                    (VehicleGlobalPosition, 'vehicle_global_position', self.on_global),
                    (VehicleStatus, 'vehicle_status_v1', self.on_status),
                    (VehicleLandDetected, 'vehicle_land_detected', self.on_landed),
                    (EstimatorStatusFlags, 'estimator_status_flags', self.on_flags)):
                self.create_subscription(cls, '/fmu/out/'+topic, callback, qos_profile_sensor_data)
            self.create_subscription(String, ESTIMATOR_HEALTH, self.on_health, qos_profile_sensor_data)
            self.emit('state', state='WARMUP', mode=opt.mode)
            self.create_timer(.05, self.tick)
            if self.release is not None:
                self.create_timer(.1, self.observe_release)

        # ---- records -------------------------------------------------------------------------------------------
        def sim(self):
            return self.get_clock().now().nanoseconds/1e9

        def emit(self, event, **details):
            payload = dict(event=event, flight_state=self.machine.state, sim_time_s=self.sim(),
                           receipt_sim_us=int(self.sim()*1e6), wall_monotonic_s=time.monotonic(),
                           route_id=plan.route_id, waypoint_index=self.progress.completed,
                           navigation_backend='px4_native_mission', **details)
            data = encode_event(payload)
            self.events.publish(String(data=data))
            with RecordWriter(self.event_file, append=True) as stream:
                stream.write(data+'\n')
            self.get_logger().info(data)

        def write_mission(self, source, reference, items):
            payload = {'navigation_backend': 'px4_native_mission', 'ekf_origin': ekf_origin, 'map_origin': map_origin,
                       'horizontal_projection': 'px4_azimuthal_equidistant', 'horizontal_reference_source': source,
                       'altitude_reference': {'mode': 'px4_launch', 'launch_altitude_px4': self.launch_altitude_px4,
                                              'mission_altitude_amsl': self.mission_altitude_amsl,
                                              'altitude_above_launch_m': opt.altitude},
                       'profile': str(opt.profile) if opt.profile else None,
                       'mission': {'route_id': plan.route_id, 'waypoint_sequences': list(plan.waypoint_sequences),
                                   'horizontal_reference': asdict(reference),
                                   'terminal_sequence': plan.terminal_sequence,
                                   'items': [asdict(item) for item in items]}}
            (output_dir/'native_mission.json').write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False)+'\n')

        def transition(self, method, **kw):
            previous = self.machine.state
            method(**kw)
            self.phase_started = self.sim()
            self.emit('state', previous=previous, state=self.machine.state)
            if self.machine.state == 'ROUTE':
                self.capture_route_start()

        def seed_at(self, phase, boundary_sim_us):
            return capture_gnss_seed(
                converter, self.global_position, self.local, receipt_sim_us=round(self.sim()*1e6),
                boundary_sim_us=boundary_sim_us, phase=phase,
                gnss_fused=bool(self.flags.get('cs_gnss_pos')), gnss_seed=opt.gnss_seed,
                launch_altitude_px4=self.launch_altitude_px4, launch_up_m=spawn[2])

        def write_seed(self, name, payload):
            with (output_dir/name).open('x') as stream:
                stream.write(json.dumps(payload, indent=2, allow_nan=False)+'\n')
            self.emit('ekf2_start_point', **payload)

        def capture_hold_start(self):
            if self.hold_seed is not None:
                return True
            boundary = round(self.phase_started*1e6)
            seed = self.seed_at('ROUTE_AUX_WARMUP', boundary)
            if seed is None or not seed['gnss_fused'] or seed['timestamp_sample_us'] < boundary:
                return False
            seed['takeoff_complete_timestamp_us'] = boundary
            self.hold_seed = seed
            self.write_seed('hold_start_ekf2.json', seed)
            self.known_start.publish(String(data=json.dumps(seed, allow_nan=False)))
            return True

        def capture_route_start(self):
            self.route_seed = self.seed_at('ROUTE', round(self.phase_started*1e6))
            if self.route_seed is not None:
                self.route_seed['takeoff_complete_timestamp_us'] = self.hold_seed['takeoff_complete_timestamp_us']
                self.write_seed('route_start_ekf2.json', self.route_seed)
            else:
                self.emit('ekf2_route_start_unavailable', truth_derived=False, pre_route_source='gnss',
                          gnss_seed=opt.gnss_seed)

        def publish_cleanup_deadline(self):
            """Tell the launcher how long a landing after an abort may take (wall clock)."""
            if self.cleanup_deadline is None or self.cleanup_published:
                return
            staged = output_dir/'landing_cleanup.tmp'
            staged.write_text(json.dumps({'deadline_monotonic_s': self.cleanup_deadline})+'\n')
            staged.replace(output_dir/'landing_cleanup.json')
            self.cleanup_published = True

        # ---- PX4 and estimator inputs ---------------------------------------------------------------------------
        def sample(self, name, valid, timestamp):
            if self.machine.state == 'WARMUP':
                self.warmup.update(name, valid=valid, sample_s=int(timestamp)/1e6, now_s=time.monotonic())

        def on_odom(self, msg):
            self.odom = msg
            self.odom_received = self.sim()
            self.sample('odometry', all(math.isfinite(x) for x in (*msg.position, *msg.velocity, *msg.q)),
                        msg.timestamp_sample)

        def on_local(self, msg):
            self.local = msg
            self.record_estimate_reset(msg)
            self.sample('local_position', (gnss_ground_position_ready(msg, self.flags)
                                           if self.machine.state == 'WARMUP' else local_position_ready(msg)),
                        msg.timestamp_sample)

        def on_global(self, msg):
            self.global_position = msg
            if bool(getattr(msg, 'alt_valid', False)) and math.isfinite(float(msg.alt)):
                self.altitude_history.append((self.sim(), float(msg.alt)))
                del self.altitude_history[:-200]
            else:
                self.altitude_history = []

        def on_status(self, msg):
            self.status = msg
            self.status_received = self.sim()
            self.sample('status', not msg.failsafe, msg.timestamp)

        def on_landed(self, msg):
            self.landed = msg
            self.landed_received = self.sim()
            self.sample('landed', msg.landed, msg.timestamp)
            armed = self.status is not None and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            if self.machine.state == 'LAND' and not self.landed_armed_seen and touchdown_observed(msg, armed=armed):
                self.landed_armed_seen = True
                self.emit('touchdown_observed_while_armed')

        def on_flags(self, msg):
            self.flags_received = self.sim()
            self.flags = {k: bool(getattr(msg, k, False)) for k in (
                'cs_ev_pos', 'cs_ev_vel', 'cs_ev_yaw', 'cs_ev_hgt', 'cs_aux_gpos', 'cs_gnss_pos',
                'cs_inertial_dead_reckoning', 'cs_gps_hgt', 'cs_mag_hdg', 'cs_mag_3d', 'cs_yaw_align')}
            self.sample('fusion', gnss_fusion_ready(self.flags), msg.timestamp)

        def on_health(self, msg):
            try:
                payload = json.loads(msg.data)
            except (TypeError, ValueError):
                return
            if isinstance(payload, dict):
                self.health = payload
                self.health_received = self.sim()

        def observe_release(self):
            if self.machine.state == 'ROUTE_AUX_WARMUP':
                self.release.observe(round(self.phase_started*1e6), round(self.sim()*1e6))

        def record_estimate_reset(self, msg):
            """PX4 position/height/heading resets (counter changes) after WARMUP, with the reset deltas."""
            counters = (int(msg.xy_reset_counter), int(msg.z_reset_counter), int(msg.heading_reset_counter))
            previous = self.reset_counters
            self.reset_counters = counters
            if previous is None or counters == previous or self.machine.state == 'WARMUP':
                return
            row = dict(phase=self.machine.state, sim_time_s=self.sim(), timestamp_sample_us=int(msg.timestamp_sample),
                       xy_reset_counter=counters[0], delta_xy_m=[float(v) for v in msg.delta_xy],
                       z_reset_counter=counters[1], delta_z_m=float(msg.delta_z),
                       heading_reset_counter=counters[2], delta_heading_rad=float(msg.delta_heading),
                       changed=[name for name, a, b in zip(('xy', 'z', 'heading'), previous, counters) if a != b])
            self.estimate_resets.append(row)
            self.emit('px4_estimate_reset', **{k: v for k, v in row.items() if k != 'sim_time_s'})

        # ---- PX4 commands and parameters ------------------------------------------------------------------------
        def command(self, command, params, period=1.):
            now = time.monotonic()
            key = (command, tuple('nan' if math.isnan(x) else x for x in params))
            if now-self.last_command.get(key, -math.inf) < period:
                return
            self.transport.command(command, params, now_wall_s=now)
            self.last_command[key] = now
            self.emit('native_command', command=command, params=[x if math.isfinite(x) else None for x in params])

        def hold(self):
            self.command(176, [1., 4., 3., 0., 0., 0., 0.])

        def request_int_param(self, name, value, now):
            """Ask PX4 for one int32 parameter once per second until PARAM_VALUE confirms it."""
            value = int(value)
            if self.transport.param_int32(name) == value:
                if self.int_param_requested.get(name) == value:
                    self.int_param_requested.pop(name, None)
                    self.param_confirmations.append({'param': name, 'value': value, 'sim_time_s': self.sim(),
                                                     'phase': self.machine.state})
                    self.emit('px4_param_confirmed', param=name, value=value)
                return True
            key = ('param', name, value)
            if now-self.last_command.get(key, -math.inf) >= 1.:
                self.transport.set_param_int32(name, value)
                self.last_command[key] = now
                self.int_param_requested[name] = value
                self.emit('px4_param_set', param=name, value=value)
            return False

        def request_float_param(self, name, value, now):
            """Ask PX4 for one float parameter once per second until PARAM_VALUE confirms it."""
            reported = self.transport.param_float(name)
            if reported is not None and abs(reported-float(value)) <= 1e-3*max(1., abs(float(value))):
                return True
            key = ('param', name, value)
            if now-self.last_command.get(key, -math.inf) >= 1.:
                self.transport.set_param_float(name, float(value))
                self.last_command[key] = now
                self.emit('px4_param_set', param=name, value=float(value))
            return False

        def request_params(self, values, now):
            return all([self.request_int_param(name, value, now) for name, value in values.items()])

        def gnss_profile_confirmed(self, now):
            """GNSS takeoff and hold EKF2 profile, confirmed before arming."""
            if self.transport.target_system is None or self.transport.target_component is None:
                return False
            confirmed = self.request_params(gnss_params, now)
            if confirmed and not self.gnss_params_emitted:
                self.gnss_params_emitted = True
                self.emit('gnss_pre_route_params_confirmed', params=dict(gnss_params))
            return confirmed

        def estimator_ready(self, sim):
            return (estimator_route_ready(self.health, now_s=sim, receipt_s=self.health_received)
                    and self.local is not None and local_position_ready(self.local)
                    and 0 <= sim-self.flags_received <= 1.5)

        def route_handover(self, state, now, sim):
            """closed-loop. ROUTE_AUX_WARMUP: GNSS hold until the estimator is route-ready.
            ROUTE_HANDOVER: EKF2 GNSS off, external vision 15, EV height; done once EV position, height, velocity
            and yaw are fused and GNSS is not."""
            ready = self.estimator_ready(sim)
            if state == 'ROUTE_AUX_WARMUP':
                return ready and bool(self.flags.get('cs_gnss_pos'))
            if self.route_switch is None:
                self.route_switch = dict(started_sim_s=sim, params=dict(route_params), flags_before=dict(self.flags))
            if not self.request_params(route_params, now):
                return False
            self.route_switch.setdefault('params_confirmed_sim_s', sim)
            if not (ready and route_switch_done(self.flags, route_params.get('EKF2_EV_CTRL', 15))):
                return False
            if 'ev_fused_sim_s' not in self.route_switch:
                self.route_switch.update(ev_fused_sim_s=sim, flags_after=dict(self.flags))
                self.emit('route_switch', switch=json_safe(self.route_switch))
            return True

        def landing_handover(self, state, now, sim):
            """closed-loop. LAND_EV_WARMUP: GNSS on beside external vision (EV position off) until EKF2 fuses GNSS;
            LAND_HANDOVER: external vision off and GNSS height before LAND."""
            if not self.request_params(landing_params.get(state, {}), now):
                return False
            if state == 'LAND_EV_WARMUP':
                fresh = 0 <= sim-self.flags_received <= 1.5
                ready = (fresh and bool(self.flags.get('cs_gnss_pos')) and self.local is not None
                         and local_position_ready(self.local))
                if ready and self.landing_gnss_confirmed_s is None:
                    self.landing_gnss_confirmed_s = sim
                    self.emit('landing_gnss_fused', cs_gnss_pos=True, cs_ev_pos=bool(self.flags.get('cs_ev_pos')))
                # Parameters are not re-issued: toggling kept EKF2 from starting GNSS fusion.
                return ready
            if state == 'LAND_HANDOVER' and not self.landing_ev_off_emitted:
                self.landing_ev_off_emitted = True
                self.emit('landing_ev_off', cs_gnss_pos=bool(self.flags.get('cs_gnss_pos')),
                          cs_ev_pos=bool(self.flags.get('cs_ev_pos')))
            return True

        def px4_launch_altitude(self):
            """PX4's own altitude on the launch pad: valid samples stable within 0.5 m for at least 1 s (right after
            the EKF origin is set PX4 briefly reports altitude 0 before the height reference settles)."""
            history = self.altitude_history
            if not history:
                return None
            newest = history[-1][0]
            window = [alt for stamp, alt in history if newest-stamp <= 1.0]
            if newest-history[0][0] < 1.0 or max(window)-min(window) >= 0.5:
                return None
            return float(window[-1])

        def mission_altitude(self):
            """Absolute altitude PX4 must fly the takeoff and hold at."""
            if self.launch_altitude_px4 is None:
                return launch_global.altitude_m+opt.altitude
            return self.launch_altitude_px4+opt.altitude

        def abort(self, reason):
            if self.finished:
                return
            previous = self.machine.state
            self.machine.failure = self.machine.failure or reason
            if previous == 'LAND' and reason not in ('landing_timeout', 'cleanup_timeout'):
                if self.cleanup_deadline is None:
                    self.cleanup_deadline = time.monotonic()+LANDING_CLEANUP_S+30.
                return
            armed = self.status is not None and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            self.machine.state = failure_phase(previous, armed=armed)
            # A ROUTE abort restores GNSS through the same landing handover.
            if armed and previous in ('ROUTE', 'ROUTE_HANDOVER'):
                self.machine.state = 'LAND_EV_WARMUP'
            if previous == 'ROUTE':
                self.machine.route_finished_sim_s = self.sim()
            self.phase_started = self.sim()
            if self.machine.state == 'LAND':
                self.cleanup_deadline = time.monotonic()+LANDING_CLEANUP_S+30.
            self.emit('state', previous=previous, state=self.machine.state, reason=reason)
            # LAND keeps the heartbeat alive; a failed route never reports success.
            self.finished = self.machine.state == 'FAILED'

        # ---- main loop --------------------------------------------------------------------------------------------
        def native_messages(self):
            for msg in self.transport.poll(time.monotonic()):
                kind = msg.get_type()
                if kind in ('MISSION_CURRENT', 'MISSION_ITEM_REACHED', 'MISSION_ACK', 'COMMAND_ACK', 'STATUSTEXT',
                            'GPS_GLOBAL_ORIGIN', 'PARAM_VALUE', 'GPS_RAW_INT'):
                    payload = dict(msg.to_dict(), receipt_sim_us=int(self.sim()*1e6), phase=self.machine.state)
                    data = json.dumps(json_safe(payload), default=str)
                    self.native_events.publish(String(data=data))
                    with RecordWriter(self.native_file, append=True) as stream:
                        stream.write(data+'\n')
                if kind == 'MISSION_CURRENT':
                    self.progress.current(msg.seq)
                elif kind == 'MISSION_ITEM_REACHED' and self.machine.state == 'ROUTE':
                    if self.progress.reached(msg.seq):
                        self.emit('waypoint_arrival', native_sequence=int(msg.seq), source='PX4_MISSION_ITEM_REACHED')

        def tick(self):
            if self.finished:
                return
            try:
                self._tick()
            except Exception as exc:
                self.get_logger().error(f'native mission error: {exc!r}')
                self.abort('native_mission_error:'+str(exc))

        def _tick(self):
            try:
                self.native_messages()
            except Exception as exc:
                self.native_message_errors += 1
                self.emit('native_message_error', error=repr(exc), count=self.native_message_errors)
                if self.machine.state != 'LAND':
                    raise
            if self.transport.failure and self.machine.state != 'LAND':
                self.abort(self.transport.failure)
                return
            now = time.monotonic()
            sim = self.sim()
            state = self.machine.state
            if state == 'WARMUP':
                self.warmup_tick(now, sim)
                return
            armed = self.status is None or self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            if state == 'LAND':
                self.land_tick(sim, armed)
                return
            if self.status is None or sim-self.status_received > 2. or sim-self.odom_received > 1.:
                self.abort('px4_telemetry_stale')
                return
            if not armed:
                self.abort('px4_disarmed_before_mission_complete')
                return
            if self.status.failsafe:
                if state in ('LAND_EV_WARMUP', 'LAND_HANDOVER'):
                    if not self.failsafe_in_land:
                        self.failsafe_in_land = True
                        self.emit('px4_failsafe_during_landing')
                else:
                    self.abort('px4_failsafe')
                    return
            if state == 'TAKEOFF':
                if sim-self.phase_started > opt.takeoff_timeout:
                    self.abort('takeoff_timeout')
                elif self.status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER:
                    # PX4 has completed the autonomous takeoff and entered hold.
                    if self.takeoff_dwell is None:
                        self.takeoff_dwell = sim
                    elif sim-self.takeoff_dwell >= 2.:
                        self.transition(self.machine.on_takeoff_reached, sim_time_s=sim)
                elif self.status.nav_state != VehicleStatus.NAVIGATION_STATE_AUTO_TAKEOFF:
                    self.command(22, [0., 0., 0., math.nan, math.nan, math.nan, self.mission_altitude()])
                return
            if state in ('ROUTE_AUX_WARMUP', 'ROUTE_HANDOVER', 'LAND_EV_WARMUP', 'LAND_HANDOVER'):
                self.handover_tick(state, now, sim)
                return
            if state == 'ROUTE':
                self.route_tick(now, sim)

        def warmup_tick(self, now, sim):
            if not self.anchored and now-self.started > 90.:
                self.abort('native_preflight_timeout')
                return
            if self.status is None or self.odom is None or self.landed is None:
                return
            if not self.anchored:
                if not all(math.isfinite(x) for x in self.odom.position):
                    return
                self.anchored = True
                self.warmup.start(now_s=now)
                self.emit('launch_anchor', launch_ned_m=list(self.odom.position))
            readiness = None
            if self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                readiness = self.warmup.status(now_s=now, now_sim_s=sim)
                if readiness == 'timeout':
                    self.emit('warmup_readiness_failed', reasons=list(self.warmup.reasons))
                    self.abort('warmup_readiness_timeout')
                    return
            if not self.gnss_profile_confirmed(now):
                return   # the WARMUP timeouts bound this
            if not self.fence_confirmed:
                if not all([self.request_float_param(n, v, now) for n, v in fence_params.items()]):
                    return
                self.fence_confirmed = True
                self.emit('geofence_confirmed', params=dict(fence_params), source=geofence.get('note'))
            if self.local is None or not gnss_ground_position_ready(self.local, self.flags):
                return
            if self.transport.target_system is None or self.transport.target_component is None:
                return
            if not origin_matches(self.local, ekf_origin):
                if now-self.last_command.get('origin', -math.inf) > 1.:
                    self.transport.set_global_origin(*ekf_origin)
                    self.last_command['origin'] = now
                return
            if not self.origin_confirmed:
                self.origin_confirmed = True
                self.emit('global_origin_confirmed', origin=list(ekf_origin))
            if not self.upload_started:
                launch_altitude = self.px4_launch_altitude()
                if launch_altitude is None:
                    return  # wait for PX4's altitude; the WARMUP timeouts bound this
                self.launch_altitude_px4 = launch_altitude
                self.mission_altitude_amsl = self.mission_altitude()
                upload_plan = plan_at(self.local.ref_lat, self.local.ref_lon)
                if profile_points is not None:
                    self.mission_items = profiles.anchor_profile_altitudes(
                        upload_plan, self.mission_altitude_amsl-opt.altitude, map_origin[2]+spawn[2])
                else:
                    self.mission_items = retarget_mission_altitude(upload_plan.items, self.mission_altitude_amsl)
                self.emit('mission_altitude_reference', reference='px4_launch',
                          launch_altitude_px4=self.launch_altitude_px4,
                          mission_altitude_amsl=self.mission_altitude_amsl, altitude_above_launch_m=opt.altitude)
                self.write_mission('vehicle_local_position', upload_plan.horizontal_reference, self.mission_items)
                self.transport.start_upload(self.mission_items, now)
                self.emit('native_communication_timing', policy=self.communication_timing())
                self.upload_started = True
            if not self.transport.upload_complete:
                return
            if self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED:
                self.transition(self.machine.on_armed)
                return
            if readiness != 'ready':
                return
            self.command(22, [0., 0., 0., math.nan, math.nan, math.nan, self.mission_altitude()])
            self.command(400, [1., 0., 0., 0., 0., 0., 0.])

        def land_tick(self, sim, armed):
            if self.status is not None and self.status.failsafe and not self.failsafe_in_land:
                self.failsafe_in_land = True
                self.machine.failure = self.machine.failure or 'px4_failsafe_during_landing'
                self.emit('px4_failsafe_during_landing')
            landed = (self.landed is not None and sim-self.status_received <= 2.
                      and landing_ready(landed=self.landed.landed, armed=armed,
                                        received_sim_s=self.landed_received, now_sim_s=sim))
            if landed:
                if not self.landed_armed_seen and self.machine.failure is None:
                    # Disarmed without a touchdown observed while armed: not a landing.
                    self.machine.failure = 'px4_disarmed_before_touchdown'
                    self.emit('px4_disarmed_before_touchdown')
                if self.landed_since is None:
                    self.landed_since = sim
                elif sim-self.landed_since >= 1.:
                    self.transition(self.machine.on_landed)
                    if self.machine.failure:
                        self.machine.state = 'FAILED'
                        self.emit('state', previous='DONE', state='FAILED', reason=self.machine.failure)
                    self.finished = True
                return
            self.landed_since = None
            if sim-self.phase_started > opt.landing_timeout:
                self.abort('landing_timeout')
            elif self.status is None or self.status.nav_state != VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
                self.command(21, [0., 0., 0., math.nan, math.nan, math.nan, math.nan])

        def handover_tick(self, state, now, sim):
            self.hold()
            landing = state in ('LAND_EV_WARMUP', 'LAND_HANDOVER')
            if landing and gnss_only:
                if not (self.flags.get('cs_gnss_pos') and self.flags.get('cs_gps_hgt')):
                    if sim-self.phase_started > opt.handover_timeout:
                        self.abort('landing_gnss_timeout')
                    return
            elif landing:
                if not self.landing_handover(state, now, sim):
                    limit = LANDING_GNSS_TIMEOUT_S if state == 'LAND_EV_WARMUP' else opt.handover_timeout
                    if sim-self.phase_started > limit:
                        self.abort('landing_'+state.lower()+'_timeout')
                    return
            hold_elapsed = sim-self.phase_started
            if state == 'ROUTE_AUX_WARMUP':
                if not self.capture_hold_start():
                    if self.release is not None:
                        expired = round(hold_elapsed*1e6) >= HOLD_LIMIT_US
                    else:
                        expired = hold_elapsed >= (opt.handover_timeout if gnss_only else opt.initialization_timeout_s)
                    if expired:
                        self.abort('hold_release_timeout' if self.release is not None else
                                   'gnss_hold_seed_unavailable' if gnss_only else 'map_initialization_timeout')
                    return
                if self.release is not None:
                    now_us = round(sim*1e6)
                    hold_us = round(self.phase_started*1e6)
                    if self.release.hold_expired(hold_us, now_us):
                        self.release.observe(hold_us, now_us)
                        if self.release.target_us is None:
                            self.abort('hold_release_timeout')
                            return
                    if not self.release.allows_handover(now_us):
                        return
                elif opt.hold_s is not None and hold_elapsed < opt.hold_s:
                    return
            if gnss_only and state == 'ROUTE_HANDOVER':
                boundary = round(sim*1e6)
                if self.release is not None and boundary < self.release.target_us:
                    return
                if self.seed_at('ROUTE', boundary) is None or not self.flags.get('cs_gnss_pos'):
                    if sim-self.phase_started > opt.handover_timeout:
                        self.abort('gnss_route_seed_unavailable')
                    return
            elif not gnss_only and state in ('ROUTE_AUX_WARMUP', 'ROUTE_HANDOVER'):
                # Joint initialization and the tracking acceptance share the hold budget.
                if state == 'ROUTE_AUX_WARMUP' and hold_elapsed >= opt.initialization_timeout_s:
                    self.abort('map_initialization_timeout')
                    return
                if not self.route_handover(state, now, sim):
                    if state == 'ROUTE_HANDOVER' and sim-self.phase_started > opt.handover_timeout:
                        self.abort('route_switch_timeout')
                    return
            if state == 'ROUTE_AUX_WARMUP':
                self.transition(self.machine.confirm_route_aux_warmup)
            elif state == 'ROUTE_HANDOVER':
                self.transport.set_current(0)
                self.transition(self.machine.confirm_route_handover, sim_time_s=sim)
                self.mission_command_time = now
                self.command(176, [1., 4., 4., 0., 0., 0., 0.])
            elif state == 'LAND_EV_WARMUP':
                self.transition(self.machine.confirm_land_ev_warmup)
            else:
                self.transition(self.machine.confirm_land_handover)
                self.command(21, [0., 0., 0., math.nan, math.nan, math.nan, math.nan])

        def gnss_fallback(self, trigger, sim, **details):
            """Leave ROUTE for GNSS: the abort path holds, turns GNSS back on beside external vision (no EV position),
            waits until EKF2 fuses GNSS, turns external vision off and lands."""
            local = self.local
            self.fallback = dict(trigger=trigger, sim_s=sim, route_elapsed_s=sim-self.phase_started,
                                 px4_local_xyz_m=[float(local.x), float(local.y), float(local.z)] if local else None,
                                 flags_before=dict(self.flags), **details)
            self.emit('gnss_fallback', **json_safe(self.fallback))
            self.abort('gnss_fallback:'+trigger)

        def route_tick(self, now, sim):
            if sim-self.phase_started > opt.route_timeout:
                self.abort('route_timeout')
                return
            if opt.gnss_fallback_at_route_s is not None and sim-self.phase_started >= opt.gnss_fallback_at_route_s:
                self.gnss_fallback('scheduled_test', sim)
                return
            if opt.ev_watchdog_s is not None:
                stamp = self.health.get('timestamp_sample_us') if isinstance(self.health, dict) else None
                if isinstance(stamp, (int, float)) and math.isfinite(stamp):
                    self.ev_fresh_sim = stamp/1e6
                age = sim-(self.ev_fresh_sim if self.ev_fresh_sim is not None else self.phase_started)
                if age > opt.ev_watchdog_s:
                    self.gnss_fallback('estimator_output_lost', sim, output_age_s=age)
                    return
            if self.status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_MISSION:
                self.mission_started = True
            elif not self.mission_started and now-self.mission_command_time < 10.:
                self.command(176, [1., 4., 4., 0., 0., 0., 0.])
            else:
                self.abort('px4_native_mission_mode_lost')
                return
            shortened = opt.route_cutoff_s is not None and sim-self.phase_started >= opt.route_cutoff_s
            if shortened or self.progress.route_complete:
                if shortened:
                    self.cutoff_exercised = True
                    self.emit('route_cutoff', duration_sim_s=sim-self.phase_started)
                elif self.progress.completed < len(plan.waypoint_sequences):
                    self.emit('route_end_confirmed', source='last_reached_and_following_item',
                              last_waypoint_sequence=plan.waypoint_sequences[-1],
                              current_sequence=self.progress.current_sequence,
                              observed_reached_count=self.progress.completed,
                              missing_reached_notifications=[x for x in plan.waypoint_sequences
                                                             if x not in self.progress.reached_sequences])
                self.hold()
                self.transition(self.machine.on_route_complete, sim_time_s=sim)

        def communication_timing(self):
            return dict(clock='wall', upload_timeout_wall_s=self.transport.upload_timeout_s(),
                        upload_retry_interval_wall_s=self.transport.upload_retry_interval_s(),
                        max_upload_retries=self.transport.MAX_UPLOAD_RETRIES,
                        heartbeat_interval_wall_s=self.transport.HEARTBEAT_INTERVAL_S,
                        mission_mode_ack_timeout_wall_s=10., scenario_watchdog_wall_s=opt.scenario_watchdog)

        def result(self):
            current = None
            if self.global_position is not None and self.global_position.lat_lon_valid:
                current = list(converter.geodetic_to_enu(GeodeticPoint(
                    self.global_position.lat, self.global_position.lon, map_origin[2]))[:2])
            switches = dict(pre_route_source='gnss', landing_source='gauss_markov_hil_gps',
                            gnss_params=dict(gnss_params), route_params=dict(route_params),
                            landing_params=landing_params, route_switch=self.route_switch,
                            param_confirmations=list(self.param_confirmations),
                            estimate_resets=list(self.estimate_resets),
                            landing_gnss_fused_sim_s=self.landing_gnss_confirmed_s,
                            gnss_fallback=self.fallback,
                            geofence=fence_params,
                            landing_ev_off_emitted=self.landing_ev_off_emitted,
                            landing_gnss_wait_timeout_s=LANDING_GNSS_TIMEOUT_S,
                            last_reported={n: self.transport.param_int32(n)
                                           for n in ('EKF2_GPS_CTRL', 'EKF2_EV_CTRL', 'EKF2_HGT_REF')})
            return dict(
                passed=mission_passed(self.machine.state, self.machine.failure, self.progress.route_complete),
                failure=self.machine.failure, final_state=self.machine.state, route_id=plan.route_id,
                mode=opt.mode, gnss_seed=opt.gnss_seed, truth_derived=False,
                profile=str(opt.profile) if opt.profile else None,
                communication_timing=self.communication_timing(),
                warmup_timing=dict(clock='wall', dwell_s=self.warmup.dwell_s, timeout_wall_s=self.warmup.timeout_s,
                                   freshness_s=dict(self.warmup.max_age_s)),
                ekf2_source_switches=switches,
                altitude_reference=dict(mode='px4_launch', launch_altitude_px4=self.launch_altitude_px4,
                                        mission_altitude_amsl=self.mission_altitude_amsl),
                route_start_recorded=self.route_seed is not None, cutoff_exercised=self.cutoff_exercised,
                hold_release_target_us=self.release.target_us if self.release is not None else None,
                navigation_backend='px4_native_mission', waypoint_completion_source='PX4_MISSION_ITEM_REACHED',
                mission_upload_accepted=self.transport.upload_complete, global_origin_confirmed=self.origin_confirmed,
                waypoints_completed=self.progress.completed, waypoints_total=len(plan.waypoint_sequences),
                target_altitude_takeoff_relative_m=opt.altitude, speed_m_s=opt.speed, current_enu_m=current,
                route_started_sim_s=self.machine.route_started_sim_s,
                route_finished_sim_s=self.machine.route_finished_sim_s,
                route_elapsed_sim_s=self.machine.route_elapsed_sim_s,
                elapsed_wall_s=time.monotonic()-self.started)

    rclpy.init(args=ros_args)
    node = Supervisor()
    result = None
    try:
        while rclpy.ok() and not node.finished:
            now = time.monotonic()
            if node.cleanup_deadline is not None and now >= node.cleanup_deadline:
                node.abort('cleanup_timeout')
                break
            if now-node.started >= opt.scenario_watchdog and node.cleanup_deadline is None:
                node.abort('scenario_timeout')
            node.publish_cleanup_deadline()
            rclpy.spin_once(node, timeout_sec=.1)
        if not node.finished:
            node.abort('scenario_timeout')
        result = node.result()
        node.emit('finished', passed=result['passed'])
        temporary = opt.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False)+'\n')
        temporary.replace(opt.output)
        print(json.dumps(json_safe(result), indent=2))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if result is not None and result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
