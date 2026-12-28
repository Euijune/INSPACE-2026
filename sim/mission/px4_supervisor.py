"""PX4 native-mission supervisor over MAVLink only (no ROS, no uXRCE-DDS). Python 3.6 compatible.

It uploads and observes a PX4 mission and switches EKF2 sources with parameters; it never generates control
setpoints. The same class runs on the companion computer of a closed-loop flight (beside the estimator, on the one
MAVLink link to PX4: TELEM2 on the flight controller, UDP to PX4 SITL) and on the desktop for recording flights.

Phases (``regain_sim.route.MissionStateMachine``), named after PX4's own modes in the documentation:

WARMUP            GNSS EKF2 profile confirmed, EKF origin set to the launch point, mission uploaded, then takeoff and
                  arm once PX4 telemetry has been ready for 2 s.
TAKEOFF           PX4 AUTO_TAKEOFF to ``altitude_m`` above PX4's launch altitude, then AUTO_LOITER (hold).
ROUTE_AUX_WARMUP  GNSS hold. The known start (PX4's position, climb and heading at the hold start) is written and handed
                  to the estimator once. closed-loop: wait until the estimator reports a geographically initialized,
                  accepted estimate. recording: wait ``hold_s`` or the ``hold_release`` event.
ROUTE_HANDOVER    closed-loop: EKF2 GNSS off, barometer height reference, external vision position, velocity and yaw.
ROUTE             PX4 AUTO_MISSION through the waypoints.
LAND_EV_WARMUP    closed-loop: hold; EKF2 straight back to GNSS only (GNSS position and height reference, external vision
                  off; the board stops its ODOMETRY at the same moment), until PX4's position agrees with GNSS.
LAND_HANDOVER     closed-loop: nothing left to switch (kept as a phase for the records).
LAND              PX4 AUTO_LAND until touchdown and disarm; then DONE.

MAVLink has no per-source EKF2 fusion flags (PX4's estimator_status_flags). The supervisor confirms a source switch
with the PARAM_VALUE echo of every switched parameter and then:
  * external vision in use: PX4's LOCAL_POSITION_NED stays within ``EV_FOLLOW_M`` of the newest external-vision
    position sent to PX4 for ``FOLLOW_S`` seconds;
  * GNSS in use: a 3D GNSS fix, EKF2's absolute horizontal position valid (ESTIMATOR_STATUS) and PX4's
    GLOBAL_POSITION_INT within ``max(GNSS_FOLLOW_M, 3 eph)`` of the GNSS fix (GPS_RAW_INT) for ``FOLLOW_S`` seconds.
PX4's position and height resets are read from its flight log after the flight (evaluation).

Time: the supervisor's clock is PX4's (time_boot_ms / time_usec of the newest message); in SITL lockstep that is the
simulation time, the same clock as the Gazebo camera stamps.
"""
from dataclasses import asdict
import json
import math
import numbers
from pathlib import Path
import time
from types import SimpleNamespace

from hold_release import HOLD_LIMIT_US, HoldRelease
import profiles
from route_seed import capture as capture_gnss_seed
from regain_sim.geodesy import GeodeticOrigin, GeodeticPoint, Wgs84Converter
from regain_sim.mission_transport import NativeMissionTransport
from regain_sim.native_mission import MissionHorizontalReference, MissionItem, build_mission
from regain_sim.readiness import WarmupReadiness
from regain_sim.record_io import RecordWriter
from regain_sim.route import MissionStateMachine, load_route

MODES = ('recording', 'closed-loop')
LANDING_GNSS_TIMEOUT_S = 150.
LANDING_CLEANUP_S = 260.
MISSION_ALTITUDE_COMMANDS = (16, 17)  # MAV_CMD_NAV_WAYPOINT, MAV_CMD_NAV_LOITER_UNLIM
HEALTH_MAX_AGE_S = 0.15               # newest estimator state no older than this for the handover
EV_FOLLOW_M = 1.0
EV_FRESH_S = 0.5                      # the newest external vision sent to PX4 is at most this old
GNSS_FOLLOW_M = 5.0
FOLLOW_S = 1.0
EV_CTRL_FLAGS = ((1, 'cs_ev_pos'), (2, 'cs_ev_hgt'), (4, 'cs_ev_vel'), (8, 'cs_ev_yaw'))

# MAVLink ESTIMATOR_STATUS_FLAGS (PX4 solution_status_flags)
EST_ATTITUDE, EST_VEL_HORIZ, EST_VEL_VERT, EST_POS_HORIZ_REL, EST_POS_HORIZ_ABS, EST_POS_VERT_ABS = 1, 2, 4, 8, 16, 32
EST_CONST_POS_MODE = 128   # also set while the vehicle is at rest
EST_LOCAL_OK = EST_ATTITUDE | EST_VEL_HORIZ | EST_VEL_VERT | EST_POS_HORIZ_REL | EST_POS_VERT_ABS
MAV_STATE_CRITICAL = 5
MAV_MODE_FLAG_SAFETY_ARMED = 128
MAV_LANDED_STATE_ON_GROUND = 1
# PX4 custom mode: main mode in bits 16-23, sub mode in bits 24-31
PX4_MAIN_AUTO = 4
PX4_AUTO_SUB = {2: 'AUTO_TAKEOFF', 3: 'AUTO_LOITER', 4: 'AUTO_MISSION', 5: 'AUTO_RTL', 6: 'AUTO_LAND'}
# Streams the supervisor needs on the link, Hz (MAV_CMD_SET_MESSAGE_INTERVAL, runtime only).
STREAMS = {'LOCAL_POSITION_NED': 30., 'GLOBAL_POSITION_INT': 20., 'ATTITUDE': 20.,
           'EXTENDED_SYS_STATE': 5., 'ESTIMATOR_STATUS': 5., 'GPS_RAW_INT': 5., 'GPS_GLOBAL_ORIGIN': 1.,
           'HOME_POSITION': 1.}


# ---- pure helpers (tested) ------------------------------------------------------------------------------------------
def px4_nav_state(custom_mode):
    """Navigation state name of a PX4 HEARTBEAT custom_mode."""
    custom_mode = int(custom_mode)
    main, sub = (custom_mode >> 16) & 0xFF, (custom_mode >> 24) & 0xFF
    if main == PX4_MAIN_AUTO:
        return PX4_AUTO_SUB.get(sub, 'AUTO_OTHER')
    return 'MAIN_{}'.format(main)


def horizontal_distance_m(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Equirectangular distance; exact enough for the metres the confirmations compare."""
    k = math.pi / 180.
    x = (lon2_deg - lon1_deg) * k * math.cos((lat1_deg + lat2_deg) * k / 2.)
    y = (lat2_deg - lat1_deg) * k
    return 6371008.8 * math.hypot(x, y)


def ev_ctrl_components(ev_ctrl):
    return [name for bit, name in EV_CTRL_FLAGS if int(ev_ctrl) & bit]


class Hysteresis(object):
    """True once a condition has held without a break for ``hold_s`` seconds (PX4 time)."""

    def __init__(self, hold_s):
        self.hold_s = float(hold_s)
        self.since = None

    def update(self, condition, now_s):
        if not condition:
            self.since = None
            return False
        if self.since is None:
            self.since = now_s
        return now_s - self.since >= self.hold_s

    def reset(self):
        self.since = None


def retarget_mission_altitude(items, altitude_m):
    from dataclasses import replace
    altitude = float(altitude_m)
    if not math.isfinite(altitude):
        raise ValueError('mission altitude must be finite')
    return tuple(replace(item, z=altitude) if int(item.command) in MISSION_ALTITUDE_COMMANDS else item
                 for item in items)


class NativeProgress(object):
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
        return (self.completed == len(self.waypoint_sequences) or
                (self.waypoint_sequences[-1] in self.reached_sequences and
                 self.current_sequence == self.waypoint_sequences[-1] + 1))


def encode_event(payload):
    def numeric(value):
        if isinstance(value, numbers.Real):
            return float(value)
        raise TypeError('unsupported event value: ' + type(value).__name__)
    return json.dumps(payload, default=numeric, allow_nan=False)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def failure_phase(current, armed):
    return 'LAND' if armed and current != 'LAND' else 'FAILED'


def mission_passed(state, failure, route_complete):
    return bool(state == 'DONE' and failure is None and route_complete)


def estimator_route_ready(payload, now_s):
    """Health of the estimator: initialized, ready, accepted and its newest state fresh (PX4 time)."""
    if not isinstance(payload, dict) or not all(payload.get(k) is True for k in
                                                ('geographic_initialized', 'ready', 'accepted')):
        return False
    stamp = payload.get('timestamp_sample_us')
    return isinstance(stamp, (int, float)) and math.isfinite(stamp) and -0.01 <= now_s - stamp / 1e6 <= HEALTH_MAX_AGE_S


# ---- PX4 state from MAVLink -------------------------------------------------------------------------------------------
class Px4State(object):
    """Newest PX4 telemetry the supervisor needs, from MAVLink messages; all times in PX4 seconds."""

    def __init__(self):
        self.time_s = None
        self.armed = False
        self.nav_state = None
        self.failsafe = False
        self.heartbeat_s = None
        self.local = None          # (t, x, y, z, vx, vy, vz)
        self.attitude = None       # (t, roll, pitch, yaw)
        self.global_position = None  # (t, lat, lon, alt_amsl, relative_alt)
        self.origin = None         # (lat, lon, alt)
        self.landed_state = None
        self.landed_s = None
        self.est_flags = None
        self.est_s = None
        self.gps = None            # (t, fix_type, lat, lon, alt, eph_m)
        self.home = None

    def _stamp(self, t):
        if t is not None and math.isfinite(t) and (self.time_s is None or t > self.time_s):
            self.time_s = t
        return t

    def now_s(self):
        return self.time_s if self.time_s is not None else 0.

    def update(self, msg):
        kind = msg.get_type()
        if kind == 'HEARTBEAT':
            if int(getattr(msg, 'autopilot', 12)) != 12:   # PX4 only
                return False
            self.armed = bool(int(msg.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED)
            self.nav_state = px4_nav_state(msg.custom_mode)
            self.failsafe = int(msg.system_status) == MAV_STATE_CRITICAL
            self.heartbeat_s = self.now_s()
        elif kind == 'LOCAL_POSITION_NED':
            t = self._stamp(msg.time_boot_ms / 1e3)
            self.local = (t, msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz)
        elif kind == 'ATTITUDE':
            t = self._stamp(msg.time_boot_ms / 1e3)
            self.attitude = (t, msg.roll, msg.pitch, msg.yaw)
        elif kind == 'GLOBAL_POSITION_INT':
            t = self._stamp(msg.time_boot_ms / 1e3)
            self.global_position = (t, msg.lat / 1e7, msg.lon / 1e7, msg.alt / 1e3, msg.relative_alt / 1e3)
        elif kind == 'GPS_GLOBAL_ORIGIN':
            self.origin = (msg.latitude / 1e7, msg.longitude / 1e7, msg.altitude / 1e3)
        elif kind == 'EXTENDED_SYS_STATE':
            self.landed_state = int(msg.landed_state)
            self.landed_s = self.now_s()
        elif kind == 'ESTIMATOR_STATUS':
            t = self._stamp(msg.time_usec / 1e6)
            self.est_flags = int(msg.flags)
            self.est_s = t
        elif kind == 'GPS_RAW_INT':
            t = self._stamp(msg.time_usec / 1e6)
            eph = msg.eph / 100. if msg.eph not in (0, 65535) else float('nan')
            self.gps = (t, int(msg.fix_type), msg.lat / 1e7, msg.lon / 1e7, msg.alt / 1e3, eph)
        elif kind == 'HOME_POSITION':
            self.home = (msg.latitude / 1e7, msg.longitude / 1e7, msg.altitude / 1e3)
        elif kind == 'HIGHRES_IMU':
            self._stamp(msg.time_usec / 1e6)
        elif kind == 'SYSTEM_TIME':
            self._stamp(msg.time_boot_ms / 1e3)
        else:
            return False
        return True

    def flag(self, bits):
        return self.est_flags is not None and (self.est_flags & bits) == bits

    def local_ok(self):
        # EST_CONST_POS_MODE is not a failure: PX4 sets it whenever the vehicle is at rest (on the pad).
        return (self.local is not None and self.flag(EST_LOCAL_OK)
                and all(math.isfinite(v) for v in self.local[1:]))

    def heading_ok(self):
        return self.attitude is not None and self.flag(EST_ATTITUDE) and math.isfinite(self.attitude[3])

    def global_ok(self):
        return self.global_position is not None and self.flag(EST_POS_HORIZ_ABS)

    def gnss_agrees(self):
        """GNSS fix and EKF2's global position within max(GNSS_FOLLOW_M, 3 eph) of it."""
        if self.gps is None or self.gps[1] < 3 or not self.global_ok():
            return False
        eph = self.gps[5] if math.isfinite(self.gps[5]) else 2.
        g = self.global_position
        return horizontal_distance_m(g[1], g[2], self.gps[2], self.gps[3]) <= max(GNSS_FOLLOW_M, 3. * eph)

    def origin_matches(self, origin):
        if self.origin is None:
            return False
        return all(math.isfinite(a) and abs(a - b) <= tol
                   for a, b, tol in zip(self.origin, origin, (2e-6, 2e-6, 1.0)))

    def seed_messages(self):
        """route_seed.capture inputs (EKF2 global position and heading) from GLOBAL_POSITION_INT and ATTITUDE."""
        if self.global_position is None or self.attitude is None:
            return None, None
        g, a = self.global_position, self.attitude
        valid = self.global_ok() and self.flag(EST_POS_VERT_ABS)
        glob = SimpleNamespace(lat=g[1], lon=g[2], alt=g[3], lat_lon_valid=valid, alt_valid=valid,
                               timestamp_sample=int(round(g[0] * 1e6)))
        local = SimpleNamespace(heading=a[3], heading_good_for_control=self.heading_ok(),
                                timestamp_sample=int(round(a[0] * 1e6)))
        return glob, local


# ---- geofence polygon ----------------------------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
FENCE_MISSION_TYPE = 1          # MAV_MISSION_TYPE_FENCE
FENCE_VERTEX_INCLUSION = 5001   # MAV_CMD_NAV_FENCE_POLYGON_VERTEX_INCLUSION
PX4_MAX_FENCE_VERTICES = 64     # PX4 dataman DM_KEY_FENCE_POINTS_MAX


def inside_polygon(point, polygon):
    """Even-odd rule; ``polygon``: [(east, north), ...] without the closing vertex."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def load_fence_polygon(geofence, route_id, required_points):
    """The route's inclusion polygon (``polygon_dir/<route>.json``, scripts/geofence/route_corridor.py); refuses a
    polygon with another margin, too many vertices for PX4, or one that leaves out the launch point or a waypoint."""
    path = Path(geofence['polygon_dir'])
    path = (path if path.is_absolute() else REPO_ROOT / path) / '{}.json'.format(route_id)
    payload = json.loads(path.read_text())
    polygon = [tuple(map(float, v)) for v in payload['polygon_enu_m']]
    margin = float(payload['margin_m'])
    wanted = geofence.get('polygon_margin_m')
    if wanted is not None and abs(margin - float(wanted)) > 1e-6:
        raise ValueError('{}: margin {} m, configuration asks for {} m'.format(path, margin, wanted))
    if not 3 <= len(polygon) <= PX4_MAX_FENCE_VERTICES:
        raise ValueError('{}: {} vertices (PX4 keeps 3 to {})'.format(path, len(polygon), PX4_MAX_FENCE_VERTICES))
    outside = [p for p in required_points if not inside_polygon(p, polygon)]
    if outside:
        raise ValueError('{}: launch point or waypoints outside the polygon: {}'.format(path, outside[:3]))
    return dict(file=str(path.relative_to(REPO_ROOT)) if REPO_ROOT in path.parents else str(path),
                margin_m=margin, polygon_enu_m=polygon)


def fence_items(polygon_enu_m, reference):
    """PX4 inclusion-polygon fence items; vertices projected like the mission waypoints (``reference``)."""
    items = []
    for east, north in polygon_enu_m:
        lat, lon = reference.waypoint_lat_lon(east, north)
        items.append(MissionItem(command=FENCE_VERTEX_INCLUSION, frame=0, param1=float(len(polygon_enu_m)),
                                 param2=0., param3=0., param4=0., x=lat, y=lon, z=0.))
    return items


# ---- supervisor ---------------------------------------------------------------------------------------------------
class MissionSupervisor(object):
    """``opt``: the options of ``parse_arguments()``. ``transport``: NativeMissionTransport on the PX4 link.
    ``io``: object with ``publish_event(text)``, ``publish_progress(text)``, ``publish_known_start(seed_dict)``,
    ``health()`` (estimator health dict or None) and ``latest_ev()`` ((timestamp_sample_us, north, east) or None)."""

    def __init__(self, opt, transport, io):
        self.opt = opt
        self.transport = transport
        self.io = io
        px4_config = json.loads(Path(opt.px4_config).read_text())
        ekf2 = px4_config['ekf2_profiles']
        self.gnss_params = ekf2['gnss']
        self.route_params = ekf2['route_external_vision']
        self.landing_params = {'LAND_EV_WARMUP': ekf2['landing_gnss'], 'LAND_HANDOVER': ekf2['landing_gnss']}
        self.geofence = px4_config.get('geofence')
        self.gnss_only = opt.mode == 'recording'
        env = json.loads(Path(opt.environment_resolution).read_text())
        self.map_origin = tuple(env['origin'])
        self.spawn = tuple(env['spawn_enu_m'])
        self.converter = Wgs84Converter(GeodeticOrigin(*self.map_origin))
        launch_global = self.converter.enu_to_geodetic(self.spawn)
        self.launch_global = launch_global
        self.ekf_origin = (launch_global.latitude_deg, launch_global.longitude_deg, launch_global.altitude_m)
        self.route = load_route(Path(opt.route_manifest), altitude_m=opt.altitude, speed_m_s=opt.speed)
        self.profile_points = profiles.load_profile(opt.profile, self.route.route_id) if opt.profile else None
        self.plan = self.plan_at(*self.ekf_origin[:2])
        self.fence_params = None
        if self.geofence is not None and opt.mode == 'closed-loop':
            farthest = max(math.hypot(x - self.spawn[0], y - self.spawn[1])
                           for x, y in self.route.absolute_waypoints_enu_m)
            self.fence_params = dict(GF_MAX_HOR_DIST=round(farthest + float(self.geofence['horizontal_margin_m']), 1),
                                     GF_MAX_VER_DIST=round(opt.altitude + float(self.geofence['vertical_margin_m']), 1))
        self.fence_polygon = None
        if self.geofence is not None and opt.mode == 'closed-loop' and self.geofence.get('polygon_dir'):
            self.fence_polygon = load_fence_polygon(self.geofence, self.route.route_id,
                                                    [tuple(self.spawn[:2])] + list(self.route.absolute_waypoints_enu_m))
        self.fence_polygon_confirmed = self.fence_polygon is None
        self.fence_upload_started = False
        self.upload_reference = None
        self.output_dir = Path(opt.output).parent
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state = Px4State()
        self.machine = MissionStateMachine()
        self.progress = NativeProgress(self.plan.waypoint_sequences)
        self.started = time.monotonic()
        self.phase_started = 0.
        self.finished = False
        self.result_payload = None
        self.cleanup_deadline = None
        self.landed_since = None
        self.landed_armed_seen = False
        self.failsafe_in_land = False
        self.native_message_errors = 0
        self.anchored = False
        self.upload_started = False
        self.origin_confirmed = False
        self.last_command = {}
        self.takeoff_dwell = None
        self.mission_started = False
        self.mission_command_time = None
        self.launch_altitude_px4 = None
        self.altitude_history = []
        self.mission_items = self.plan.items
        self.mission_altitude_amsl = None
        self.warmup = WarmupReadiness(dwell_s=opt.warmup_dwell, timeout_s=opt.warmup_timeout)
        self.param_requested = {}
        self.param_confirmations = []
        self.gnss_params_emitted = False
        self.route_switch = None
        self.landing_gnss_confirmed_s = None
        self.landing_ev_off_emitted = False
        self.hold_seed = None
        self.route_seed = None
        self.cutoff_exercised = False
        self.fallback = None
        self.fence_confirmed = self.fence_params is None
        self.ev_fresh_sim = None
        self.ev_follow = Hysteresis(FOLLOW_S)
        self.gnss_follow = Hysteresis(FOLLOW_S)
        self.params_confirmed_s = None
        self.release = (HoldRelease(opt.hold_release, self.output_dir / 'route_schedule.json')
                        if getattr(opt, 'hold_release', None) is not None else None)
        self.event_file = self.output_dir / 'native_mission_events.csv'
        self.native_file = self.output_dir / 'native_progress.csv'
        self.write_mission('requested', self.plan.horizontal_reference, self.plan.items)
        self.emit('state', state='WARMUP', mode=opt.mode)

    # ---- planning and records ----------------------------------------------------------------------------
    def plan_at(self, ref_lat, ref_lon):
        opt = self.opt
        reference = MissionHorizontalReference(ref_lat, ref_lon, *self.spawn[:2])
        if self.profile_points is not None:
            return profiles.build_profile_mission(self.route, self.profile_points, self.map_origin, self.spawn[2],
                                                  opt.arrival_radius, reference)
        return build_mission(self.route, self.map_origin, self.spawn[2], altitude_m=opt.altitude, speed_m_s=opt.speed,
                             arrival_radius_m=opt.arrival_radius, horizontal_reference=reference)

    def sim(self):
        return self.state.now_s()

    def emit(self, event, **details):
        payload = dict(event=event, flight_state=self.machine.state, sim_time_s=self.sim(),
                       receipt_sim_us=int(self.sim() * 1e6), wall_monotonic_s=time.monotonic(),
                       route_id=self.plan.route_id, waypoint_index=self.progress.completed,
                       navigation_backend='px4_native_mission', **details)
        data = encode_event(payload)
        self.io.publish_event(data)
        with RecordWriter(self.event_file, append=True) as stream:
            stream.write(data + '\n')

    def write_mission(self, source, reference, items):
        opt = self.opt
        payload = {'navigation_backend': 'px4_native_mission', 'ekf_origin': self.ekf_origin,
                   'map_origin': self.map_origin, 'horizontal_projection': 'px4_azimuthal_equidistant',
                   'horizontal_reference_source': source,
                   'altitude_reference': {'mode': 'px4_launch', 'launch_altitude_px4': self.launch_altitude_px4,
                                          'mission_altitude_amsl': self.mission_altitude_amsl,
                                          'altitude_above_launch_m': opt.altitude},
                   'profile': str(opt.profile) if opt.profile else None,
                   'mission': {'route_id': self.plan.route_id, 'waypoint_sequences': list(self.plan.waypoint_sequences),
                               'horizontal_reference': asdict(reference),
                               'terminal_sequence': self.plan.terminal_sequence,
                               'items': [asdict(item) for item in items]}}
        (self.output_dir / 'native_mission.json').write_text(
            json.dumps(json_safe(payload), indent=2, allow_nan=False) + '\n')

    def transition(self, method, **kw):
        previous = self.machine.state
        method(**kw)
        self.phase_started = self.sim()
        self.emit('state', previous=previous, state=self.machine.state)
        if self.machine.state == 'ROUTE':
            self.capture_route_start()

    def seed_at(self, phase, boundary_sim_us):
        glob, local = self.state.seed_messages()
        return capture_gnss_seed(
            self.converter, glob, local, receipt_sim_us=round(self.sim() * 1e6), boundary_sim_us=boundary_sim_us,
            phase=phase, gnss_fused=self.state.gnss_agrees(), gnss_seed=self.opt.gnss_seed,
            launch_altitude_px4=self.launch_altitude_px4, launch_up_m=self.spawn[2])

    def write_seed(self, name, payload):
        with (self.output_dir / name).open('x') as stream:
            stream.write(json.dumps(payload, indent=2, allow_nan=False) + '\n')
        self.emit('ekf2_start_point', **payload)

    def capture_hold_start(self):
        if self.hold_seed is not None:
            return True
        boundary = round(self.phase_started * 1e6)
        seed = self.seed_at('ROUTE_AUX_WARMUP', boundary)
        if seed is None or not seed['gnss_fused'] or seed['timestamp_sample_us'] < boundary:
            return False
        seed['takeoff_complete_timestamp_us'] = boundary
        seed['source'] = 'px4_mavlink_global_position_int'
        self.hold_seed = seed
        self.write_seed('hold_start_ekf2.json', seed)
        self.io.publish_known_start(seed)
        return True

    def capture_route_start(self):
        self.route_seed = self.seed_at('ROUTE', round(self.phase_started * 1e6))
        if self.route_seed is not None:
            self.route_seed['takeoff_complete_timestamp_us'] = self.hold_seed['takeoff_complete_timestamp_us']
            self.write_seed('route_start_ekf2.json', self.route_seed)
        else:
            self.emit('ekf2_route_start_unavailable', truth_derived=False, pre_route_source='gnss',
                      gnss_seed=self.opt.gnss_seed)

    # ---- inputs --------------------------------------------------------------------------------------------
    def on_mavlink(self, msg):
        """Every message read from the PX4 link (the caller reads the link)."""
        kind = msg.get_type()
        known = self.state.update(msg)
        self.transport.feed(msg)
        if not known:
            return
        now = self.sim()
        wall = time.monotonic()   # readiness freshness: receipt on the wall clock, samples on PX4's clock
        if kind == 'LOCAL_POSITION_NED':
            self.warmup.update('odometry', valid=all(math.isfinite(v) for v in self.state.local[1:]),
                               sample_s=self.state.local[0], now_s=wall)
            self.warmup.update('local_position', valid=self.ground_position_ready(), sample_s=self.state.local[0],
                               now_s=wall)
        elif kind == 'HEARTBEAT':
            self.warmup.update('status', valid=not self.state.failsafe, sample_s=now, now_s=wall)
        elif kind == 'EXTENDED_SYS_STATE':
            self.warmup.update('landed', valid=self.state.landed_state == MAV_LANDED_STATE_ON_GROUND, sample_s=now,
                               now_s=wall)
            armed = self.state.armed
            if (self.machine.state == 'LAND' and not self.landed_armed_seen and armed
                    and self.state.landed_state == MAV_LANDED_STATE_ON_GROUND):
                self.landed_armed_seen = True
                self.emit('touchdown_observed_while_armed')
        elif kind == 'ESTIMATOR_STATUS':
            self.warmup.update('fusion', valid=self.gnss_fusion_ready(), sample_s=self.state.est_s, now_s=wall)
        elif kind == 'GLOBAL_POSITION_INT':
            g = self.state.global_position
            if self.state.global_ok() and math.isfinite(g[3]):
                self.altitude_history.append((g[0], g[3]))
                del self.altitude_history[:-200]
            else:
                self.altitude_history = []

    def waiting(self, gate, now):
        """Every 5 s (wall) while WARMUP waits: which gate, and the PX4 state behind it."""
        if now - self.last_command.get('waiting', -math.inf) < 5.:
            return
        self.last_command['waiting'] = now
        st = self.state
        self.emit('warmup_waiting', gate=gate, estimator_flags=st.est_flags, local_ok=st.local_ok(),
                  heading_ok=st.heading_ok(), global_ok=st.global_ok(), gnss_agrees=st.gnss_agrees(),
                  gps_fix=st.gps[1] if st.gps else None, origin=list(st.origin) if st.origin else None,
                  readiness=list(self.warmup.reasons))

    def ground_position_ready(self):
        return self.state.local_ok() and self.state.heading_ok() and self.state.global_ok()

    def gnss_fusion_ready(self):
        return self.state.gnss_agrees() and self.state.local_ok()

    # ---- PX4 commands --------------------------------------------------------------------------------------
    def command(self, command, params, period=1.):
        now = time.monotonic()
        key = (command, tuple('nan' if math.isnan(x) else x for x in params))
        if now - self.last_command.get(key, -math.inf) < period:
            return
        self.transport.command(command, params, now_wall_s=now)
        self.last_command[key] = now
        self.emit('native_command', command=command, params=[x if math.isfinite(x) else None for x in params])

    def hold(self):
        self.command(176, [1., 4., 3., 0., 0., 0., 0.])

    def request_param(self, name, value, now):
        """Ask PX4 for one parameter once per second until PARAM_VALUE confirms it (int32 or float)."""
        is_int = isinstance(value, int) and not isinstance(value, bool)
        reported = self.transport.param_int32(name) if is_int else self.transport.param_float(name)
        if reported is not None and (reported == value if is_int
                                     else abs(reported - float(value)) <= 1e-3 * max(1., abs(float(value)))):
            if self.param_requested.get(name) == value:
                self.param_requested.pop(name, None)
                self.param_confirmations.append({'param': name, 'value': value, 'sim_time_s': self.sim(),
                                                 'phase': self.machine.state})
                self.emit('px4_param_confirmed', param=name, value=value)
            return True
        key = ('param', name, value)
        if now - self.last_command.get(key, -math.inf) >= 1.:
            if is_int:
                self.transport.set_param_int32(name, value)
            else:
                self.transport.set_param_float(name, float(value))
            self.last_command[key] = now
            self.param_requested[name] = value
            self.emit('px4_param_set', param=name, value=value)
        return False

    def request_params(self, values, now):
        return all([self.request_param(name, value, now) for name, value in values.items()])

    def gnss_profile_confirmed(self, now):
        if self.transport.target_system is None or self.transport.target_component is None:
            return False
        confirmed = self.request_params(self.gnss_params, now)
        if confirmed and not self.gnss_params_emitted:
            self.gnss_params_emitted = True
            self.emit('gnss_pre_route_params_confirmed', params=dict(self.gnss_params))
        return confirmed

    def estimator_ready(self, sim):
        return (estimator_route_ready(self.io.health(), sim) and self.state.local_ok()
                and self.state.est_s is not None and 0 <= sim - self.state.est_s <= 1.5)

    def ev_followed(self):
        """PX4's local position within EV_FOLLOW_M of the newest external-vision position sent to it."""
        ev = self.io.latest_ev()
        if ev is None or self.state.local is None or not self.state.flag(EST_POS_HORIZ_REL):
            return False
        if not 0 <= self.sim() - ev[0] / 1e6 <= EV_FRESH_S:
            return False
        return math.hypot(self.state.local[1] - ev[1], self.state.local[2] - ev[2]) <= EV_FOLLOW_M

    def route_handover(self, state, now, sim):
        ready = self.estimator_ready(sim)
        if state == 'ROUTE_AUX_WARMUP':
            return ready and self.state.gnss_agrees()
        if self.route_switch is None:
            self.route_switch = dict(started_sim_s=sim, params=dict(self.route_params),
                                     confirmation='param_value_and_local_position_follows_ev',
                                     ev_components=ev_ctrl_components(self.route_params.get('EKF2_EV_CTRL', 15)))
            self.ev_follow.reset()
        if not self.request_params(self.route_params, now):
            return False
        self.route_switch.setdefault('params_confirmed_sim_s', sim)
        # PX4 follows the external vision for FOLLOW_S without a break; the estimator is ready at the switch itself
        # (its newest state is fresh only between outputs, as in the hold).
        followed = self.ev_follow.update(self.ev_followed(), sim)
        if not (followed and ready):
            return False
        if 'ev_fused_sim_s' not in self.route_switch:
            self.route_switch.update(ev_fused_sim_s=sim)
            self.emit('route_switch', switch=json_safe(self.route_switch))
        return True

    def landing_handover(self, state, now, sim):
        if not self.request_params(self.landing_params.get(state, {}), now):
            self.gnss_follow.reset()
            return False
        if state == 'LAND_EV_WARMUP':
            ready = self.gnss_follow.update(self.state.gnss_agrees() and self.state.local_ok(), sim)
            if ready and self.landing_gnss_confirmed_s is None:
                self.landing_gnss_confirmed_s = sim
                self.emit('landing_gnss_fused', confirmation='param_value_and_global_position_follows_gnss')
            return ready
        if state == 'LAND_HANDOVER' and not self.landing_ev_off_emitted:
            self.landing_ev_off_emitted = True
            self.emit('landing_ev_off')
        return True

    def px4_launch_altitude(self):
        history = self.altitude_history
        if not history:
            return None
        newest = history[-1][0]
        window = [alt for stamp, alt in history if newest - stamp <= 1.0]
        if newest - history[0][0] < 1.0 or max(window) - min(window) >= 0.5:
            return None
        return float(window[-1])

    def mission_altitude(self):
        if self.launch_altitude_px4 is None:
            return self.launch_global.altitude_m + self.opt.altitude
        return self.launch_altitude_px4 + self.opt.altitude

    def abort(self, reason):
        if self.finished:
            return
        previous = self.machine.state
        self.machine.failure = self.machine.failure or reason
        if previous == 'LAND' and reason not in ('landing_timeout', 'cleanup_timeout'):
            if self.cleanup_deadline is None:
                self.cleanup_deadline = time.monotonic() + LANDING_CLEANUP_S + 30.
            return
        armed = self.state.armed
        self.machine.state = failure_phase(previous, armed)
        if armed and previous in ('ROUTE', 'ROUTE_HANDOVER'):
            self.machine.state = 'LAND_EV_WARMUP'
        if previous == 'ROUTE':
            self.machine.route_finished_sim_s = self.sim()
        self.phase_started = self.sim()
        if self.machine.state == 'LAND':
            self.cleanup_deadline = time.monotonic() + LANDING_CLEANUP_S + 30.
        self.emit('state', previous=previous, state=self.machine.state, reason=reason)
        self.finished = self.machine.state == 'FAILED'

    def gnss_fallback(self, trigger, sim, **details):
        local = self.state.local
        self.fallback = dict(trigger=trigger, sim_s=sim, route_elapsed_s=sim - self.phase_started,
                             px4_local_xyz_m=list(local[1:4]) if local else None, **details)
        self.emit('gnss_fallback', **json_safe(self.fallback))
        self.abort('gnss_fallback:' + trigger)

    # ---- main loop -----------------------------------------------------------------------------------------
    def native_messages(self):
        for msg in self.transport.poll(time.monotonic()):
            kind = msg.get_type()
            if kind in ('MISSION_CURRENT', 'MISSION_ITEM_REACHED', 'MISSION_ACK', 'COMMAND_ACK', 'STATUSTEXT',
                        'GPS_GLOBAL_ORIGIN', 'PARAM_VALUE'):
                payload = dict(msg.to_dict(), receipt_sim_us=int(self.sim() * 1e6), phase=self.machine.state)
                data = json.dumps(json_safe(payload), default=str)
                self.io.publish_progress(data)
                with RecordWriter(self.native_file, append=True) as stream:
                    stream.write(data + '\n')
            if kind == 'MISSION_CURRENT':
                self.progress.current(msg.seq)
            elif kind == 'MISSION_ITEM_REACHED' and self.machine.state == 'ROUTE':
                if self.progress.reached(msg.seq):
                    self.emit('waypoint_arrival', native_sequence=int(msg.seq), source='PX4_MISSION_ITEM_REACHED')

    def tick(self):
        """Call every ~50 ms (wall)."""
        if self.finished:
            return
        try:
            self._tick()
        except Exception as exc:
            self.abort('native_mission_error:' + repr(exc))
        now = time.monotonic()
        if self.cleanup_deadline is not None and now >= self.cleanup_deadline:
            self.abort('cleanup_timeout')
        if now - self.started >= self.opt.scenario_watchdog and self.cleanup_deadline is None:
            self.abort('scenario_timeout')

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
        armed = self.state.armed if self.state.heartbeat_s is not None else True
        if state == 'LAND':
            self.land_tick(sim, armed)
            return
        if (self.state.heartbeat_s is None or sim - self.state.heartbeat_s > 2.5 or self.state.local is None
                or sim - self.state.local[0] > 1.):
            self.abort('px4_telemetry_stale')
            return
        if not armed:
            self.abort('px4_disarmed_before_mission_complete')
            return
        if self.state.failsafe:
            if state in ('LAND_EV_WARMUP', 'LAND_HANDOVER'):
                if not self.failsafe_in_land:
                    self.failsafe_in_land = True
                    self.emit('px4_failsafe_during_landing')
            else:
                self.abort('px4_failsafe')
                return
        if state == 'TAKEOFF':
            if sim - self.phase_started > self.opt.takeoff_timeout:
                self.abort('takeoff_timeout')
            elif self.state.nav_state == 'AUTO_LOITER':
                if self.takeoff_dwell is None:
                    self.takeoff_dwell = sim
                elif sim - self.takeoff_dwell >= 2.:
                    self.transition(self.machine.on_takeoff_reached, sim_time_s=sim)
            elif self.state.nav_state != 'AUTO_TAKEOFF':
                self.command(22, [0., 0., 0., math.nan, math.nan, math.nan, self.mission_altitude()])
            return
        if state in ('ROUTE_AUX_WARMUP', 'ROUTE_HANDOVER', 'LAND_EV_WARMUP', 'LAND_HANDOVER'):
            self.handover_tick(state, now, sim)
            return
        if state == 'ROUTE':
            self.route_tick(now, sim)

    def warmup_tick(self, now, sim):
        if not self.anchored and now - self.started > 90.:
            self.abort('native_preflight_timeout')
            return
        if self.state.heartbeat_s is None or self.state.local is None or self.state.landed_state is None:
            return
        if not self.anchored:
            self.anchored = True
            self.warmup.start(now_s=now)
            self.emit('launch_anchor', launch_ned_m=list(self.state.local[1:4]))
        readiness = None
        if not self.state.armed:
            readiness = self.warmup.status(now_s=now, now_sim_s=sim)
            if readiness == 'timeout':
                self.emit('warmup_readiness_failed', reasons=list(self.warmup.reasons))
                self.abort('warmup_readiness_timeout')
                return
        if not self.gnss_profile_confirmed(now):
            return
        if not self.fence_confirmed:
            if not self.request_params(self.fence_params, now):
                return
            self.fence_confirmed = True
            self.emit('geofence_confirmed', params=dict(self.fence_params), source=self.geofence.get('note'))
        if not self.ground_position_ready():
            self.waiting('ground_position', now)
            return
        if self.transport.target_system is None or self.transport.target_component is None:
            return
        if not self.state.origin_matches(self.ekf_origin):
            self.waiting('ekf_origin', now)
            if now - self.last_command.get('origin', -math.inf) > 1.:
                self.transport.set_global_origin(*self.ekf_origin)
                # GPS_GLOBAL_ORIGIN is streamed only when it changes: ask for it (MAV_CMD_REQUEST_MESSAGE)
                self.transport.command(512, [49., 0., 0., 0., 0., 0., 0.], now_wall_s=now)
                self.last_command['origin'] = now
            return
        if not self.origin_confirmed:
            self.origin_confirmed = True
            self.emit('global_origin_confirmed', origin=list(self.ekf_origin))
        if not self.upload_started:
            launch_altitude = self.px4_launch_altitude()
            if launch_altitude is None:
                return
            self.launch_altitude_px4 = launch_altitude
            self.mission_altitude_amsl = self.mission_altitude()
            upload_plan = self.plan_at(*self.state.origin[:2])
            if self.profile_points is not None:
                self.mission_items = profiles.anchor_profile_altitudes(
                    upload_plan, self.mission_altitude_amsl - self.opt.altitude, self.map_origin[2] + self.spawn[2])
            else:
                self.mission_items = retarget_mission_altitude(upload_plan.items, self.mission_altitude_amsl)
            self.emit('mission_altitude_reference', reference='px4_launch', launch_altitude_px4=self.launch_altitude_px4,
                      mission_altitude_amsl=self.mission_altitude_amsl, altitude_above_launch_m=self.opt.altitude)
            self.upload_reference = upload_plan.horizontal_reference
            self.write_mission('gps_global_origin', upload_plan.horizontal_reference, self.mission_items)
            self.transport.start_upload(self.mission_items, now)
            self.emit('native_communication_timing', policy=self.communication_timing())
            self.upload_started = True
        if not self.transport.upload_complete:
            return
        if not self.fence_polygon_confirmed:
            if not self.fence_upload_started:
                self.transport.start_upload(fence_items(self.fence_polygon['polygon_enu_m'], self.upload_reference),
                                            now, mission_type=FENCE_MISSION_TYPE)
                self.fence_upload_started = True
                return
            self.fence_polygon_confirmed = True
            self.emit('geofence_polygon_confirmed', file=self.fence_polygon['file'],
                      vertices=len(self.fence_polygon['polygon_enu_m']), margin_m=self.fence_polygon['margin_m'])
        if self.state.armed:
            self.transition(self.machine.on_armed)
            return
        if readiness != 'ready':
            return
        self.command(22, [0., 0., 0., math.nan, math.nan, math.nan, self.mission_altitude()])
        self.command(400, [1., 0., 0., 0., 0., 0., 0.])

    def land_tick(self, sim, armed):
        if self.state.failsafe and not self.failsafe_in_land:
            self.failsafe_in_land = True
            self.machine.failure = self.machine.failure or 'px4_failsafe_during_landing'
            self.emit('px4_failsafe_during_landing')
        landed = (self.state.landed_s is not None and sim - (self.state.heartbeat_s or -1e9) <= 2.5
                  and self.state.landed_state == MAV_LANDED_STATE_ON_GROUND and not armed
                  and 0 <= sim - self.state.landed_s <= 2.5)
        if landed:
            if not self.landed_armed_seen and self.machine.failure is None:
                self.machine.failure = 'px4_disarmed_before_touchdown'
                self.emit('px4_disarmed_before_touchdown')
            if self.landed_since is None:
                self.landed_since = sim
            elif sim - self.landed_since >= 1.:
                self.transition(self.machine.on_landed)
                if self.machine.failure:
                    self.machine.state = 'FAILED'
                    self.emit('state', previous='DONE', state='FAILED', reason=self.machine.failure)
                self.finished = True
            return
        self.landed_since = None
        if sim - self.phase_started > self.opt.landing_timeout:
            self.abort('landing_timeout')
        elif self.state.nav_state != 'AUTO_LAND':
            self.command(21, [0., 0., 0., math.nan, math.nan, math.nan, math.nan])

    def handover_tick(self, state, now, sim):
        opt = self.opt
        self.hold()
        landing = state in ('LAND_EV_WARMUP', 'LAND_HANDOVER')
        if landing and self.gnss_only:
            if not self.state.gnss_agrees():
                if sim - self.phase_started > opt.handover_timeout:
                    self.abort('landing_gnss_timeout')
                return
        elif landing:
            if not self.landing_handover(state, now, sim):
                limit = LANDING_GNSS_TIMEOUT_S if state == 'LAND_EV_WARMUP' else opt.handover_timeout
                if sim - self.phase_started > limit:
                    self.abort('landing_' + state.lower() + '_timeout')
                return
        hold_elapsed = sim - self.phase_started
        if state == 'ROUTE_AUX_WARMUP':
            if not self.capture_hold_start():
                if self.release is not None:
                    expired = round(hold_elapsed * 1e6) >= HOLD_LIMIT_US
                else:
                    expired = hold_elapsed >= (opt.handover_timeout if self.gnss_only else opt.initialization_timeout_s)
                if expired:
                    self.abort('hold_release_timeout' if self.release is not None else
                               'gnss_hold_seed_unavailable' if self.gnss_only else 'map_initialization_timeout')
                return
            if self.release is not None:
                now_us = round(sim * 1e6)
                hold_us = round(self.phase_started * 1e6)
                if self.release.hold_expired(hold_us, now_us):
                    self.release.observe(hold_us, now_us)
                    if self.release.target_us is None:
                        self.abort('hold_release_timeout')
                        return
                if not self.release.allows_handover(now_us):
                    return
            elif opt.hold_s is not None and hold_elapsed < opt.hold_s:
                return
        if self.gnss_only and state == 'ROUTE_HANDOVER':
            boundary = round(sim * 1e6)
            if self.release is not None and boundary < self.release.target_us:
                return
            if self.seed_at('ROUTE', boundary) is None or not self.state.gnss_agrees():
                if sim - self.phase_started > opt.handover_timeout:
                    self.abort('gnss_route_seed_unavailable')
                return
        elif not self.gnss_only and state in ('ROUTE_AUX_WARMUP', 'ROUTE_HANDOVER'):
            if state == 'ROUTE_AUX_WARMUP' and hold_elapsed >= opt.initialization_timeout_s:
                self.abort('map_initialization_timeout')
                return
            if not self.route_handover(state, now, sim):
                if state == 'ROUTE_HANDOVER' and sim - self.phase_started > opt.handover_timeout:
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

    def route_tick(self, now, sim):
        opt = self.opt
        if sim - self.phase_started > opt.route_timeout:
            self.abort('route_timeout')
            return
        if opt.gnss_fallback_at_route_s is not None and sim - self.phase_started >= opt.gnss_fallback_at_route_s:
            self.gnss_fallback('scheduled_test', sim)
            return
        if opt.ev_watchdog_s is not None:
            health = self.io.health()
            stamp = health.get('timestamp_sample_us') if isinstance(health, dict) else None
            if isinstance(stamp, (int, float)) and math.isfinite(stamp) and stamp > 0:
                self.ev_fresh_sim = stamp / 1e6
            age = sim - (self.ev_fresh_sim if self.ev_fresh_sim is not None else self.phase_started)
            if age > opt.ev_watchdog_s:
                self.gnss_fallback('estimator_output_lost', sim, output_age_s=age)
                return
        if self.state.nav_state == 'AUTO_MISSION':
            self.mission_started = True
        elif not self.mission_started and now - self.mission_command_time < 10.:
            self.command(176, [1., 4., 4., 0., 0., 0., 0.])
        else:
            self.abort('px4_native_mission_mode_lost')
            return
        shortened = opt.route_cutoff_s is not None and sim - self.phase_started >= opt.route_cutoff_s
        if shortened or self.progress.route_complete:
            if shortened:
                self.cutoff_exercised = True
                self.emit('route_cutoff', duration_sim_s=sim - self.phase_started)
            elif self.progress.completed < len(self.plan.waypoint_sequences):
                self.emit('route_end_confirmed', source='last_reached_and_following_item',
                          last_waypoint_sequence=self.plan.waypoint_sequences[-1],
                          current_sequence=self.progress.current_sequence,
                          observed_reached_count=self.progress.completed,
                          missing_reached_notifications=[x for x in self.plan.waypoint_sequences
                                                         if x not in self.progress.reached_sequences])
            self.hold()
            self.transition(self.machine.on_route_complete, sim_time_s=sim)

    def communication_timing(self):
        return dict(clock='wall', upload_timeout_wall_s=self.transport.upload_timeout_s(),
                    upload_retry_interval_wall_s=self.transport.upload_retry_interval_s(),
                    max_upload_retries=self.transport.MAX_UPLOAD_RETRIES,
                    heartbeat_interval_wall_s=self.transport.HEARTBEAT_INTERVAL_S,
                    mission_mode_ack_timeout_wall_s=10., scenario_watchdog_wall_s=self.opt.scenario_watchdog)

    def result(self):
        opt = self.opt
        current = None
        if self.state.global_ok():
            g = self.state.global_position
            current = list(self.converter.geodetic_to_enu(GeodeticPoint(g[1], g[2], self.map_origin[2]))[:2])
        switches = dict(pre_route_source='gnss', landing_source='gnss', gnss_params=dict(self.gnss_params),
                        route_params=dict(self.route_params), landing_params=self.landing_params,
                        route_switch=self.route_switch, param_confirmations=list(self.param_confirmations),
                        estimate_resets='px4_flight_log', landing_gnss_fused_sim_s=self.landing_gnss_confirmed_s,
                        gnss_fallback=self.fallback, geofence=self.fence_params,
                        geofence_polygon=None if self.fence_polygon is None else dict(
                            file=self.fence_polygon['file'], margin_m=self.fence_polygon['margin_m'],
                            vertices=len(self.fence_polygon['polygon_enu_m']), uploaded=self.fence_polygon_confirmed),
                        landing_ev_off_emitted=self.landing_ev_off_emitted,
                        landing_gnss_wait_timeout_s=LANDING_GNSS_TIMEOUT_S,
                        last_reported={n: self.transport.param_int32(n)
                                       for n in ('EKF2_GPS_CTRL', 'EKF2_EV_CTRL', 'EKF2_HGT_REF')},
                        transport='mavlink')
        return dict(
            passed=mission_passed(self.machine.state, self.machine.failure, self.progress.route_complete),
            failure=self.machine.failure, final_state=self.machine.state, route_id=self.plan.route_id,
            mode=opt.mode, gnss_seed=opt.gnss_seed, truth_derived=False,
            profile=str(opt.profile) if opt.profile else None, communication_timing=self.communication_timing(),
            warmup_timing=dict(clock='wall', dwell_s=self.warmup.dwell_s, timeout_wall_s=self.warmup.timeout_s,
                               freshness_s=dict(self.warmup.max_age_s)),
            ekf2_source_switches=switches,
            altitude_reference=dict(mode='px4_launch', launch_altitude_px4=self.launch_altitude_px4,
                                    mission_altitude_amsl=self.mission_altitude_amsl),
            route_start_recorded=self.route_seed is not None, cutoff_exercised=self.cutoff_exercised,
            hold_release_target_us=self.release.target_us if self.release is not None else None,
            navigation_backend='px4_native_mission', waypoint_completion_source='PX4_MISSION_ITEM_REACHED',
            mission_upload_accepted=self.transport.upload_complete, global_origin_confirmed=self.origin_confirmed,
            waypoints_completed=self.progress.completed, waypoints_total=len(self.plan.waypoint_sequences),
            target_altitude_takeoff_relative_m=opt.altitude, speed_m_s=opt.speed, current_enu_m=current,
            route_started_sim_s=self.machine.route_started_sim_s,
            route_finished_sim_s=self.machine.route_finished_sim_s,
            route_elapsed_sim_s=self.machine.route_elapsed_sim_s, elapsed_wall_s=time.monotonic() - self.started)

    def finish(self):
        """Write mission_result.json (and return it). Call once the supervisor is finished or stopped."""
        if not self.finished:
            self.abort('scenario_timeout')
        result = self.result()
        self.emit('finished', passed=result['passed'])
        out = Path(self.opt.output)
        temporary = out.with_suffix('.tmp')
        temporary.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + '\n')
        temporary.replace(out)
        self.result_payload = result
        return result


def parse_arguments(args=None):
    import argparse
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
                        help='closed-loop: fall back to GNSS when the newest estimator output is older than this')
    opt, rest = parser.parse_known_args(args)
    if opt.mode != 'recording' and (opt.hold_s is not None or opt.hold_release is not None):
        parser.error('--hold-s and --hold-release are recording options')
    for name in ('gnss_fallback_at_route_s', 'ev_watchdog_s'):
        value = getattr(opt, name)
        if value is not None and (opt.mode != 'closed-loop' or not math.isfinite(value) or value <= 0):
            parser.error('--' + name.replace('_', '-') + ' must be finite and positive, in closed-loop flights')
    return opt, rest


# ---- desktop process (recording flights) --------------------------------------------------------------------------
class RosIO(object):
    """Mission events, PX4 progress and the known start on the desktop ROS 2 topics (GNSS bridge, recorders)."""

    def __init__(self, node):
        from std_msgs.msg import String
        from regain_sim import topics
        self.String = String
        self.events = node.create_publisher(String, topics.MISSION_EVENTS, topics.mission_event_qos())
        self.progress = node.create_publisher(String, topics.MISSION_PROGRESS, 50)
        self.known_start = node.create_publisher(String, topics.KNOWN_START, topics.known_start_qos())

    def _publish(self, publisher, text):
        try:
            publisher.publish(self.String(data=text))
        except Exception:   # ROS already shut down (end of the flight): the files still get every record
            pass

    def publish_event(self, text):
        self._publish(self.events, text)

    def publish_progress(self, text):
        self._publish(self.progress, text)

    def publish_known_start(self, seed):
        self._publish(self.known_start, json.dumps(seed, allow_nan=False))

    def health(self):
        return None

    def latest_ev(self):
        return None


def main(argv=None):
    """Desktop supervisor of a recording flight on PX4's GCS link (UDP 18570). Closed-loop flights run the supervisor
    on the companion computer, in the estimator's process (geovins/board_flight.py)."""
    opt, rest = parse_arguments(argv)
    if opt.mode != 'recording':
        raise SystemExit('closed-loop flights run the supervisor in the board process (geovins/board_flight.py)')
    from pymavlink import mavutil
    import rclpy
    try:   # SIGINT ends the flight here, not inside rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=rest, signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init(args=rest)
    node = rclpy.create_node('regain_mission_supervisor')
    connection = mavutil.mavlink_connection('udpout:127.0.0.1:18570',
                                            source_system=NativeMissionTransport.SOURCE_SYSTEM,
                                            source_component=NativeMissionTransport.SOURCE_COMPONENT)
    transport = NativeMissionTransport(connection=connection)
    supervisor = MissionSupervisor(opt, transport, RosIO(node))
    requested = 0.
    try:
        while not supervisor.finished:
            msg = connection.recv_match(blocking=True, timeout=0.02)
            while msg is not None:
                supervisor.on_mavlink(msg)
                msg = connection.recv_match(blocking=False)
            now = time.monotonic()
            if transport.target_system is not None and now - requested > 2. and supervisor.machine.state == 'WARMUP':
                for name, rate in STREAMS.items():
                    connection.mav.command_long_send(transport.target_system, transport.target_component, 511, 0,
                                                     getattr(mavutil.mavlink, 'MAVLINK_MSG_ID_' + name),
                                                     1e6 / rate, 0, 0, 0, 0, 0)
                requested = now
            supervisor.tick()
            cleanup = supervisor.output_dir / 'landing_cleanup.json'
            if supervisor.cleanup_deadline is not None and not cleanup.exists():   # read by the launcher
                staged = supervisor.output_dir / 'landing_cleanup.tmp'
                staged.write_text(json.dumps({'deadline_monotonic_s': supervisor.cleanup_deadline}) + '\n')
                staged.replace(cleanup)
            rclpy.spin_once(node, timeout_sec=0)
    except KeyboardInterrupt:
        pass
    finally:
        result = supervisor.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    import sys
    sys.path[:0] = [str(Path(__file__).resolve().parent)]
    raise SystemExit(main())
