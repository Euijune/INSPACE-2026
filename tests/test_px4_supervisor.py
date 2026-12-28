"""Pure parts of the MAVLink mission supervisor: PX4 modes, the PX4 state read from MAVLink and the confirmations."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'sim' / 'mission'), str(ROOT / 'sim' / 'ros2_ws' / 'src' / 'regain_sim')]
if (ROOT / 'build' / 'sim' / 'python' / 'pymavlink').is_dir():   # desktop: pymavlink vendored by the sim build
    sys.path.append(str(ROOT / 'build' / 'sim' / 'python'))

import px4_supervisor as ps  # noqa: E402
from regain.px4_mavlink import imu_flu  # noqa: E402


class Msg(object):
    def __init__(self, kind, **fields):
        self._kind = kind
        self.__dict__.update(fields)

    def get_type(self):
        return self._kind


def heartbeat(sub, armed=True, critical=False):
    return Msg('HEARTBEAT', autopilot=12, base_mode=128 if armed else 0, custom_mode=(4 << 16) | (sub << 24),
               system_status=5 if critical else 4)


def test_px4_nav_state_from_custom_mode():
    assert ps.px4_nav_state((4 << 16) | (2 << 24)) == 'AUTO_TAKEOFF'
    assert ps.px4_nav_state((4 << 16) | (3 << 24)) == 'AUTO_LOITER'
    assert ps.px4_nav_state((4 << 16) | (4 << 24)) == 'AUTO_MISSION'
    assert ps.px4_nav_state((4 << 16) | (6 << 24)) == 'AUTO_LAND'
    assert ps.px4_nav_state(6 << 16) == 'MAIN_6'


def test_heartbeat_sets_armed_mode_and_failsafe():
    state = ps.Px4State()
    assert state.update(heartbeat(4, armed=True, critical=True))
    assert state.armed and state.nav_state == 'AUTO_MISSION' and state.failsafe
    other = ps.Px4State()
    other.update(Msg('HEARTBEAT', autopilot=8, base_mode=128, custom_mode=0, system_status=4))   # not PX4
    assert other.heartbeat_s is None and not other.armed


def test_clock_is_newest_px4_time():
    state = ps.Px4State()
    state.update(Msg('LOCAL_POSITION_NED', time_boot_ms=12000, x=1., y=2., z=-3., vx=0., vy=0., vz=0.))
    state.update(Msg('ATTITUDE', time_boot_ms=11000, roll=0., pitch=0., yaw=0.5))
    assert state.now_s() == 12.
    state.update(Msg('HIGHRES_IMU', time_usec=12500000))
    assert state.now_s() == 12.5


def _global_state(lat_offset_deg=0., eph_cm=100, flags=ps.EST_LOCAL_OK | ps.EST_POS_HORIZ_ABS):
    state = ps.Px4State()
    state.update(Msg('ESTIMATOR_STATUS', time_usec=10000000, flags=flags))
    state.update(Msg('GLOBAL_POSITION_INT', time_boot_ms=10000, lat=int(37.2441e7), lon=int(127.0778e7),
                     alt=66000, relative_alt=1000))
    state.update(Msg('GPS_RAW_INT', time_usec=10000000, fix_type=3, lat=int((37.2441 + lat_offset_deg) * 1e7),
                     lon=int(127.0778e7), alt=66000, eph=eph_cm))
    return state


def test_gnss_agreement_uses_eph_floor():
    assert _global_state(lat_offset_deg=3e-5).gnss_agrees()         # 3.3 m < 5 m floor
    assert not _global_state(lat_offset_deg=8e-5).gnss_agrees()     # 8.9 m
    assert _global_state(lat_offset_deg=8e-5, eph_cm=400).gnss_agrees()   # 3 eph = 12 m
    assert not _global_state(flags=ps.EST_LOCAL_OK).gnss_agrees()   # EKF2 global position not valid


def test_seed_messages_carry_validity_and_heading():
    state = _global_state()
    state.update(Msg('ATTITUDE', time_boot_ms=10000, roll=0., pitch=0., yaw=1.2))
    glob, local = state.seed_messages()
    assert glob.lat_lon_valid and glob.alt_valid and math.isclose(glob.alt, 66.)
    assert glob.timestamp_sample == 10000000 and local.heading == 1.2 and local.heading_good_for_control


def test_hysteresis_needs_unbroken_hold():
    h = ps.Hysteresis(1.)
    assert not h.update(True, 0.) and not h.update(True, 0.9)
    assert not h.update(False, 0.95)
    assert not h.update(True, 1.)
    assert h.update(True, 2.)


def test_estimator_route_ready():
    ok = dict(geographic_initialized=True, ready=True, accepted=True, timestamp_sample_us=10000000)
    assert ps.estimator_route_ready(ok, 10.1)
    assert not ps.estimator_route_ready(ok, 10.2)
    assert not ps.estimator_route_ready(dict(ok, accepted=False), 10.)
    assert not ps.estimator_route_ready(None, 10.)


def test_ev_ctrl_components_of_route_profile():
    assert ps.ev_ctrl_components(13) == ['cs_ev_pos', 'cs_ev_vel', 'cs_ev_yaw']
    assert ps.ev_ctrl_components(12) == ['cs_ev_vel', 'cs_ev_yaw']


def test_native_progress_route_complete():
    p = ps.NativeProgress((1, 2, 3))
    assert p.reached(1) and not p.reached(1) and not p.reached(7)
    p.reached(3)
    p.current(4)
    assert p.route_complete and p.completed == 2


def test_imu_flu_from_highres_imu_frd():
    sample = dict(time_us=2500000, gyro_frd=(0.1, 0.2, 0.3), accel_frd=(0.5, -0.4, -9.8))
    assert imu_flu(sample) == [2.5, 0.1, -0.2, -0.3, 0.5, 0.4, 9.8]


def test_landing_profile_is_gnss_only():
    import json
    profiles = json.loads((ROOT / 'configs' / 'sim' / 'px4.json').read_text())['ekf2_profiles']
    assert 'landing_overlap' not in profiles
    assert profiles['landing_gnss'] == {'EKF2_GPS_CTRL': 3, 'EKF2_EV_CTRL': 0, 'EKF2_HGT_REF': 1}
    stops = json.loads((ROOT / 'configs' / 'geovins' / 'flight.json').read_text())['link']['stop_phases']
    assert 'LAND_EV_WARMUP' in stops


def test_fence_polygon_contains_route_and_builds_px4_items():
    import json
    from regain_sim.native_mission import MissionHorizontalReference
    geofence = json.loads((ROOT / 'configs' / 'sim' / 'px4.json').read_text())['geofence']
    for route in ('KHU_R1', 'KHU_R2', 'KHU_R3', 'KHU_R4', 'AMvalley_R1', 'HKairport_R1', 'HKisland_R1', 'AMtown_R1',
                  'Jeju_R1', 'Yeongdeungpo_R1'):
        payload = json.loads((ROOT / 'configs' / 'geofence' / (route + '.json')).read_text())
        fence = ps.load_fence_polygon(geofence, route, [tuple(payload['launch_enu_m'])])
        assert fence['margin_m'] == 50.0 and len(fence['polygon_enu_m']) <= ps.PX4_MAX_FENCE_VERTICES
    assert not ps.inside_polygon((1000.0, 1000.0), fence['polygon_enu_m'])
    ref = MissionHorizontalReference(37.0, 127.0, 0.0, 0.0)
    items = ps.fence_items([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)], ref)
    assert [i.command for i in items] == [5001] * 3 and all(i.param1 == 3.0 for i in items)
    assert abs(items[2].x - 37.0 - 10.0 / 6371000.0 * 180.0 / math.pi) < 1e-9


def test_fence_polygon_refuses_points_outside():
    import json
    import pytest
    geofence = json.loads((ROOT / 'configs' / 'sim' / 'px4.json').read_text())['geofence']
    with pytest.raises(ValueError):
        ps.load_fence_polygon(geofence, 'KHU_R1', [(5000.0, 5000.0)])
