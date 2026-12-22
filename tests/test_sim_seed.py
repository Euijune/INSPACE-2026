"""Known-start height: PX4's climb since the launch, independent of PX4's absolute altitude."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'sim' / 'mission'), str(ROOT / 'sim' / 'ros2_ws' / 'src' / 'regain_sim')]

from regain_sim.geodesy import GeodeticOrigin, Wgs84Converter  # noqa: E402
import route_seed  # noqa: E402


def _seed(px4_altitude, launch_altitude_px4):
    origin = (37.244, 127.0777, 64.5)
    converter = Wgs84Converter(GeodeticOrigin(*origin))
    g = SimpleNamespace(lat=37.2441, lon=127.0778, alt=px4_altitude, lat_lon_valid=True, alt_valid=True,
                        timestamp_sample=1_000_000)
    l = SimpleNamespace(heading=0.3, heading_good_for_control=True, timestamp_sample=1_000_000)
    return route_seed.capture(converter, g, l, receipt_sim_us=1_000_000, boundary_sim_us=0, phase='ROUTE_AUX_WARMUP',
                              gnss_fused=True, gnss_seed=1, launch_altitude_px4=launch_altitude_px4, launch_up_m=1.4)


def test_seed_height_is_climb_from_launch():
    # PX4 on a barometer height reference: 1.7 m on the pad, 81.7 m in the hold (the pad is 65.9 m above sea level).
    seed = _seed(81.7, 1.7)
    assert abs(seed['position_enu_m'][2] - 81.4) < 1e-6
    assert seed['height_source'] == 'px4_climb_from_launch'
    assert abs(seed['px4_map_origin_altitude_m'] - 0.3) < 1e-9
    # The same climb on a GNSS height reference gives the same map height.
    assert abs(_seed(145.9, 65.9)['position_enu_m'][2] - 81.4) < 1e-6
