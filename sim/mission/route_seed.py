"""EKF2 global position and heading at a phase boundary: the GNSS-derived start point handed to an estimator.

The seed is PX4's own GNSS-fused estimate, never simulator truth. It is
captured at the hold start (``hold_start_ekf2.json``, also published on the
known-start topic) and at the ROUTE start (``route_start_ekf2.json``).

Height: when PX4's altitude on the launch pad and the pad's map height are given, the map height of the
seed is the pad height plus PX4's climb since the launch (``px4_climb_from_launch``). PX4's absolute
altitude follows its height reference (the barometer can be tens of metres off mean sea level), its
climb does not. The seed also carries ``px4_map_origin_altitude_m``, the altitude of the map origin in
PX4's own altitude frame, so that the estimator's external-vision height matches PX4.
"""
import math

from regain_sim.geodesy import GeodeticPoint
from regain_sim.topics import KNOWN_START_POLICY

# EKF2 position and heading samples must describe the same instant.
HEADING_SAMPLE_MAX_SKEW_US = 100_000


def enu_yaw_from_ned_heading(heading_ned_rad):
    """ENU yaw (counter-clockwise from east) of the forward axis whose NED heading is clockwise from north."""
    yaw = math.pi / 2 - float(heading_ned_rad)
    return math.atan2(math.sin(yaw), math.cos(yaw))


def ekf2_seed_fields(converter, *, latitude_deg, longitude_deg, altitude_m, heading_ned_rad):
    """Map-ENU position and ENU yaw of one EKF2 global position and heading."""
    values = (latitude_deg, longitude_deg, altitude_m, heading_ned_rad)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("EKF2 seed fields must be finite")
    enu = converter.geodetic_to_enu(GeodeticPoint(float(latitude_deg), float(longitude_deg), float(altitude_m)))
    return [float(v) for v in enu], enu_yaw_from_ned_heading(heading_ned_rad)


def capture(converter, global_position, local_position, *, receipt_sim_us,
            boundary_sim_us, phase, gnss_fused, gnss_seed, launch_altitude_px4=None, launch_up_m=None):
    """Seed from the latest VehicleGlobalPosition and VehicleLocalPosition, or None if they are not usable.
    ``launch_altitude_px4`` (PX4's altitude on the launch pad) and ``launch_up_m`` (the pad's map height) give
    the seed height as the climb since the launch; without them the seed height is PX4's absolute altitude."""
    if global_position is None or local_position is None:
        return None
    g, l = global_position, local_position
    if not (g.lat_lon_valid and g.alt_valid and l.heading_good_for_control):
        return None
    if not all(math.isfinite(float(v)) for v in (g.lat, g.lon, g.alt, l.heading)):
        return None
    stamp_us, heading_us = int(g.timestamp_sample), int(l.timestamp_sample)
    if abs(stamp_us - heading_us) > HEADING_SAMPLE_MAX_SKEW_US:
        return None
    sample_age_us = receipt_sim_us - stamp_us
    if not -100_000 <= sample_age_us <= 500_000:
        return None
    position, yaw = ekf2_seed_fields(converter, latitude_deg=g.lat, longitude_deg=g.lon,
                                     altitude_m=g.alt, heading_ned_rad=l.heading)
    height = dict(height_source="px4_absolute_altitude")
    if launch_altitude_px4 is not None and launch_up_m is not None:
        position[2] = float(launch_up_m) + float(g.alt) - float(launch_altitude_px4)
        height = dict(height_source="px4_climb_from_launch", px4_launch_altitude_m=float(launch_altitude_px4),
                      launch_up_m=float(launch_up_m),
                      px4_map_origin_altitude_m=float(launch_altitude_px4) - float(launch_up_m))
    return {
        "policy": KNOWN_START_POLICY, "applied_once": True, "source": "px4_ekf2_global_position",
        "yaw_source": "px4_ekf2_heading", "truth_derived": False, "pre_route_source": "gnss",
        "gnss_sensor": "gauss_markov_hil_gps", "gnss_seed": gnss_seed, "gnss_fused": gnss_fused,
        "capture_phase": phase, "phase_boundary_sim_us": boundary_sim_us,
        "timestamp_sample_us": stamp_us, "heading_timestamp_sample_us": heading_us,
        "position_enu_m": position, "yaw_enu_rad": yaw, "heading_ned_rad": float(l.heading),
        "latitude_deg": float(g.lat), "longitude_deg": float(g.lon), "altitude_amsl_m": float(g.alt),
        "continuous_truth_correction": False, **height,
    }
