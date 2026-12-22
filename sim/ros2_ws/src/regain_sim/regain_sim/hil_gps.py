"""MAVLink HIL_GPS payload of one map-ENU position.

PX4 accepts HIL_GPS outside HIL mode only with MAV_USEHILGPS 1 and the
vehicle's own system id as the message source. Velocity is reported as unknown
(vel 65535, cog 65535).
"""
from __future__ import annotations

import math

from .geodesy import GeodeticOrigin, Wgs84Converter

HIL_GPS_FIELDS = ("time_usec", "fix_type", "lat", "lon", "alt", "eph", "epv", "vel",
                  "vn", "ve", "vd", "cog", "satellites_visible")


def hil_gps_fields(position_enu_m, *, origin: GeodeticOrigin, eph_m: float, epv_m: float, fix_type: int,
                   satellites: int, sample_us: int) -> dict[str, object]:
    """Integer HIL_GPS fields (lat/lon 1e-7 deg, alt mm, eph/epv cm) plus the decoded geodetic position."""
    e, n, u = (float(v) for v in position_enu_m)
    if not all(math.isfinite(v) for v in (e, n, u, eph_m, epv_m)):
        raise ValueError("HIL_GPS fields must be finite")
    geodetic = Wgs84Converter(origin).enu_to_geodetic((e, n, u))
    eph_cm = int(round(max(0.01, float(eph_m)) * 100.0))
    epv_cm = int(round(max(0.01, float(epv_m)) * 100.0))
    if eph_cm > 65535 or epv_cm > 65535:
        raise ValueError("HIL_GPS accuracy exceeds the uint16 centimetre range")
    return {"time_usec": int(sample_us), "fix_type": int(fix_type), "lat": int(round(geodetic.latitude_deg * 1e7)),
            "lon": int(round(geodetic.longitude_deg * 1e7)), "alt": int(round(geodetic.altitude_m * 1e3)),
            "eph": eph_cm, "epv": epv_cm, "vel": 65535, "vn": 0, "ve": 0, "vd": 0, "cog": 65535,
            "satellites_visible": int(satellites), "latitude_deg": geodetic.latitude_deg,
            "longitude_deg": geodetic.longitude_deg, "altitude_m": geodetic.altitude_m}
