"""WGS-84 geodetic <-> local map ENU conversion about a fixed geodetic origin."""

import math
from dataclasses import dataclass
from typing import Sequence, Tuple


Vector3 = Tuple[float, float, float]

_WGS84_A = 6_378_137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def _finite_tuple(
    values: 'Sequence[float]', size: 'int', name: 'str'
) -> 'tuple[float, ...]':
    if len(values) != size:
        raise ValueError(f"{name} must contain {size} values")
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class GeodeticOrigin:
    latitude_deg: 'float'
    longitude_deg: 'float'
    altitude_m: 'float'

    def __post_init__(self) -> 'None':
        if not all(
            math.isfinite(float(value))
            for value in (self.latitude_deg, self.longitude_deg, self.altitude_m)
        ):
            raise ValueError("geodetic origin must be finite")
        if not -90.0 <= float(self.latitude_deg) <= 90.0:
            raise ValueError("latitude must be inside [-90, 90]")
        if not -180.0 <= float(self.longitude_deg) <= 180.0:
            raise ValueError("longitude must be inside [-180, 180]")


@dataclass(frozen=True)
class GeodeticPoint:
    latitude_deg: 'float'
    longitude_deg: 'float'
    altitude_m: 'float'


def _geodetic_to_ecef(point: 'GeodeticPoint | GeodeticOrigin') -> 'Vector3':
    latitude = math.radians(point.latitude_deg)
    longitude = math.radians(point.longitude_deg)
    sin_latitude = math.sin(latitude)
    cos_latitude = math.cos(latitude)
    radius = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_latitude**2)
    x = (radius + point.altitude_m) * cos_latitude * math.cos(longitude)
    y = (radius + point.altitude_m) * cos_latitude * math.sin(longitude)
    z = (radius * (1.0 - _WGS84_E2) + point.altitude_m) * sin_latitude
    return x, y, z


def _ecef_to_geodetic(ecef: 'Sequence[float]') -> 'GeodeticPoint':
    x, y, z = _finite_tuple(ecef, 3, "ECEF point")
    longitude = math.atan2(y, x)
    horizontal = math.hypot(x, y)
    latitude = math.atan2(z, horizontal * (1.0 - _WGS84_E2))
    altitude = 0.0
    for _ in range(20):
        sin_latitude = math.sin(latitude)
        radius = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_latitude**2)
        cosine = math.cos(latitude)
        if abs(cosine) < 1e-15:
            altitude = abs(z) - radius * (1.0 - _WGS84_E2)
        else:
            altitude = horizontal / cosine - radius
        denominator = radius + altitude
        next_latitude = math.atan2(
            z,
            horizontal * (1.0 - _WGS84_E2 * radius / denominator),
        )
        if abs(next_latitude - latitude) < 1e-12:
            latitude = next_latitude
            break
        latitude = next_latitude
    return GeodeticPoint(
        latitude_deg=math.degrees(latitude),
        longitude_deg=math.degrees(longitude),
        altitude_m=altitude,
    )


class Wgs84Converter:
    def __init__(self, origin: 'GeodeticOrigin') -> 'None':
        self.origin = origin
        self._origin_ecef = _geodetic_to_ecef(origin)
        self._latitude = math.radians(origin.latitude_deg)
        self._longitude = math.radians(origin.longitude_deg)

    def enu_to_geodetic(self, enu: 'Sequence[float]') -> 'GeodeticPoint':
        east, north, up = _finite_tuple(enu, 3, "ENU point")
        sin_lat = math.sin(self._latitude)
        cos_lat = math.cos(self._latitude)
        sin_lon = math.sin(self._longitude)
        cos_lon = math.cos(self._longitude)
        delta_x = (
            -sin_lon * east
            - sin_lat * cos_lon * north
            + cos_lat * cos_lon * up
        )
        delta_y = (
            cos_lon * east
            - sin_lat * sin_lon * north
            + cos_lat * sin_lon * up
        )
        delta_z = cos_lat * north + sin_lat * up
        return _ecef_to_geodetic(
            (
                self._origin_ecef[0] + delta_x,
                self._origin_ecef[1] + delta_y,
                self._origin_ecef[2] + delta_z,
            )
        )

    def geodetic_to_enu(self, point: 'GeodeticPoint') -> 'Vector3':
        target = _geodetic_to_ecef(point)
        delta_x = target[0] - self._origin_ecef[0]
        delta_y = target[1] - self._origin_ecef[1]
        delta_z = target[2] - self._origin_ecef[2]
        sin_lat = math.sin(self._latitude)
        cos_lat = math.cos(self._latitude)
        sin_lon = math.sin(self._longitude)
        cos_lon = math.cos(self._longitude)
        east = -sin_lon * delta_x + cos_lon * delta_y
        north = (
            -sin_lat * cos_lon * delta_x
            - sin_lat * sin_lon * delta_y
            + cos_lat * delta_z
        )
        up = (
            cos_lat * cos_lon * delta_x
            + cos_lat * sin_lon * delta_y
            + sin_lat * delta_z
        )
        return east, north, up
