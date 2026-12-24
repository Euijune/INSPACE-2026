"""PX4 native mission items (MAVLink) built from a map-frame route."""

import math
from dataclasses import dataclass
from pathlib import Path

from pymavlink import mavutil

from .geodesy import GeodeticOrigin
from .route import MissionRoute, load_route


@dataclass(frozen=True)
class MissionHorizontalReference:
    """Geographic origin reported by PX4 and the same local zero in map ENU."""

    latitude_deg: 'float'
    longitude_deg: 'float'
    map_east_m: 'float'
    map_north_m: 'float'

    def __post_init__(self) -> 'None':
        GeodeticOrigin(self.latitude_deg, self.longitude_deg, 0.0)
        if not all(map(math.isfinite, (self.map_east_m, self.map_north_m))):
            raise ValueError("map coordinates of the PX4 origin must be finite")

    def waypoint_lat_lon(self, east_m: 'float', north_m: 'float') -> 'tuple[float, float]':
        # PX4 src/lib/geo/geo.cpp, MapProjection::reproject(x=north, y=east).
        radius_m = 6_371_000.0
        north = (north_m - self.map_north_m) / radius_m
        east = (east_m - self.map_east_m) / radius_m
        arc = math.hypot(north, east)
        if arc == 0.0:
            return self.latitude_deg, self.longitude_deg
        if not math.isfinite(arc) or arc >= math.pi:
            raise ValueError("local waypoint must be finite and inside the projection's antipode")
        ref = math.radians(self.latitude_deg)
        sin_ref, cos_ref = math.sin(ref), math.cos(ref)
        sin_arc, cos_arc = math.sin(arc), math.cos(arc)
        sin_lat = cos_arc * sin_ref + north * sin_arc * cos_ref / arc
        lat = math.degrees(math.asin(max(-1.0, min(1.0, sin_lat))))
        lon = self.longitude_deg + math.degrees(math.atan2(
            east * sin_arc, arc * cos_ref * cos_arc - north * sin_ref * sin_arc))
        return lat, (lon + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class MissionItem:
    command: 'int'
    frame: 'int'
    param1: 'float'
    param2: 'float'
    param3: 'float'
    param4: 'float'
    x: 'float'
    y: 'float'
    z: 'float'


@dataclass(frozen=True)
class NativeMissionPlan:
    items: 'tuple[MissionItem, ...]'
    waypoint_sequences: 'tuple[int, ...]'
    terminal_sequence: 'int'
    route_id: 'str'
    horizontal_reference: 'MissionHorizontalReference'


def _positive_finite(value: 'float', name: 'str') -> 'float':
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def build_mission(
    route_path: 'Path | MissionRoute',
    map_origin: 'tuple[float, float, float]',
    launch_up_m: 'float',
    altitude_m: 'float' = 200.0,
    speed_m_s: 'float' = 10.0,
    arrival_radius_m: 'float' = 20.0,
    *,
    horizontal_reference: 'MissionHorizontalReference | None' = None,
) -> 'NativeMissionPlan':
    """Build a fixed global mission from the immutable map-frame route."""

    altitude = _positive_finite(altitude_m, "altitude_m")
    speed = _positive_finite(speed_m_s, "speed_m_s")
    arrival_radius = _positive_finite(arrival_radius_m, "arrival_radius_m")
    launch_up = float(launch_up_m)
    if not math.isfinite(launch_up):
        raise ValueError("launch_up_m must be finite")

    if len(map_origin) != 3:
        raise ValueError("map_origin must contain latitude, longitude, and altitude")
    origin = GeodeticOrigin(*(float(value) for value in map_origin))
    route = (route_path if isinstance(route_path, MissionRoute)
             else load_route(Path(route_path), altitude_m=altitude, speed_m_s=speed))
    if horizontal_reference is None:
        horizontal_reference = MissionHorizontalReference(
            origin.latitude_deg, origin.longitude_deg, 0.0, 0.0)
    mission_altitude_msl = origin.altitude_m + launch_up + altitude
    if not math.isfinite(mission_altitude_msl):
        raise ValueError("mission altitude must be finite")

    items: 'list[MissionItem]' = [
        MissionItem(
            command=mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
            frame=mavutil.mavlink.MAV_FRAME_MISSION,
            param1=1.0,
            param2=speed,
            param3=-1.0,
            param4=0.0,
            x=0.0,
            y=0.0,
            z=0.0,
        )
    ]
    waypoint_sequences: 'list[int]' = []
    for east_m, north_m in route.absolute_waypoints_enu_m:
        latitude, longitude = horizontal_reference.waypoint_lat_lon(east_m, north_m)
        waypoint_sequences.append(len(items))
        items.append(
            MissionItem(
                command=mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
                frame=mavutil.mavlink.MAV_FRAME_GLOBAL,
                param1=0.0,
                param2=arrival_radius,
                param3=0.0,
                param4=math.nan,
                x=latitude,
                y=longitude,
                z=mission_altitude_msl,
            )
        )

    final_waypoint = items[-1]
    terminal_sequence = len(items)
    items.append(
        MissionItem(
            command=mavutil.mavlink.MAV_CMD_NAV_LOITER_UNLIM,
            frame=mavutil.mavlink.MAV_FRAME_GLOBAL,
            param1=0.0,
            param2=0.0,
            param3=0.0,
            param4=math.nan,
            x=final_waypoint.x,
            y=final_waypoint.y,
            z=final_waypoint.z,
        )
    )
    return NativeMissionPlan(
        items=tuple(items),
        waypoint_sequences=tuple(waypoint_sequences),
        terminal_sequence=terminal_sequence,
        route_id=route.route_id,
        horizontal_reference=horizontal_reference,
    )
