"""Frozen speed and altitude profiles for the varying-profile routes.

A profile file lists every mission point (map ENU east, north, up and the
commanded horizontal speed). The route keeps its launch point, takeoff and
hold; only the ROUTE mission is replaced: one waypoint per profile point,
a DO_CHANGE_SPEED item wherever the speed changes, and the profile altitude at
every point. Altitudes are planned in the map frame and shifted to PX4's
measured launch altitude before upload.
"""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

from regain_sim.native_mission import build_mission

MAX_PROFILE_SPEED_MPS = 15.0


@dataclass(frozen=True)
class ProfilePoint:
    east_m: float
    north_m: float
    up_m: float
    speed_mps: float


def load_profile(path, route_id):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    if profile['route_id'] != route_id:
        raise ValueError(f"profile route {profile['route_id']!r} does not match {route_id!r}")
    points = []
    for index, item in enumerate(profile['mission']):
        point = ProfilePoint(*(float(item[key]) for key in ('east_m', 'north_m', 'up_m', 'speed_mps')))
        if not all(map(math.isfinite, (point.east_m, point.north_m, point.up_m, point.speed_mps))):
            raise ValueError(f'profile point {index} must contain finite coordinates and speed')
        if not 0.0 < point.speed_mps <= MAX_PROFILE_SPEED_MPS:
            raise ValueError(f'profile point {index} speed must be in (0, {MAX_PROFILE_SPEED_MPS:g}] m/s')
        points.append(point)
    if len(points) < 2:
        raise ValueError('a profile requires at least two mission points')
    return tuple(points)


def build_profile_mission(route, points, map_origin, launch_up_m, arrival_radius_m, horizontal_reference):
    """PX4 mission of a profile; altitudes are map-frame (origin altitude + point up)."""
    altitude_m = points[0].up_m - launch_up_m
    profile_route = replace(route, absolute_waypoints_enu_m=tuple((p.east_m, p.north_m) for p in points))
    base = build_mission(profile_route, map_origin, launch_up_m, altitude_m, points[0].speed_mps,
                         arrival_radius_m, horizontal_reference=horizontal_reference)
    speed_command = base.items[0]
    current_speed = speed_command.param2
    items = [speed_command]
    waypoint_sequences = []
    for point, base_sequence in zip(points, base.waypoint_sequences, strict=True):
        if point.speed_mps != current_speed:
            items.append(replace(speed_command, param2=point.speed_mps))
            current_speed = point.speed_mps
        waypoint_sequences.append(len(items))
        items.append(replace(base.items[base_sequence], z=map_origin[2] + point.up_m))
    terminal_sequence = len(items)
    items.append(replace(base.items[base.terminal_sequence], z=items[-1].z))
    return replace(base, items=tuple(items), waypoint_sequences=tuple(waypoint_sequences),
                   terminal_sequence=terminal_sequence)


def anchor_profile_altitudes(plan, px4_launch_amsl_m, map_launch_amsl_m):
    """Shift the planned altitudes by the offset between PX4's launch altitude and the map launch altitude."""
    offset = px4_launch_amsl_m - map_launch_amsl_m
    if not math.isfinite(offset):
        raise ValueError('profile altitude offset must be finite')
    navigational = set(plan.waypoint_sequences) | {plan.terminal_sequence}
    return tuple(replace(item, z=item.z + offset) if index in navigational else item
                 for index, item in enumerate(plan.items))
