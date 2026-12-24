"""Map-frame route manifests and the mission phase state machine.

Phases: WARMUP -> TAKEOFF -> ROUTE_AUX_WARMUP (GNSS hold) -> ROUTE_HANDOVER -> ROUTE
-> LAND_EV_WARMUP -> LAND_HANDOVER -> LAND -> DONE, or FAILED.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple


Pair = Tuple[float, float]


def _finite_pair(values: 'Sequence[float]', name: 'str') -> 'Pair':
    if len(values) != 2:
        raise ValueError(f"{name} must contain two values")
    pair = float(values[0]), float(values[1])
    if not all(math.isfinite(value) for value in pair):
        raise ValueError(f"{name} must be finite")
    return pair


def _positive(value: 'float', name: 'str') -> 'float':
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


@dataclass(frozen=True)
class MissionRoute:
    route_id: 'str'
    absolute_waypoints_enu_m: 'tuple[Pair, ...]'
    altitude_takeoff_relative_m: 'float'
    speed_m_s: 'float'


def load_route(
    path: 'Path',
    *,
    altitude_m: 'float' = 200.0,
    speed_m_s: 'float' = 10.0,
) -> 'MissionRoute':
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    start = _finite_pair(payload["route_start_enu_m"], "route_start_enu_m")
    waypoints = tuple(
        _finite_pair(point, "waypoint_enu_m")
        for point in payload.get("waypoints_enu_m", ())
    )
    if not waypoints:
        raise ValueError("route must contain at least one waypoint")
    absolute = (start, *waypoints)
    route_id = str(payload.get("route_id") or Path(path).parent.name)
    if not route_id:
        raise ValueError("route_id must not be empty")
    return MissionRoute(
        route_id=route_id,
        absolute_waypoints_enu_m=absolute,
        altitude_takeoff_relative_m=_positive(altitude_m, "altitude_m"),
        speed_m_s=_positive(speed_m_s, "speed_m_s"),
    )


class MissionStateMachine:
    STATES = (
        "WARMUP",
        "TAKEOFF",
        "ROUTE_AUX_WARMUP",
        "ROUTE_HANDOVER",
        "ROUTE",
        "LAND_EV_WARMUP",
        "LAND_HANDOVER",
        "LAND",
        "FAILED",
        "DONE",
    )

    def __init__(self) -> 'None':
        self.state = "WARMUP"
        self.failure: 'str | None' = None
        self.route_started_sim_s: 'float | None' = None
        self.route_finished_sim_s: 'float | None' = None

    @property
    def route_elapsed_sim_s(self) -> 'float | None':
        if self.route_started_sim_s is None or self.route_finished_sim_s is None:
            return None
        return self.route_finished_sim_s - self.route_started_sim_s

    def on_armed(self) -> 'None':
        if self.state != "WARMUP":
            raise RuntimeError(f"cannot arm from {self.state}")
        self.state = "TAKEOFF"

    def on_takeoff_reached(self, *, sim_time_s: 'float') -> 'None':
        if self.state != "TAKEOFF":
            raise RuntimeError(f"cannot complete takeoff from {self.state}")
        timestamp = float(sim_time_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("sim_time_s must be finite and non-negative")
        self.state = "ROUTE_AUX_WARMUP"

    def confirm_route_aux_warmup(self) -> 'None':
        if self.state != "ROUTE_AUX_WARMUP":
            raise RuntimeError(f"cannot confirm route aux warmup from {self.state}")
        self.state = "ROUTE_HANDOVER"

    def confirm_route_handover(self, *, sim_time_s: 'float') -> 'None':
        if self.state != "ROUTE_HANDOVER":
            raise RuntimeError(f"cannot confirm route handover from {self.state}")
        timestamp = float(sim_time_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("sim_time_s must be finite and non-negative")
        self.route_started_sim_s = timestamp
        self.state = "ROUTE"

    def on_route_complete(self, *, sim_time_s: 'float') -> 'None':
        if self.state != "ROUTE" or self.route_started_sim_s is None:
            raise RuntimeError("route is not active")
        timestamp = float(sim_time_s)
        if not math.isfinite(timestamp) or timestamp < self.route_started_sim_s:
            raise ValueError("route completion time is invalid")
        self.route_finished_sim_s = timestamp
        self.state = "LAND_EV_WARMUP"

    def confirm_land_ev_warmup(self) -> 'None':
        if self.state != "LAND_EV_WARMUP":
            raise RuntimeError(f"cannot confirm land EV warmup from {self.state}")
        self.state = "LAND_HANDOVER"

    def confirm_land_handover(self) -> 'None':
        if self.state != "LAND_HANDOVER":
            raise RuntimeError(f"cannot confirm land handover from {self.state}")
        self.state = "LAND"

    def abort(self, reason: 'str') -> 'None':
        if self.state in {"DONE", "LAND"}:
            return
        if self.failure is None:
            self.failure = str(reason)
        self.state = "FAILED"

    def on_landed(self) -> 'None':
        if self.state != "LAND":
            raise RuntimeError(f"cannot finish landing from {self.state}")
        self.state = "DONE"
