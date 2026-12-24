"""Continuous pre-arm readiness of PX4 telemetry, bounded by a wall-clock deadline."""

import math
from typing import Any


def local_position_ready(message: 'Any') -> 'bool':
    return (
        all(bool(getattr(message, name, False)) for name in (
            "xy_valid", "z_valid", "v_xy_valid", "v_z_valid", "heading_good_for_control"))
        and not bool(getattr(message, "dead_reckoning", True))
        and all(math.isfinite(float(getattr(message, name, math.nan)))
                for name in ("x", "y", "z", "vx", "vy", "vz", "heading"))
    )


class WarmupReadiness:
    def __init__(self, *, dwell_s: 'float' = 2.0, timeout_s: 'float' = 30.0) -> 'None':
        if not all(math.isfinite(v) and v > 0 for v in (dwell_s, timeout_s)):
            raise ValueError("warmup timings must be positive and finite")
        if dwell_s >= timeout_s:
            raise ValueError("warmup dwell must be shorter than timeout")
        self.dwell_s = dwell_s
        self.timeout_s = timeout_s
        # EKF status flags publish at 1 Hz when unchanged; allow delivery jitter.
        self.max_age_s = {"odometry": 0.5, "local_position": 0.5,
                          "fusion": 1.5, "status": 2.5, "landed": 2.5}
        self._samples: 'dict[str, tuple[bool, float, float]]' = {}
        self.started_s: 'float | None' = None
        self.candidate_s: 'float | None' = None
        self.reasons: 'tuple[str, ...]' = ()

    def start(self, *, now_s: 'float') -> 'None':
        self.started_s = now_s
        self.candidate_s = None

    def invalidate(self) -> 'None':
        """Restart dwell on a frame reset or interrupted control stream."""
        self.candidate_s = None

    def update(self, name: 'str', *, valid: 'bool', sample_s: 'float', now_s: 'float') -> 'None':
        if name not in self.max_age_s:
            return
        previous = self._samples.get(name)
        valid = valid and math.isfinite(sample_s) and sample_s > 0
        if previous is not None:
            if now_s - previous[2] > self.max_age_s[name]:
                self.invalidate()
            if valid and sample_s == previous[1]:
                return  # Replayed samples never refresh the receipt watchdog.
            valid = valid and sample_s > previous[1]
        if not valid:
            self.invalidate()
        self._samples[name] = (valid, sample_s, now_s)

    def status(self, *, now_s: 'float', now_sim_s: 'float',
               check_timeout: 'bool' = True) -> 'str':
        reasons = []
        for name, max_age in self.max_age_s.items():
            sample = self._samples.get(name)
            if sample is None:
                reasons.append(f"{name}_missing")
                continue
            valid, sample_s, received_s = sample
            if not valid:
                reasons.append(f"{name}_invalid")
            elif not (0 <= now_s - received_s <= max_age
                      and 0 <= now_sim_s - sample_s <= max_age):
                reasons.append(f"{name}_stale")
        self.reasons = tuple(reasons)
        if reasons:
            self.invalidate()
        if self.started_s is None:
            return "waiting"
        if check_timeout and now_s - self.started_s >= self.timeout_s:
            return "timeout"
        if reasons:
            return "waiting"
        if self.candidate_s is None:
            self.candidate_s = now_s
        return "ready" if now_s - self.candidate_s >= self.dwell_s else "waiting"
