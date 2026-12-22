"""ROUTE start scheduled by an external release event (recording flights only).

A recording flight can hold on GNSS until a live estimator running beside the
simulator reports the moment it would hand over to map-aided navigation (its
``swap_event_us``, simulation time). ROUTE then starts ``ROUTE_DELAY_US`` after
that moment, or at once if the event is observed later, so the recorded hold
matches what a closed-loop flight would have flown. The hold is bounded by
``HOLD_LIMIT_US`` (the closed-loop initialization budget).
"""
import json

ROUTE_DELAY_US = 840_000
HOLD_LIMIT_US = 90_000_000
# The handover check runs every 50 ms; allow it to start one tick early.
SCHEDULE_TOLERANCE_US = 50_000


def route_target(hold_us, release_us, observed_us, *, hold_limit_us=HOLD_LIMIT_US, delay_us=ROUTE_DELAY_US):
    """Simulation time at which ROUTE may start, or None if the release event is outside the hold."""
    if hold_us <= release_us <= min(observed_us, hold_us + hold_limit_us):
        return max(release_us + delay_us, observed_us)
    return None


class HoldRelease:
    """Polls a JSON file with ``swap_event_us`` and keeps the resulting ROUTE target."""

    def __init__(self, path, schedule_path, *, hold_limit_us=HOLD_LIMIT_US, delay_us=ROUTE_DELAY_US):
        self.path = path
        self.schedule_path = schedule_path
        self.hold_limit_us = hold_limit_us
        self.delay_us = delay_us
        self.target_us = None

    def observe(self, hold_started_us, now_us):
        if self.target_us is not None:
            return
        try:
            release = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            return
        target = route_target(hold_started_us, int(release["swap_event_us"]), now_us,
                              hold_limit_us=self.hold_limit_us, delay_us=self.delay_us)
        if target is None:
            return
        evidence = {"hold_us": hold_started_us, "swap_observed_us": now_us, "target_us": target,
                    "release_file": self.path.name, "route_delay_us": self.delay_us}
        self.schedule_path.write_text(json.dumps(evidence) + "\n")
        self.target_us = target

    def hold_expired(self, hold_started_us, now_us):
        return now_us - hold_started_us >= self.hold_limit_us

    def allows_handover(self, now_us):
        return self.target_us is not None and now_us >= self.target_us - SCHEDULE_TOLERANCE_US
