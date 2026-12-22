"""Mission phases in which the simulated GNSS fix is sent to PX4.

The bias process runs in every phase; this switch only gates the transport.
A recording flight keeps GNSS throughout. A closed-loop flight either keeps
sending GNSS during ROUTE as a real receiver would (``route_sends``; EKF2 does not
fuse it because the ROUTE profile sets EKF2_GPS_CTRL 0, and the PX4 geofence and the
GNSS fallback can use it) or withholds it, so EKF2 cannot see GNSS at all.
"""

PRE_ROUTE = ("WARMUP", "TAKEOFF", "ROUTE_AUX_WARMUP", "ROUTE_HANDOVER")
LANDING = ("LAND_EV_WARMUP", "LAND_HANDOVER", "LAND")
MODES = ("recording", "closed-loop")


class GnssPhases:
    def __init__(self, mode, route_sends=False):
        if mode not in MODES:
            raise ValueError(f"unknown GNSS mode: {mode}")
        self.mode = mode
        self.route_sends = bool(route_sends)
        self.phase = "WARMUP"

    def accept(self, phase):
        if phase not in (*PRE_ROUTE, "ROUTE", *LANDING, "FAILED", "DONE"):
            return False
        self.phase = phase
        return True

    @property
    def sends(self):
        return self.phase in (*PRE_ROUTE, *LANDING) or (self.phase == "ROUTE" and (self.mode == "recording" or self.route_sends))
