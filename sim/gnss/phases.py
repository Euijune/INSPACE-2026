"""Mission phases in which the simulated GNSS fix is sent to PX4.

The bias process runs in every phase; this switch only gates the transport.
In a closed-loop flight GNSS is withheld during ROUTE, so EKF2 navigates on the
route estimator alone. A recording flight keeps GNSS throughout.
"""

PRE_ROUTE = ("WARMUP", "TAKEOFF", "ROUTE_AUX_WARMUP", "ROUTE_HANDOVER")
LANDING = ("LAND_EV_WARMUP", "LAND_HANDOVER", "LAND")
MODES = ("recording", "closed-loop")


class GnssPhases:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(f"unknown GNSS mode: {mode}")
        self.mode = mode
        self.phase = "WARMUP"

    def accept(self, phase):
        if phase not in (*PRE_ROUTE, "ROUTE", *LANDING, "FAILED", "DONE"):
            return False
        self.phase = phase
        return True

    @property
    def sends(self):
        return self.phase in (*PRE_ROUTE, *LANDING) or (self.mode == "recording" and self.phase == "ROUTE")
