"""Stationary, independent Gauss-Markov GNSS position bias in map east, north, up.

b[k+1] = phi*b[k] + sigma*sqrt(1-phi**2)*n[k], phi = exp(-dt/tau), n ~ N(0, I).
The first sample is drawn from the stationary distribution N(0, sigma^2). The
parameters come from ``configs/sim/gnss.json``.
"""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import lfilter


class GnssErrorModel:
    def __init__(self, sigma_enu_m, tau_s, period_us, eph_m, epv_m, fix_type=3, satellites_visible=12):
        self.sigma_enu_m = np.asarray(sigma_enu_m, dtype=float)
        self.tau_s = float(tau_s)
        self.period_us = int(period_us)
        self.eph_m = float(eph_m)
        self.epv_m = float(epv_m)
        self.fix_type = int(fix_type)
        self.satellites_visible = int(satellites_visible)
        if (self.sigma_enu_m.shape != (3,) or not np.all(np.isfinite(self.sigma_enu_m))
                or not math.isfinite(self.tau_s) or self.tau_s <= 0 or self.period_us <= 0):
            raise ValueError("invalid GNSS error model parameters")
        self._transition = lru_cache(maxsize=64)(self._transition_uncached)

    @classmethod
    def from_config(cls, path):
        values = json.loads(Path(path).read_text())
        return cls(values["sigma_enu_m"], values["tau_s"], values["period_us"], values["eph_m"],
                   values["epv_m"], values.get("fix_type", 3), values.get("satellites_visible", 12))

    def describe(self):
        return dict(sigma_enu_m=self.sigma_enu_m.tolist(), tau_s=self.tau_s, rate_hz=1e6 / self.period_us,
                    eph_m=self.eph_m, epv_m=self.epv_m)

    def _transition_uncached(self, delta_s):
        if not math.isfinite(delta_s) or delta_s <= 0:
            raise ValueError("GNSS bias update interval must be finite and positive")
        phi = math.exp(-delta_s / self.tau_s)
        innovation = math.sqrt(-math.expm1(-2 * delta_s / self.tau_s)) * self.sigma_enu_m
        return phi, innovation

    def advance(self, previous, unit_normals, delta_s):
        """Advance the bias over equal intervals; each row of ``unit_normals`` is one ENU innovation."""
        phi, innovation = self._transition(delta_s)
        values, _ = lfilter([1.0], [1.0, -phi], unit_normals * innovation, axis=0,
                            zi=(phi * previous)[None, :])
        return values

    def simulate(self, seed, count):
        """``count`` consecutive bias samples at the nominal period (offline checks)."""
        if count < 1:
            raise ValueError("GNSS simulation needs at least one sample")
        rng = np.random.default_rng(seed)
        output = np.empty((count, 3))
        output[0] = rng.standard_normal(3) * self.sigma_enu_m
        if count > 1:
            output[1:] = self.advance(output[0], rng.standard_normal((count - 1, 3)), self.period_us / 1e6)
        return output


class BiasClock:
    """Bias samples on the simulation clock, at most one per nominal period."""

    def __init__(self, model, seed):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.previous = None
        self.last_sample_us = None

    def sample(self, timestamp_us):
        if self.last_sample_us is None:
            self.previous = self.rng.standard_normal(3) * self.model.sigma_enu_m
        else:
            elapsed_us = timestamp_us - self.last_sample_us
            if elapsed_us < self.model.period_us:
                return None
            self.previous = self.model.advance(self.previous, self.rng.standard_normal((1, 3)),
                                               elapsed_us / 1_000_000)[0]
        self.last_sample_us = timestamp_us
        return self.previous
