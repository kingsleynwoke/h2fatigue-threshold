"""Cyclic loading between R * max and max, with an optional ramp in the first half-cycle."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CyclicLoad:
    """Load amplitude s(t) in [R * max, max] with period `period`.

    The shape is a raised cosine, minimum at t = 0 and peak at t = period / 2. With
    `ramp_first`, the first half-cycle rises from 0 instead of from R * max, as in a test
    that starts from an unloaded specimen. With `hold`, the load stays at the first peak.
    """

    maximum: float
    ratio: float = 0.1
    period: float = 1.0
    ramp_first: bool = True
    hold: bool = False

    def __post_init__(self):
        if self.period <= 0:
            raise ValueError("period must be positive")
        if not -1.0 <= self.ratio < 1.0:
            raise ValueError("load ratio R must lie in [-1, 1)")

    def value(self, t):
        t = np.asarray(t, dtype=float)
        half = 0.5 * self.period
        shape = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / self.period))
        low = self.ratio * self.maximum
        s = low + (self.maximum - low) * shape
        if self.ramp_first:
            s = np.where(t <= half, self.maximum * shape, s)
        if self.hold:
            s = np.where(t >= half, self.maximum, s)
        return s

    def value_in_cycle(self, n, k, steps):
        """Load at step k of `steps` equal steps in cycle n (n = 1, 2, ...; k = 0 ... steps).

        Same as value((n - 1 + k / steps) * period), but the cosine is evaluated from the
        position within the cycle only, so its argument stays small and accurate after
        millions of cycles.
        """
        if self.hold and (n > 1 or 2 * k >= steps):
            return self.maximum
        if self.ramp_first and n == 1 and 2 * k <= steps:
            return self.maximum * 0.5 * (1 - np.cos(2 * np.pi * k / steps))
        low = self.ratio * self.maximum
        return low + (self.maximum - low) * 0.5 * (1 - np.cos(2 * np.pi * k / steps))

    def cycle(self, t):
        """Cycle count at time t (a float; 1.0 at the end of the first cycle)."""
        return np.asarray(t, dtype=float) / self.period

    def next_turning_point(self, t, tol=1e-12):
        """Next time after t at which the load is at a peak or a valley."""
        half = 0.5 * self.period
        u = np.asarray(t, dtype=float) / half
        k = np.floor(u + tol * np.maximum(1.0, np.abs(u))) + 1.0    # relative tolerance: t / half loses digits
        nxt = k * half                                              # at high cycle counts
        return np.where(nxt <= t, nxt + half, nxt)
