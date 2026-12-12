"""Quantities the paper reports, computed from crack-length records a(N)."""
from __future__ import annotations

import numpy as np


def extension(a):
    """Crack extension from the first recorded length."""
    a = np.asarray(a, dtype=float)
    return a - a[0]


def cycles_to_extension(cycles, a, delta_a):
    """First cycle at which the crack has grown by delta_a, linearly interpolated; nan if never."""
    N = np.asarray(cycles, dtype=float)
    da = extension(a)
    k = np.flatnonzero(da >= delta_a)
    if len(k) == 0:
        return np.nan
    i = k[0]
    if i == 0:
        return N[0]
    return N[i - 1] + (delta_a - da[i - 1]) / (da[i] - da[i - 1]) * (N[i] - N[i - 1])


def burst_onsets(cycles, a, jump=0.005):
    """Records at which the crack length rises by more than `jump` since the previous record."""
    N = np.asarray(cycles, dtype=float)
    a = np.asarray(a, dtype=float)
    k = np.flatnonzero(np.diff(a) > jump) + 1
    return N[k], a[k]


def growth_rate(cycles, a, jump=0.005, skip=0):
    """da/dN as the least-squares slope through the burst onsets (crack length units per cycle).

    Fitting through burst onsets avoids the bias of fitting a staircase sampled unevenly.
    Returns nan if fewer than two bursts remain after skipping the first `skip`.
    """
    Nb, ab = burst_onsets(cycles, a, jump)
    Nb, ab = Nb[skip:], ab[skip:]
    if len(Nb) < 2:
        return np.nan
    return float(np.polyfit(Nb, ab, 1)[0])


def acceleration(cycles_air, cycles_hydrogen):
    """Acceleration A = N_air / N_hydrogen for the same crack extension."""
    return float(cycles_air) / float(cycles_hydrogen)
