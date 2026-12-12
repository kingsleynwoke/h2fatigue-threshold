"""Fatigue degradation of Carrara et al. (2020) with the threshold choice of the paper.

Equation labels in original comments refer to the archived draft.
"""
from __future__ import annotations

import numpy as np


def threshold(gc, ell, toughness_factor=1.0, zeta=0):
    """Fatigue threshold alpha_T = f_C^zeta G_c / (12 ell) (Eq. zeta).

    zeta = 0 keeps the threshold of air; zeta = 1 evaluates it with the hydrogen-degraded
    fracture energy f_C G_c.
    """
    if zeta not in (0, 1):
        raise ValueError("zeta must be 0 or 1")
    return np.asarray(toughness_factor, dtype=float) ** zeta * gc / (12.0 * ell)


def degradation(alpha_bar, alpha_t):
    """Asymptotic fatigue degradation function f(alpha_bar) (Eq. ffat)."""
    ab = np.asarray(alpha_bar, dtype=float)
    at = np.asarray(alpha_t, dtype=float)
    return np.where(ab <= at, 1.0, (2.0 * at / (ab + at)) ** 2)


def accumulate(alpha_bar, alpha_now, alpha_prev):
    """Add the loading-only increment of the fatigue driver (Eq. abar, discrete form).

    alpha_prev is None at the first step, in which case the full value is added.
    """
    if alpha_prev is None:
        return alpha_bar + alpha_now
    return alpha_bar + np.maximum(alpha_now - alpha_prev, 0.0)


def similarity_acceleration(toughness_factor, zeta):
    """Local inverse slope at fixed coverage: A = f_C^{-(1 + 2 zeta)/2} (Prop. similarity).

    Use for a cycle ratio only under the matched-increment conditions. See the article for
    the assumptions.
    """
    if zeta not in (0, 1):
        raise ValueError("zeta must be 0 or 1")
    return np.asarray(toughness_factor, dtype=float) ** (-(1.0 + 2.0 * zeta) / 2.0)
