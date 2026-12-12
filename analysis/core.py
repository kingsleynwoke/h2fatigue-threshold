"""Finite-history identities and one damage solve at the saved air state."""

from pathlib import Path

import numpy as np

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel

ROOT = Path(__file__).resolve().parents[1]
Q = 0.11


def history(x, q, z):
    """Active branch match at and above the boundary (choose y=q**z at equality)."""
    x = np.asarray(x)
    return np.where(x >= 2 / np.sqrt(q) - 1, q**z * (np.sqrt(q) * (x + 1) - 1), np.nan)


def frozen(q=Q):
    m = BoundaryLayerModel(Case.load(ROOT / "cases/x65/air10.json"))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as s:
        x = s["abar"] / m.alpha_T0
        d = s["d"]
        H = s["H"]
        tip = float(s["a"])
        assert s["N"] == 20387 and np.all(s["aT"] == m.alpha_T0)
    dg = np.einsum("gi,ei->eg", m.Ng, d[m.el])
    grad = np.einsum("egai,ei->ega", m.dNdx, d[m.el])
    gamma = (dg**2 / m.ell + m.ell * (grad**2).sum(-1)) / 2
    air = degradation(x, 1)
    weights = gamma * m.wdet * air
    weights /= weights.sum()
    masks = [
        x < 2 / np.sqrt(q) - 1,
        (x >= 2 / np.sqrt(q) - 1) & (x < (q ** (-0.5) - 1) / 0.05),
        x >= (q ** (-0.5) - 1) / 0.05,
    ]
    shares = [weights[w].sum() for w in masks]
    ratios = {
        "Air": air,
        "Rescaled": q * degradation(x * np.sqrt(q), 1),
        "Best local match": np.minimum(air, q),
        "Retained, fixed": q * air,
        "Retained, scaled": q * degradation(x, q),
    }
    rows = []
    fields = {}
    for name, g in ratios.items():
        new = m.solve_damage(H, m.Gc * g, d)
        fields[name] = new[m.sym_s]
        rows.append(
            {
                "case": name,
                "energy_ratio": np.sum(weights * g / air),
                "abs_error": np.sum(weights * abs(g / air - 1)),
                "max_rise": (new - d).max(),
                "tip_um": m.crack_tip(new) * 1000,
                "advance_um": (m.crack_tip(new) - tip) * 1000,
            }
        )
    return rows, shares, m.x_s, d[m.sym_s], fields, x, weights


def first_passage(n, a, target):
    ids = np.flatnonzero(a >= target)
    if not len(ids):
        return np.nan
    return n[ids[0]]


def mean_passage(n, a, left, right):
    """Integral of first passage over crack position using the running maximum."""
    if right <= left or max(a) < right:
        raise ValueError("Need a positive interval covered by the trace")
    envelope = np.maximum.accumulate(a)
    increments = np.diff(np.r_[left, np.clip(envelope, left, right)])
    return np.dot(n, increments) / (right - left)
