"""Constrained damage minimisation on the saved state. Do not change the cyclic solver."""

import csv

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel

from .core import ROOT, Q


def system(m, H, g):
    N, D, w = m.Ng, m.dNdx, m.wdet
    G = g * m.Gc
    A = np.einsum("eg,gi,gj,eg->eij", G / m.ell + 2 * H, N, N, w)
    A += np.einsum("eg,egai,egaj,eg->eij", G * m.ell, D, D, w)
    b = np.bincount(m.el.ravel(), np.einsum("eg,gi,eg->ei", 2 * H, N, w).ravel(), m.nn)
    return csr_matrix((A.ravel(), (m.rows4, m.cols4)), shape=(m.nn, m.nn)).tocsc(), b


def projected_residual(A, b, v, lo):
    return v - np.clip(v - (A @ v - b) / A.diagonal(), lo, 1.0)


def solve(A, b, lo, initial, tol=1.0e-11):
    v = initial.copy()
    diag = A.diagonal()
    for i in range(101):
        t = v - (A @ v - b) / diag
        if np.max(abs(v - np.clip(t, lo, 1.0))) < tol:
            return v, i
        L = (t <= lo) | (lo >= 1.0)
        U = (t >= 1.0) & (~L)
        free = ~(L | U)
        v[L] = lo[L]
        v[U] = 1.0
        v[free] = spsolve(A[free][:, free], b[free] - A[free][:, ~free] @ v[~free])
    raise RuntimeError("The active set did not converge")


def evaluate(q=Q):
    m = BoundaryLayerModel(Case.load(ROOT / "cases/x65/air10.json"))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        x, H, lo = z["abar"] / m.alpha_T0, z["H"], z["d"]
    air = degradation(x, 1)
    pairs = {
        "air": air,
        "proportional": q * degradation(x * np.sqrt(q), 1),
        "local": np.minimum(air, q),
        "retain0": q * air,
        "retain1": q * degradation(x, q),
    }
    rows = []
    for name, g in pairs.items():
        A, b = system(m, H, g)
        projected = m.solve_damage(H, g * m.Gc, lo)
        check = np.clip(spsolve(A, b), lo, 1.0)
        np.testing.assert_allclose(check, projected, atol=1.0e-12, rtol=0.0)
        u, i = solve(A, b, lo, projected)
        if name == "air":
            ref = u.copy()
            d = ref[m.el]
            weight = (
                (
                    np.einsum("gi,ei->eg", m.Ng, d) ** 2 / m.ell
                    + m.ell * (np.einsum("egai,ei->ega", m.dNdx, d) ** 2).sum(-1)
                )
                * m.wdet
                * m.Gc
            )
            J = (weight * air).sum()
        err = u - ref
        actual = np.sqrt(err @ (A @ err) / J)
        bound = np.sqrt(np.sum(weight * (air - g) ** 2 / g) / J)
        assert actual <= bound + 1.0e-10
        diff = projected - u
        gap = 0.5 * (diff @ (A @ diff)) + diff @ (A @ u - b)
        rows.append(
            {
                "case": name,
                "steps": i,
                "tip_clipped_um": 1000 * m.crack_tip(projected),
                "tip_constrained_um": 1000 * m.crack_tip(u),
                "max_nodal_difference": max(abs(diff)),
                "gap": gap,
                "clipped_residual": max(abs(projected_residual(A, b, projected, lo))),
                "constrained_residual": max(abs(projected_residual(A, b, u, lo))),
                "relative_change": actual,
                "upper_bound": bound,
            }
        )
    return rows


if __name__ == "__main__":
    rows = evaluate()
    with (ROOT / "results/obstacle.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
