"""Energy estimate before nodal projection. Stiffness is assembled by the original solver."""

import numpy as np

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel

from .core import ROOT, Q


def check_bound():
    model = BoundaryLayerModel(Case.load(ROOT / "cases/x65/air10.json"))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as s:
        x = s["abar"] / model.alpha_T0
        H = s["H"]
    air = degradation(x, 1)

    def energy(u):
        d = u[model.el]
        return np.einsum(
            "gi,ei->eg", model.Ng, d
        ) ** 2 / model.ell + model.ell * np.sum(
            np.einsum("egai,ei->ega", model.dNdx, d) ** 2, axis=-1
        )

    def solve(g):
        # Assemble the same matrix without clipping or a lower obstacle.
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve

        N, D, w = model.Ng, model.dNdx, model.wdet
        G = g * model.Gc
        K = np.einsum("eg,gi,gj,eg->eij", G / model.ell + 2 * H, N, N, w)
        K += np.einsum("eg,egai,egaj,eg->eij", G * model.ell, D, D, w)
        rhs = np.bincount(
            model.el.ravel(), np.einsum("eg,gi,eg->ei", 2 * H, N, w).ravel(), model.nn
        )
        K = csr_matrix(
            (K.ravel(), (model.rows4, model.cols4)), shape=(model.nn, model.nn)
        ).tocsc()
        return spsolve(K, rhs), K

    d0, _ = solve(air)
    weight = energy(d0) * model.wdet * model.Gc
    ref = (weight * air).sum()
    rows = []
    for name, g in [
        ("Rescaled", Q * degradation(x * np.sqrt(Q), 1)),
        ("Best local match", np.minimum(air, Q)),
        ("Retained, fixed", Q * air),
        ("Retained, scaled", Q * degradation(x, Q)),
    ]:
        d, K = solve(g)
        u = d - d0
        actual = np.sqrt(u @ (K @ u) / ref)
        bound = np.sqrt(np.sum(weight * (air - g) ** 2 / g) / ref)
        assert 0 < actual <= bound
        rows.append({"case": name, "relative_error": actual, "upper_bound": bound})
    return rows
