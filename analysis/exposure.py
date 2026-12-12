"""Instantaneous exposure with the air stress history held fixed, versus uniform q."""

import csv

import numpy as np

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel

from .connectivity import adjacency, widest_path
from .contours import excess, tip
from .core import ROOT
from .obstacle import projected_residual, solve, system


def sweep():
    m = BoundaryLayerModel(Case.load(ROOT / "cases/controls/retain1.json"))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        old, H, x = z["d"], z["H"], z["abar"] / m.alpha_T0
    p, v = 1000 * m.x_s, old[m.sym_s]
    assert np.isclose(p[30], 300)
    edges = adjacency(m.el, m.nn, False)
    # Ratios 0.11 to 1 without interpreting a value as a pressure.
    for q in np.arange(11, 101) / 100.0:
        for mode, argument in [("fixed", x), ("current", x / q)]:
            gd = q * degradation(argument, 1.0)
            clipped = m.solve_damage(H, gd * m.Gc, old)
            A, b = system(m, H, gd)
            exact, steps = solve(A, b, old, clipped)
            residual = np.max(np.abs(projected_residual(A, b, exact, old)))
            assert residual < 1e-11
            for solution, new in [("clipped", clipped), ("constrained", exact)]:
                d = new[m.sym_s]
                target = m.sym_s[np.flatnonzero(d > 0.95)[-1]]
                lower = widest_path(edges, new, m.face)[target]
                yield {
                    "q": q,
                    "mode": mode,
                    "solution": solution,
                    "advance_um": tip(p, d, 0.95) - tip(p, v, 0.95),
                    "excess_um": excess(p[:31], d[:31], v[:31]),
                    "face_max": new[m.face].max(),
                    "edge_level": lower,
                    "n_high": int(np.sum(new > 0.95)),
                    "active_steps": steps,
                    "constrained_residual": residual,
                }


if __name__ == "__main__":
    dest = ROOT / "results/switch"
    dest.mkdir(exist_ok=True, parents=True)
    records = list(sweep())
    with (dest / "exposure.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "cases")
