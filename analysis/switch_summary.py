"""Recompute first-cycle observables from fields, and check the history arguments."""

import csv

import numpy as np

from .connectivity import connection
from .contours import excess, tip
from .core import ROOT, BoundaryLayerModel, Case, degradation

DEST = ROOT / "results/switch"
TAGS = [
    "fixed_4",
    "increment_4",
    "current_4",
    "increment_8",
    "increment_16",
    "increment_32",
    "increment_64",
]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(rows, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(tags=TAGS):
    m = BoundaryLayerModel(Case.load(ROOT / "cases/controls/retain1.json"))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        old = z["d"]
        x = z["abar"] / m.alpha_T0
        q1 = 1 - m.chi * m.coverage(
            np.einsum("gi,ei->eg", m.Ng, z["C"][m.el]) * m.C_env
        )
        assert np.allclose(z["C"], 1) and int(z["N"]) == 20387
    metrics = []
    cuts = []
    control = None
    for tag in tags:
        mode, n = tag.split("_")
        n = int(n)
        (row,) = read(DEST / f"{tag}.csv")
        assert row["mode"] == mode and int(row["increments"]) == n
        assert float(row["last_change"]) < 1e-4 and int(row["passes"]) < 200
        diag = read(DEST / f"{tag}_mechanics.csv")
        assert len(diag) == int(row["passes"]) + n
        residuals = []
        for i, r in enumerate(diag, 1):
            assert int(r["call"]) == i
            norm = float(r["final_norm"]) / max(1.0, float(r["initial_norm"]))
            np.testing.assert_allclose(
                norm, float(r["scaled_final_norm"]), rtol=1.0e-12
            )
            assert norm <= 1e-6
            residuals.append(norm)
        with np.load(DEST / f"{tag}.npz", allow_pickle=False) as z:
            p, ix, d = z["p_um"], z["ligament"], z["d"]
            np.testing.assert_array_equal(ix, m.sym_s)
            np.testing.assert_array_equal(z["d0"], old)
            np.testing.assert_allclose(p, 1000 * m.x_s)
            assert np.all(d >= old) and np.max(d) <= 1.0
            q = 1 - m.chi * m.coverage(
                np.einsum("gi,ei->eg", m.Ng, z["C_prepeak"][m.el]) * m.C_env
            )
            np.testing.assert_allclose(q, z["q_peak"], rtol=1.0e-12)
            before = z["increment_before"]
            assert before.min() >= 0
            if n == 4:
                if control is None:
                    control = (q, before)
                for a, b in zip(control, (q, before)):
                    np.testing.assert_array_equal(a, b)
                arg = {
                    "fixed": x + before,
                    "increment": x + before / q1,
                    "current": (x + before) / q,
                }[mode]
                np.testing.assert_allclose(
                    q * degradation(arg, 1.0), z["g_peak"], rtol=1e-11, atol=1e-14
                )
                if mode != "increment":
                    key = "retain0" if mode == "fixed" else "retain1"
                    (baseline,) = read(ROOT / f"results/one_cycle/{key}.csv")
                    assert (
                        abs(float(row["advance_um"]) - float(baseline["advance_um"]))
                        < 1e-6
                    )
                    assert int(row["passes"]) == int(baseline["staggered_passes"])
            integral = excess(p[:31], d[ix][:31], old[ix][:31])
            assert abs(integral - float(row["excess_um"])) < 1e-8
            values = {}
            for k in range(900, 991):
                t = k / 1000.0
                a = tip(p, old[ix], t)
                b = tip(p, d[ix], t)
                cuts.append(
                    {
                        "case": tag,
                        "cutoff": t,
                        "initial_um": a,
                        "final_um": b,
                        "advance_um": b - a,
                    }
                )
                if k in (900, 950, 990):
                    values[f"shift_{k}_um"] = b - a
            assert abs(values["shift_950_um"] - float(row["advance_um"])) < 1.0e-7
            metrics.append(
                dict(
                    case=tag,
                    **values,
                    integral_um=integral,
                    **connection(m, d),
                    solves=len(diag),
                    max_residual=max(residuals),
                    longest_solve=max(int(r["iterations"]) for r in diag),
                )
            )
    return metrics, cuts


def main():
    metrics, cuts = collect()
    write(metrics, DEST / "summary.csv")
    write(cuts, DEST / "cutoffs.csv")
    print(
        len(metrics),
        "first-cycle runs,",
        sum(r["solves"] for r in metrics),
        "equilibrium solves",
    )


if __name__ == "__main__":
    main()
