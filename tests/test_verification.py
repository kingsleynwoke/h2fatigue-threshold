"""Cross-checks for the numerical verification revision."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from analysis.contours import metrics, tip
from analysis.obstacle import evaluate, projected_residual, solve
from analysis.summary_resolution import collect


def test_obstacle_solver_known_constraint():
    A = csc_matrix([[2.0, -1.0], [-1.0, 2.0]])
    b = np.array([0.0, 0.4])
    lower = np.array([0.6, 0.0])
    projected = np.clip(np.linalg.solve(A.toarray(), b), lower, 1.0)
    u, _ = solve(A, b, lower, projected)
    np.testing.assert_allclose(u, [0.6, 0.5])
    assert np.max(abs(projected_residual(A, b, u, lower))) < 1.0e-12
    assert np.max(abs(projected_residual(A, b, projected, lower))) > 0.1


def test_constrained_control():
    r = evaluate()
    assert len(r) == 5
    for v in r:
        assert v["constrained_residual"] < 1.0e-11
        assert v["gap"] >= -1.0e-12
        assert abs(v["tip_clipped_um"] - v["tip_constrained_um"]) < 4e-4
        assert v["relative_change"] <= v["upper_bound"] + 1e-10
    assert r[4]["max_nodal_difference"] == pytest.approx(0.00302753, abs=1.0e-8)


def test_contour_and_origin():
    p, d, r = metrics()
    assert d[0] < 0.95 and d[1] < 0.95 and d[2] > 0.95
    assert tip(p, d, 0.95) == pytest.approx(33.27980886)
    assert tip(p, d, 1.0) == 0.0
    fixed = [v for v in r if v["case"] == "Retained, fixed"]
    scaled = [v for v in r if v["case"] == "Retained, scaled"]
    assert len(fixed) == len(scaled) == 91
    for a, b in zip(fixed, scaled, strict=True):
        assert a["cutoff"] == b["cutoff"] and a["advance_um"] < b["advance_um"]
    assert fixed[0]["excess_um"] == pytest.approx(90.89124918)
    assert scaled[-1]["excess_um"] == pytest.approx(220.3561471)
    assert scaled[0]["advance_um"] == pytest.approx(249.61987267)
    assert scaled[-1]["advance_um"] == pytest.approx(130.68265804)


def test_resolution_summary():
    air, fixed, scaled, r0, r1 = collect()
    for n in [4, 8, 16]:
        col = f"advance_{n}_um"
        assert air[col] < min(fixed[col], scaled[col])
        assert max(fixed[col], scaled[col]) < r0[col] < r1[col]


def test_budget_uses_identical_acceptance_tolerance():
    import csv

    from analysis.core import ROOT

    p = ROOT / "results/retry"
    with (p / "mechanics.csv").open() as stream:
        calls = list(csv.DictReader(stream))
    assert len(calls) > 16
    assert all(float(r["scaled_final_norm"]) <= 1e-6 for r in calls)
    changed = [r for r in calls if int(r["iterations"]) > 60]
    assert changed
    for r in changed:
        assert float(r["norm_after_60"]) > 1e-6 * max(1.0, float(r["initial_norm"]))
    assert float(changed[0]["norm_after_60"]) == pytest.approx(0.000833, abs=0.00000051)
