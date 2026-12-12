"""Numerical, mathematical and provenance checks for the switching experiment."""

import numpy as np

from analysis.connectivity import adjacency, widest_path
from analysis.core import degradation
from analysis.switch_summary import DEST, collect, read


def test_switch_bound_and_piecewise_formula():
    x = np.r_[0.0, np.logspace(-5, 7, 2000)][None, :]
    q = np.arange(11, 101)[:, None] / 100.0
    ratio = degradation(x, q) / degradation(x, 1.0)
    explicit = np.where(
        x <= q,
        1.0,
        np.where(x <= 1, 4 * q**2 / (q + x) ** 2, q**2 * (1 + x) ** 2 / (q + x) ** 2),
    )
    np.testing.assert_allclose(ratio, explicit, rtol=1.0e-13)
    assert np.all(q**2 - 1.0e-12 <= ratio) and np.max(ratio) <= 1 + 1.0e-12
    assert np.max(np.diff(ratio, axis=1)) < 1.0e-12


def test_switch_identity_and_counterexample():
    increments = np.array([0.1, 0.2, 0.3, 0.4])
    for prior in (0.0, 0.3, 1.0, 3.0, 100.0):
        for q in (np.full(4, 0.25), np.array([0.7, 0.6, 0.4, 0.25])):
            fixed = prior + increments.sum()
            incremental = prior + (increments / q).sum()
            retrospective = fixed / q[-1]
            gap = prior * (1 / q[-1] - 1) + np.dot(increments, 1 / q[-1] - 1 / q)
            np.testing.assert_allclose(retrospective - incremental, gap, atol=1.0e-13)
            assert fixed <= incremental <= retrospective
    # Recovery of q to 1 after the step at q=.2.
    assert (1.0 + 0.5) / 1.0 < 1.0 + 0.5 / 0.2


def test_no_diagonal_shortcut():
    el = np.array([[0, 1, 2, 3]])
    d = np.array([0.99, 0.1, 0.97, 0.2])
    lo, hi = [widest_path(adjacency(el, 4, diag), d, [0])[2] for diag in (False, True)]
    assert lo == 0.2 and hi == 0.97


def test_uniform_exposure_measurements():
    data = read(DEST / "exposure.csv")
    assert len(data) == 360
    assert max(float(r["constrained_residual"]) for r in data) < 1.0e-11
    for mode, qstar in [("fixed", 0.46), ("current", 0.77)]:
        pair = []
        for solver in ("clipped", "constrained"):
            rows = [r for r in data if r["mode"] == mode and r["solution"] == solver]
            np.testing.assert_array_equal(
                [float(r["q"]) for r in rows], np.arange(11, 101) / 100.0
            )
            for r in rows:
                assert (float(r["advance_um"]) > 5) == (float(r["q"]) <= qstar)
                if mode == "current" and float(r["q"]) <= 0.22:
                    assert float(r["edge_level"]) > 0.95
                else:
                    assert float(r["face_max"]) < 0.95
            pair.append(
                np.array(
                    [
                        [float(r[key]) for key in ("advance_um", "excess_um")]
                        for r in rows
                    ]
                )
            )
        assert np.all(np.max(abs(pair[0] - pair[1]), axis=0) < [0.00036, 0.0036])


def test_reconstruct_switch_records():
    metrics, cuts = collect()
    assert len(cuts) == 7 * 91
    for rebuilt, filename in [(metrics, "summary.csv"), (cuts, "cutoffs.csv")]:
        for old, new in zip(read(DEST / filename), rebuilt, strict=True):
            assert old["case"] == new["case"]
            for k, v in new.items():
                if k != "case":
                    np.testing.assert_allclose(float(old[k]), v, rtol=1e-10, atol=1e-12)
    cases = {r["case"]: r for r in metrics}
    assert all(r["face_max"] < 0.526 for r in metrics if r["case"] != "current_4")
    assert cases["fixed_4"]["shift_950_um"] < cases["increment_4"]["shift_950_um"]
    assert cases["fixed_4"]["integral_um"] > cases["increment_4"]["integral_um"]
    assert (
        abs(
            cases["increment_64"]["shift_950_um"]
            - cases["increment_32"]["shift_950_um"]
        )
        < 0.002
    )


def test_coupled_connectivity_and_cutoff_range():
    shifts = {}
    records = read(DEST / "cutoffs.csv")
    for tag in ("fixed_4", "increment_4", "current_4"):
        shifts[tag] = np.array(
            [float(r["advance_um"]) for r in records if r["case"] == tag]
        )
        assert len(shifts[tag]) == 91
        with np.load(DEST / f"{tag}.npz") as fields:
            if tag == "fixed_4":
                initial_concentration = fields["C_prepeak"]
            np.testing.assert_array_equal(fields["C_prepeak"], initial_concentration)
            if tag == "current_4":
                v = fields["d"][fields["ligament"]]
                assert v[:25].min() == v[24] and v[24] > 0.95 and max(v[25:]) < 0.95
                np.testing.assert_allclose(fields["p_um"][24], 240.0)
    diff = shifts["current_4"] - shifts["increment_4"]
    np.testing.assert_allclose([min(diff), max(diff)], [69.18, 157.83], atol=0.005)
