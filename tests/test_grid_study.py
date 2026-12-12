"""Cross-check reported quantities against the field and cycle records."""

import numpy as np
import pytest

from analysis.grid import BoundaryLayerModel, configuration
from analysis.grid_summary import (
    RULES,
    SW,
    TRIALS,
    D,
    comparison,
    cycles,
    nojump,
    read,
    resumed,
)
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import State


def test_matched_histories():
    records, bursts, stats = cycles()
    assert len(records) == 12 and len(stats) == 4
    assert len(bursts) == sum(x["event_count"] for x in records)
    for recomputed, name in [
        (records, "histories"),
        (stats, "matched"),
        (bursts, "bursts"),
    ]:
        saved = read(D / (name + ".csv"))
        for observed, row in zip(saved, recomputed, strict=True):
            for key, expected in row.items():
                if isinstance(expected, str):
                    assert observed[key] == expected
                else:
                    assert observed[key] == pytest.approx(
                        expected, rel=1.0e-10, abs=1.0e-14
                    )
    assert [r["first_N"] for r in records[:3]] == [15133, 4750, 518]


def test_no_skip():
    records = nojump()
    assert records[0]["resolved"] == records[0]["cycle"]
    assert [r["cycle"] for r in records[1:]] == [518, 523]
    rows = read(D / "no_skip.csv")
    for stored, record in zip(rows, records, strict=True):
        assert stored["signed_pct"] == pytest.approx(record["signed_pct"])


@pytest.mark.parametrize("name", list(TRIALS))
def test_switch_state_and_effect(name):
    key = TRIALS[name]
    result = resumed(name)
    assert 114 < result["R_minus_I"] < 117
    assert result["gap_min"] > 67
    assert (
        result["edge_R"] > 0.95 and max(result["maxface_I"], result["maxface_F"]) < 0.95
    )
    assert abs(result["shift_F"] - result["shift_I"]) < 0.4
    assert (result["shift_F"] > result["shift_I"]) == (name == "jump")
    with np.load(SW / "initial" / (key + ".npz"), allow_pickle=False) as g:
        assert g["N"] == 20387 and g["capped"] == 0 and np.all(g["C"] == 1)
        assert all(np.isfinite(g[k]).all() for k in State.ARRAYS)
        assert g["a"] * 1000 == pytest.approx(result["start_um"])
        m = BoundaryLayerModel(configuration("R_" + key))
        x = g["abar"] / g["aT"]
        q1 = 1 - m.chi * m.coverage(
            np.einsum("gi,ei->eg", m.Ng, g["C"][m.el]) * m.C_env
        )
        for rule, mode in RULES.items():
            with np.load(SW / (key + "_" + mode + ".npz"), allow_pickle=False) as field:
                np.testing.assert_array_equal(field["d0"], g["d"])
                q, inc = field["qpeak"], field["prepeak"]
                if rule == "R":
                    v = (x + inc) / q
                elif rule == "F":
                    v = x + inc
                else:
                    # Each pre-peak increment has its own concentration field.
                    # Only four-step runs have a single pre-peak increment.
                    if key.split("_")[2] != "4":
                        continue
                    v = x + inc / q1
                np.testing.assert_allclose(
                    q * degradation(v, 1.0), field["coefficient"], rtol=1.0e-10
                )


def test_iteration_limit_retry():
    failed = read(D / "audit/limit200.csv")
    retry = read(D / "A_10_48_4_25.csv")
    np.testing.assert_array_equal(failed["cycle"], retry["cycle"][: len(failed)])
    np.testing.assert_allclose(
        failed["crack_length"], retry["crack_length"][: len(failed)], atol=1.0e-9
    )
    assert retry["cycle"][len(failed)] == 15238
    assert retry["staggered_passes"][len(failed)] == 219


def test_implementation_checks():
    rows = read(D / "solver_check.csv")
    assert len(rows) == 54 and rows["relative"].max() < 1.0e-6
    comparisons = comparison()
    assert len(comparisons) == 4
    assert max(r["max_um"] for r in comparisons) < 1.0e-5
    assert all(r["max_pass_difference"] == 0 for r in comparisons)
