import numpy as np
import pytest

from analysis.core import ROOT, first_passage, frozen, history, mean_passage
from analysis.reproduce import traces
from h2fatigue.fatigue import degradation
from h2fatigue.hydrogen import R_GAS, coverage


@pytest.mark.parametrize("q", [0.11, 0.25, 0.5, 0.95])
@pytest.mark.parametrize("z", [0, 1])
def test_identity_and_offset(q, z):
    edge = 2 / np.sqrt(q) - 1
    x = np.array([edge, edge + 1, edge + 40, edge + 100])
    y = history(x, q, z)
    np.testing.assert_allclose(q * degradation(y, q**z), degradation(x, 1), rtol=2e-14)
    np.testing.assert_allclose(np.diff(y), q ** (z + 0.5) * np.diff(x))
    assert np.isnan(history(edge - 0.001, q, z))


def test_symmetry():
    c = np.geomspace(0.0001, 0.1, 100)
    for b in [0.05, 2.0, 10.0]:
        np.testing.assert_allclose(
            coverage(c, 40000, 293),
            coverage(c * b, 40000 - R_GAS * 293 * np.log(b), 293),
        )


def test_stairs():
    n = np.array([0, 5, 9, 10, 15])
    a = np.array([0.0, 0.1, 0.08, 0.2, 0.3])
    assert np.isnan(first_passage(n, a, 0.4))
    assert first_passage(n, a, 0.1) == 5
    assert mean_passage(n, a, 0.05, 0.25) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        mean_passage(n, a, 0.1, 0.4)


def test_frozen():
    rows, w, *_ = frozen()
    assert sum(w) == pytest.approx(1.0)
    np.testing.assert_allclose(
        [r["energy_ratio"] for r in rows],
        [1, 0.887504399, 0.994371342, 0.11, 0.001544089],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        [r["tip_um"] for r in rows],
        [33.27982, 33.58782, 33.27989, 47.49742, 240.34094],
        atol=0.00001,
    )


def test_ratio():
    data = dict(traces())
    for name, expected in [("satT", 3.221895), ("satC", 28.655650)]:

        def avg(k):
            n, a = data[k]
            return mean_passage(n - 20387, a, 0.1, 0.45)

        assert avg("air10") / avg(name) == pytest.approx(expected)

    def zero(k):
        return mean_passage(*data[k], 0.1, 0.25)

    assert zero("air10_ref") / zero("scrC_h2") == pytest.approx(28.395193)


def test_first_cycle():
    for k in ["air10", "satT", "satC"]:
        r = np.genfromtxt(
            ROOT / f"results/one_cycle/{k}.csv", delimiter=",", names=True
        )
        s = np.genfromtxt(ROOT / f"data/x65_rerun/{k}.csv", delimiter=",", names=True)[
            0
        ]
        assert r["cycle"] == s["cycle"] == 20388
        assert abs(r["crack_length"] - s["crack_length"]) < 1e-10
        assert r["staggered_passes"] == s["staggered_passes"]


def test_discrete_energy_bound():
    from analysis.bound import check_bound

    rows = check_bound()
    assert all(0 < r["relative_error"] <= r["upper_bound"] for r in rows)
    np.testing.assert_allclose(
        [r["relative_error"] for r in rows],
        [0.203443, 0.165337, 1.347519, 3.882060],
        atol=1.0e-6,
    )


@pytest.mark.parametrize(
    "name,cycle,tip",
    [
        ("virgin0", 4750, 0.03228574327),
        ("virgin1", 518, 0.03208515003),
        ("halfJump1", 523, 0.03237223498),
    ],
)
def test_first_burst_controls(name, cycle, tip):
    a = np.genfromtxt(
        ROOT / f"results/first_event/{name}.csv", names=True, delimiter=","
    )
    assert a["cycle"][0] == 1
    assert a["cycle"][-1] == cycle
    assert a["crack_length"][-1] == pytest.approx(tip)
    assert np.count_nonzero(np.diff(a["crack_length"]) > 0.005) == 1
    assert a["cycle"][-2] == cycle - 1
    assert a["staggered_passes"].max() < 200


def test_retained_history_first_cycle():
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as s:
        for case, passes, advance in [
            ("retain0", 20, 90.725883),
            ("retain1", 85, 207.086808),
        ]:
            row = np.genfromtxt(
                ROOT / f"results/one_cycle/{case}.csv", delimiter=",", names=True
            )
            assert row["cycle"] == s["N"] + 1
            assert row["jumps"] == s["jumps"]
            assert row["staggered_passes"] == passes
            assert row["capped"] == 0
            assert (row["crack_length"] - s["a"]) * 1000 == pytest.approx(advance)
