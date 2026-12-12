import numpy as np
import pytest

from h2fatigue import fatigue as f


def test_similarity_factors_of_paper():
    # Paper, Proposition similarity: (1 - chi)^(-1/2) = 3.02, (1 - chi)^(-3/2) = 27.4 for chi = 0.89.
    fc = 1 - 0.89
    assert float(f.similarity_acceleration(fc, 0)) == pytest.approx(3.015, abs=0.005)
    assert float(f.similarity_acceleration(fc, 1)) == pytest.approx(27.4, abs=0.05)


def test_threshold():
    assert float(f.threshold(0.285, 0.005)) == pytest.approx(0.285 / 0.06)
    assert float(f.threshold(1.0, 1.0, toughness_factor=0.5, zeta=0)) == pytest.approx(1 / 12)
    assert float(f.threshold(1.0, 1.0, toughness_factor=0.5, zeta=1)) == pytest.approx(0.5 / 12)
    with pytest.raises(ValueError):
        f.threshold(1.0, 1.0, zeta=2)


def test_degradation_is_one_below_threshold_and_continuous():
    at = 2.0
    ab = np.array([0.0, 1.0, 2.0, 2.0 + 1e-9, 6.0, 1e6])
    d = f.degradation(ab, at)
    assert np.all(d[:3] == 1.0)
    assert d[3] == pytest.approx(1.0, abs=1e-8)
    assert d[4] == pytest.approx((4 / 8) ** 2)
    assert np.all(np.diff(d) <= 0)


def test_degradation_asymptote_matches_similarity_assumption():
    at, ab = 1.0, 1e4
    assert float(f.degradation(ab, at)) == pytest.approx(4 * at ** 2 / ab ** 2, rel=1e-3)


def test_accumulate_counts_loading_only():
    ab = 0.0
    prev = None
    for a in (0.0, 1.0, 3.0, 2.0, 0.5, 2.5, 3.0):
        ab = f.accumulate(ab, a, prev)
        prev = a
    # increments: 0 + 1 + 2 + 0 + 0 + 2 + 0.5
    assert ab == pytest.approx(5.5)
