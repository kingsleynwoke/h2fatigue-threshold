"""Hydrogen laws against the values stated in the paper."""
import numpy as np
import pytest

from h2fatigue import hydrogen as h


def test_sieverts_matches_paper_at_service_pressures():
    # Paper, Section 3: 0.0085 wppm at 10 MPa and 0.0170 wppm at 34 MPa, 20 C.
    c10 = float(h.lattice_concentration(10.0, 293.15))
    c34 = float(h.lattice_concentration(34.0, 293.15))
    assert c10 == pytest.approx(0.0085, abs=5e-5)
    assert c34 == pytest.approx(0.0170, abs=5e-5)


def test_sieverts_reproduces_golahmar_value():
    # Paper: the SM490B constants reproduce 0.0404 wppm at 115 MPa (Golahmar et al., 293 K)
    # to within 0.6 %.
    c = float(h.lattice_concentration(115.0, 293.0))
    assert c == pytest.approx(0.0404, rel=0.006)


def test_real_gas_raises_fugacity():
    assert float(h.fugacity(34.0)) > 34.0
    assert float(h.fugacity(0.0)) == 0.0


def test_blend_scales_with_fraction():
    full = float(h.fugacity(10.0, h2_fraction=1.0))
    blend = float(h.fugacity(10.0, h2_fraction=0.2))
    assert blend == pytest.approx(0.2 * full)


def test_coverage_limits_and_monotonicity():
    th = h.coverage(np.array([0.0, 0.01, 1.0, 100.0]), 30e3)
    assert th[0] == 0.0
    assert np.all(np.diff(th) > 0)
    assert th[-1] < 1.0


def test_coverage_values_of_paper():
    # Paper: coverage 0.10 and 0.17 at the two service pressures with 30 kJ/mol.
    for p, expected in ((10.0, 0.10), (34.0, 0.17)):
        c = float(h.lattice_concentration(p))
        assert float(h.coverage(c, 30e3)) == pytest.approx(expected, abs=0.006)


def test_identifiability_shift():
    # A factor a in concentration equals a shift RT ln a in binding energy.
    c, dg, a = 0.0085, 30e3, 26.0
    theta1 = h.coverage(a * c, dg)
    theta2 = h.coverage(c, h.equivalent_binding_energy(dg, a))
    assert float(theta1) == pytest.approx(float(theta2), rel=1e-12)
    assert h.equivalent_binding_energy(0.0, 10.0) == pytest.approx(5.6e3, abs=50)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        h.fugacity(-1.0)
    with pytest.raises(ValueError):
        h.fugacity(10.0, h2_fraction=1.5)
