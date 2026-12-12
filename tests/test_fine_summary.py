"""Regression checks for Appendix B. These do not rerun the nonlinear solver."""

import csv

import pytest

from analysis.core import ROOT
from analysis.fine_summary import collect


def test_restarted_cycle_histories():
    data = collect()
    assert [r["steps"] for r in data] == [8, 16, 32, 64] * 2
    for fixed, scaled in zip(data[:4], data[4:], strict=True):
        assert 0 < fixed["advance_um"] < scaled["advance_um"]
    assert data[5]["abs_relative_change_pct"] == pytest.approx(5.054, abs=0.002)
    with (ROOT / "results/fine/summary.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == len(data)
    for check, row in zip(saved, data, strict=True):
        for k, v in row.items():
            if isinstance(v, float):
                assert float(check[k]) == pytest.approx(v)
            else:
                assert check[k] == str(v)


def test_refinement_inputs_differ_only_in_threshold_and_metadata():
    import json

    a, b = [
        json.loads((ROOT / "cases/controls" / f"retain{n}.json").read_text())
        for n in (0, 1)
    ]
    for i, d in enumerate((a, b)):
        assert d.pop("name") == f"retain{i}"
        assert d["fatigue"].pop("zeta") == i
    assert a == b
