"""Meshes of the notched specimen (needs FEniCSx and Gmsh; skipped without them)."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("gmsh")

from h2fatigue.models.gradient_flow import mesh as gm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cells(msh):
    return msh.topology.index_map(2).size_local


def test_thesis_mesh_matches_the_thesis_code():
    # create_mesh(8) of the thesis: element size 2H/8 = 0.25, then 5 passes in |y| < 1, 0.5, ...,
    # each halving the size, so 0.25 / 2^5 = 0.0078 along the crack line.
    msh, _ = gm.thesis_mesh(dv=8, scal=1.0, passes=5)
    assert cells(msh) == 31017
    h = gm.element_size(msh)
    from dolfinx import mesh as dmesh
    mid = dmesh.compute_midpoints(msh, 2, np.arange(cells(msh), dtype=np.int32))
    on_line = (np.abs(mid[:, 1]) < 0.005) & (mid[:, 0] > gm.NOTCH_DEPTH)
    assert h[on_line].max() == pytest.approx(0.25 / 2**5, rel=0.05)


def test_thesis_mesh_resolves_the_reference_length_scale():
    msh, _ = gm.thesis_mesh()
    h_max, ok = gm.check_resolution(msh, eps=0.04)
    assert ok and h_max <= 0.02


def test_fewer_passes_is_reported_as_too_coarse():
    msh, _ = gm.thesis_mesh(passes=3)
    _, ok = gm.check_resolution(msh, eps=0.04)
    assert not ok


def test_mesher_names():
    with pytest.raises(ValueError, match="unknown mesher"):
        gm.build("no_such_mesher", 0.04, 0.5, 0.5, {})
    msh, _ = gm.build("thesis", 0.04, 0.5, 0.5, {"thesis_passes": 2})
    assert cells(msh) < 31017


def test_campaign_cases_use_the_thesis_mesh():
    for f in sorted((ROOT / "cases" / "gradient_flow").glob("*.json")):
        assert json.loads(f.read_text())["model_options"]["mesher"] == "thesis", f.name


def test_spatial_study_refines_the_campaign_mesh(tmp_path):
    from h2fatigue.verify.gradient_flow import crack_line_size, write_spatial_cases
    paths = write_spatial_cases(ROOT / "cases" / "gradient_flow" / "gf_air.json", tmp_path)
    params = [json.loads(Path(p).read_text()) for p in paths]
    assert [p["model_options"]["mesher"] for p in params] == ["thesis"] * 3
    sizes = [crack_line_size(p) for p in params]
    assert sizes[0] / sizes[1] == pytest.approx(2) and sizes[1] / sizes[2] == pytest.approx(2)
    assert sizes[1] == pytest.approx(2 / (8 * 32))
