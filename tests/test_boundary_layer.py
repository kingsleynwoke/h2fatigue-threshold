"""boundary_layer model: equivalence with the original script, determinism and resume.

The equivalence tests run the original script (tests/legacy/full_model_v2.py, as published with
the paper) and the package on the same case and require identical crack-length records. They take
a few minutes and run only when H2F_SLOW=1 is set:

    H2F_SLOW=1 pytest tests/test_boundary_layer.py
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from h2fatigue import hydrogen
from h2fatigue.config import Case, Fatigue, Hydrogen, Loading, Material, Mesh, Output, Stepping
from h2fatigue.models.boundary_layer import run
from h2fatigue.records import read_record

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "tests" / "legacy" / "full_model_v2.py"
PRECRACK = ROOT / "h2fatigue" / "data" / "x65" / "precrack_air_dK10.npz"
slow = pytest.mark.skipif(os.environ.get("H2F_SLOW") != "1", reason="slow; set H2F_SLOW=1")


def x65_case(name, hydrogen_on, zeta, binding_energy, cycles, start=True, abar_scale=1.0, band=0.6, hfac=2):
    return Case(
        name=name, model="boundary_layer",
        material=Material(fracture_energy=173.0, length_scale=0.02),
        hydrogen=Hydrogen(enabled=hydrogen_on, concentration=0.01717, binding_energy=binding_energy,
                          temperature=293.0),
        fatigue=Fatigue(zeta=zeta),
        loading=Loading(kind="K", maximum=20.0, ratio=0.5, cycles=cycles),
        stepping=Stepping(steps_per_cycle_min=4),
        mesh=Mesh(h_over_ell=1.0 / hfac, band=band),
        output=Output(checkpoint_every_steps=5),
        model_options={"fbar": 0.37, "cycle_jump_delta": 0.05, "crack_stop": 0.45,
                       "start_from": str(PRECRACK) if start else None, "abar_scale": abar_scale},
    )


def legacy(tmp, name, kmax, fbar, env):
    e = dict(os.environ, PF_GC="173", PF_ELL="0.02", PF_BAND="0.6", PF_R="0.5", PF_NINC="4",
             PF_JUMPD="0.05", PF_AMAX="0.45", PF_CASE=name, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    e.update(env)
    subprocess.run([sys.executable, str(LEGACY), str(kmax), fbar], cwd=tmp, env=e, check=True,
                   capture_output=True)
    return np.loadtxt(tmp / f"{name}.csv", delimiter=",", skiprows=1, ndmin=2)


@pytest.fixture
def legacy_gas_constant(monkeypatch):
    # The original script uses R = 8.314; the package uses the CODATA value. For an exact
    # comparison the package is run with the script's constant.
    monkeypatch.setattr(hydrogen, "R_GAS", 8.314)


@slow
@pytest.mark.parametrize("zeta,eb,scale", [(0, 60000, 0.33166), (1, 45000, 0.0389)])
def test_equivalence_from_precrack(tmp_path, legacy_gas_constant, zeta, eb, scale):
    n_max = 20387 + 600
    ref = legacy(tmp_path, "ref", 20, "0.37",
                 {"PF_CENV": "0.01717", "PF_EB": str(eb), "PF_CHIF": "0.89" if zeta else "0",
                  "PF_ABAR_SCALE": str(scale), "PF_LOAD": str(PRECRACK), "PF_NMAX": str(n_max)})
    ref = ref[ref[:, 0] > 20387]
    case = x65_case("pkg", True, zeta, eb, n_max, abar_scale=scale)
    run(case, tmp_path / "pkg", log=lambda *a: None)
    rec = read_record(tmp_path / "pkg" / "record.csv")
    assert len(rec["cycle"]) == len(ref)
    np.testing.assert_array_equal(rec["cycle"], ref[:, 0])
    np.testing.assert_allclose(rec["crack_length"], ref[:, 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rec["c_peak"], ref[:, 2], rtol=1e-12)


@slow
def test_equivalence_from_scratch_in_air(tmp_path, legacy_gas_constant):
    ref = legacy(tmp_path, "ref", 20, "none", {"PF_NMAX": "6", "PF_BAND": "0.12"})
    case = x65_case("pkg", False, 0, 30000, 6, start=False, band=0.12)
    run(case, tmp_path / "pkg", log=lambda *a: None)
    rec = read_record(tmp_path / "pkg" / "record.csv")
    np.testing.assert_array_equal(rec["cycle"], ref[:, 0])
    np.testing.assert_allclose(rec["crack_length"], ref[:, 1], rtol=0, atol=1e-12)


def small_case(cycles, name="small"):
    c = x65_case(name, True, 1, 60000, cycles, start=False, band=0.06)
    c.model_options.update({"n_theta": 16, "n_coarse": 10, "fbar": 0.37})
    c.output.checkpoint_every_steps = 2
    return c


def test_resume_gives_the_same_record_as_an_uninterrupted_run(tmp_path):
    run(small_case(6), tmp_path / "full", log=lambda *a: None)
    run(small_case(6), tmp_path / "split", log=lambda *a: None, max_simulated_cycles=2)   # session cut off
    run(small_case(6), tmp_path / "split", resume=True, log=lambda *a: None)
    a = read_record(tmp_path / "full" / "record.csv")
    b = read_record(tmp_path / "split" / "record.csv")
    for col in ("cycle", "crack_length", "c_peak"):
        np.testing.assert_array_equal(a[col], b[col])
    assert (tmp_path / "full" / "mesh.h5").exists()
    assert (tmp_path / "full" / "state_6.h5").exists()


def test_batch_runs_cases_and_skips_finished_ones(tmp_path, capsys):
    from h2fatigue import cli
    paths = []
    for name in ("one", "two"):
        c = small_case(3, name=name)
        p = tmp_path / f"{name}.json"
        c.save(p)
        paths.append(str(p))
    out = tmp_path / "runs"
    assert cli.main(["batch", *paths, "--out", str(out), "--workers", "2"]) == 0
    assert (out / "one" / "record.csv").exists() and (out / "two" / "state_3.h5").exists()
    assert "2 cases on 2 worker(s)" in capsys.readouterr().out
    assert cli.main(["batch", *paths, "--out", str(out), "--workers", "2"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("skipped (finished)") == 2 and "nothing to run" in printed
    assert cli.main(["post", str(out / "one"), str(out / "two")]) == 0
    changed = small_case(3, name="one")
    changed.loading.ratio = 0.2
    changed.save(paths[0])
    assert cli.main(["batch", paths[0], "--out", str(out), "--workers", "1"]) == 0
    assert "different settings" in capsys.readouterr().out


def test_case_files_of_the_paper_are_valid():
    from h2fatigue import resolve
    for path in sorted((ROOT / "cases" / "x65").glob("*.json")):
        case = Case.load(path).check()
        start = case.model_options.get("start_from")
        if start:
            assert resolve(start).exists(), start


# ---------------------------------------------------------------------- HELP coupling
def help_model(kappa, floor=0.5):
    from h2fatigue.models.boundary_layer.model import BoundaryLayerModel
    case = x65_case("help", True, 0, 60000.0, 2, start=False, band=0.12)
    case.model_options.update({"help_kappa": kappa, "help_floor": floor})
    return BoundaryLayerModel(case)


def test_help_off_by_default_keeps_the_scalar_yield_stress():
    model = help_model(0.0)
    assert not model.help and model.sy == model.sy0


def test_help_lowers_the_yield_stress_with_coverage():
    model = help_model(0.3)
    sy = model.yield_stress(np.ones(model.nn))           # gas equilibrium; 60 kJ/mol saturates coverage
    assert sy.shape == model.wdet.shape
    assert np.allclose(sy, 0.7 * model.sy0, rtol=1e-3)
    assert np.allclose(help_model(0.9, floor=0.5).yield_stress(np.ones(model.nn)), 0.5 * model.sy0)


def test_help_increases_plastic_strain_at_the_tip():
    strain = []
    for kappa in (0.0, 0.3):
        model = help_model(kappa)
        s = model.initial_state()
        model.cycle(s)
        strain.append(np.abs(s.epsp).max())
    assert strain[1] > strain[0]


def test_unknown_option_is_rejected():
    from h2fatigue.models.boundary_layer.model import BoundaryLayerModel
    case = x65_case("typo", True, 0, 60000.0, 2, start=False)
    case.model_options["help_kapa"] = 0.3
    with pytest.raises(ValueError, match="unknown model_options"):
        BoundaryLayerModel(case)


def test_without_decohesion_hydrogen_leaves_fracture_energy_and_threshold_alone():
    from h2fatigue.models.boundary_layer.model import BoundaryLayerModel
    case = x65_case("help_only", True, 1, 60000.0, 2, start=False, band=0.12)
    case.model_options.update({"decohesion": False, "help_kappa": 0.3})
    model = BoundaryLayerModel(case)
    assert model.chi_f == 0.0
    s = model.initial_state()
    model.cycle(s)
    assert model._last_fC == 1.0 and np.allclose(s.aT, model.alpha_T0)
