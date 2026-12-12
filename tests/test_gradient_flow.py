"""gradient_flow model (needs FEniCSx; skipped without it).

The equivalence tests run the paper's FEniCSx script (tests/legacy/he_gf_v4.py, with its option
--pvariation uc, the package's correction of the plastic-strain equation) and the package
with the script's settings (structured mesh, no landing on load peaks) for one
load cycle. They take a few minutes and run only with H2F_SLOW=1.
"""
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

dolfinx = pytest.importorskip("dolfinx")
pytest.importorskip("gmsh")

from h2fatigue.config import template  # noqa: E402
from h2fatigue.models.gradient_flow import run  # noqa: E402
from h2fatigue.records import RunFolder, read_record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
slow = pytest.mark.skipif(os.environ.get("H2F_SLOW") != "1", reason="slow; set H2F_SLOW=1")
quiet = lambda *a: None  # noqa: E731


def legacy_case(name, couplings, zeta=0, hydrogen=True, cycles=1):
    c = template("gradient_flow")
    c.name = name
    c.hydrogen.enabled = hydrogen
    c.fatigue.zeta = zeta
    c.loading.cycles = cycles
    c.loading.ramp_first = False
    c.output.checkpoint_every_steps = 1000
    c.model_options.update({"mesher": "structured", "seed_radius": 0.2, "land_on_turning_points": False,
                            "couplings": couplings})
    return c


@slow
@pytest.mark.parametrize("tag,args,couplings,zeta,hyd", [
    ("base", ["--toughness", "const", "--m1", "0", "--kappa", "0", "--beta", "0"], [], 0, False),
    ("full_z1", ["--toughness", "coverage", "--m1", "20000", "--kappa", "0.1", "--beta", "0.02", "--chi_f", "0.89"],
     ["decohesion", "mobility", "plasticity", "expansion"], 1, True),
])
def test_equivalence_with_paper_script(tmp_path, tag, args, couplings, zeta, hyd):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    # --pvariation uc: the script with the correction of the P equation that the package makes
    subprocess.run([sys.executable, str(ROOT / "tests" / "legacy" / "he_gf_v4.py"), "--tag", tag,
                    "--alphaE", "0", "--N", "1", "--pvariation", "uc", *args],
                   cwd=tmp_path, env=env, check=True, capture_output=True)
    ref = np.loadtxt(tmp_path / f"{tag}.csv", delimiter=",", skiprows=1)
    run(legacy_case(tag, couplings, zeta, hyd), tmp_path / "pkg", log=quiet)
    rec = read_record(tmp_path / "pkg" / "record.csv")
    assert len(rec["time"]) == len(ref)
    for col, j in (("time", 0), ("crack_length", 2), ("c_max", 3), ("f_min", 4), ("energy", 5),
                   ("reaction", 6), ("newton_iterations", 8)):
        np.testing.assert_allclose(rec[col], ref[:, j], rtol=1e-12, atol=1e-14, err_msg=col)


def small_case(name="small"):
    c = template("gradient_flow")
    c.name = name
    c.loading.cycles = 0.5
    c.material.length_scale = 0.1              # coarse mesh (h = 0.05) for fast tests only
    c.model_options["mesher"] = "gmsh"
    c.output.checkpoint_every_steps = 3
    c.output.state_every_cycles = 0.25
    c.model_options.update({"couplings": ["decohesion", "expansion", "mobility"]})
    return c


def test_resume_gives_the_same_record_as_an_uninterrupted_run(tmp_path):
    case = small_case()
    run(case, tmp_path / "full", log=quiet, max_steps=8)
    run(case, tmp_path / "split", log=quiet, max_steps=4)
    run(case, tmp_path / "split", resume=True, log=quiet, max_steps=4)
    a = read_record(tmp_path / "full" / "record.csv")
    b = read_record(tmp_path / "split" / "record.csv")
    for col in ("time", "crack_length", "c_max", "energy", "reaction"):
        np.testing.assert_allclose(a[col], b[col], rtol=1e-12, err_msg=col)
    assert_same_fields(tmp_path / "full", tmp_path / "split")


def field_snapshots(folder):
    """Every dataset of a run's fields.h5, keyed by its path in the file."""
    out = {}

    def collect(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[name] = obj[()]

    with h5py.File(folder / "fields.h5", "r") as f:
        f.visititems(collect)
    return out


def assert_same_fields(a, b):
    """Check that two runs wrote the same field files; return the number of snapshots."""
    fa, fb = field_snapshots(a), field_snapshots(b)
    assert sorted(fa) == sorted(fb)
    for key in fa:
        scale = max(np.abs(fb[key]).max(), 1e-300)
        np.testing.assert_allclose(fa[key], fb[key], rtol=1e-10, atol=1e-10 * scale, err_msg=key)
    assert (a / "fields.xdmf").read_text() == (b / "fields.xdmf").read_text()
    return len([k for k in fa if k.startswith("Function/phase_field/")])


def test_resume_after_a_killed_session(tmp_path):
    # Emulate a Colab session killed after step 15: the last checkpoint is from step 12, a state was
    # written at step 15, and the field file is damaged.
    case = small_case()
    case.output.state_every_cycles = 0.1          # states at steps 9, 12, 15 and 18
    case.output.checkpoint_every_steps = 4
    full, split = tmp_path / "full", tmp_path / "split"
    run(case, full, log=quiet, max_steps=18)
    run(case, split, log=quiet, max_steps=15)
    (split / "checkpoint.h5").unlink()            # the step-15 pause checkpoint; step 12 remains
    assert len(RunFolder(split).states()) == 3
    damaged = split / "fields.h5"
    damaged.write_bytes(damaged.read_bytes()[:200])

    # Resuming removes the state after the checkpoint and rebuilds the field file up to step 12.
    run(case, split, resume=True, log=quiet, max_steps=2)
    assert len(RunFolder(split).states()) == 2
    phase_snapshots = [k for k in field_snapshots(split) if k.startswith("Function/phase_field/")]
    assert len(phase_snapshots) == 3              # t = 0 and steps 9, 12

    # A second resume (from the healthy step-14 pause) completes the run as if never interrupted.
    run(case, split, resume=True, log=quiet, max_steps=4)
    a, b = read_record(full / "record.csv"), read_record(split / "record.csv")
    for col in ("time", "crack_length", "c_max", "energy", "reaction"):
        np.testing.assert_allclose(a[col], b[col], rtol=1e-12, err_msg=col)
    assert [t for t, _ in RunFolder(split).states()] == [t for t, _ in RunFolder(full).states()]
    assert assert_same_fields(full, split) == 5   # t = 0 and four states


def test_steps_land_on_load_peaks(tmp_path):
    case = small_case()
    run(case, tmp_path / "r", log=quiet)
    rec = read_record(tmp_path / "r" / "record.csv")
    period = case.loading.period
    assert np.min(np.abs(rec["time"] - 0.5 * period)) < 1e-12 * period
    assert np.max(np.diff(np.r_[0.0, rec["time"]])) <= period / 20 * (1 + 1e-9)
    assert rec["load"].max() == pytest.approx(case.loading.maximum)


def test_stiffness_factor():
    from h2fatigue.models.gradient_flow.model import stiffness_factor
    assert stiffness_factor(1.0, 1.0, -0.1) == pytest.approx(1.0)
    assert stiffness_factor(4.25, 1.0, -0.1) == pytest.approx(0.675)   # peak of the paper runs
    assert stiffness_factor(11.0, 1.0, -0.1) == pytest.approx(0.0)     # E would vanish here


def test_snes_newton_gives_the_same_steps_as_the_deprecated_newton_solver(tmp_path, monkeypatch):
    # FEniCSx 0.10 and later solve with PETSc SNES. Until NewtonSolver is removed, check that SNES
    # gives the same steps, iterations and results as NewtonSolver, the solver of the paper runs.
    import dolfinx.fem.petsc as fem_petsc
    if not hasattr(fem_petsc, "NewtonSolverNonlinearProblem"):
        pytest.skip("FEniCSx 0.9 solves with NewtonSolver itself")
    case = small_case()
    run(case, tmp_path / "snes", log=quiet, max_steps=12)
    monkeypatch.setattr(fem_petsc, "NonlinearProblem", fem_petsc.NewtonSolverNonlinearProblem)
    monkeypatch.delattr(fem_petsc, "NewtonSolverNonlinearProblem")
    run(case, tmp_path / "newton", log=quiet, max_steps=12)
    a, b = read_record(tmp_path / "snes" / "record.csv"), read_record(tmp_path / "newton" / "record.csv")
    assert np.array_equal(a["newton_iterations"], b["newton_iterations"])
    for col in ("time", "crack_length", "c_max", "f_min", "energy", "reaction"):
        np.testing.assert_allclose(a[col], b[col], rtol=1e-10, err_msg=col)


def test_plastic_strain_stays_zero_with_plasticity_off(tmp_path):
    # P must follow its flow rule only; dF/dP must not enter its equation (it did in the paper script).
    from h2fatigue.records import read_h5
    case = small_case()
    case.model_options["plasticity_model"] = False
    run(case, tmp_path / "run", log=quiet, max_steps=6)
    w = read_h5(tmp_path / "run" / "checkpoint.h5")[0]["w"]
    from h2fatigue.models.gradient_flow.model import GradientFlowModel
    W = GradientFlowModel(case).w.function_space
    p_dofs = np.concatenate([np.asarray(W.sub(k).collapse()[1]).ravel() for k in (5, 6, 7)])
    assert np.abs(w[p_dofs]).max() < 1e-12


def test_resume_restores_the_record_from_the_checkpoint(tmp_path):
    # The drive may not have uploaded record.csv when the session stopped; the checkpoint holds it.
    case = small_case()
    run(case, tmp_path / "full", log=quiet, max_steps=8)
    run(case, tmp_path / "split", log=quiet, max_steps=4)
    (tmp_path / "split" / "record.csv").write_text("time,cycle\n0.5,")      # what an incomplete upload leaves
    run(case, tmp_path / "split", resume=True, log=quiet, max_steps=4)
    a = read_record(tmp_path / "full" / "record.csv")
    b = read_record(tmp_path / "split" / "record.csv")
    np.testing.assert_allclose(a["time"], b["time"], rtol=1e-12)
    np.testing.assert_allclose(a["crack_length"], b["crack_length"], rtol=1e-12)


def test_an_old_checkpoint_with_a_broken_record_starts_the_run_again(tmp_path):
    # Checkpoints written before the record was stored in them: if record.csv does not reach back
    # to the first step, the history cannot be trusted and the run starts from the beginning.
    from h2fatigue.records import read_h5, write_h5
    case = small_case()
    run(case, tmp_path / "full", log=quiet, max_steps=8)
    split = tmp_path / "split"
    run(case, split, log=quiet, max_steps=4)
    for name in ("checkpoint.h5", "checkpoint_prev.h5"):
        p = split / name
        if p.exists():
            arrays, attrs = read_h5(p)
            arrays.pop("record")
            attrs.pop("record_columns")
            write_h5(p, arrays, attrs)
    lines = (split / "record.csv").read_text().splitlines()
    (split / "record.csv").write_text("\n".join([lines[0]] + lines[3:]) + "\n")   # first rows lost
    messages = []
    run(case, split, resume=True, log=messages.append, max_steps=4)
    assert any("starts again from the beginning" in m for m in messages)
    run(case, split, resume=True, log=quiet, max_steps=4)   # the restarted run resumes cleanly
    a, b = read_record(tmp_path / "full" / "record.csv"), read_record(split / "record.csv")
    np.testing.assert_allclose(a["crack_length"], b["crack_length"], rtol=1e-12)
    assert len(a["time"]) == len(b["time"])


def test_a_checkpoint_is_also_written_after_ten_minutes(tmp_path, monkeypatch):
    """Long steps: a checkpoint after CHECKPOINT_SECONDS of computing even if the step count is not
    reached, so a session that dies loses little work."""
    from h2fatigue.models.gradient_flow import model as gf
    from h2fatigue.records import RunFolder
    steps = []
    original = RunFolder.write_checkpoint

    def spy(self, arrays, time, cycle, extra):
        steps.append(extra["steps"])
        return original(self, arrays, time=time, cycle=cycle, extra=extra)

    monkeypatch.setattr(RunFolder, "write_checkpoint", spy)
    monkeypatch.setattr(gf, "CHECKPOINT_SECONDS", -1)     # every step is "ten minutes later"
    case = small_case()
    case.output.checkpoint_every_steps = 1000
    run(case, tmp_path / "r", log=quiet, max_steps=3)
    assert steps == [1, 2, 3, 3]                          # three timed checkpoints and the final one
