import json

import numpy as np
import pytest

from h2fatigue import cli, post
from h2fatigue.config import Case, ConfigError, MODELS, template
from h2fatigue.records import RunFolder, read_record


@pytest.mark.parametrize("model", MODELS)
def test_templates_are_valid_and_round_trip(tmp_path, model):
    case = template(model).check()
    path = tmp_path / "parameters.json"
    case.save(path)
    again = Case.load(path)
    assert again.to_dict() == case.to_dict()


def test_check_lists_every_problem():
    case = Case(model="nope")
    case.material.poisson_ratio = 0.6
    case.fatigue.zeta = 3
    case.stepping.steps_per_cycle_min = 2
    with pytest.raises(ConfigError) as err:
        case.check()
    msg = str(err.value)
    for word in ("model", "poisson_ratio", "zeta", "steps_per_cycle_min"):
        assert word in msg


def test_unknown_keys_are_reported(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"name": "x", "material": {"youngs_modulus": 1.0, "typo": 2}}))
    with pytest.raises(ConfigError):
        Case.load(path)


def test_run_folder_record_checkpoint_and_resume(tmp_path):
    run = RunFolder(tmp_path / "run", case=template("gradient_flow"),
                    columns=["time", "cycle", "crack_length"])
    run.update_manifest(status="running")
    for i in range(10):
        run.append({"time": 0.1 * i, "cycle": 0.1 * i, "crack_length": 0.01 * i})
        if i == 5:
            run.write_checkpoint({"u": np.arange(4.0)}, time=0.5, cycle=0.5)
    run.write_checkpoint({"u": np.arange(4.0) + 1}, time=0.9, cycle=0.9)
    run.close()

    arrays, attrs = run.latest_checkpoint()
    assert attrs["time"] == pytest.approx(0.9)
    assert np.allclose(arrays["u"], np.arange(4.0) + 1)
    assert (run.path / "checkpoint_prev.h5").exists()

    # a run cut off after its checkpoint at t = 0.5 drops later rows when it resumes
    run.truncate_record(0.5)
    rec = read_record(run.path / "record.csv")
    assert rec["time"][-1] == pytest.approx(0.5)
    assert run.manifest()["status"] == "running"
    assert (run.path / "parameters.json").exists()


@pytest.mark.parametrize("cut_row", ["0.0", "0.3,0.", "1.5e-"])
def test_a_half_written_last_row_is_dropped_on_resume(tmp_path, cut_row):
    # A session stopped while writing a row, just after its checkpoint at t = 0.5.
    run = RunFolder(tmp_path / "run", columns=["time", "cycle", "crack_length"])
    for i in range(6):
        run.append({"time": 0.1 * i, "cycle": 0.1 * i, "crack_length": 0.01 * i})
    run.close()
    with open(run.path / "record.csv", "a") as fh:
        fh.write(cut_row)
    run.truncate_record(0.5)
    rec = read_record(run.path / "record.csv")
    assert len(rec["time"]) == 6
    assert np.isfinite(rec["crack_length"]).all()


def test_states_are_listed_by_time_and_unreadable_files_skipped(tmp_path):
    run = RunFolder(tmp_path / "run")
    run.write_state(2, {"phi": np.ones(3)}, time=2.0)
    run.write_state(1, {"phi": np.ones(3)}, time=1.0)
    (run.path / "state_3.h5").write_bytes(b"not an HDF5 file")
    assert [(t, p.name) for t, p in run.states()] == [(1.0, "state_1.h5"), (2.0, "state_2.h5")]


def test_state_file_stores_time_and_cycle(tmp_path):
    from h2fatigue.records import read_h5
    run = RunFolder(tmp_path / "run")
    run.write_state(12, {"phi": np.ones(3)}, time=3.6e-3)
    arrays, attrs = read_h5(run.path / "state_12.h5")
    assert attrs["cycle"] == 12 and attrs["time"] == pytest.approx(3.6e-3)


def test_post_quantities():
    N = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
    a = np.array([0.16, 0.16, 0.18, 0.18, 0.30, 0.30, 0.42])
    assert post.cycles_to_extension(N, a, 0.015) == pytest.approx(1.75)
    assert np.isnan(post.cycles_to_extension(N, a, 1.0))
    Nb, ab = post.burst_onsets(N, a, jump=0.05)
    assert list(Nb) == [4.0, 6.0]
    assert post.growth_rate(N, a, jump=0.005) == pytest.approx(np.polyfit([2, 4, 6], [0.18, 0.30, 0.42], 1)[0])
    assert post.acceleration(12.6, 10.6) == pytest.approx(1.1887, abs=1e-4)


def test_cli_hydrogen_json(capsys):
    assert cli.main(["hydrogen", "--pressure", "34", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["lattice_concentration_wppm"] == pytest.approx(0.0170, abs=5e-5)
    assert out["acceleration_consistent_threshold"] > out["acceleration_threshold_of_air"] > 1.0


def test_cli_new_case_and_check(tmp_path, capsys):
    path = tmp_path / "case.json"
    assert cli.main(["new-case", "gradient_flow", str(path)]) == 0
    assert cli.main(["check", str(path)]) == 0
    data = json.loads(path.read_text())
    data["fatigue"]["zeta"] = 5
    path.write_text(json.dumps(data))
    assert cli.main(["check", str(path)]) == 1
    assert "zeta" in capsys.readouterr().out


def test_every_model_has_a_template_and_a_runner_entry():
    from h2fatigue.config import TEMPLATES
    from h2fatigue.models import MODELS as RUNNERS
    assert set(TEMPLATES) == set(MODELS) == set(RUNNERS)


def test_unknown_model_names_are_rejected():
    from h2fatigue.models import get_runner
    with pytest.raises(ConfigError, match="model must be one of"):
        template("no_such_model")
    with pytest.raises(ValueError, match="unknown model"):
        get_runner("no_such_model")


def test_state_names_keep_high_cycle_counts_apart(tmp_path):
    run = RunFolder(tmp_path / "run")
    for n in (1234567, 1234568):
        run.write_state(n, {"phi": np.ones(2)}, time=float(n))
    assert len(run.states()) == 2


def test_batch_does_not_resume_a_run_the_model_ended(tmp_path):
    case = template("boundary_layer")
    case_file = tmp_path / "case.json"
    case.save(case_file)
    folder = RunFolder(tmp_path / "out" / case.name, case=case)
    folder.update_manifest(status="failed: time step 1e-12 below dt_min = 2e-12")
    folder.write_checkpoint({"u": np.zeros(2)}, time=1.0, cycle=1.0)
    name, status = cli._batch_one((str(case_file), str(tmp_path / "out"), None))
    assert status.startswith("skipped (failed")


def test_model_specific_settings_are_checked():
    bl = template("boundary_layer")
    bl.stepping.steps_per_cycle_min = 5
    bl.loading.kind = "U"
    gf = template("gradient_flow")
    gf.loading.kind = "K"
    msg_bl, msg_gf = " ".join(bl.problems()), " ".join(gf.problems())
    assert "even" in msg_bl and "'K'" in msg_bl
    assert "'U'" in msg_gf


def test_out_root_gives_each_set_its_own_folder(tmp_path):
    cases = ["cases/x65/satT.json", "cases/gradient_flow/gf_air.json"]
    assert cli._out_folders(cases, "runs") == ["runs", "runs"]
    outs = cli._out_folders(cases, "runs", out_root=str(tmp_path))
    assert outs == [str(tmp_path / "x65"), str(tmp_path / "gradient_flow")]


def test_a_write_refused_for_a_moment_is_retried(tmp_path, monkeypatch):
    import h2fatigue.records as records
    monkeypatch.setattr(records.time, "sleep", lambda s: None)
    calls = {"n": 0}
    real = records.h5py.File

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("Unable to synchronously create file")
        return real(*args, **kwargs)

    monkeypatch.setattr(records.h5py, "File", flaky)
    records.write_h5(tmp_path / "a.h5", {"x": np.ones(3)})
    monkeypatch.setattr(records.h5py, "File", real)
    assert records.read_h5(tmp_path / "a.h5")[0]["x"].sum() == 3.0


def test_checkpoint_holds_the_record_and_restores_it(tmp_path):
    run = RunFolder(tmp_path / "run", columns=["time", "cycle", "crack_length"])
    for i in range(5):
        run.append({"time": 0.1 * i, "cycle": 0.1 * i, "crack_length": 0.01 * i})
    run.write_checkpoint({"u": np.zeros(2)}, time=0.4, cycle=0.4)
    run.close()
    (run.path / "record.csv").unlink()
    again = RunFolder(tmp_path / "run")
    again.restore_record(*again.latest_checkpoint())
    rec = read_record(run.path / "record.csv")
    assert len(rec["time"]) == 5 and rec["crack_length"][-1] == pytest.approx(0.04)


def test_repair_keeps_the_final_attempt_of_a_restarted_run(tmp_path):
    from h2fatigue.records import repair_record
    run = RunFolder(tmp_path / "run", columns=["time", "cycle", "crack_length"])
    for t in (0.5, 0.6, 0.7, 0.1, 0.2, 0.3, 0.4):        # abandoned attempt, then the final one
        run.append({"time": t, "cycle": t, "crack_length": t / 10})
    run.close()
    run._rows = []
    run.write_checkpoint({"u": np.zeros(2)}, time=0.4, cycle=0.4, extra={"steps": 4})
    assert repair_record(run.path).startswith("repaired")
    rec = read_record(run.path / "record.csv")
    assert list(rec["time"]) == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert repair_record(run.path) == "ok"
    again = RunFolder(run.path)
    again.restore_record(*again.latest_checkpoint())
    assert list(read_record(run.path / "record.csv")["time"]) == pytest.approx([0.1, 0.2, 0.3, 0.4])


def test_repair_refuses_when_the_final_attempt_does_not_match_the_checkpoint(tmp_path):
    from h2fatigue.records import repair_record
    run = RunFolder(tmp_path / "run", columns=["time", "cycle", "crack_length"])
    for t in (0.5, 0.6, 0.1, 0.2):
        run.append({"time": t, "cycle": t, "crack_length": t / 10})
    run.close()
    run._rows = []
    run.write_checkpoint({"u": np.zeros(2)}, time=0.2, cycle=0.2, extra={"steps": 5})
    assert repair_record(run.path).startswith("not repaired")


def test_batch_gives_a_single_remaining_run_all_the_cores(tmp_path, monkeypatch, capsys):
    """Finished runs are skipped before the workers start, and the cores are shared out among the
    runs that are left: one run left gets every physical core as a solver thread."""
    import os
    from concurrent import futures
    from h2fatigue import cli
    seen = {}

    class NoPool:                                # records the settings instead of starting runs
        def __init__(self, max_workers, mp_context):
            seen["workers"] = max_workers
            seen["threads"] = os.environ["OMP_NUM_THREADS"]
            seen["blas"] = os.environ["OPENBLAS_NUM_THREADS"]
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def submit(self, fn, job):
            f = futures.Future()
            f.set_result(("x", "not run"))
            return f

    monkeypatch.setattr(futures, "ProcessPoolExecutor", NoPool)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(cli, "_physical_cores", lambda: 4)  # 8 hardware threads on 4 cores
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    paths = []
    for name in ("done", "todo"):
        c = template("boundary_layer")
        c.name = name
        p = tmp_path / f"{name}.json"
        c.save(p)
        paths.append(str(p))
    done = tmp_path / "out" / "done"
    done.mkdir(parents=True)
    Case.load(paths[0]).save(done / "parameters.json")
    (done / "manifest.json").write_text('{"status": "finished: end of loading"}')
    assert cli.main(["batch", *paths, "--out", str(tmp_path / "out")]) == 0
    assert seen == {"workers": 1, "threads": "4", "blas": "1"}
    assert "done: skipped (finished)" in capsys.readouterr().out


def test_physical_cores_counts_cores_not_hardware_threads(monkeypatch):
    import builtins
    import io
    import os
    n = cli._physical_cores()
    assert 1 <= n <= (os.cpu_count() or 1)
    # 4 hardware threads on 2 cores (two per core)
    fake = "\n\n".join(f"processor\t: {i}\nphysical id\t: 0\ncore id\t\t: {i % 2}" for i in range(4))
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open",
                        lambda f, *a, **k: io.StringIO(fake) if f == "/proc/cpuinfo" else real_open(f, *a, **k))
    assert cli._physical_cores() == 2
