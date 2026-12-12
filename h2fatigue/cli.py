"""Command line: h2fatigue <command> ...

Commands:

  hydrogen   concentration, coverage, toughness factor and predicted acceleration for a gas
  new-case   write a case file with documented defaults for a model
  check      check a case file and list every problem
  run        run one case into a run folder
  resume     continue a run folder from its last checkpoint
  batch      run many cases side by side, one per processor core; finished runs are skipped
             and stopped runs are resumed
  post       growth rate, crack extension and cycles of one or more run folders
  verify-x65 compare boundary_layer runs with the X65 records published with the paper
  report-gf  table and crack curves of gradient_flow runs (Landmark 2, Table 4 and Fig. 5)
  version    print the package version
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, fatigue, hydrogen
from .config import Case, ConfigError, MODELS, template


def _hydrogen(args):
    if args.concentration is not None:
        c = args.concentration
        source = "given"
    else:
        c = float(hydrogen.lattice_concentration(args.pressure, args.temperature, args.fraction))
        source = "Sieverts' law, Abel-Noble fugacity, SM490B solubility"
    theta = float(hydrogen.coverage(c, args.binding_energy * 1e3, args.temperature))
    fc = float(hydrogen.toughness_factor(theta, args.chi))
    out = {
        "lattice_concentration_wppm": c,
        "concentration_source": source,
        "coverage": theta,
        "toughness_factor": fc,
        "acceleration_threshold_of_air": float(fatigue.similarity_acceleration(fc, 0)),
        "acceleration_consistent_threshold": float(fatigue.similarity_acceleration(fc, 1)),
        "note": "Accelerations follow the similarity law, which assumes uniform coverage and a "
                "fatigue history well above the threshold.",
    }
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"Lattice hydrogen      C     = {c:.4g} wppm ({source})")
    print(f"Grain-boundary cover  theta = {theta:.3f}")
    print(f"Toughness factor      f_C   = {fc:.3f}")
    print(f"Acceleration, threshold of air    (zeta = 0): {out['acceleration_threshold_of_air']:.2f}")
    print(f"Acceleration, consistent threshold (zeta = 1): {out['acceleration_consistent_threshold']:.2f}")
    print(out["note"])
    return 0


def _new_case(args):
    case = template(args.model)
    case.save(args.path)
    print(f"wrote {args.path} ({args.model}); edit it, then run: h2fatigue check {args.path}")
    return 0


def _check(args):
    try:
        case = Case.load(args.path)
    except (ConfigError, ValueError, TypeError) as err:
        print(f"{args.path}: cannot be read: {err}")
        return 1
    problems = case.problems()
    if problems:
        print(f"{args.path}: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"{args.path}: valid ({case.model}, case '{case.name}')")
    return 0


def _out_dir(case, out):
    from pathlib import Path
    return Path(out) / case.name


def _run(args):
    from .models import get_runner
    case = Case.load(args.case).check()
    folder = _out_dir(case, args.out)
    hours = args.max_hours * 3600 if args.max_hours else None
    get_runner(case.model)(case, folder, max_wall_seconds=hours)
    print(f"run folder: {folder}")
    return 0


def _resume(args):
    from pathlib import Path
    from .models import get_runner
    folder = Path(args.folder)
    case = Case.load(folder / "parameters.json").check()
    hours = args.max_hours * 3600 if args.max_hours else None
    get_runner(case.model)(case, folder, resume=True, max_wall_seconds=hours)
    return 0


def _skip_reason(case_path, out):
    """Why the run of this case must not be started or resumed, or None if it should run."""
    import json as _json
    from pathlib import Path
    case = Case.load(case_path).check()
    folder = Path(out) / case.name
    manifest = folder / "manifest.json"
    saved = folder / "parameters.json"
    if saved.exists() and _json.loads(saved.read_text()) != _json.loads(_json.dumps(case.to_dict())):
        # Never mix settings: an old run of this name must not be skipped or resumed as if it were new.
        return (f"not run: {folder} holds a run with different settings; "
                "choose a new --out folder or delete the old run folder")
    status = _json.loads(manifest.read_text()).get("status", "") if manifest.exists() else ""
    if status.startswith("finished"):
        return "skipped (finished)"
    if status.startswith(("failed", "stopped")):
        # the model ended the run itself; resuming would repeat the same end
        return f"skipped ({status}); delete {folder} to run it again"
    return None


def _batch_one(job):
    """Run, resume or skip one case; runs in a separate process."""
    import json as _json
    from pathlib import Path
    from .models import get_runner
    case_path, out, seconds = job
    case = Case.load(case_path).check()
    reason = _skip_reason(case_path, out)
    if reason:
        return case.name, reason
    folder = Path(out) / case.name
    manifest = folder / "manifest.json"
    resume = (folder / "checkpoint.h5").exists() or (folder / "checkpoint_prev.h5").exists()
    log_path = folder / "run.log"
    folder.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as fh:
        def log(msg):
            fh.write(msg + "\n")
            fh.flush()
            print(msg, flush=True)           # progress also in the notebook cell
        try:
            get_runner(case.model)(case, folder, resume=resume, log=log, max_wall_seconds=seconds)
        except Exception as err:            # keep the other runs going; the error is in run.log
            log(f"FAILED: {type(err).__name__}: {err}")
            return case.name, f"failed: {err}"
    status = _json.loads(manifest.read_text()).get("status", "")
    return case.name, ("resumed, " if resume else "") + status


def _out_folders(cases, out, out_root=None):
    """Parent folder of each run: out, or with out_root, out_root/<folder of the case file>,
    so that cases/x65/satT.json runs in <out_root>/x65/satT."""
    from pathlib import Path
    if out_root is None:
        return [out] * len(cases)
    return [str(Path(out_root) / Path(c).resolve().parent.name) for c in cases]


def _physical_cores():
    """Number of physical cores. Two hardware threads of one core share its arithmetic units, so a
    sparse LU solve gains nothing from the second one; the solver threads are counted in cores."""
    import os
    cores = set()
    try:
        for block in open("/proc/cpuinfo").read().split("\n\n"):      # one block per hardware thread
            fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
            fields = {k.strip(): v.strip() for k, v in fields.items()}
            if "physical id" in fields and "core id" in fields:
                cores.add((fields["physical id"], fields["core id"]))
    except OSError:
        pass
    return len(cores) or os.cpu_count() or 1


def _batch(args):
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed
    seconds = args.max_hours * 3600 if args.max_hours else None
    jobs = []
    for c, out in zip(args.cases, _out_folders(args.cases, args.out, args.out_root)):
        reason = _skip_reason(c, out)
        if reason:
            print(f"{Case.load(c).name}: {reason}", flush=True)
        else:
            jobs.append((c, out, seconds))
    if not jobs:
        print("nothing to run")
        return 0
    workers = min(args.workers or os.cpu_count() or 1, len(jobs))
    threads = max(1, _physical_cores() // workers)   # shared out, so a single run uses every core
    # The threads go to MUMPS (OpenMP). BLAS stays on one thread: MUMPS calls BLAS from inside its
    # own threads, and threads inside threads overload the cores. Measured on the dv16 mesh with
    # 2 cores, 6 steps: 595 s serial, 378 s like this, 431 s with BLAS threads as well.
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    # "spawn" starts each worker as a new Python process that reads these settings; a forked worker
    # would inherit the thread pools NumPy has already set up in this process.
    context = multiprocessing.get_context("spawn")
    print(f"{len(jobs)} cases on {workers} worker(s) with {threads} thread(s) each; logs in <out>/<case>/run.log")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(_batch_one, j) for j in jobs]
        for f in as_completed(futures):
            name, status = f.result()
            print(f"{name}: {status}", flush=True)
    return 0


def _crack_path(args):
    import csv
    from pathlib import Path

    from .verify.gradient_flow import crack_path
    for folder in map(Path, args.folders):
        if not (folder / "mesh.h5").exists():
            continue
        rows = crack_path(folder)
        if not rows:
            print(f"{folder.name}: no saved states yet")
            continue
        with open(folder / "crack_path.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        last = rows[-1]
        print(f"{folder.name}: cycle {last['cycle']:.2f}  tip {last['a_tip']:.3f}  total length {last['gamma']:.3f}"
              f"  ratio {last['ratio']:.2f}  largest |y| of the crack {last['y_extent']:.3f}")
    return 0


def _repair_record(args):
    from pathlib import Path
    from .records import repair_record
    for folder in args.folders:
        if (Path(folder) / "record.csv").exists():
            print(f"{Path(folder).name}: {repair_record(folder)}")
    return 0


def _post(args):
    import csv
    from pathlib import Path
    from . import post
    from .records import read_record
    rows = []
    for folder in args.folders:
        folder = Path(folder)
        man = json.loads((folder / "manifest.json").read_text()) if (folder / "manifest.json").exists() else {}
        rec = read_record(folder / "record.csv") if (folder / "record.csv").exists() else {"cycle": []}
        if len(rec["cycle"]) == 0:
            print(f"{folder.name}: status {man.get('status', '?')}; no steps recorded yet")
            continue
        N, a = rec["cycle"], rec["crack_length"]
        rate = post.growth_rate(N, a)
        print(f"{folder.name}: status {man.get('status', '?')}; cycles {N[0]:.0f} to {N[-1]:.0f}; "
              f"crack {a[0]:.4g} to {a[-1]:.4g}; growth rate {rate:.4g} per cycle (burst onsets)")
        rows.append({"case": folder.name, "status": man.get("status", "?"), "first_cycle": N[0], "last_cycle": N[-1],
                     "first_crack": a[0], "last_crack": a[-1], "growth_rate": rate})
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"summary: {args.csv}")
    return 0


def _verify_x65(args):
    from pathlib import Path
    from .verify.x65 import compare
    rows = []
    for folder in sorted(Path(args.runs).iterdir()):
        if (folder / "record.csv").exists():
            try:
                rows.append(compare(folder))
            except FileNotFoundError:
                continue
    print(f"{'case':10s} {'rate':>11s} {'reference':>11s} {'diff %':>8s}  status")
    for r in rows:
        print(f"{r['name']:10s} {r['rate_mm_per_cycle']:11.4e} {r['rate_reference']:11.4e} "
              f"{r['rate_difference_percent']:8.2f}  {r['status']}")
    return 0


def _report_gf(args):
    from pathlib import Path
    from .report import gradient_flow_table, plot_crack_curves, print_table
    rows = gradient_flow_table(args.runs, reference=args.reference)
    print_table(rows)
    if args.csv and rows:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"table: {args.csv}")
    if args.figure:
        plot_crack_curves(args.runs, Path(args.figure))
        print(f"figure: {args.figure} (and .pdf)")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="h2fatigue", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    h = sub.add_parser("hydrogen", help="hydrogen uptake, coverage and predicted acceleration")
    h.add_argument("--pressure", type=float, default=10.0, help="total gas pressure in MPa (default 10)")
    h.add_argument("--fraction", type=float, default=1.0, help="H2 mole fraction of the gas (default 1)")
    h.add_argument("--temperature", type=float, default=293.15, help="temperature in K (default 293.15)")
    h.add_argument("--binding-energy", type=float, default=30.0, help="grain-boundary binding energy in kJ/mol (default 30)")
    h.add_argument("--chi", type=float, default=hydrogen.CHI, help="toughness reduction at full coverage (default 0.89)")
    h.add_argument("--concentration", type=float, default=None, help="lattice concentration in wppm; overrides the gas")
    h.add_argument("--json", action="store_true", help="print the result as JSON")
    h.set_defaults(func=_hydrogen)

    n = sub.add_parser("new-case", help="write a case file with defaults")
    n.add_argument("model", choices=MODELS)
    n.add_argument("path")
    n.set_defaults(func=_new_case)

    c = sub.add_parser("check", help="check a case file")
    c.add_argument("path")
    c.set_defaults(func=_check)

    r = sub.add_parser("run", help="run one case")
    r.add_argument("case", help="case file (JSON)")
    r.add_argument("--out", default="runs", help="parent folder of the run folder (default runs)")
    r.add_argument("--max-hours", type=float, default=None, help="pause with a checkpoint after this many hours")
    r.set_defaults(func=_run)

    rs = sub.add_parser("resume", help="continue a run from its last checkpoint")
    rs.add_argument("folder")
    rs.add_argument("--max-hours", type=float, default=None)
    rs.set_defaults(func=_resume)

    b = sub.add_parser("batch", help="run many cases side by side")
    b.add_argument("cases", nargs="+", help="case files (JSON)")
    where = b.add_mutually_exclusive_group()
    where.add_argument("--out", default="runs", help="parent folder of all run folders (default runs)")
    where.add_argument("--out-root", default=None,
                       help="one parent folder per set: <out-root>/<folder of the case file>")
    b.add_argument("--workers", type=int, default=None, help="parallel runs (default: number of cores)")
    b.add_argument("--max-hours", type=float, default=None, help="pause every run after this many hours")
    b.set_defaults(func=_batch)

    po = sub.add_parser("post", help="summarise run folders")
    po.add_argument("folders", nargs="+")
    po.add_argument("--csv", default=None, help="also save the summary to this .csv")
    po.set_defaults(func=_post)

    rr = sub.add_parser("repair-record", help="drop the rows of an abandoned earlier attempt from record.csv")
    rr.add_argument("folders", nargs="+")
    rr.set_defaults(func=_repair_record)

    cp = sub.add_parser("crack-path", help="gradient_flow: tip position, total crack length and branching, "
                                           "from the saved states; writes crack_path.csv in each run folder")
    cp.add_argument("folders", nargs="+")
    cp.set_defaults(func=_crack_path)

    vx = sub.add_parser("verify-x65", help="compare X65 runs with the published records")
    vx.add_argument("runs", help="folder that holds the run folders")
    vx.set_defaults(func=_verify_x65)

    rg = sub.add_parser("report-gf", help="table and figure of gradient_flow runs")
    rg.add_argument("runs", help="folder that holds the run folders")
    rg.add_argument("--reference", default="gf_air", help="case in air used for the acceleration")
    rg.add_argument("--figure", default=None, help="save the crack curves to this .png")
    rg.add_argument("--csv", default=None, help="also save the table to this .csv")
    rg.set_defaults(func=_report_gf)

    v = sub.add_parser("version", help="print the version")
    v.set_defaults(func=lambda a: print(__version__) or 0)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
