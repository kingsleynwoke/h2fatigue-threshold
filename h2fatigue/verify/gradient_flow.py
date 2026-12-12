"""Verification studies of the gradient-flow model (plan, Section 5, studies A2 to A5).

Each study has a function that writes its case files and a function that analyses the finished
runs. The analysis needs only NumPy (no FEniCSx), so it can run anywhere the run folders are.

A2  spatial convergence: the same case on meshes with h = eps/2, eps/4, eps/8 at fixed eps;
    the cycles to grow the crack by 0.2 and 1.0 and the peak concentration, with the observed
    order of convergence.
A3  temporal convergence: fixed steps of period/16 ... period/256 on one mesh; errors of the phase
    field and the concentration in the Bochner norm L2(0, T; L2) and L2(0, T; H1) against the finest
    run, at the times of the coarsest run, and the observed order.
A4  energy balance: for every complete load cycle, the change of the free energy minus the work
    done by the grips must not be positive (Eq. gfEDI, discrete form).
A5  time rescaling: (T, D, m0, m1, eta) and (T/s, sD, s m0, s m1, eta/s) must give the same
    record against the cycle count.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .. import post
from ..config import Case
from ..models.specimen import thesis_crack_line_size
from ..models.specimen import NOTCH_DEPTH
from ..records import RunFolder, read_h5, read_record


# ---------------------------------------------------------------------- case writers
def _base(case_file):
    return Case.load(case_file)


def write_spatial_cases(case_file, out_dir, dv=(4, 8, 16), cycles=None):
    """Mesh convergence cases on the thesis mesh family.

    Doubling dv halves every element size and keeps the refinement bands, so the runs form a
    family with refinement ratio 2; dv = 8 is the mesh of the campaign runs.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for value in dv:
        c = _base(case_file)
        c.name = f"A2_{c.name}_dv{value}"
        c.model_options.update({"mesher": "thesis", "thesis_dv": value})
        if cycles:
            c.loading.cycles = cycles
        c.check().save(out / f"{c.name}.json")
        paths.append(out / f"{c.name}.json")
    return paths


def crack_line_size(params):
    """Nominal element size along the crack line of a run, from its parameters."""
    o = params["model_options"]
    if o.get("mesher", "thesis") == "thesis":
        return thesis_crack_line_size(o.get("thesis_dv", 8), o.get("thesis_passes", 5))
    return params["mesh"]["h_over_ell"] * params["material"]["length_scale"]


def write_temporal_cases(case_file, out_dir, steps=(16, 32, 64, 128, 256), cycles=8):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for n in steps:
        c = _base(case_file)
        c.name = f"A3_{c.name}_n{n}"
        c.stepping.steps_per_cycle_min = n
        c.loading.cycles = cycles
        c.output.state_every_cycles = 1.0 / steps[0]
        c.model_options["fixed_steps"] = True
        c.check().save(out / f"{c.name}.json")
        paths.append(out / f"{c.name}.json")
    return paths


def write_rescaling_cases(case_file, out_dir, s=2.0, cycles=2, steps=40):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for tag, f in (("s1", 1.0), (f"s{s:g}", s)):
        c = _base(case_file)
        c.name = f"A5_{c.name}_{tag}"
        c.loading.period = c.loading.period / f
        c.loading.cycles = cycles
        c.hydrogen.diffusivity *= f
        o = c.model_options
        o["m0"] = o.get("m0", 2e4) * f
        o["m1"] = o.get("m1", 2e4) * f
        o["eta"] = o.get("eta", 1e-6) / f
        o["fixed_steps"] = True
        c.stepping.steps_per_cycle_min = steps
        c.check().save(out / f"{c.name}.json")
        paths.append(out / f"{c.name}.json")
    return paths


# ---------------------------------------------------------------------- P1 norms
def _p1_matrices(coords, cells):
    """Mass and stiffness matrices of P1 triangles (scipy sparse)."""
    import scipy.sparse as sp
    x = coords[cells]                                       # (ne, 3, 2)
    d1, d2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    area = 0.5 * np.abs(det)
    Mloc = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0
    Me = area[:, None, None] * Mloc
    Jinv = np.stack([np.stack([d2[:, 1], -d2[:, 0]], 1), np.stack([-d1[:, 1], d1[:, 0]], 1)], 1) / det[:, None, None]
    G = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    grads = np.einsum("eij,jk->eik", np.transpose(Jinv, (0, 2, 1)), G)   # (ne, 2, 3)
    Ke = area[:, None, None] * np.einsum("eai,eaj->eij", grads, grads)
    rows = np.repeat(cells, 3, axis=1).ravel()
    cols = np.tile(cells, (1, 3)).ravel()
    n = coords.shape[0]
    M = sp.csr_matrix((Me.ravel(), (rows, cols)), shape=(n, n))
    K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))
    return M, K


def _states(run_dir):
    out = {}
    for p in Path(run_dir).glob("state_*.h5"):
        arrays, attrs = read_h5(p)
        out[round(float(attrs["cycle"]), 6)] = arrays
    return out


# ---------------------------------------------------------------------- analyses
def spatial_convergence(run_dirs, extensions=(0.2, 1.0)):
    """Cycles to each crack extension and the peak concentration up to the largest extension, per mesh.

    The peak concentration rises while the crack grows, so it is compared at the same extension on
    every mesh, not over whole runs: a run counts as soon as it has passed the largest extension,
    whether or not it has reached crack_stop."""
    last = max(extensions)
    c_key = f"c_max_to_N_{last:g}"
    rows = []
    for d in run_dirs:
        rec = read_record(Path(d) / "record.csv")
        params = json.loads((Path(d) / "parameters.json").read_text())
        row = {"run": Path(d).name, "h": crack_line_size(params)}
        for da in extensions:
            row[f"N_{da:g}"] = post.cycles_to_extension(rec["cycle"], rec["crack_length"], da)
        n_last = row[f"N_{last:g}"]
        row[c_key] = float(rec["c_max"][rec["cycle"] <= n_last].max()) if np.isfinite(n_last) else np.nan
        rows.append(row)
    rows.sort(key=lambda r: -r["h"])
    finest = rows[-3:]                                       # the order is estimated on the three finest meshes
    for key in [f"N_{da:g}" for da in extensions] + [c_key]:
        v = [r[key] for r in finest]
        if len(v) >= 3 and np.all(np.isfinite(v)):
            if (v[0] - v[1]) * (v[1] - v[2]) <= 0:          # not monotone: no order can be estimated
                rows[-1][f"{key}_observed_order"] = float("nan")
                continue
            e1, e2 = abs(v[0] - v[1]), abs(v[1] - v[2])
            ratio = finest[0]["h"] / finest[1]["h"]
            order = np.log(e1 / e2) / np.log(ratio) if e1 > 0 and e2 > 0 else np.nan
            rows[-1][f"{key}_observed_order"] = float(order)
            if np.isfinite(order) and order > 0:
                rows[-1][f"{key}_extrapolated"] = float(v[2] + (v[2] - v[1]) / (ratio ** order - 1))
    return rows


def temporal_convergence(run_dirs):
    """Bochner-norm errors of phi and c against the run with the most steps per cycle.

    The error of each run is evaluated at the stored states it shares with the reference run
    (every 1/16 cycle) and summed with the coarsest step dt:
        ||e||_{L2(0,T;X)} = ( sum_n ||e^n||_X^2 dt )^(1/2),  X = L2 or H1.
    """
    runs = []
    for d in run_dirs:
        params = json.loads((Path(d) / "parameters.json").read_text())
        runs.append((params["stepping"]["steps_per_cycle_min"], Path(d), params["loading"]["period"]))
    runs.sort()
    ref_n, ref_dir, period = runs[-1]
    mesh, _ = read_h5(ref_dir / "mesh.h5")
    M, K = _p1_matrices(mesh["p1_coords"], mesh["p1_cells"])
    ref = _states(ref_dir)
    dt = period / runs[0][0]
    out = []
    for n, d, _ in runs[:-1]:
        st = _states(d)
        common = sorted(set(st) & set(ref) - {0.0})
        row = {"steps_per_cycle": n, "dt": period / n, "states_compared": len(common)}
        for field in ("phi", "c"):
            l2 = h1 = 0.0
            for t in common:
                e = st[t][field] - ref[t][field]
                l2 += float(e @ (M @ e)) * dt
                h1 += float(e @ (K @ e)) * dt
            row[f"{field}_L2L2"] = np.sqrt(l2)
            row[f"{field}_L2H1"] = np.sqrt(l2 + h1)
        out.append(row)
    for i in range(1, len(out)):
        for key in ("phi_L2L2", "phi_L2H1", "c_L2L2", "c_L2H1"):
            a, b = out[i - 1][key], out[i][key]
            out[i][f"{key}_order"] = float(np.log(a / b) / np.log(out[i - 1]["dt"] / out[i]["dt"])) if a > 0 and b > 0 else np.nan
    return out


def energy_balance(run_dir):
    """Per complete load cycle: Delta F - W_grips (W_grips by the trapezoidal rule on reaction dU).

    The record has no row at t = 0, so the first cycle is checked from its first step onwards;
    Delta F and W_grips cover the same interval.
    """
    rec = read_record(Path(run_dir) / "record.csv")
    cyc, E, R, U = rec["cycle"], rec["energy"], rec["reaction"], rec["load"]
    dW = 0.5 * (R[1:] + R[:-1]) * np.diff(U)
    rows = []
    for k in range(1, int(np.floor(cyc[-1] + 1e-9)) + 1):
        i0 = int(np.argmin(np.abs(cyc - (k - 1)))) if k > 1 else 0
        i1 = int(np.argmin(np.abs(cyc - k)))
        if abs(cyc[i1] - k) > 1e-6 or (k > 1 and abs(cyc[i0] - (k - 1)) > 1e-6):
            continue
        W = float(dW[i0:i1].sum())
        dF = float(E[i1] - E[i0])
        rows.append({"cycle": k, "dF": dF, "W_grips": W, "dF_minus_W": dF - W, "holds": dF - W <= 1e-8 * max(1.0, abs(W))})
    return rows


def rescaling_check(run_a, run_b, columns=("crack_length", "c_max", "energy", "reaction", "f_min")):
    a = read_record(Path(run_a) / "record.csv")
    b = read_record(Path(run_b) / "record.csv")
    n = min(len(a["cycle"]), len(b["cycle"]))
    out = {"steps_a": len(a["cycle"]), "steps_b": len(b["cycle"]), "steps_compared": n,
           "max_cycle_difference": float(np.max(np.abs(a["cycle"][:n] - b["cycle"][:n])))}
    for col in columns:
        scale = np.max(np.abs(a[col][:n])) or 1.0
        out[f"{col}_max_relative_difference"] = float(np.max(np.abs(a[col][:n] - b[col][:n])) / scale)
    return out


# ---------------------------------------------------------------------- crack path
def crack_surface(coords, cells, phi, eps):
    """Total crack length of an AT1 phase field on linear triangles:
        Gamma = (3/8) int (1 - phi)/eps + eps |grad phi|^2 dx.
    It counts every branch, so for a branched crack it exceeds the tip position."""
    x = np.asarray(coords)[np.asarray(cells)]
    e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    p = np.asarray(phi)[np.asarray(cells)]
    dp1, dp2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    gx = (e2[:, 1] * dp1 - e1[:, 1] * dp2) / det
    gy = (e1[:, 0] * dp2 - e2[:, 0] * dp1) / det
    return float(np.sum(0.5 * np.abs(det) * 3.0 / 8.0 * ((1.0 - p.mean(axis=1)) / eps + eps * (gx ** 2 + gy ** 2))))


def crack_path(run_dir):
    """Crack measures at every saved state of a gradient-flow run, to see whether the crack branched.

    a_tip       farthest broken point (phi < 0.5) beyond the notch tip, anywhere in the specimen
    gamma       total crack length (crack_surface), minus that of the initial damage seed
    y_extent    largest |y| of a broken point ahead of the seed (a straight crack: about eps/2)
    ratio       gamma / (a_tip - a_tip of the seed): about 1 for a straight crack, above 1 with branches
    """
    from ..models.gradient_flow.model import DEFAULT_OPTIONS

    d = Path(run_dir)
    params = json.loads((d / "parameters.json").read_text())
    eps = params["material"]["length_scale"]
    r0 = params["model_options"].get("seed_radius", DEFAULT_OPTIONS["seed_radius"])
    mesh = read_h5(d / "mesh.h5")[0]
    xy, cells = mesh["p1_coords"], mesh["p1_cells"]
    seed = 1.0 - np.exp(-((xy[:, 0] - NOTCH_DEPTH) ** 2 + xy[:, 1] ** 2) / r0 ** 2)
    gamma0 = crack_surface(xy, cells, seed, eps)
    a0 = xy[seed < 0.5, 0].max() - NOTCH_DEPTH
    rows = []
    for time, path in RunFolder(d).states():
        arrays, attrs = read_h5(path)
        phi = arrays["phi"]
        broken = phi < 0.5
        a_tip = float(xy[broken, 0].max() - NOTCH_DEPTH) if broken.any() else 0.0
        gamma = crack_surface(xy, cells, phi, eps) - gamma0
        grown = a_tip - a0
        ahead = broken & (xy[:, 0] - NOTCH_DEPTH > a0)
        rows.append({"cycle": float(attrs["cycle"]), "a_tip": a_tip, "gamma": gamma,
                     "y_extent": float(np.abs(xy[ahead, 1]).max()) if ahead.any() else 0.0,
                     "ratio": gamma / grown if grown > 0.05 else float("nan")})
    return rows
