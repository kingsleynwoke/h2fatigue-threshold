"""Transient-ingress air-to-hydrogen switch (C_0 = 0 in interior) and generalized-p verification.

Starts from the freshly prepared reference air state (results/grid/regrown/initial/10_48_4_50.npz,
cycle 20,387, tip 32.73 um) and compares Rules F, I and R under:
  1. Pre-saturated baseline (C_0 = 1, f = 46.99 Hz) — cross-checks Table 6
  2. Transient ingress at f = 46.99 Hz (C_0 = 0 interior, f w^2 / D = 0.37) — 5 cycles
  3. Transient ingress at f = 1.0 Hz   (C_0 = 0 interior, f w^2 / D = 0.00787, X65 gas test) — 5 cycles

Outputs:
  - results/transient_switch.csv
  - results/generalized_p.csv
  - manuscript/figures/transient.pdf (and results/transient.pdf)
"""
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel, State
from .connectivity import connection
from .contours import excess, tip
from .core import ROOT

INIT_NPZ = ROOT / "results/grid/regrown/initial/10_48_4_50.npz"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "manuscript/figures"


class FastBandModel(BoundaryLayerModel):
    """Exact pure-NumPy/SciPy banded-Cholesky mechanical solver (identical equations, ~50x faster)."""

    def __init__(self, case):
        super().__init__(case)
        n_dof = 2 * self.nn
        mask = np.zeros(n_dof, dtype=bool)
        mask[self.free] = True
        fixed = np.flatnonzero(~mask)
        r = self.rows8
        c = self.cols8
        keep = mask[r] & mask[c] & (r >= c)
        self._keep_idx = np.flatnonzero(keep)
        rr = r[keep]
        cc = c[keep]
        self._bw = int((rr - cc).max()) + 1
        self._flat_band = (rr - cc) * n_dof + cc
        self._fixed_dof = fixed
        self._n_dof = n_dof
        self._BT = np.ascontiguousarray(np.swapaxes(self.B, -1, -2))
        self._B = np.ascontiguousarray(self.B)

    def solve_mech(self, Kload, u, d, epsp, alpha):
        el, B, BT, wdet, dofs, free, nn = self.el, self._B, self._BT, self.wdet, self.dofs, self.free, self.nn
        u = u.copy()
        u[2 * self.outer] = Kload * self.uKx
        u[2 * self.outer + 1] = Kload * self.uKy
        u[2 * self.sym + 1] = 0.0
        g = (1.0 - np.einsum("gi,ei->eg", self.Ng, d[el])) ** 2 + self.k_res

        def resid(uu):
            eps = (B @ uu[dofs][:, None, :, None])[..., 0]
            se, Ct, a1, a2 = self.ret_map(eps, epsp, alpha)
            sig = (g * wdet)[..., None] * se
            Rv = np.bincount(dofs.ravel(), np.sum((BT @ sig[..., None])[..., 0], axis=1).ravel(), self._n_dof)
            return Rv, se, Ct, a1, a2, eps

        out = resid(u)
        res0 = res = float(np.linalg.norm(out[0][free]))
        for it in range(180):
            if res < 1e-9 * max(res0, 1.0) or res < 1e-8:
                break
            if it == 60 and res <= 1e-6 * max(res0, 1.0):
                break
            Ke = np.sum(BT @ ((g * wdet)[..., None, None] * out[2]) @ B, axis=1).ravel()
            ab = np.bincount(self._flat_band, weights=Ke[self._keep_idx], minlength=self._bw * self._n_dof).reshape(self._bw, self._n_dof)
            ab[0, self._fixed_dof] = 1.0
            rhs = -out[0].copy()
            rhs[self._fixed_dof] = 0.0
            du_full = solveh_banded(ab, rhs, lower=True, overwrite_ab=True, overwrite_b=True)
            lam_ = 1.0
            while True:
                ut = u + lam_ * du_full
                o2 = resid(ut)
                r2 = float(np.linalg.norm(o2[0][free]))
                if r2 < res or lam_ < 1e-3:
                    break
                lam_ *= 0.5
            u, out, res = ut, o2, r2
        if res > 1e-6 * max(res0, 1.0) and res > 1e-6:
            raise RuntimeError(f"mechanics did not converge at K = {Kload:.1f}: {res:.2e}")
        se, epsp_n, alpha_n, eps = out[1], out[3], out[4], out[5]
        sh_e = (g * (se[..., 0] + se[..., 1] + se[..., 2]) / 3.0 * wdet).sum(1) / wdet.sum(1)
        sh_n = np.bincount(el.ravel(), np.repeat(sh_e * wdet.sum(1) / 4.0, 4), nn) / self.area_node
        psi = self.psi_e_plus(eps - epsp_n)
        return u, epsp_n, alpha_n, sh_n, psi, g


def make_model(fbar):
    case = Case.load(ROOT / "cases/x65/satC.json")
    case.model_options["fbar"] = float(fbar)
    case.model_options["staggered_max_passes"] = 400
    return FastBandModel(case)


def load_air_state(m, init_c):
    with np.load(INIT_NPZ, allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in State.ARRAYS if k in d}
        scalars = {k: d[k].item() for k in ("N", "a", "jumps", "peak_solves", "capped") if k in d}
    s = m.state_from(arrays, scalars)
    if init_c == 0.0:
        s.C = np.zeros(m.nn, dtype=float)
    else:
        s.C = np.ones(m.nn, dtype=float)
    return s


def run_one(args):
    regime, fbar, init_c, mode, n_cycles = args
    t0 = time.monotonic()
    m = make_model(fbar)
    s = load_air_state(m, init_c)
    n_inc = m.n_inc
    peak = n_inc // 2

    d0 = s.d.copy()
    a0 = s.a
    x = s.abar / m.alpha_T0
    eta = x.copy()
    physical = x.copy()

    ix = m.sym_s
    p = 1000.0 * m.x_s
    count = int(np.rint(300.0 / p[1])) + 1
    assert np.isclose(p[count - 1], 300.0)

    # First, evaluate initial hydrostatic stress if C_0 = 0? No: follow exact step loop
    # where diffusion runs at the end of each load substep k = 1..n_inc (C=0 at k=1, then
    # hydrogen diffuses inward from crack face & d>0.95 nodes during substep 1 BEFORE peak k=2!)
    rows = []
    final_d = None
    for cyc in range(1, n_cycles + 1):
        s.N += 1
        d_floor = s.d.copy()
        for k in range(1, n_inc + 1):
            K = m.K_of(s.N, k)
            Cg = np.einsum("gi,ei->eg", m.Ng, s.C[m.el]) * m.C_env
            q = 1.0 - m.chi * m.coverage(Cg)
            if k == peak:
                argument = {"fixed": physical, "increment": eta, "current": physical / q}[mode]
                coeff = q * degradation(argument, 1.0)
                q_min_peak = float(np.min(q))
                u_pass = s.u
                for passes in range(1, m.opt["staggered_max_passes"] + 1):
                    u_pass, *_, psi, g = m.solve_mech(K, u_pass, s.d, s.epsp, s.alpha)
                    s.H = np.maximum(s.H, psi)
                    d_new = m.solve_damage(s.H, coeff * m.Gc, d_floor)
                    change = float(np.max(np.abs(d_new - s.d)))
                    s.d = d_new
                    if change < m.opt["staggered_tol"]:
                        break
                else:
                    raise RuntimeError(f"Did not converge: {regime} {mode} cyc {cyc}")
            s.u, s.epsp, s.alpha, sh, psi, g = m.solve_mech(K, u_pass if k == peak else s.u, s.d, s.epsp, s.alpha)
            val = g * psi
            step = np.maximum(val - s.alpha_prev, 0.0) / m.alpha_T0
            eta = eta + step / q
            physical = physical + step
            s.alpha_prev = val
            s.C = m.hydrogen_step(s.C, sh, s.d, m.dt)

        a_now = m.crack_tip(s.d)
        adv = 1000.0 * (a_now - a0)
        inc_id = excess(p[:count], s.d[ix][:count], d0[ix][:count])
        conn = connection(m, s.d)
        c_lig_100 = float(s.C[ix][np.argmin(np.abs(p - 100.0))])
        rows.append(dict(
            regime=regime,
            freq_Hz=m.freq,
            fbar=fbar,
            init_C=init_c,
            mode=mode,
            cycle=cyc,
            start_um=a0 * 1000.0,
            advance_um=adv,
            integral_um=inc_id,
            passes=passes,
            q_min_peak=q_min_peak,
            c_100um=c_lig_100,
            edge_level=float(conn["edge_level"]),
            cell_level=float(conn["cell_level"]),
            face_max=float(conn["face_max"]),
        ))
        print(
            f"  [{regime:11s} {mode:9s} cyc {cyc}/{n_cycles}] ({time.monotonic()-t0:4.1f}s) "
            f"adv={adv:6.2f}um Id={inc_id:6.2f}um passes={passes} qmin={q_min_peak:.4f} c100={c_lig_100:.3f} edge={conn['edge_level']:.3f}",
            flush=True,
        )
        final_d = s.d[ix][:count].copy()
    return regime, mode, rows, p[:count], d0[ix][:count], final_d


def verify_generalized_p():
    """Exact verification of generalized Carrara exponent F_p(v) = (2/(1+v))^p."""
    rows = []
    for label, p_exp, q in [
        ("Golahmar / Paper 2 (X65 sat.)", 2.0, 0.11),
        ("Paper 6 exponent at q=0.11", 1.25, 0.11),
        ("Paper 6 X52 (5.5 MPa, theta=0.793)", 1.25, 1.0 - 0.89 * 0.793),
    ]:
        x_star = 2.0 * (q ** (-1.0 / p_exp)) - 1.0
        a0 = q ** (-1.0 / p_exp)
        a1 = q ** (-(1.0 + 1.0 / p_exp))
        ratio_min = q ** p_exp
        # Numerical check of exact matching F_p(x) == q * F_p(y / q^zeta)
        for zeta in (0, 1):
            s_z = q ** (zeta + 1.0 / p_exp)
            b_z = (q ** zeta) * (1.0 - q ** (1.0 / p_exp))
            xs = np.linspace(x_star + 0.1, x_star + 50.0, 200)
            ys = s_z * xs - b_z
            lhs = (2.0 / (1.0 + xs)) ** p_exp
            rhs = q * ((2.0 / (1.0 + ys / (q ** zeta))) ** p_exp)
            assert np.max(np.abs(lhs - rhs)) < 1e-13
        rows.append(dict(
            case=label, p_fat=p_exp, q=round(q, 6),
            x_star=round(x_star, 4), A0=round(a0, 4), A1=round(a1, 4),
            threshold_factor=round(1.0 / q, 4), min_GdR_over_GdI=round(ratio_min, 6),
        ))
    out = RES_DIR / "generalized_p.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Verified generalized-p matching equations:", flush=True)
    for r in rows:
        print("  ", r, flush=True)


def make_figure(all_rows, profiles):
    mpl.rcParams.update({
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#71808a",
        "pdf.fonttype": 42,
        "axes.labelcolor": "#162936",
        "xtick.color": "#344555",
        "ytick.color": "#344555",
    })
    blue, red, teal, ink = "#156481", "#b04b1c", "#2d8a68", "#1a2636"
    fig, axs = plt.subplots(1, 2, figsize=(6.76, 2.75))

    # Panel (a): Contour movement vs resumed cycle under transient ingress (1 Hz vs 46.99 Hz)
    ax = axs[0]
    styles = [
        ("trans_1Hz", "current", red, "-", "o", "R, transient 1 Hz"),
        ("trans_1Hz", "increment", blue, "-", "s", "I, transient 1 Hz"),
        ("trans_47Hz", "current", red, "--", "^", "R, transient 47 Hz"),
        ("trans_47Hz", "increment", blue, "--", "v", "I, transient 47 Hz"),
    ]
    for reg, mode, col, ls, mk, lab in styles:
        sub = sorted([r for r in all_rows if r["regime"] == reg and r["mode"] == mode], key=lambda r: r["cycle"])
        ax.plot([r["cycle"] for r in sub], [r["advance_um"] for r in sub], color=col, ls=ls, marker=mk, ms=4.2, lw=1.5, label=lab)
    # Mark pre-saturated Cycle-1 benchmarks
    for mode, col in [("current", red), ("increment", blue)]:
        sub = [r for r in all_rows if r["regime"] == "presat_47Hz" and r["mode"] == mode]
        ax.axhline(sub[0]["advance_um"], color=col, ls=":", lw=0.9, alpha=0.75)
    ax.text(1.03, 212.5, "Pre-sat. R", color=red, fontsize=7.2)
    ax.text(3.92, 77.5, "Pre-sat. I", color=blue, fontsize=7.2)
    ax.set_xlabel("Resumed cycles after switch")
    ax.set_ylabel(r"Contour movement at $d=0.95$ ($\mu$m)")
    ax.set_title("(a)  Transient ingress ($C_0 = 0$)", loc="left", fontsize=9.1, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(-5, 248)
    ax.legend(frameon=False, loc="center right", fontsize=6.9, labelspacing=0.28, bbox_to_anchor=(1.01, 0.62))

    # Panel (b): Ligament damage profiles at cycle 5 under transient 1 Hz ingress
    ax = axs[1]
    p_um, d0, d_f = profiles[("trans_1Hz", "fixed")]
    _, _, d_i = profiles[("trans_1Hz", "increment")]
    _, _, d_r = profiles[("trans_1Hz", "current")]
    ax.plot(p_um, d0, color="#71808a", ls="-.", lw=1.1, label="Before switch")
    ax.plot(p_um, d_f, color=teal, ls="--", lw=1.5, label="Fixed (F)")
    ax.plot(p_um, d_i, color=blue, ls="-", lw=1.4, marker="o", ms=3.0, mfc="white", markevery=2, label="Incremental (I)")
    ax.plot(p_um, d_r, color=red, ls="-", lw=1.7, label="Retrospective (R)")
    ax.axhline(0.95, color=ink, ls=":", lw=0.8)
    ax.set_xlabel(r"Distance from original tip ($\mu$m)")
    ax.set_ylabel(r"Damage $d$ (cycle 5, 1 Hz)")
    ax.set_title("(b)  Ligament profile after 5 cycles", loc="left", fontsize=9.1, fontweight="bold")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0, labelspacing=0.28, bbox_to_anchor=(1.01, 0.86))

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.19, top=0.88, wspace=0.31)
    fig.savefig(RES_DIR / "transient.pdf", metadata={"CreationDate": None})
    shutil.copy2(RES_DIR / "transient.pdf", FIG_DIR / "transient.pdf")
    print("Saved results/transient.pdf and manuscript/figures/transient.pdf", flush=True)


def main():
    t0 = time.monotonic()
    if "--plot-only" in sys.argv:
        with (RES_DIR / "transient_switch.csv").open(newline="") as f:
            all_rows = []
            for r in csv.DictReader(f):
                for k in ("freq_Hz", "fbar", "init_C", "start_um", "advance_um", "integral_um", "q_min_peak", "c_100um", "edge_level", "cell_level", "face_max"):
                    r[k] = float(r[k])
                for k in ("cycle", "passes"):
                    r[k] = int(r[k])
                all_rows.append(r)
        with np.load(RES_DIR / "transient_profiles.npz", allow_pickle=False) as d:
            p_um = d["p_um"]
            d0 = d["d0"]
            profiles = {
                (reg, mode): (p_um, d0, d[f"{reg}_{mode}"])
                for reg in ("presat_47Hz", "trans_47Hz", "trans_1Hz")
                for mode in ("fixed", "increment", "current")
            }
        make_figure(all_rows, profiles)
        return

    verify_generalized_p()
    jobs = []
    # Pre-saturated 1-cycle cross-check (exact Table 6 reference)
    for mode in ("fixed", "increment", "current"):
        jobs.append(("presat_47Hz", 0.37, 1.0, mode, 1))
    # Transient ingress from C_0 = 0 in interior: 5 cycles at 46.99 Hz and 1.0 Hz
    fbar_1Hz = 1.0 * (0.010 ** 2) / 0.0127
    for mode in ("fixed", "increment", "current"):
        jobs.append(("trans_47Hz", 0.37, 0.0, mode, 5))
        jobs.append(("trans_1Hz", fbar_1Hz, 0.0, mode, 5))

    results = [run_one(j) for j in jobs]

    all_rows = []
    profiles = {}
    npz_payload = {}
    for reg, mode, rows, p_um, d0, d_end in results:
        all_rows.extend(rows)
        profiles[(reg, mode)] = (p_um, d0, d_end)
        npz_payload["p_um"] = p_um
        npz_payload["d0"] = d0
        npz_payload[f"{reg}_{mode}"] = d_end

    out = RES_DIR / "transient_switch.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    np.savez_compressed(RES_DIR / "transient_profiles.npz", **npz_payload)
    make_figure(all_rows, profiles)
    print(f"Completed transient switch & generalized-p study in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
