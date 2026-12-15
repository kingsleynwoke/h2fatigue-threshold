"""Reviewer-2 computational studies for Paper 2 (base mesh, FastBandModel):
  1. Face-connected moving-boundary hydrogen BC (C_0 = 0, 1 Hz & 46.99 Hz, 5 cycles)
     -- eliminates gas teleportation onto disconnected interior d > 0.95 pockets.
  2. Multi-burst long-term post-switch lifecycle of Rules F, I, and R from the retained
     fresh reference air precrack (NO artificial proportional rescaling) to a = 450 um.
  3. Realistic partial-coverage single-cycle switches (Eb = 35 and 40 kJ/mol, retained history).
  4. Publication figure: manuscript/figures/r2_lifecycle.pdf.
"""
from collections import deque
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from .connectivity import adjacency, connection
from .contours import excess
from .core import ROOT
from .transient_switch import FastBandModel, INIT_NPZ, load_air_state, RES_DIR, FIG_DIR


class ConnectedBCModel(FastBandModel):
    """FastBandModel with physically consistent face-connected d > 0.95 hydrogen BC."""

    def __init__(self, case, connected_only=True):
        super().__init__(case)
        self.connected_only = connected_only
        self._edge_adj = adjacency(self.el, self.nn, diagonal=False)

    def _face_connected_broken(self, d):
        """Strict edge-connected d > 0.95 component touching a d > 0.95 crack-face node
        (exact topological definition of connectivity.py)."""
        thr = self.opt["crack_threshold"]
        seeds = [int(i) for i in self.face if d[i] > thr]
        visited = set(seeds)
        q = deque(seeds)
        while q:
            u = q.popleft()
            for v in self._edge_adj[u]:
                if v not in visited and d[v] > thr:
                    visited.add(v)
                    q.append(v)
        return np.unique(np.r_[self.face, np.array(sorted(visited), dtype=int)])

    def hydrogen_step(self, C, sh_n, d, dt):
        if not self.connected_only:
            return super().hydrogen_step(C, sh_n, d, dt)
        el, nn, D, beta0 = self.el, self.nn, self.D, self.beta0
        gs = np.einsum("egai,ei->ega", self.dNdx, sh_n[el])
        A = self.Kd - D * beta0 * np.einsum("ega,egai,gj,eg->eij", gs, self.dNdx, self.Ng, self.wdet)
        M = sp.csr_matrix((A.ravel(), (self.rows4, self.cols4)), shape=(nn, nn)) + sp.diags(self.mlump / dt)
        broken_conn = self._face_connected_broken(d)
        bnd = np.unique(np.r_[broken_conn, self.outer])
        inn = np.setdiff1d(np.arange(nn), bnd)
        Cn = C.copy()
        Cn[bnd] = np.exp(beta0 * sh_n[bnd])
        rhs = self.mlump[inn] / dt * C[inn] - M[inn][:, bnd] @ Cn[bnd]
        Cn[inn] = spsolve(M[inn][:, inn].tocsc(), rhs)
        return Cn


def make_connected_model(fbar, eb_kj=60.0, connected_only=True, jump_delta=0.0):
    case = Case.load(ROOT / "cases/x65/satC.json")
    case.model_options["fbar"] = float(fbar)
    case.model_options["staggered_max_passes"] = 600
    case.model_options["cycle_jump_delta"] = float(jump_delta)
    case.hydrogen.binding_energy = float(eb_kj) * 1000.0
    return ConnectedBCModel(case, connected_only=connected_only)


def run_study1_connected_bc():
    """Five-cycle transient ingress (C_0 = 0) with face-connected Dirichlet BC."""
    print("=== Study 1: Face-connected moving-boundary hydrogen BC (C_0 = 0) ===", flush=True)
    fbar_1Hz = 1.0 * (0.010 ** 2) / 0.0127
    rows = []
    for regime, fbar in [("conn_1Hz", fbar_1Hz), ("conn_47Hz", 0.37)]:
        for mode in ("fixed", "increment", "current"):
            t0 = time.monotonic()
            m = make_connected_model(fbar, eb_kj=60.0, connected_only=True, jump_delta=0.0)
            s = load_air_state(m, init_c=0.0)
            d0, a0 = s.d.copy(), s.a
            x = s.abar / m.alpha_T0
            eta, physical = x.copy(), x.copy()
            ix = m.sym_s
            p = 1000.0 * m.x_s
            count = int(np.rint(300.0 / p[1])) + 1
            peak = m.n_inc // 2
            for cyc in range(1, 6):
                s.N += 1
                d_floor = s.d.copy()
                for k in range(1, m.n_inc + 1):
                    K = m.K_of(s.N, k)
                    Cg = np.einsum("gi,ei->eg", m.Ng, s.C[m.el]) * m.C_env
                    q = 1.0 - m.chi * m.coverage(Cg)
                    if k == peak:
                        arg = {"fixed": physical, "increment": eta, "current": physical / q}[mode]
                        coeff = q * degradation(arg, 1.0)
                        u_pass = s.u
                        for passes in range(1, m.opt["staggered_max_passes"] + 1):
                            u_pass, *_, psi, g = m.solve_mech(K, u_pass, s.d, s.epsp, s.alpha)
                            s.H = np.maximum(s.H, psi)
                            d_new = m.solve_damage(s.H, coeff * m.Gc, d_floor)
                            chg = float(np.max(np.abs(d_new - s.d)))
                            s.d = d_new
                            if chg < m.opt["staggered_tol"]:
                                break
                        else:
                            raise RuntimeError(f"Non-convergence {regime} {mode} c{cyc}")
                    s.u, s.epsp, s.alpha, sh, psi, g = m.solve_mech(K, u_pass if k == peak else s.u, s.d, s.epsp, s.alpha)
                    val = g * psi
                    step = np.maximum(val - s.alpha_prev, 0.0) / m.alpha_T0
                    eta = eta + step / q
                    physical = physical + step
                    s.alpha_prev = val
                    s.C = m.hydrogen_step(s.C, sh, s.d, m.dt)
                adv = 1000.0 * (m.crack_tip(s.d) - a0)
                inc_id = excess(p[:count], s.d[ix][:count], d0[ix][:count])
                conn = connection(m, s.d)
                c100 = float(s.C[ix][np.argmin(np.abs(p - 100.0))])
                n_bc = len(m._face_connected_broken(s.d)) - len(m.face)
                rows.append(dict(
                    regime=regime, freq_Hz=m.freq, mode=mode, cycle=cyc,
                    advance_um=adv, integral_um=inc_id, passes=passes,
                    c_100um=c100, edge_level=float(conn["edge_level"]),
                    face_max=float(conn["face_max"]), connected_broken_nodes=n_bc,
                ))
                print(
                    f"  [{regime:9s} {mode:9s} c{cyc}] ({time.monotonic()-t0:4.1f}s) "
                    f"adv={adv:6.2f}um Id={inc_id:6.2f}um c100={c100:.3f} edge={conn['edge_level']:.3f} bc_extra={n_bc}",
                    flush=True,
                )
    out = RES_DIR / "r2_connected_bc.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def run_study2_long_fir():
    """Long-term post-switch cyclic trajectories of F, I, and R from retained fresh air precrack to a = 450 um."""
    print("=== Study 2: Long-term multi-burst F vs I vs R from retained air precrack ===", flush=True)
    trace_rows = []
    summary_rows = []
    a_stop = 0.45  # 450 um
    for mode in ("fixed", "increment", "current"):
        t0 = time.monotonic()
        m = make_connected_model(0.37, eb_kj=60.0, connected_only=False, jump_delta=0.05)
        s = load_air_state(m, init_c=1.0)
        n0 = s.N
        a0 = s.a
        x = s.abar / m.alpha_T0
        eta, physical = x.copy(), x.copy()
        peak = m.n_inc // 2
        just_jumped = False
        sim_cyc = 0
        bursts = []
        last_a = a0
        trace_rows.append(dict(mode=mode, elapsed_cycles=0, crack_um=a0 * 1000.0, passes=0, jumped=0))

        while s.a < a_stop and (s.N - n0) < 30000:
            s.N += 1
            sim_cyc += 1
            d_start = s.d.copy()
            a_start = s.a
            phys_start = physical.copy()
            eta_start = eta.copy()
            sh_sum = np.zeros(m.nn)
            q_peak = None
            for k in range(1, m.n_inc + 1):
                K = m.K_of(s.N, k)
                Cg = np.einsum("gi,ei->eg", m.Ng, s.C[m.el]) * m.C_env
                q = 1.0 - m.chi * m.coverage(Cg)
                if k == peak:
                    arg = {"fixed": physical, "increment": eta, "current": physical / q}[mode]
                    coeff = q * degradation(arg, 1.0)
                    q_peak = q
                    u_pass = s.u
                    for passes in range(1, m.opt["staggered_max_passes"] + 1):
                        u_pass, *_, psi, g = m.solve_mech(K, u_pass, s.d, s.epsp, s.alpha)
                        s.H = np.maximum(s.H, psi)
                        d_new = m.solve_damage(s.H, coeff * m.Gc, d_start)
                        chg = float(np.max(np.abs(d_new - s.d)))
                        s.d = d_new
                        if chg < m.opt["staggered_tol"]:
                            break
                    else:
                        raise RuntimeError(f"Long FIR did not converge: {mode} N={s.N - n0}")
                s.u, s.epsp, s.alpha, sh, psi, g = m.solve_mech(K, u_pass if k == peak else s.u, s.d, s.epsp, s.alpha)
                val = g * psi
                step = np.maximum(val - s.alpha_prev, 0.0) / m.alpha_T0
                eta = eta + step / q
                physical = physical + step
                s.alpha_prev = val
                sh_sum += sh
                s.C = m.hydrogen_step(s.C, sh, s.d, m.dt)

            s.a = m.crack_tip(s.d)
            elap = s.N - n0
            trace_rows.append(dict(mode=mode, elapsed_cycles=elap, crack_um=s.a * 1000.0, passes=passes, jumped=0))
            if (s.a - last_a) * 1000.0 > 5.0:
                bursts.append((elap, s.a * 1000.0))
                print(f"  [{mode:9s}] burst #{len(bursts)} at +{elap:5d} cyc -> a={s.a*1000:6.2f}um (sim={sim_cyc}, {time.monotonic()-t0:4.1f}s)", flush=True)
            elif sim_cyc % 10 == 0:
                print(f"  [{mode:9s}] sim={sim_cyc:3d} +{elap:5d} cyc a={s.a*1000:6.2f}um passes={passes} ({time.monotonic()-t0:4.1f}s)", flush=True)
            last_a = s.a
            if s.a >= a_stop:
                break

            # Adaptive cycle jump identical to BoundaryLayerModel._jump (DELTA = 0.05)
            was_jump, just_jumped = just_jumped, False
            unbroken = d_start < 0.95
            dd_max = float(np.abs(s.d - d_start)[unbroken].max()) if unbroken.any() else 0.0
            if (elap >= 3) and ((s.a - a_start) < 0.125 * m.ell) and (not was_jump):
                if mode == "increment":
                    v_now = eta
                    dv = eta - eta_start
                    q_scale = np.ones_like(q_peak)
                elif mode == "fixed":
                    v_now = physical
                    dv = physical - phys_start
                    q_scale = np.ones_like(q_peak)
                else:
                    v_now = physical
                    dv = physical - phys_start
                    q_scale = q_peak
                dg = np.einsum("gi,ei->eg", m.Ng, s.d[m.el])
                live = (dv > 1e-9 * dv.max()) & (dg < 0.95)
                if live.any():
                    Gd_now = q_peak * degradation(v_now / q_scale, 1.0) * m.Gc
                    d_loc = 2.0 * s.H / (Gd_now / m.ell + 2.0 * s.H)
                    live &= d_loc < 0.9
                    if live.any():
                        d_tgt = np.minimum(d_loc + 0.05, 0.95)
                        f_tgt = np.clip(2.0 * s.H * m.ell * (1.0 / d_tgt - 1.0) / (q_peak * m.Gc), 1e-12, 1.0)
                        tgt = np.where(f_tgt < 1.0, 2.0 * q_scale / np.sqrt(f_tgt) - q_scale, v_now)
                        tgt = np.maximum(tgt, v_now + dv)
                        dN = int(np.floor(((tgt - v_now)[live] / dv[live]).min()))
                        if dd_max > 0:
                            dN = min(dN, int(np.floor(0.05 / dd_max)))
                        if dN >= 2:
                            physical = physical + dN * (physical - phys_start)
                            eta = eta + dN * (eta - eta_start)
                            s.N += dN
                            s.jumps += 1
                            just_jumped = True
                            arg_j = {"fixed": physical, "increment": eta, "current": physical / q_peak}[mode]
                            s.d = m.solve_damage(s.H, q_peak * degradation(arg_j, 1.0) * m.Gc, s.d)
                            s.C = m.hydrogen_step(s.C, sh_sum / m.n_inc, s.d, dN / m.freq)
                            s.a = m.crack_tip(s.d)
                            trace_rows.append(dict(mode=mode, elapsed_cycles=s.N - n0, crack_um=s.a * 1000.0, passes=0, jumped=1))
                            last_a = s.a

        # Compute post-burst-1 steady-state da/dN (m/cycle) between first burst (cycle 1) and final burst >= 450 um
        b1_n, b1_a = bursts[0]
        bf_n, bf_a = bursts[-1]
        dadn_post1 = ((bf_a - b1_a) * 1e-6) / max(bf_n - b1_n, 1)
        dadn_total = ((bf_a - a0 * 1000.0) * 1e-6) / max(bf_n, 1)
        summary_rows.append(dict(
            mode=mode, start_um=round(a0 * 1000.0, 2),
            n_bursts=len(bursts),
            burst_list="; ".join(f"({n},{a:.1f})" for n, a in bursts),
            cycles_to_450=bf_n, end_um=round(bf_a, 2),
            post_cyc1_cycles=bf_n - b1_n, post_cyc1_da_um=round(bf_a - b1_a, 2),
            dadn_post1_m_per_cyc=dadn_post1,
            dadn_total_m_per_cyc=dadn_total,
            resolved_cycles=sim_cyc,
        ))
        print(
            f"  DONE {mode:9s}: {len(bursts)} bursts, N_450={bf_n}, post-c1 da/dN={dadn_post1:.3e} m/cyc ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    with (RES_DIR / "r2_long_fir.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=trace_rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(trace_rows)
    with (RES_DIR / "r2_long_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)
    return trace_rows, summary_rows


def run_study3_partial_coverage():
    """Realistic partial-coverage single-cycle switches (Eb = 35 and 40 kJ/mol, retained history)."""
    print("=== Study 3: Partial-coverage switches (Eb = 35 & 40 kJ/mol) ===", flush=True)
    rows = []
    for eb_kj in (35.0, 40.0, 45.0):
        for mode in ("fixed", "increment", "current"):
            m = make_connected_model(0.37, eb_kj=eb_kj, connected_only=False, jump_delta=0.0)
            s = load_air_state(m, init_c=1.0)
            d0, a0 = s.d.copy(), s.a
            x = s.abar / m.alpha_T0
            eta, physical = x.copy(), x.copy()
            ix = m.sym_s
            p = 1000.0 * m.x_s
            count = int(np.rint(300.0 / p[1])) + 1
            peak = m.n_inc // 2
            s.N += 1
            theta_env = float(m.coverage(m.C_env))
            q_env = 1.0 - m.chi * theta_env
            for k in range(1, m.n_inc + 1):
                K = m.K_of(s.N, k)
                Cg = np.einsum("gi,ei->eg", m.Ng, s.C[m.el]) * m.C_env
                q = 1.0 - m.chi * m.coverage(Cg)
                if k == peak:
                    arg = {"fixed": physical, "increment": eta, "current": physical / q}[mode]
                    coeff = q * degradation(arg, 1.0)
                    u_pass = s.u
                    for passes in range(1, m.opt["staggered_max_passes"] + 1):
                        u_pass, *_, psi, g = m.solve_mech(K, u_pass, s.d, s.epsp, s.alpha)
                        s.H = np.maximum(s.H, psi)
                        d_new = m.solve_damage(s.H, coeff * m.Gc, d0)
                        chg = float(np.max(np.abs(d_new - s.d)))
                        s.d = d_new
                        if chg < m.opt["staggered_tol"]:
                            break
                    else:
                        raise RuntimeError(f"Partial cov non-conv Eb={eb_kj} {mode}")
                s.u, s.epsp, s.alpha, sh, psi, g = m.solve_mech(K, u_pass if k == peak else s.u, s.d, s.epsp, s.alpha)
                val = g * psi
                step = np.maximum(val - s.alpha_prev, 0.0) / m.alpha_T0
                eta = eta + step / q
                physical = physical + step
                s.alpha_prev = val
                s.C = m.hydrogen_step(s.C, sh, s.d, m.dt)
            adv = 1000.0 * (m.crack_tip(s.d) - a0)
            inc_id = excess(p[:count], s.d[ix][:count], d0[ix][:count])
            conn = connection(m, s.d)
            rows.append(dict(
                Eb_kJ=eb_kj, theta_env=round(theta_env, 5), q_env=round(q_env, 5),
                mode=mode, advance_um=round(adv, 3), integral_um=round(inc_id, 3),
                passes=passes, edge_level=round(float(conn["edge_level"]), 4),
                face_max=round(float(conn["face_max"]), 4),
            ))
            print(f"  [Eb={eb_kj:4.1f} q_env={q_env:.3f} {mode:9s}] adv={adv:6.2f}um Id={inc_id:6.2f}um edge={conn['edge_level']:.3f}", flush=True)
    with (RES_DIR / "r2_partial_coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def make_figure():
    mpl.rcParams.update({
        "font.size": 8.5,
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

    # Panel (a): Face-connected BC vs standard d>0.95 BC at 46.99 Hz and 1 Hz
    with (RES_DIR / "transient_switch.csv").open(newline="") as f:
        std_rows = list(csv.DictReader(f))
    with (RES_DIR / "r2_connected_bc.csv").open(newline="") as f:
        con_rows = list(csv.DictReader(f))

    ax = axs[0]
    for src, reg, mode, col, ls, mk, lab in [
        (con_rows, "conn_1Hz", "current", red, "-", "o", "R, 1 Hz (face-conn.)"),
        (con_rows, "conn_1Hz", "increment", blue, "-", "s", "I, 1 Hz (face-conn.)"),
        (con_rows, "conn_47Hz", "current", red, "--", "^", "R, 47 Hz (face-conn.)"),
        (con_rows, "conn_47Hz", "increment", blue, "--", "v", "I, 47 Hz (face-conn.)"),
        (std_rows, "trans_47Hz", "current", "#8c8c8c", ":", None, "R, 47 Hz (all $d>0.95$)"),
    ]:
        sub = sorted([r for r in src if r["regime"] == reg and r["mode"] == mode], key=lambda r: int(r["cycle"]))
        ax.plot([int(r["cycle"]) for r in sub], [float(r["advance_um"]) for r in sub],
                color=col, ls=ls, marker=mk, ms=4.0, lw=1.45, label=lab)
    ax.set_xlabel("Resumed cycles after switch")
    ax.set_ylabel(r"Contour movement at $d=0.95$ ($\mu$m)")
    ax.set_title("(a)  Face-connected ingress ($C_0 = 0$)", loc="left", fontsize=9.0, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(-8, 250)
    ax.legend(frameon=False, loc="center right", fontsize=6.6, labelspacing=0.25, bbox_to_anchor=(1.01, 0.56))

    # Panel (b): Long-term retained-history lifecycle of F, I, R (log cycles vs crack length)
    with (RES_DIR / "r2_long_fir.csv").open(newline="") as f:
        lrows = list(csv.DictReader(f))
    ax = axs[1]
    for mode, col, ls, lab in [
        ("fixed", teal, "--", "Fixed (F), retained"),
        ("increment", blue, "-", "Incremental (I), retained"),
        ("current", red, "-", "Retrospective (R), retained"),
    ]:
        sub = [r for r in lrows if r["mode"] == mode and int(r["elapsed_cycles"]) >= 1]
        xs = [int(r["elapsed_cycles"]) for r in sub]
        ys = [float(r["crack_um"]) for r in sub]
        ax.step(xs, ys, where="post", color=col, ls=ls, lw=1.55, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Elapsed hydrogen cycles after switch")
    ax.set_ylabel(r"Outer $d=0.95$ position ($\mu$m)")
    ax.set_title("(b)  Post-switch lifecycle", loc="left", fontsize=9.0, fontweight="bold")
    ax.set_xlim(0.8, 25000)
    ax.set_ylim(20, 560)
    ax.text(1.15, 200.0, r"R: off-axis collapse ($r = 1.45$ mm)", color=red, fontsize=6.5)
    ax.text(900.0, 395.0, "I: 739 cyc", color=blue, fontsize=6.6, ha="left")
    ax.text(7400.0, 395.0, "F: 6,445", color=teal, fontsize=6.6, ha="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.8, labelspacing=0.28)

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.19, top=0.88, wspace=0.31)
    fig.savefig(RES_DIR / "r2_lifecycle.pdf", metadata={"CreationDate": None})
    shutil.copy2(RES_DIR / "r2_lifecycle.pdf", FIG_DIR / "r2_lifecycle.pdf")
    print("Saved results/r2_lifecycle.pdf and manuscript/figures/r2_lifecycle.pdf", flush=True)


def main():
    if "--plot-only" in sys.argv:
        make_figure()
        return
    t0 = time.monotonic()
    if "--study2-only" not in sys.argv:
        run_study1_connected_bc()
        run_study3_partial_coverage()
    run_study2_long_fir()
    make_figure()
    print(f"Completed all base-mesh R2 studies in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
