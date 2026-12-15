"""Study 4 for Paper 2 Reviewer-2 defense: standard phase-field resolution h = 4 um (h/ell = 0.20, 5 elems/ell).

Grows an independent air precrack from zero history to cycle 20,387 on h = 4 um (48 angular divisions,
4 load steps, jump limit 0.05), then switches to hydrogen under Rules F, I, and R for one resolved cycle.
Outputs: results/r2_mesh4.csv.
"""
import csv
import time
from copy import deepcopy

import numpy as np

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from .connectivity import connection
from .contours import excess
from .core import ROOT
from .transient_switch import FastBandModel, RES_DIR

LAST = 20387


def make_mesh4_model(hydrogen_enabled):
    case = Case.load(ROOT / ("cases/x65/satC.json" if hydrogen_enabled else "cases/x65/air10.json"))
    case.mesh.h_over_ell = 0.20  # h = 4 um for ell = 20 um (5 elements per ell)
    case.model_options["staggered_max_passes"] = 800
    case.model_options["cycle_jump_delta"] = 0.05 if not hydrogen_enabled else 0.0
    if hydrogen_enabled:
        case.model_options["fbar"] = 0.37
    return FastBandModel(case)


def main():
    t0 = time.monotonic()
    print("=== Study 4: Growing air precrack on h = 4 um (h/ell = 0.20) to N = 20,387 ===", flush=True)
    m_air = make_mesh4_model(hydrogen_enabled=False)
    print(f"  Mesh: {m_air.ne} elems, {m_air.nn} nodes, band_bw={m_air._bw}", flush=True)
    s = m_air.initial_state()
    m_air._just_jumped = False
    m_air.N_max = LAST - 1
    step_count = 0
    while s.N < LAST - 1:
        rows = m_air.cycle(s)
        step_count += 1
        assert s.capped == 0, f"Air capped at N={s.N}"
        if step_count % 25 == 0:
            print(f"  air step {step_count:3d}: N={s.N:5d}, a={s.a*1000:6.2f}um ({time.monotonic()-t0:5.1f}s)", flush=True)
    m_air.N_max = LAST
    m_air.opt["cycle_jump_delta"] = 0.0
    m_air.cycle(s)
    assert s.N == LAST and s.capped == 0
    print(f"  Prepared h=4um air state: N={s.N}, a={s.a*1000:.2f}um in {time.monotonic()-t0:.1f}s ({step_count+1} resolved cycles)", flush=True)

    # Now switch under F, I, R for 1 resolved cycle on native h=4um mesh
    m_h2 = make_mesh4_model(hydrogen_enabled=True)
    ix = m_h2.sym_s
    p = 1000.0 * m_h2.x_s
    count = int(np.rint(300.0 / p[1])) + 1
    assert np.isclose(p[count - 1], 300.0)
    peak = m_h2.n_inc // 2

    out_rows = []
    for mode in ("fixed", "increment", "current"):
        ts = time.monotonic()
        st = deepcopy(s)
        st.C = np.ones(m_h2.nn, dtype=float)
        d0, a0 = st.d.copy(), st.a
        x = st.abar / m_h2.alpha_T0
        eta, physical = x.copy(), x.copy()
        st.N += 1
        for k in range(1, m_h2.n_inc + 1):
            K = m_h2.K_of(st.N, k)
            Cg = np.einsum("gi,ei->eg", m_h2.Ng, st.C[m_h2.el]) * m_h2.C_env
            q = 1.0 - m_h2.chi * m_h2.coverage(Cg)
            if k == peak:
                arg = {"fixed": physical, "increment": eta, "current": physical / q}[mode]
                coeff = q * degradation(arg, 1.0)
                u_pass = st.u
                for passes in range(1, m_h2.opt["staggered_max_passes"] + 1):
                    u_pass, *_, psi, g = m_h2.solve_mech(K, u_pass, st.d, st.epsp, st.alpha)
                    st.H = np.maximum(st.H, psi)
                    d_new = m_h2.solve_damage(st.H, coeff * m_h2.Gc, d0)
                    chg = float(np.max(np.abs(d_new - st.d)))
                    st.d = d_new
                    if chg < m_h2.opt["staggered_tol"]:
                        break
                else:
                    raise RuntimeError(f"h=4um {mode} did not converge")
            st.u, st.epsp, st.alpha, sh, psi, g = m_h2.solve_mech(K, u_pass if k == peak else st.u, st.d, st.epsp, st.alpha)
            val = g * psi
            step = np.maximum(val - st.alpha_prev, 0.0) / m_h2.alpha_T0
            eta = eta + step / q
            physical = physical + step
            st.alpha_prev = val
            st.C = m_h2.hydrogen_step(st.C, sh, st.d, m_h2.dt)
        adv = 1000.0 * (m_h2.crack_tip(st.d) - a0)
        inc_id = excess(p[:count], st.d[ix][:count], d0[ix][:count])
        conn = connection(m_h2, st.d)
        row = dict(
            h_um=4.0, h_over_ell=0.20, mode=mode,
            start_um=round(a0 * 1000.0, 3),
            advance_um=round(adv, 3),
            integral_um=round(inc_id, 3),
            passes=passes,
            edge_level=round(float(conn["edge_level"]), 4),
            face_max=round(float(conn["face_max"]), 4),
        )
        out_rows.append(row)
        print(f"  [h=4um {mode:9s}] ({time.monotonic()-ts:4.1f}s) start={a0*1000:.2f}um adv={adv:.2f}um Id={inc_id:.2f}um passes={passes} edge={conn['edge_level']:.4f} face_max={conn['face_max']:.4f}", flush=True)

    with (RES_DIR / "r2_mesh4.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    print(f"Completed h=4um study in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
