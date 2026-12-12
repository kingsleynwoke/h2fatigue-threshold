"""One-cycle test of when the fatigue threshold acts. No jumps, no changes to solver files."""

import csv
import sys

import numpy as np

from h2fatigue.config import Case
from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import State

from .core import ROOT
from .retry import ExtendedBudget

DEST = ROOT / "results/switch"


def run(mode, n):
    assert mode in ("increment", "fixed", "current") and n >= 4 and n % 2 == 0
    DEST.mkdir(parents=True, exist_ok=True)
    tag = f"{mode}_{n}"
    name = "retain0" if mode == "fixed" else "retain1"
    case = Case.load(ROOT / f"cases/controls/{name}.json")
    case.stepping.steps_per_cycle_min = n
    case.model_options["cycle_jump_delta"] = 0.0
    m = ExtendedBudget(case)
    m.logpath = DEST / f"{tag}_mechanics.csv"
    m.logpath.write_text(
        "call,K_MPa_sqrt_mm,iterations,initial_norm,norm_after_60,final_norm,scaled_final_norm\n"
    )
    assert m.hydrogen and not m.help and m.opt["decohesion"]
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        s = m.state_from(
            {k: z[k] for k in State.ARRAYS},
            {k: z[k].item() for k in ("N", "a", "jumps")},
        )
    d0, a0 = s.d.copy(), s.a
    x = s.abar / m.alpha_T0
    eta = x.copy()
    physical = x.copy()
    s.N += 1
    assert s.N == 20388
    peak = n // 2
    for k in range(1, n + 1):
        K = m.K_of(s.N, k)
        # Concentration at the start of this load step. The peak update precedes
        # accumulation of the peak increment, exactly as in the supplied solver.
        Cg = np.einsum("gi,ei->eg", m.Ng, s.C[m.el]) * m.C_env
        q = 1 - m.chi * m.coverage(Cg)
        assert np.min(q) > 0.001
        if k == peak:
            before = physical - x
            argument = {"increment": eta, "fixed": physical, "current": physical / q}[
                mode
            ]
            coeff = q * degradation(argument, 1.0)
            qpeak = q.copy()
            for passes in range(1, m.opt["staggered_max_passes"] + 1):
                *_, psi, g = m.solve_mech(K, s.u, s.d, s.epsp, s.alpha)
                s.H = np.maximum(s.H, psi)
                d = m.solve_damage(s.H, coeff * m.Gc, d0)
                change = np.max(np.abs(d - s.d))
                s.d = d
                if change < m.opt["staggered_tol"]:
                    break
            else:
                raise RuntimeError("Damage did not converge")
        s.u, s.epsp, s.alpha, sh, psi, g = m.solve_mech(K, s.u, s.d, s.epsp, s.alpha)
        if k == peak:
            peak_sh = sh.copy()
            peak_c = s.C.copy()
        value = g * psi
        step = np.maximum(value - s.alpha_prev, 0.0) / m.alpha_T0
        eta = eta + step / q
        physical = physical + step
        s.alpha_prev = value
        s.C = m.hydrogen_step(s.C, sh, s.d, m.dt)
    assert m.calls == passes + n
    advance = 1000 * (m.crack_tip(s.d) - a0)
    ix = m.sym_s
    p = 1000 * m.x_s
    assert np.all(np.diff(p) > 0) and abs(p[30] - 300) < 1e-8
    excess = (
        np.trapezoid((s.d - d0)[ix][:31], p[:31])
        if hasattr(np, "trapezoid")
        else np.trapz((s.d - d0)[ix][:31], p[:31])
    )
    row = {
        "mode": mode,
        "increments": n,
        "advance_um": advance,
        "excess_um": excess,
        "passes": passes,
        "last_change": change,
        "q_min": qpeak.min(),
        "q_max": qpeak.max(),
        "prepeak_history_N": np.sum(before * m.wdet) * m.alpha_T0,
        "history_N": np.sum((physical - x) * m.wdet) * m.alpha_T0,
    }
    np.savez_compressed(
        DEST / f"{tag}.npz",
        p_um=p,
        d0=d0,
        d=s.d,
        ligament=ix,
        peak_sh=peak_sh,
        C_prepeak=peak_c,
        q_peak=qpeak,
        g_peak=coeff,
        increment_before=before,
    )
    with (DEST / f"{tag}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(row, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
