"""Grow independent air states at the same cycle count and switch on each native mesh."""

import csv
import sys
import time
from copy import deepcopy

import numpy as np

from h2fatigue.fatigue import degradation
from h2fatigue.models.boundary_layer.model import State

from .connectivity import connection
from .contours import excess, tip
from .grid import D, model

SW = D / "regrown"
LAST = 20387


def air_state(label):
    m = model("A_" + label)
    s = m.initial_state()
    m._just_jumped = False
    m.N_max = LAST - 1
    m.opt["staggered_max_passes"] = 800
    branch = D.parent.parent / "runs" / "grid" / (label + "_branch.npz")
    if branch.exists():
        from .grid_state import restore

        s, records, _ = restore(branch, m)
        assert s.N < LAST - 1
        for row in records:
            yield m, s, row
    while s.N < LAST - 1:
        for r in m.cycle(s):
            yield m, s, r
        assert s.capped == 0
    m.N_max = LAST
    m.opt["cycle_jump_delta"] = 0.0
    (row,) = m.cycle(s)
    assert s.N == LAST and s.capped == 0
    yield m, s, row


def prepare(label):
    SW.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with (SW / (label + "_air.csv")).open("w", newline="") as f:
        writer = None
        for i, (m, s, r) in enumerate(air_state(label)):
            if "solves" not in r:
                r.update(
                    solves=m.calls,
                    newton=m.iterations,
                    worst=m.worst,
                    longest=m.max_it,
                    extensions=m.extra,
                )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=r, lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            f.flush()
            if i % 30 == 0:
                print(
                    label,
                    i,
                    r["cycle"],
                    r["crack_length"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    cache = D.parent.parent / "runs" / "grid"
    cache.mkdir(exist_ok=True, parents=True)
    np.savez(cache / (label + ".npz"), **s.arrays(), **s.scalars())
    export_state(label)
    print("Prepared", label, s.N, s.a, flush=True)


def export_state(label):
    output = SW / "initial"
    output.mkdir(exist_ok=True, parents=True)
    with np.load(
        D.parent.parent / "runs" / "grid" / (label + ".npz"), allow_pickle=False
    ) as data:
        assert data["N"] == LAST and data["capped"] == 0
        np.savez_compressed(output / (label + ".npz"), **dict(data))


def switch(label, mode, s, output=SW):
    m = model("R_" + label)
    n = m.n_inc
    m.opt["staggered_max_passes"] = 800
    assert np.all(s.C == 1)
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
            assert np.all(np.isfinite(sh))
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

    count = int(np.rint(300 / p[1])) + 1
    assert np.isclose(p[count - 1], 300)
    increase = excess(p[:count], s.d[ix][:count], d0[ix][:count])
    assert abs(tip(p, d0[ix], 0.95) - a0 * 1000) < 1.0e-7
    tag = label + "_" + mode
    np.savez_compressed(
        output / (tag + ".npz"),
        d=s.d,
        d0=d0,
        ligament=ix,
        face=m.face,
        p=p,
        qpeak=qpeak,
        prepeak=before,
        coefficient=coeff,
    )
    row = dict(
        label=label,
        mode=mode,
        start_um=a0 * 1000,
        advance_um=advance,
        integral_um=increase,
        passes=passes,
        last_change=change,
        solves=m.calls,
        newton=m.iterations,
        worst=m.worst,
        longest=m.max_it,
        extensions=m.extra,
        **connection(m, s.d),
    )
    with (output / (tag + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(tag, row, flush=True)


def resume(label, modes, from_fields=False):
    checkpoint = D.parent.parent / "runs" / "grid" / (label + ".npz")
    if from_fields:
        checkpoint = SW / "initial" / (label + ".npz")
    elif not checkpoint.exists():
        prepare(label)
    with np.load(checkpoint, allow_pickle=False) as z:
        s = State(
            **{k: z[k] for k in State.ARRAYS},
            N=int(z["N"]),
            a=float(z["a"]),
            jumps=int(z["jumps"]),
        )
    for mode in modes:
        switch(label, mode, deepcopy(s))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    elif sys.argv[1] in ("run", "from-fields"):
        resume(
            sys.argv[2],
            sys.argv[3:] or ["fixed", "increment", "current"],
            sys.argv[1] == "from-fields",
        )
    else:
        raise SystemExit(
            "Use prepare, run or from-fields, followed by a setting and optional rules."
        )
