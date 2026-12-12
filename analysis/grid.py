"""Full histories on matched meshes. Native C++ assembly, LAPACK band Cholesky."""

import csv
import ctypes as ct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded

from h2fatigue.config import Case
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel

from .core import ROOT

D = ROOT / "results/grid"


class BandModel(BoundaryLayerModel):
    def __init__(self, case, library=None):
        super().__init__(case)
        if self.help or self.dofs.max() >= 2**30:
            raise ValueError(
                "This assembly requires scalar yield strength and 32-bit indices."
            )
        self.width = int(np.ptp(self.dofs, axis=1).max() + 1)
        self.mask = np.zeros(2 * self.nn, dtype=np.int32)
        self.mask[self.free] = 1
        self.idof = np.ascontiguousarray(self.dofs, dtype=np.int32)
        self.B = np.ascontiguousarray(self.B)
        self.wdet = np.ascontiguousarray(self.wdet)
        if (
            self.idof.shape != (self.ne, 8)
            or self.idof.min() < 0
            or self.idof.max() >= 2 * self.nn
        ):
            raise ValueError("Unexpected element numbering")
        if self.B.shape != (self.ne, 4, 4, 8) or self.wdet.shape != (self.ne, 4):
            raise ValueError("Four-point bilinear elements are required")
        self.asm = ct.CDLL(
            str(library or Path(__file__).with_name("grid_kernel.so"))
        ).assemble
        self.asm.argtypes = (
            [ct.c_int] * 2 + [ct.c_double] * 4 + [ct.c_void_p] * 14 + [ct.c_int]
        )
        self.asm.restype = None
        self.band = np.empty((2 * self.nn, self.width))
        self.calls = 0
        self.iterations = 0
        self.worst = 0.0
        self.max_it = 0
        self.extra = 0

    def solve_mech(self, Kload, u, d, epsp, alpha):
        u = u.copy()
        u[2 * self.outer] = Kload * self.uKx
        u[2 * self.outer + 1] = Kload * self.uKy
        u[2 * self.sym + 1] = 0.0
        g = (1 - np.einsum("gi,ei->eg", self.Ng, d[self.el])) ** 2 + self.k_res
        ep = np.empty_like(epsp)
        back = np.empty_like(alpha)
        stress = np.empty_like(epsp)
        psi = np.empty_like(g)
        R = np.zeros_like(u)
        A = self.band
        fixed = np.flatnonzero(self.mask == 0)
        args = [
            self.idof,
            self.mask,
            self.B,
            self.wdet,
            g,
            u,
            epsp,
            alpha,
            R,
            A,
            stress,
            ep,
            back,
            psi,
        ]
        if not all(a.flags.c_contiguous and a.dtype == np.float64 for a in args[2:]):
            raise ValueError("Contiguous float64 buffers required")
        if (
            u.shape != (2 * self.nn,)
            or g.shape != (self.ne, 4)
            or epsp.shape != (self.ne, 4, 4)
            or alpha.shape != epsp.shape
        ):
            raise ValueError("Field and mesh dimensions do not agree")
        pointers = [v.ctypes.data for v in args]

        def call(v, mode):
            pointers[5] = v.ctypes.data
            R.fill(0.0)
            if mode == 1:
                A.fill(0.0)
                A[fixed, 0] = 1.0
            self.asm(
                self.ne * 4,
                self.width,
                self.G,
                self.Kb,
                self.Hh,
                self.sy,
                *pointers,
                mode,
            )
            return np.linalg.norm(R)

        res = call(u, 0)
        scale = max(1.0, res)
        it = 0
        while res >= max(1.0e-9 * scale, 1.0e-8) and it < 180:
            if it == 60 and res <= 1.0e-6 * scale:
                break
            call(u, 1)
            step = solveh_banded(
                A.T,
                -R,
                lower=True,
                check_finite=False,
                overwrite_ab=True,
                overwrite_b=True,
            )
            lam = 1.0
            while True:
                trial = u + lam * step
                test = call(trial, 0)
                if test < res or lam < 1.0e-3:
                    break
                lam *= 0.5
            u, res = trial, test
            it += 1
        if not np.isfinite(res) or res > 1.0e-6 * scale:
            raise RuntimeError(
                f"Newton solve failed at {Kload}, scaled residual {res / scale}"
            )
        self.calls += 1
        self.iterations += it
        self.worst = max(self.worst, res / scale)
        self.max_it = max(self.max_it, it)
        self.extra += int(it > 60)
        call(u, 2)
        force = (g * stress[:, :, :3].sum(2) * self.wdet).sum(1) / 12.0
        sh = np.bincount(self.el.ravel(), np.repeat(force, 4), self.nn) / self.area_node
        return u, ep, back, sh, psi, g


def configuration(label):
    mode, h, a, n, delta = label.split("_")
    case = Case.load(
        ROOT
        / "cases/controls"
        / ({"A": "virginAir", "F": "virgin0", "R": "virgin1"}[mode] + ".json")
    )
    case.mesh.h_over_ell = float(h) / 20
    case.model_options["n_theta"] = int(a)
    case.stepping.steps_per_cycle_min = int(n)
    case.model_options["cycle_jump_delta"] = int(delta) / 1000.0
    return case


def model(label):
    return BandModel(configuration(label))


def run(label):
    target = 0.005 if label == "R_10_48_4_0" else 0.25
    m = model(label)
    state = m.initial_state()
    m._just_jumped = False
    start = time.monotonic()
    D.mkdir(exist_ok=True, parents=True)
    tag = D / label
    m.opt["staggered_max_passes"] = 800
    cache = ROOT / "runs/grid" / (label + "_history.npz")
    cache.parent.mkdir(exist_ok=True, parents=True)
    records = []
    count = 0
    if cache.exists():
        from .grid_state import restore

        state, records, count = restore(cache, m)
    with open(str(tag) + ".csv", "w", newline="") as f:
        writer = None
        if records:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        while state.a < target and state.N < 100000:
            old = state.a
            rows = m.cycle(state)
            count += 1
            if state.capped:
                raise RuntimeError("peak iteration limit reached")
            for row in rows:
                row.update(
                    solves=m.calls,
                    newton=m.iterations,
                    worst=m.worst,
                    longest=m.max_it,
                    extensions=m.extra,
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                records.append(row)
            f.flush()
            if state.a - old > 0.005 or count % 20 == 0 or count <= 3:
                print(
                    label,
                    count,
                    state.N,
                    state.a,
                    m.iterations,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            if state.a - old > 0.005:
                np.savez_compressed(
                    str(tag) + f"_N{state.N}.npz",
                    d=state.d,
                    ligament=m.sym_s,
                    p=m.x_s,
                    face=m.face,
                )
            if count % 10 == 0 or state.a - old > 0.005:
                from .grid_state import save

                save(cache, m, state, records, count)
    assert state.a >= target
    print("OK", label, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
