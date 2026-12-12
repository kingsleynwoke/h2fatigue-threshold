"""Retry one load-step study. Keep 60 iterations whenever acceptable, otherwise allow up to 180.
The copied mechanics routine retains the material law, return map, assembly, line search and
residual tests. Only its outer iteration budget and diagnostics are different.
"""

import csv

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from h2fatigue.models.boundary_layer.model import BoundaryLayerModel

from .core import ROOT
from .resolution import refine


class ExtendedBudget(BoundaryLayerModel):
    calls = 0
    logpath = ROOT / "results/retry/mechanics.csv"

    def solve_mech(self, Kload, u, d, epsp, alpha):
        el, B, wdet, dofs, free, nn = (
            self.el,
            self.B,
            self.wdet,
            self.dofs,
            self.free,
            self.nn,
        )
        u = u.copy()
        u[2 * self.outer] = Kload * self.uKx
        u[2 * self.outer + 1] = Kload * self.uKy
        u[2 * self.sym + 1] = 0.0
        g = (1 - np.einsum("gi,ei->eg", self.Ng, d[el])) ** 2 + self.k_res

        def resid(uu):
            eps = np.einsum("egij,ej->egi", B, uu[dofs])
            se, Ct, a1, a2 = self.ret_map(eps, epsp, alpha)
            sig = g[..., None] * se
            Rv = np.bincount(
                dofs.ravel(), np.einsum("egij,egi,eg->ej", B, sig, wdet).ravel(), 2 * nn
            )
            return Rv, se, Ct, a1, a2, eps

        out = resid(u)
        res0 = res = np.linalg.norm(out[0][free])
        self.calls += 1
        used = 0
        residual60 = None
        for iteration in range(180):
            if iteration == 60:
                residual60 = res
                if res <= 1e-6 * max(res0, 1.0):
                    break

            if res < 1e-9 * max(res0, 1.0) or res < 1e-8:
                break
            Ke = np.einsum(
                "egki,egkl,eglj,eg->eij", B, g[..., None, None] * out[2], B, wdet
            )
            Kg = sp.csr_matrix(
                (Ke.ravel(), (self.rows8, self.cols8)), shape=(2 * nn, 2 * nn)
            )
            du = -spsolve(Kg[free][:, free].tocsc(), out[0][free])
            lam_ = 1.0
            while True:
                ut = u.copy()
                ut[free] += lam_ * du
                o2 = resid(ut)
                r2 = np.linalg.norm(o2[0][free])
                if r2 < res or lam_ < 1e-3:
                    break
                lam_ *= 0.5
            u, out, res = ut, o2, r2
            used = iteration + 1
        with self.logpath.open("a", newline="") as stream:
            csv.writer(stream).writerow(
                [self.calls, Kload, used, res0, residual60, res, res / max(res0, 1.0)]
            )

        if res > 1e-6 * max(res0, 1.0) and res > 1e-6:
            raise RuntimeError(
                f"mechanics did not converge at K = {Kload:.1f}: {res:.2e}"
            )
        se, epsp_n, alpha_n, eps = out[1], out[3], out[4], out[5]
        sh_e = (g * (se[..., 0] + se[..., 1] + se[..., 2]) / 3 * wdet).sum(
            1
        ) / wdet.sum(1)
        sh_n = (
            np.bincount(el.ravel(), np.repeat(sh_e * wdet.sum(1) / 4, 4), nn)
            / self.area_node
        )
        psi = self.psi_e_plus(eps - epsp_n)
        return u, epsp_n, alpha_n, sh_n, psi, g


if __name__ == "__main__":
    ExtendedBudget.logpath.parent.mkdir(exist_ok=True, parents=True)
    ExtendedBudget.logpath.write_text(
        "call,K_MPa_sqrt_mm,iterations,initial_norm,norm_after_60,final_norm,scaled_final_norm\n"
    )
    row = refine("retain1", 16, model_cls=ExtendedBudget)
    row["max_iterations_allowed"] = 180
    with (ROOT / "results/retry/retain1_16.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    print(row)
