"""Gradient-flow model of hydrogen-assisted fatigue in a notched specimen (Landmark 2, Appendix B).

Non-dimensional. State q = (u, phi, c, P): displacement, phase field (1 intact, 0 broken),
hydrogen concentration and deviatoric plastic strain, plus the chemical potentials mu_phi, mu_c.

Free energy  W = W_el + W_frac + W_H + W_p
  W_el   = (delta + phi^2) psi+(eps_e) + psi-(eps_e)          Amor split, E(c) = E0 [1 + alpha_E (c - c0)/c0]
  eps_e  = eps(u) - (beta/3)(c - c0) I - P
  W_frac = f(abar) G_c(c) (3/8) [(1 - phi)/eps + eps |grad phi|^2]          AT1, elastic threshold
  G_c(c) = g0 (1 - chi theta),  theta = c / (c + K_theta),  theta(c0) = theta0
  W_H    = k1 [c ln c + (cs - c) ln(cs - c)] + k2 |grad c|^2
  W_p    = (H_k / 2) P : P
Evolution
  equilibrium;  dphi/dt = -m(c) <mu_phi>+,  m = m0 + m1 <c - c0>+;  dc/dt = div(D c grad mu_c);
  dP/dt = -(1/eta) <|dev M| - sqrt(2/3) sigma_y(c)>+ dev M / |dev M|,  M = dW/dP,
  sigma_y(c) = sigma_y0 max(1 - kappa <c - c0>+ / c0, 0.5)
Fatigue (Carrara et al. 2020): abar accumulates the increases of (delta + phi^2) psi+;
  alpha_T = f_C^zeta g0 / (12 eps), f_C = 1 - chi theta. The factor f(abar) is updated after
  each accepted step and held fixed during the next one.

Hydrogen couplings, each switched on in model_options["couplings"]:
  "decohesion" (chi), "plasticity" (kappa), "mobility" (m1), "expansion" (beta), "stiffness" (alpha_E)

Time stepping: implicit Euler, monolithic Newton with a direct solver. The grip displacement is
applied at the end of each step. Steps are capped at period / steps_per_cycle_min and land on
every peak and valley of the load.

The formulation is that of the FEniCSx script he_gf_v4.py used for the paper, with one correction:
P evolves by the flow rule above alone. The script also put dF/dP into the equation for P, which
added a flow with unit mobility below yield and gave P = -dF/dP instead of 0 with plasticity off.
The damage seed is
phi = 1 - exp(-r^2 / r0^2) with r0 = seed_radius = 0.2, as stated in the paper (the script wrote
r^2 / eps with eps = 0.04, the same value). Differences, each switchable for reproducing the
paper's runs: the mesh (the thesis mesh instead of a structured grid), steps that land on load
peaks, and a first half-cycle that starts from zero load.
"""
from __future__ import annotations

import time as _time

import numpy as np

from ... import fatigue

DEFAULT_OPTIONS = {
    "couplings": [],            # subset of decohesion, plasticity, mobility, expansion, stiffness
    "c0": 1.0, "cs": 20.0, "k1": 0.01, "k2": 2e-5,
    "theta0": 0.17,             # coverage at c0
    "beta": 0.02,               # lattice expansion (used if "expansion" is on)
    "kappa": 0.1,               # yield-stress reduction (used if "plasticity" is on)
    "alpha_E": -0.1,            # stiffness change (used if "stiffness" is on): E is 10% lower where c = 2 c0.
                                # Deliberately far larger than measured (about 1.6% per at.% H in iron),
                                # and of the same size as kappa, so the couplings are compared on equal terms.
    "m0": 2e4, "m1": 2e4,       # damage mobility; m1 used if "mobility" is on
    "eta": 1e-6,                # plastic viscosity
    "plasticity_model": True,   # False: no plastic strain
    "fatigue_model": True,      # False: no fatigue degradation
    "heal": False,              # True: allow phi to increase (not physical; for tests)
    "damage_band": 0.9,         # damage may evolve only where |y| < damage_band (keeps the grips intact)
    "seed_radius": 0.2,         # r0 of the damage seed phi = 1 - exp(-r^2/r0^2) at the notch tip
    "mesher": "thesis",         # "thesis" (thesis create_mesh), "band" (size from eps), "gmsh", "structured"
    "thesis_dv": 8, "thesis_scal": 1.0, "thesis_passes": 5,
    "structured_hx": 0.02, "structured_ny": 40,
    "land_on_turning_points": True,
    "fixed_steps": False,       # True: steps of period / steps_per_cycle_min; a failed step is split (convergence studies)
    "quadrature_degree": 2,
    "smoothing": 2e-3,          # width of the smoothed max(0, x) in the split and the flow rule
    "newton_rtol": 1e-6, "newton_atol": 1e-10, "newton_max_it": 25,
    "crack_stop": 3.5,          # stop when the crack tip reaches x = crack_stop
}

COLUMNS = ["time", "cycle", "crack_length", "c_max", "f_min", "energy", "reaction", "load",
           "newton_iterations", "dt"]
NOTCH_DEPTH = 0.2
# A checkpoint is also written after this much computing, so a session that dies loses at most
# this many seconds, however long each step takes.
CHECKPOINT_SECONDS = 600

MIN_STIFFNESS_FACTOR = 0.05


def stiffness_factor(c_max, c0, alpha_E):
    """E(c_max) / E0 = 1 + alpha_E (c_max - c0) / c0, the smallest stiffness factor in the specimen
    when alpha_E < 0. The model is meaningful only while this stays well above zero."""
    return 1.0 + alpha_E * (c_max - c0) / c0


class GradientFlowModel:
    def __init__(self, case, comm=None):
        from mpi4py import MPI
        import basix.ufl
        import ufl
        from dolfinx import fem, mesh as dmesh

        from . import mesh as gmesh
        from .compat import collapse, interpolation_points
        from ...loading import CyclicLoad
        from ...stepping import StepController

        self.case = case
        o = dict(DEFAULT_OPTIONS)
        given = case.model_options or {}
        misspelt = set(given) - set(DEFAULT_OPTIONS)
        if misspelt:
            raise ValueError(f"unknown model_options {sorted(misspelt)}; valid: {sorted(DEFAULT_OPTIONS)}")
        o.update(given)
        unknown = set(o["couplings"]) - {"decohesion", "plasticity", "mobility", "expansion", "stiffness"}
        if unknown:
            raise ValueError(f"unknown couplings {sorted(unknown)}")
        self.opt = o
        comm = comm or MPI.COMM_WORLD
        if comm.size > 1:
            raise NotImplementedError("gradient_flow runs on one process (its outputs are not reduced over "
                                      "MPI ranks); run several cases at once with `h2fatigue batch`")
        self.comm = comm
        m = case.material
        eps = m.length_scale
        on = set(o["couplings"]) if case.hydrogen.enabled else set()
        self.couplings = on

        # ---------------- mesh ----------------
        msh, _ = gmesh.build(o["mesher"], eps, case.mesh.h_over_ell, case.mesh.band, o, comm=comm)
        self.h_max_damage_zone, self.resolved = gmesh.check_resolution(msh, eps)
        self.msh = msh
        H = gmesh.H

        # ---------------- spaces ----------------
        P1 = basix.ufl.element("Lagrange", msh.basix_cell(), 1)
        P1v = basix.ufl.element("Lagrange", msh.basix_cell(), 1, shape=(2,))
        DG0 = basix.ufl.element("DG", msh.basix_cell(), 0)
        W = fem.functionspace(msh, basix.ufl.mixed_element([P1v, P1, P1, P1, P1, DG0, DG0, DG0]))
        self.W = W
        w, w_old = fem.Function(W), fem.Function(W)
        self.w, self.w_old = w, w_old
        u, phi, c, mphi, mc, pxx, pyy, pxy = ufl.split(w)
        _, phi_o, c_o, _, _, pxx_o, pyy_o, pxy_o = ufl.split(w_old)
        _, vphi, vc, xphi, xc, qxx, qyy, qxy = ufl.TestFunctions(W)
        Q0 = fem.functionspace(msh, DG0)
        self.Q0 = Q0
        self.fdeg, self.abar, self.aprev = fem.Function(Q0), fem.Function(Q0), fem.Function(Q0)
        self.fdeg.x.array[:] = 1.0

        c0, cs = o["c0"], o["cs"]
        r0 = o["seed_radius"]
        for target in (w, w_old):
            target.sub(1).interpolate(lambda X: 1.0 - np.exp(-((X[0] - NOTCH_DEPTH) ** 2 + X[1] ** 2) / r0 ** 2))
            target.sub(2).interpolate(lambda X: np.full(X.shape[1], c0))
            target.x.scatter_forward()

        # ---------------- energy ----------------
        dxq = ufl.dx(metadata={"quadrature_degree": o["quadrature_degree"]})
        self.dt_c = fem.Constant(msh, 1.0)
        dt_c = self.dt_c
        E0, nu = m.youngs_modulus, m.poisson_ratio
        alphaE = o["alpha_E"] if "stiffness" in on else 0.0
        beta = o["beta"] if "expansion" in on else 0.0
        kappa = o["kappa"] if "plasticity" in on else 0.0
        m1 = o["m1"] if "mobility" in on else 0.0
        chi = case.hydrogen.chi
        Ec = E0 * (1 + alphaE * (c - c0) / c0)
        lam = Ec * nu / ((1 + nu) * (1 - 2 * nu))
        mu_s = Ec / (2 * (1 + nu))
        K = lam + 2 * mu_s / 3
        e2 = ufl.sym(ufl.grad(u))
        hH = beta / 3 * (c - c0)
        Pt = ufl.variable(ufl.as_matrix([[pxx, pxy, 0], [pxy, pyy, 0], [0, 0, -pxx - pyy]]))
        ee = ufl.as_matrix([[e2[0, 0] - hH, e2[0, 1], 0], [e2[1, 0], e2[1, 1] - hH, 0], [0, 0, -hH]]) - Pt
        tr = ufl.tr(ee)
        dev = ee - tr / 3 * ufl.Identity(3)
        sm = o["smoothing"]
        sabs = lambda z: ufl.sqrt(z ** 2 + sm ** 2)
        pos = lambda z: (z + sabs(z)) / 2
        neg = lambda z: (z - sabs(z)) / 2
        psi_p = K / 2 * pos(tr) ** 2 + mu_s * ufl.inner(dev, dev)
        psi_n = K / 2 * neg(tr) ** 2
        Kth = c0 * (1 - o["theta0"]) / o["theta0"]
        theta = c / (c + Kth)
        g0 = m.fracture_energy
        Gc = g0 * (1 - chi * theta) if "decohesion" in on else g0
        delta = m.residual_stiffness
        W_el = (delta + phi ** 2) * psi_p + psi_n
        W_frac = self.fdeg * Gc * 3.0 / 8.0 * ((1 - phi) / eps + eps * ufl.inner(ufl.grad(phi), ufl.grad(phi)))
        cl = ufl.max_value(c, 1e-8)
        csl = ufl.max_value(cs - c, 1e-8)
        W_H = o["k1"] * (c * ufl.ln(cl) + (cs - c) * ufl.ln(csl)) + o["k2"] * ufl.inner(ufl.grad(c), ufl.grad(c))
        W_p = 0.5 * m.hardening_modulus * ufl.inner(Pt, Pt)
        Fint = (W_el + W_frac + W_H + W_p) * dxq
        M = ufl.diff(W_el + W_p, Pt)
        devM = M - ufl.tr(M) / 3 * ufl.Identity(3)
        nM = ufl.sqrt(ufl.inner(devM, devM) + 1e-12)
        sy = m.yield_stress * ufl.max_value(1 - kappa * ufl.max_value(c - c0, 0.0) / c0, 0.5)
        ov = nM - np.sqrt(2.0 / 3.0) * sy
        rate = (ov + ufl.sqrt(ov ** 2 + sm ** 2)) / 2 / (o["eta"] * nM)
        alpha_expr = (delta + phi ** 2) * psi_p

        Xs = ufl.SpatialCoordinate(msh)
        mob = (o["m0"] + m1 * ufl.max_value(c_o - c0, 0.0)) * ufl.conditional(ufl.lt(abs(Xs[1]), o["damage_band"]), 1.0, 0.0)
        drive = mphi if o["heal"] else ufl.max_value(mphi, 0.0)
        D = case.hydrogen.diffusivity
        # Variation of F in u, phi and c only. P evolves by the flow rule below alone, so the term
        # dF/dP : dP (= M : dP) is removed from the variation in all fields.
        dP = ufl.as_matrix([[qxx, qxy, 0], [qxy, qyy, 0], [0, 0, -qxx - qyy]])
        dFdw = ufl.derivative(Fint, w, ufl.TestFunction(W)) - ufl.inner(M, dP) * dxq
        R = (dFdw - (mphi * vphi + mc * vc) * dxq
             + ((phi - phi_o) / dt_c * xphi + mob * drive * xphi) * dxq
             + ((c - c_o) / dt_c * xc + D * c_o * ufl.inner(ufl.grad(mc), ufl.grad(xc))) * dxq)
        if o["plasticity_model"]:
            R = R + (((pxx - pxx_o) / dt_c + rate * devM[0, 0]) * qxx + ((pyy - pyy_o) / dt_c + rate * devM[1, 1]) * qyy
                     + ((pxy - pxy_o) / dt_c + rate * devM[0, 1]) * qxy) * dxq
        else:
            R = R + (pxx * qxx + pyy * qyy + pxy * qxy) * dxq
        J = ufl.derivative(R, w, ufl.TrialFunction(W))

        # ---------------- loading: grips on top and bottom ----------------
        lo = case.loading
        self.load = CyclicLoad(maximum=lo.maximum, ratio=lo.ratio, period=lo.period,
                               ramp_first=lo.ramp_first, hold=lo.hold)
        fdim = msh.topology.dim - 1
        V0, _ = W.sub(0).collapse()
        top = dmesh.locate_entities_boundary(msh, fdim, lambda X: np.isclose(X[1], H))
        bot = dmesh.locate_entities_boundary(msh, fdim, lambda X: np.isclose(X[1], -H))
        self.g_top, self.g_bot = fem.Function(V0), fem.Function(V0)
        bcs = [fem.dirichletbc(self.g_top, fem.locate_dofs_topological((W.sub(0), V0), fdim, top), W.sub(0)),
               fem.dirichletbc(self.g_bot, fem.locate_dofs_topological((W.sub(0), V0), fdim, bot), W.sub(0))]
        self.bcs = bcs
        self.R_form, self.J_form = R, J

        # ---------------- outputs ----------------
        self.E_form = fem.form(Fint)
        lift = fem.Function(W)
        lift.sub(0).interpolate(lambda X: np.vstack((0 * X[0], X[1] / H)))
        self.React_form = fem.form(ufl.derivative(Fint, w, lift))
        self.alpha_ex = fem.Expression(alpha_expr, interpolation_points(Q0))
        self.theta_ex = fem.Expression(theta, interpolation_points(Q0))
        Vphi, self.map_phi = collapse(W.sub(1))
        self.xd = Vphi.tabulate_dof_coordinates()
        self.band_dofs = np.where(np.abs(self.xd[:, 1]) < 0.5)[0]
        Vc, self.map_c = collapse(W.sub(2))
        if not np.array_equal(Vc.dofmap.list, Vphi.dofmap.list):
            raise RuntimeError("phase field and concentration spaces are numbered differently")
        self.p1_cells = Vphi.dofmap.list.copy()
        self.anow, self.thq = fem.Function(Q0), fem.Function(Q0)
        self.aT0 = case.fatigue.threshold if case.fatigue.threshold is not None else g0 / (12 * eps)
        self.chi_f = chi * case.fatigue.zeta if "decohesion" in on else 0.0
        self.cs = cs
        self.steps = StepController(period=lo.period, n_min=case.stepping.steps_per_cycle_min,
                                    grow=case.stepping.grow, shrink=case.stepping.shrink,
                                    few_iterations=case.stepping.few_iterations,
                                    many_iterations=case.stepping.many_iterations,
                                    fixed=bool(o["fixed_steps"]))
        self.T_total = float(lo.cycles) * lo.period
        self._make_solver()

    # ------------------------------------------------------------------ solver
    def _make_solver(self):
        from .compat import Newton

        o = self.opt
        self.solver = Newton(self.R_form, self.w, self.bcs, self.J_form,
                             rtol=o["newton_rtol"], atol=o["newton_atol"], max_it=o["newton_max_it"])

    def set_load(self, t):
        U = float(self.load.value(t))
        self.g_top.interpolate(lambda X: np.vstack((0 * X[0], np.full(X.shape[1], U))))
        self.g_bot.interpolate(lambda X: np.vstack((0 * X[0], np.full(X.shape[1], -U))))
        return U

    # ------------------------------------------------------------------ quantities
    def crack_length(self):
        phi = self.w.x.array[self.map_phi]
        broken = self.band_dofs[phi[self.band_dofs] < 0.5]
        return max(0.0, self.xd[broken, 0].max() - NOTCH_DEPTH) if len(broken) else 0.0

    def update_fatigue(self):
        self.anow.interpolate(self.alpha_ex)
        self.abar.x.array[:] += np.maximum(self.anow.x.array - self.aprev.x.array, 0.0)
        self.aprev.x.array[:] = self.anow.x.array
        if self.opt["fatigue_model"]:
            self.thq.interpolate(self.theta_ex)
            aT = self.aT0 * np.maximum(1 - self.chi_f * self.thq.x.array, 1e-3)
            self.fdeg.x.array[:] = fatigue.degradation(self.abar.x.array, aT)

    # ------------------------------------------------------------------ one step
    def step(self, t):
        """Try one step from time t. Returns (accepted, row or None)."""
        from dolfinx import fem

        dt = self.steps.propose(t, self.T_total, self.load.next_turning_point(t)
                                if self.opt["land_on_turning_points"] else np.inf)
        self.dt_c.value = dt
        U = self.set_load(t + dt)
        try:
            it, conv = self.solver.solve()
        except RuntimeError:
            it, conv = -1, False
            self._make_solver()
        cc = self.w.x.array[self.map_c]
        bad = (not conv) or it == 0 or (not np.isfinite(self.w.x.array).all()) or cc.min() <= 0 or cc.max() >= self.cs
        if bad:
            self.w.x.array[:] = self.w_old.x.array
            self.w.x.scatter_forward()
            if (not np.isfinite(cc).all()) or it <= 0:
                self._make_solver()
            self.steps.rejected(dt)
            return False, None, t
        t_new = t + dt
        self.w_old.x.array[:] = self.w.x.array
        self.update_fatigue()
        E = fem.assemble_scalar(self.E_form)
        Rf = fem.assemble_scalar(self.React_form)
        row = {"time": t_new, "cycle": t_new / self.load.period, "crack_length": self.crack_length(),
               "c_max": float(cc.max()), "f_min": float(self.fdeg.x.array.min()), "energy": float(E),
               "reaction": float(Rf), "load": U, "newton_iterations": int(it), "dt": dt}
        self.steps.accepted(it)
        return True, row, t_new

    # ------------------------------------------------------------------ state
    def state_arrays(self):
        return {"w": self.w.x.array.copy(), "abar": self.abar.x.array.copy(), "aprev": self.aprev.x.array.copy(),
                "fdeg": self.fdeg.x.array.copy(), "mesh_x": self.msh.geometry.x.copy(),
                "phi": self.w.x.array[self.map_phi].copy(), "c": self.w.x.array[self.map_c].copy()}

    def restore(self, arrays, attrs):
        if arrays["mesh_x"].shape != self.msh.geometry.x.shape or not np.allclose(arrays["mesh_x"], self.msh.geometry.x):
            raise RuntimeError("the checkpoint belongs to a different mesh; it cannot be resumed with these settings")
        self.w.x.array[:] = arrays["w"]
        self.w_old.x.array[:] = arrays["w"]
        self.abar.x.array[:] = arrays["abar"]
        self.aprev.x.array[:] = arrays["aprev"]
        self.fdeg.x.array[:] = arrays["fdeg"]
        self.steps.dt = float(attrs["dt"])
        self.steps.rejections = int(attrs.get("rejections", 0))
        return float(attrs["time"]), int(attrs["steps"])

    def fields(self):
        """Phase field, concentration and displacement as separate P1 functions (for ParaView)."""
        phi = self.w.sub(1).collapse()
        phi.name = "phase_field"
        c = self.w.sub(2).collapse()
        c.name = "concentration"
        u = self.w.sub(0).collapse()
        u.name = "displacement"
        return phi, c, u


def _open_fields(model, xdmf_path):
    """A new, empty field file (fields.xdmf with its fields.h5) holding the mesh."""
    from dolfinx.io import XDMFFile

    xdmf_path.unlink(missing_ok=True)
    xdmf_path.with_suffix(".h5").unlink(missing_ok=True)
    xdmf = XDMFFile(model.comm, str(xdmf_path), "w")
    xdmf.write_mesh(model.msh)
    return xdmf


def _rebuild_fields(model, run_dir, xdmf, w0, t_end, period):
    """Rewrite the field file from the initial state w0 up to time t_end; return the cycles written.

    The field file is never appended to: a session stopped while writing it leaves it damaged.
    Every snapshot in it except the initial one also exists as a state file, and state files are
    written atomically, so the field file is rebuilt from them. States later than t_end will be
    computed again by the resumed run, so they are removed. The model's state is left unchanged.
    """
    from ...records import read_h5

    w_now = model.w.x.array.copy()
    model.w.x.array[:] = w0
    for f in model.fields():
        xdmf.write_function(f, 0.0)
    written = {0.0}
    for time, path in run_dir.states():
        if time > t_end * (1 + 1e-12):
            path.unlink()
            continue
        w = read_h5(path)[0]["w"]
        if w.shape != w_now.shape:
            raise RuntimeError(f"{path.name} belongs to a different mesh; it cannot be resumed with these settings")
        model.w.x.array[:] = w
        for f in model.fields():
            xdmf.write_function(f, time)
        written.add(round(time / period, 9))
    model.w.x.array[:] = w_now
    return written


def run(case, folder, resume=False, log=print, max_wall_seconds=None, max_steps=None):
    """Run a gradient_flow case into `folder`; with resume, continue from its last checkpoint.

    The run pauses with a checkpoint after `max_wall_seconds` of computing or after `max_steps`
    steps in this session.
    """
    from ...records import RecordMismatch, RunFolder, write_h5
    from .compat import geometry_dofmap

    case.check()
    if case.loading.kind != "U" or case.loading.period is None:
        raise ValueError("gradient_flow needs loading.kind = 'U' and a loading.period")
    model = GradientFlowModel(case)
    run_dir = RunFolder(folder, case=None if resume else case, columns=COLUMNS)
    xdmf_path = run_dir.path / "fields.xdmf"
    if resume:
        ck = run_dir.latest_checkpoint()
        if ck is None:
            raise FileNotFoundError(f"no checkpoint in {folder}")
        try:
            run_dir.restore_record(*ck, check_steps=True)
        except RecordMismatch as err:
            log(f"{case.name}: {err}; the run starts again from the beginning")
            resume = False
            case.save(run_dir.path / "parameters.json")
    if resume:
        w0 = model.w.x.array.copy()   # the initial state, for the first snapshot
        t, n = model.restore(*ck)     # also checks that the checkpoint belongs to this mesh
        xdmf = _open_fields(model, xdmf_path)
        written = _rebuild_fields(model, run_dir, xdmf, w0, t, case.loading.period)
        log(f"{case.name}: resumed at t = {t:.4e} (cycle {t / case.loading.period:.2f})")
    else:
        run_dir.start_fresh()
        for stale in run_dir.path.glob("state_*.h5"):
            stale.unlink()
        geo = model.msh.geometry
        write_h5(run_dir.path / "mesh.h5", {"nodes": geo.x[:, :2], "triangles": geometry_dofmap(model.msh),
                                            "p1_coords": model.xd[:, :2], "p1_cells": model.p1_cells})
        t, n = 0.0, 0
        xdmf = _open_fields(model, xdmf_path)
        for f in model.fields():
            xdmf.write_function(f, 0.0)
        written = {0.0}
    ncells = model.msh.topology.index_map(2).size_local
    run_dir.update_manifest(status="running", model="gradient_flow", cells=int(ncells),
                            couplings=sorted(model.couplings), mesher=model.opt["mesher"],
                            h_max_damage_zone=model.h_max_damage_zone, mesh_resolves_eps=model.resolved)
    if not model.resolved:
        log(f"{case.name}: WARNING: elements in the damage zone are up to {model.h_max_damage_zone:.4f}, "
            f"more than eps/2 = {case.material.length_scale / 2:.4f}; refine the mesh")
    period = case.loading.period
    every_state = case.output.state_every_cycles
    next_state = (np.floor(t / period / every_state + 1e-9) + 1) * every_state if every_state > 0 else np.inf
    t0 = _time.time()
    last_checkpoint = t0
    status = "finished"
    session_steps = 0
    from ...stepping import StepTooSmall
    while t < model.T_total - 1e-14 * period:
        try:
            ok, row, t = model.step(t)
        except StepTooSmall as err:
            status = f"failed: {err}"
            break
        if not ok:
            continue
        n += 1
        session_steps += 1
        run_dir.append(row)
        cyc = t / period
        if cyc >= next_state - 1e-9:
            for f in model.fields():
                xdmf.write_function(f, t)
            written.add(round(cyc, 9))
            run_dir.write_state(round(next_state, 6), model.state_arrays(), time=t)
            while next_state <= cyc + 1e-9:            # a long step may pass more than one output time
                next_state += every_state
        if n % case.output.checkpoint_every_steps == 0 or _time.time() - last_checkpoint > CHECKPOINT_SECONDS:
            last_checkpoint = _time.time()
            run_dir.write_checkpoint(model.state_arrays(), time=t, cycle=cyc, extra={"dt": model.steps.dt, "steps": n, "rejections": model.steps.rejections})
        if n % 200 == 0:
            log(f"{case.name}: step {n} cycle {cyc:7.2f} a = {row['crack_length']:.3f} c_max = {row['c_max']:.2f} "
                f"f_min = {row['f_min']:.3f} its = {row['newton_iterations']} dt = {row['dt']:.2e} "
                f"wall {_time.time() - t0:.0f} s")
        if row["crack_length"] + NOTCH_DEPTH > model.opt["crack_stop"]:
            status = "finished: crack reached crack_stop"
            break
        if "stiffness" in model.couplings:
            factor = stiffness_factor(row["c_max"], model.opt["c0"], model.opt["alpha_E"])
            if factor < MIN_STIFFNESS_FACTOR:
                status = f"stopped: stiffness E(c)/E0 = {factor:.3f} at c_max = {row['c_max']:.2f}; reduce |alpha_E|"
                break
        if max_wall_seconds and _time.time() - t0 > max_wall_seconds:
            status = "paused: wall-time limit"
            break
        if max_steps and session_steps >= max_steps:
            status = "paused: step limit"
            break
    run_dir.write_checkpoint(model.state_arrays(), time=t, cycle=t / period, extra={"dt": model.steps.dt, "steps": n, "rejections": model.steps.rejections})
    if not status.startswith("paused") and round(t / period, 9) not in written:
        for f in model.fields():
            xdmf.write_function(f, t)
        run_dir.write_state(round(t / period, 6), model.state_arrays(), time=t)
    xdmf.close()
    run_dir.close()
    run_dir.update_manifest(status=status, steps=n, rejected_steps=model.steps.rejections, cycles=t / period,
                            wall_seconds=round(_time.time() - t0, 1))
    log(f"{case.name}: {status} at cycle {t / period:.2f} after {n} steps")
    return run_dir.path
