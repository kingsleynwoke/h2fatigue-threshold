"""Boundary-layer model of a crack tip in X65 under cyclic mode I loading (Landmark 2, Section 2).

mechanics : J2 plasticity with linear kinematic hardening, effective-stress concept,
            sigma = g(d) sigma_eff(eps - eps_p), g = (1 - d)^2 + k, Q4 elements with B-bar;
            optional HELP: sigma_y = sigma_y0 max(1 - help_kappa theta, help_floor), the linear
            hydrogen softening of Liang, Sofronis and Aravas (2003) with the trap coverage theta
damage    : AT2 phase field driven by the tensile elastic energy (Amor split),
            (G_d/ell + 2H) d - div(G_d ell grad d) = 2H, G_d = f_C(theta) f(alpha_bar) G_c
fatigue   : alpha = g psi_e+, accumulated during loading only (Carrara et al. 2020)
hydrogen  : dC/dt = div(D grad C) - div(D V_H/(RT) C grad sigma_h), lumped mass; crack faces and
            fully broken nodes in chemical equilibrium with the environment
domain    : half disc around the tip, symmetry on the ligament, Williams K-field on the outer edge
loading   : K between R K_max and K_max; the damage is solved staggered at each peak

Long runs use an adaptive cycle jump between growth bursts: the per-cycle increment of the
fatigue history is extrapolated over dN cycles, with dN chosen so that the local damage
estimate rises by at most `cycle_jump_delta`; hydrogen is advanced over the same time with the
cycle-mean hydrostatic stress.

This is the model of full_model_v2.py, moved into the package without changing its numerics;
tests/test_boundary_layer.py checks that it reproduces that script.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from ... import fatigue, hydrogen
from ...loading import CyclicLoad
from . import mesh as _mesh

DEFAULT_OPTIONS = {
    "fbar": 1e-3,              # non-dimensional loading frequency, f w_ref^2 / D (Eq. fbar)
    "w_ref": 0.010,            # mm, reference length of the process zone in fbar
    "outer_radius": 50.0,      # mm
    "n_theta": 48,
    "n_coarse": 30,
    "grading": 1.3,
    "staggered_tol": 1e-4,     # change of d below which the staggered loop at the peak stops
    "staggered_max_passes": 200,
    "cycle_jump_delta": 0.0,   # max rise of the local damage estimate per jump; 0 = no jumps
    "cycle_jump_tau": 0.0,     # older jump rule (relative drop of G_d); used if delta = 0
    "crack_stop": None,        # mm; stop when the crack reaches this length (default 0.8 band)
    "start_from": None,        # checkpoint (.h5) or legacy state (.npz) to start from
    "abar_scale": 1.0,         # factor applied to the fatigue history at the start (Prop. similarity)
    "crack_threshold": 0.95,   # d above which a point counts as cracked
    "decohesion": True,        # HEDE: hydrogen lowers G_c through f_C = 1 - chi theta; False = HELP alone
    "help_kappa": 0.0,         # HELP: fractional drop of the yield stress at full coverage; 0 = off
    "help_floor": 0.5,         # HELP: the yield stress never falls below this fraction of sigma_y0
}

COLUMNS = ["time", "cycle", "crack_length", "c_peak", "jumps", "staggered_passes", "max_abar_over_aT"]


@dataclass
class State:
    u: np.ndarray
    d: np.ndarray
    C: np.ndarray
    epsp: np.ndarray
    alpha: np.ndarray
    H: np.ndarray
    abar: np.ndarray
    aT: np.ndarray
    alpha_prev: np.ndarray | None
    N: int = 0
    a: float = 0.0
    jumps: int = 0
    peak_solves: int = 0
    capped: int = 0

    ARRAYS = ("u", "d", "C", "epsp", "alpha", "H", "abar", "aT", "alpha_prev")

    def arrays(self):
        return {k: getattr(self, k) for k in self.ARRAYS}

    def scalars(self):
        return {"N": self.N, "a": self.a, "jumps": self.jumps,
                "peak_solves": self.peak_solves, "capped": self.capped}


class BoundaryLayerModel:
    def __init__(self, case):
        self.case = case
        o = dict(DEFAULT_OPTIONS)
        given = case.model_options or {}
        misspelt = set(given) - set(DEFAULT_OPTIONS)
        if misspelt:
            raise ValueError(f"unknown model_options {sorted(misspelt)}; valid: {sorted(DEFAULT_OPTIONS)}")
        o.update(given)
        self.opt = o
        m, h = case.material, case.hydrogen

        # material (MPa, mm, N/mm)
        self.E, self.nu, self.sy0, self.Hh = m.youngs_modulus, m.poisson_ratio, m.yield_stress, m.hardening_modulus
        self.sy = self.sy0                  # yield stress at the Gauss points; an array when HELP is on
        self.Gc, self.ell, self.k_res = m.fracture_energy, m.length_scale, m.residual_stiffness
        self.G = self.E / (2 * (1 + self.nu))
        self.Kb = self.E / (3 * (1 - 2 * self.nu))
        self.kap = 3 - 4 * self.nu
        self.Ivol = np.array([1, 1, 1, 0.0])
        self.Idev = np.diag([1, 1, 1, 0.5]) - np.outer(self.Ivol, self.Ivol) / 3
        self.Ce = self.Kb * np.outer(self.Ivol, self.Ivol) + 2 * self.G * self.Idev

        # fatigue threshold (Eq. zeta): alpha_T = alpha_T0 f_C^zeta
        self.alpha_T0 = case.fatigue.threshold if case.fatigue.threshold is not None else self.Gc / (12 * self.ell)
        self.zeta = case.fatigue.zeta

        # hydrogen
        self.hydrogen = h.enabled
        self.D, self.Vh, self.T = h.diffusivity, h.partial_molar_volume, h.temperature
        self.beta0 = self.Vh / (hydrogen.R_GAS * 1000.0 * self.T)      # R in N mm/(mol K)
        self.chi = h.chi
        # the threshold follows the degraded fracture energy (zeta = 1) only when decohesion is on
        self.chi_f = self.chi if (self.zeta == 1 and o["decohesion"]) else 0.0
        self.binding_energy = h.binding_energy
        self.help = h.enabled and o["help_kappa"] > 0
        if not 0.0 <= o["help_kappa"] < 1.0 or not 0.0 < o["help_floor"] <= 1.0:
            raise ValueError("help_kappa must lie in [0, 1) and help_floor in (0, 1]")
        if h.enabled:
            self.C_env = h.concentration if h.concentration is not None else \
                float(hydrogen.lattice_concentration(h.pressure, h.temperature, h.h2_fraction))
        else:
            self.C_env = 0.0

        # loading: K in MPa sqrt(mm); one cycle lasts 1/freq seconds
        lo = case.loading
        if lo.hold:
            raise ValueError("boundary_layer does not support loading.hold")
        self.K_max = lo.maximum * np.sqrt(1000.0)
        self.load = CyclicLoad(maximum=self.K_max, ratio=lo.ratio, period=1.0, ramp_first=lo.ramp_first)
        self.n_inc = int(case.stepping.steps_per_cycle_min)
        if self.n_inc % 2:
            raise ValueError("boundary_layer needs an even number of load steps per cycle (peak at the middle)")
        self.freq = o["fbar"] * self.D / o["w_ref"] ** 2 if h.enabled else 1.0
        self.dt = 1.0 / (self.freq * self.n_inc)
        self.N_max = int(float(lo.cycles))

        band = case.mesh.band
        self.a_stop = o["crack_stop"] if o["crack_stop"] is not None else 0.8 * band
        self._build_mesh(o["outer_radius"], self.ell * case.mesh.h_over_ell, band,
                         o["n_theta"], o["n_coarse"], o["grading"])

    # ------------------------------------------------------------------ mesh and operators
    def _build_mesh(self, R, h, band, n_theta, n_coarse, grading):
        msh = _mesh.build(R, h, band, n_theta, n_coarse, grading)
        self.mesh = msh
        p, el, nid, r, th = msh.p, msh.el, msh.nid, msh.r, msh.th
        ne, nn = msh.ne, msh.nn
        self.ne, self.nn, self.el = ne, nn, el
        self.Ng, self.dNdx, self.wdet, self.B = msh.Ng, msh.dNdx, msh.wdet, msh.B
        self.dofs = np.stack([2 * el[:, k // 2] + k % 2 for k in range(8)], axis=1)
        self.rows8 = np.repeat(self.dofs, 8, axis=1).ravel()
        self.cols8 = np.tile(self.dofs, (1, 8)).ravel()
        self.rows4 = np.repeat(el, 4, axis=1).ravel()
        self.cols4 = np.tile(el, (1, 4)).ravel()
        n_t = len(th) - 1
        self.outer = np.array([nid[(len(r) - 1, j)] for j in range(n_t + 1)])
        self.sym = np.r_[0, [nid[(i, 0)] for i in range(1, len(r))]]
        self.face = np.r_[0, [nid[(i, n_t)] for i in range(1, len(r))]]
        fixed = np.unique(np.r_[2 * self.outer, 2 * self.outer + 1, 2 * self.sym + 1])
        self.free = np.setdiff1d(np.arange(2 * nn), fixed)
        G, kap = self.G, self.kap
        self.uKx = np.sqrt(R / (2 * np.pi)) / (2 * G) * np.cos(th / 2) * (kap - np.cos(th))
        self.uKy = np.sqrt(R / (2 * np.pi)) / (2 * G) * np.sin(th / 2) * (kap - np.cos(th))
        self.area_node = np.bincount(el.ravel(), np.repeat(self.wdet.sum(1) / 4, 4), nn)
        self.mlump = np.bincount(el.ravel(), np.einsum("gi,eg->ei", self.Ng, self.wdet).ravel(), nn)
        x_sym = p[self.sym, 0]
        order = np.argsort(x_sym)
        self.sym_s, self.x_s = self.sym[order], x_sym[order]
        self.Kd = self.D * np.einsum("egai,egaj,eg->eij", self.dNdx, self.dNdx, self.wdet)

    # ------------------------------------------------------------------ constitutive
    def ret_map(self, eps, epsp, alpha):
        """J2 return mapping with linear kinematic hardening; returns stress, tangent, eps_p, back stress."""
        G, Kb, Hh, sy, Idev, Ivol, Ce = self.G, self.Kb, self.Hh, self.sy, self.Idev, self.Ivol, self.Ce
        ee = eps - epsp
        s_tr = 2 * G * (ee @ Idev.T)
        p_ = Kb * (ee @ Ivol)
        xi = s_tr - alpha
        x2 = xi[..., 0] ** 2 + xi[..., 1] ** 2 + xi[..., 2] ** 2 + 2 * xi[..., 3] ** 2
        seq = np.sqrt(1.5 * x2)
        f = seq - sy
        yld = f > 0
        dl = np.where(yld, f / (3 * G + Hh), 0.0)
        nflow = xi / np.maximum(seq, 1e-30)[..., None]
        sig = s_tr - 3 * G * dl[..., None] * nflow + p_[..., None] * Ivol
        fac = 1 - 3 * G * dl / np.maximum(seq, 1e-30)
        nh = xi / np.maximum(np.sqrt(x2), 1e-30)[..., None]
        th2 = 1 / (1 + Hh / (3 * G)) - (1 - fac)
        Ct = np.broadcast_to(Ce, sig.shape + (4,)).copy()
        Cp = Kb * np.outer(Ivol, Ivol) + 2 * G * fac[..., None, None] * Idev \
            - 2 * G * th2[..., None, None] * np.einsum("...i,...j->...ij", nh, nh)
        Ct[yld] = Cp[yld]
        return sig, Ct, epsp + dl[..., None] * 1.5 * nflow * np.array([1, 1, 1, 2.0]), alpha + Hh * dl[..., None] * nflow

    def psi_e_plus(self, ee):
        """Tensile part of the elastic strain energy, Amor split; ee in Voigt form."""
        tr = ee[..., 0] + ee[..., 1] + ee[..., 2]
        dev2 = (ee[..., 0] - tr / 3) ** 2 + (ee[..., 1] - tr / 3) ** 2 + (ee[..., 2] - tr / 3) ** 2 + 0.5 * ee[..., 3] ** 2
        return 0.5 * self.Kb * np.maximum(tr, 0) ** 2 + self.G * dev2

    # ------------------------------------------------------------------ sub-problems
    def solve_mech(self, Kload, u, d, epsp, alpha):
        el, B, wdet, dofs, free, nn = self.el, self.B, self.wdet, self.dofs, self.free, self.nn
        u = u.copy()
        u[2 * self.outer] = Kload * self.uKx
        u[2 * self.outer + 1] = Kload * self.uKy
        u[2 * self.sym + 1] = 0.0
        g = (1 - np.einsum("gi,ei->eg", self.Ng, d[el])) ** 2 + self.k_res

        def resid(uu):
            eps = np.einsum("egij,ej->egi", B, uu[dofs])
            se, Ct, a1, a2 = self.ret_map(eps, epsp, alpha)
            sig = g[..., None] * se
            Rv = np.bincount(dofs.ravel(), np.einsum("egij,egi,eg->ej", B, sig, wdet).ravel(), 2 * nn)
            return Rv, se, Ct, a1, a2, eps

        out = resid(u)
        res0 = res = np.linalg.norm(out[0][free])
        for _ in range(60):
            if res < 1e-9 * max(res0, 1.0) or res < 1e-8:
                break
            Ke = np.einsum("egki,egkl,eglj,eg->eij", B, g[..., None, None] * out[2], B, wdet)
            Kg = sp.csr_matrix((Ke.ravel(), (self.rows8, self.cols8)), shape=(2 * nn, 2 * nn))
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
        if res > 1e-6 * max(res0, 1.0) and res > 1e-6:
            raise RuntimeError(f"mechanics did not converge at K = {Kload:.1f}: {res:.2e}")
        se, epsp_n, alpha_n, eps = out[1], out[3], out[4], out[5]
        sh_e = (g * (se[..., 0] + se[..., 1] + se[..., 2]) / 3 * wdet).sum(1) / wdet.sum(1)
        sh_n = np.bincount(el.ravel(), np.repeat(sh_e * wdet.sum(1) / 4, 4), nn) / self.area_node
        psi = self.psi_e_plus(eps - epsp_n)
        return u, epsp_n, alpha_n, sh_n, psi, g

    def solve_damage(self, H, Gd, d_floor):
        ell, Ng, dNdx, wdet, el, nn = self.ell, self.Ng, self.dNdx, self.wdet, self.el, self.nn
        a = Gd / ell + 2 * H
        b = Gd * ell
        Ke = np.einsum("eg,gi,gj,eg->eij", a, Ng, Ng, wdet) + np.einsum("eg,egai,egaj,eg->eij", b, dNdx, dNdx, wdet)
        rhs = np.bincount(el.ravel(), np.einsum("eg,gi,eg->ei", 2 * H, Ng, wdet).ravel(), nn)
        d = spsolve(sp.csr_matrix((Ke.ravel(), (self.rows4, self.cols4)), shape=(nn, nn)).tocsc(), rhs)
        return np.clip(np.maximum(d, d_floor), 0.0, 1.0)

    def hydrogen_step(self, C, sh_n, d, dt):
        """One implicit step of stress-driven diffusion; C is normalised by the environment value."""
        el, nn, D, beta0 = self.el, self.nn, self.D, self.beta0
        gs = np.einsum("egai,ei->ega", self.dNdx, sh_n[el])
        A = self.Kd - D * beta0 * np.einsum("ega,egai,gj,eg->eij", gs, self.dNdx, self.Ng, self.wdet)
        M = sp.csr_matrix((A.ravel(), (self.rows4, self.cols4)), shape=(nn, nn)) + sp.diags(self.mlump / dt)
        bnd = np.unique(np.r_[self.face, self.outer, np.where(d > 0.95)[0]])
        inn = np.setdiff1d(np.arange(nn), bnd)
        Cn = C.copy()
        Cn[bnd] = np.exp(beta0 * sh_n[bnd])
        rhs = self.mlump[inn] / dt * C[inn] - M[inn][:, bnd] @ Cn[bnd]
        Cn[inn] = spsolve(M[inn][:, inn].tocsc(), rhs)
        return Cn

    def crack_tip(self, d):
        thr = self.opt["crack_threshold"]
        ds_ = d[self.sym_s]
        k = np.where(ds_ > thr)[0]
        if len(k) == 0:
            return 0.0
        i = k.max()
        if i + 1 < len(ds_) and ds_[i + 1] < thr:
            return self.x_s[i] + (ds_[i] - thr) / (ds_[i] - ds_[i + 1]) * (self.x_s[i + 1] - self.x_s[i])
        return self.x_s[i]

    def coverage(self, Cg):
        return hydrogen.coverage(Cg, self.binding_energy, self.T)

    def yield_stress(self, C):
        """HELP: yield stress at the Gauss points for the normalised concentration C at the nodes."""
        theta = self.coverage(np.einsum("gi,ei->eg", self.Ng, C[self.el]) * self.C_env)
        return self.sy0 * np.maximum(1.0 - self.opt["help_kappa"] * theta, self.opt["help_floor"])

    def K_of(self, N, k):
        return self.load.value_in_cycle(N, k, self.n_inc)

    # ------------------------------------------------------------------ state
    def initial_state(self):
        ne, nn = self.ne, self.nn
        return State(u=np.zeros(2 * nn), d=np.zeros(nn), C=np.ones(nn),
                     epsp=np.zeros((ne, 4, 4)), alpha=np.zeros((ne, 4, 4)), H=np.zeros((ne, 4)),
                     abar=np.zeros((ne, 4)), aT=np.full((ne, 4), self.alpha_T0), alpha_prev=None)

    def state_from(self, arrays, scalars):
        s = State(**{k: arrays.get(k) for k in State.ARRAYS})
        if s.alpha_prev is not None and np.ndim(s.alpha_prev) == 0:
            s.alpha_prev = None
        for k in ("N", "jumps", "peak_solves", "capped"):
            if k in scalars:
                setattr(s, k, int(scalars[k]))
        s.a = float(scalars.get("a", 0.0))
        if s.u.shape[0] != 2 * self.nn:
            raise ValueError(f"start state has {s.u.shape[0] // 2} nodes, this mesh has {self.nn}")
        return s

    # ------------------------------------------------------------------ one simulated cycle
    def cycle(self, s):
        """Advance by one load cycle, then possibly jump. Returns the rows to record."""
        o = self.opt
        el, Ng, Gc = self.el, self.Ng, self.Gc
        s.N += 1
        d_start, abar_start, a_start = s.d.copy(), s.abar.copy(), s.a
        sh_sum = np.zeros(self.nn)
        fC = 1.0
        C_pk = None
        passes = 0
        for k in range(1, self.n_inc + 1):
            Kk = self.K_of(s.N, k)
            if self.help:
                self.sy = self.yield_stress(s.C)                          # hydrogen at the start of the step
            if k == self.n_inc // 2:                                     # peak: staggered solution
                for it in range(o["staggered_max_passes"]):
                    u_t, ep_t, al_t, sh_n, psi, g = self.solve_mech(Kk, s.u, s.d, s.epsp, s.alpha)
                    s.H = np.maximum(s.H, psi)
                    if self.hydrogen:
                        th_g = self.coverage(np.einsum("gi,ei->eg", Ng, s.C[el]) * self.C_env)
                        fC = 1 - self.chi * th_g if o["decohesion"] else 1.0
                        s.aT = self.alpha_T0 * np.maximum(1 - self.chi_f * th_g, 1e-3)
                    else:
                        fC = 1.0
                    d_new = self.solve_damage(s.H, fC * fatigue.degradation(s.abar, s.aT) * Gc, d_start)
                    change = np.abs(d_new - s.d).max()
                    s.d = d_new
                    if change < o["staggered_tol"]:
                        break
                passes = it + 1
                s.peak_solves += 1
                s.capped += int(change >= o["staggered_tol"])
                u_t, ep_t, al_t, sh_n, psi, g = self.solve_mech(Kk, s.u, s.d, s.epsp, s.alpha)
            else:
                u_t, ep_t, al_t, sh_n, psi, g = self.solve_mech(Kk, s.u, s.d, s.epsp, s.alpha)
            a_now = g * psi                                              # fatigue driver, loading only
            s.abar = fatigue.accumulate(s.abar, a_now, s.alpha_prev)
            s.alpha_prev = a_now
            s.u, s.epsp, s.alpha = u_t, ep_t, al_t
            sh_sum += sh_n
            if self.hydrogen:
                s.C = self.hydrogen_step(s.C, sh_n, s.d, self.dt)
                if k == self.n_inc // 2:
                    C_pk = s.C.copy()
        s.a = self.crack_tip(s.d)
        ahead = self.sym_s[self.x_s >= s.a]
        c_peak = C_pk[ahead].max() if self.hydrogen else 1.0
        rows = [self._row(s, c_peak, passes)]
        self._last_fC = fC
        if self._jump(s, d_start, abar_start, a_start, fC, sh_sum):
            rows.append(self._row(s, c_peak, 0))
        return rows

    def _row(self, s, c_peak, passes):
        return {"time": s.N / self.freq, "cycle": s.N, "crack_length": s.a, "c_peak": c_peak,
                "jumps": s.jumps, "staggered_passes": passes,
                "max_abar_over_aT": float((s.abar / s.aT).max())}

    def _jump(self, s, d_start, abar_start, a_start, fC, sh_sum):
        """Adaptive cycle jump between bursts. Returns True if a jump was made."""
        o = self.opt
        TAU, DELTA = o["cycle_jump_tau"], o["cycle_jump_delta"]
        was_jump, self._just_jumped = getattr(self, "_just_jumped", False), False
        unbroken = d_start < 0.95
        dd_max = np.abs(s.d - d_start)[unbroken].max() if unbroken.any() else 0.0
        if not ((TAU > 0 or DELTA > 0) and s.N >= 3 and (s.a - a_start) < 0.125 * self.ell
                and (DELTA > 0 or dd_max < 0.01) and not was_jump):
            return False
        dA = s.abar - abar_start
        dg = np.einsum("gi,ei->eg", self.Ng, s.d[self.el])
        live = (dA > 1e-9 * dA.max()) & (dg < 0.95)
        if not live.any():
            return False
        abar, aT, Gc, ell = s.abar, s.aT, self.Gc, self.ell
        if DELTA > 0:                                                    # cap the local damage increase
            fCa = fC if np.ndim(fC) else np.full_like(abar, fC)
            Gd_now = fCa * fatigue.degradation(abar, aT) * Gc
            d_loc = 2 * s.H / (Gd_now / ell + 2 * s.H)
            live &= d_loc < 0.9
            if not live.any():
                return False
            d_new = np.minimum(d_loc + DELTA, 0.95)
            f_tgt = np.clip(2 * s.H * ell * (1 / d_new - 1) / (fCa * Gc), 1e-12, 1.0)
            target = np.where(f_tgt < 1.0, 2 * aT / np.sqrt(f_tgt) - aT, abar)
            target = np.maximum(target, abar + dA)                       # at least one cycle
        else:
            base = np.maximum(abar + aT, 2 * aT)
            target = base / np.sqrt(1 - TAU) - aT
        dN = int(np.floor(((target - abar)[live] / dA[live]).min()))
        if DELTA > 0 and dd_max > 0:
            dN = min(dN, int(np.floor(DELTA / dd_max)))                  # nonlocal check: measured damage rate
        dN = min(dN, self.N_max - s.N)
        if dN < 2:
            return False
        s.abar = s.abar + dN * dA
        s.N += dN
        s.jumps += 1
        self._just_jumped = True
        s.d = self.solve_damage(s.H, fC * fatigue.degradation(s.abar, s.aT) * Gc, s.d)
        if self.hydrogen:
            s.C = self.hydrogen_step(s.C, sh_sum / self.n_inc, s.d, dN / self.freq)
        return True


def run(case, folder, resume=False, log=print, max_wall_seconds=None, max_simulated_cycles=None):
    """Run a boundary_layer case into `folder`; with resume, continue from its last checkpoint.

    The run pauses (with a checkpoint) after `max_wall_seconds` of computing or after
    `max_simulated_cycles` cycles, so a long run can be split over several sessions.
    """
    from ...records import RunFolder, read_h5

    case.check()
    model = BoundaryLayerModel(case)
    run_dir = RunFolder(folder, case=None if resume else case, columns=COLUMNS)
    if not resume:
        from ...records import write_h5
        run_dir.start_fresh()                                        # a fresh start begins empty
        write_h5(run_dir.path / "mesh.h5", {"nodes": model.mesh.p, "elements": model.mesh.el})

    if resume:
        ck = run_dir.latest_checkpoint()
        if ck is None:
            raise FileNotFoundError(f"no checkpoint in {folder}")
        arrays, attrs = ck
        s = model.state_from(arrays, attrs)
        model._just_jumped = bool(attrs.get("just_jumped", False))
        run_dir.restore_record(arrays, attrs)
        log(f"{case.name}: resumed at N = {s.N}, a = {s.a * 1000:.1f} um")
    elif model.opt["start_from"]:
        from ... import resolve
        src = resolve(model.opt["start_from"])
        if str(src).endswith(".npz"):
            z = np.load(src, allow_pickle=True)
            arrays = {k: z[k] for k in State.ARRAYS if k in z.files}
            scalars = {k: z[k].item() for k in ("N", "a", "jumps") if k in z.files}
        else:
            arrays, scalars = read_h5(src)
        s = model.state_from(arrays, scalars)
        s.peak_solves = s.capped = 0
        if model.opt["abar_scale"] != 1.0:
            s.abar = s.abar * model.opt["abar_scale"]
        run_dir.update_manifest(start_from=str(src), start_cycle=s.N, start_crack_length=s.a,
                                abar_scale=model.opt["abar_scale"])
        log(f"{case.name}: started from {src} at N = {s.N}, a = {s.a * 1000:.1f} um")
    else:
        s = model.initial_state()
        model._just_jumped = False

    run_dir.update_manifest(status="running", model="boundary_layer", nodes=model.nn, elements=model.ne,
                            C_env_wppm=model.C_env, frequency_hz=model.freq)
    every = max(int(case.output.checkpoint_every_steps), 1)
    t0 = _time.time()
    simulated = 0
    status = "finished"
    while s.N < model.N_max:
        for row in model.cycle(s):
            run_dir.append(row)
        simulated += 1
        if simulated % every == 0:
            run_dir.write_checkpoint(s.arrays(), time=s.N / model.freq, cycle=s.N,
                                     extra={**s.scalars(), "just_jumped": int(model._just_jumped)})
        if simulated % 10 == 0:
            log(f"{case.name}: N = {s.N:9d}  a = {s.a * 1000:7.1f} um  max d = {s.d.max():.3f}  "
                f"jumps = {s.jumps}  wall {_time.time() - t0:.0f} s")
        if s.a > model.a_stop:
            status = "finished: crack reached crack_stop"
            break
        if max_wall_seconds and _time.time() - t0 > max_wall_seconds:
            status = "paused: wall-time limit"
            break
        if max_simulated_cycles and simulated >= max_simulated_cycles:
            status = "paused: cycle limit"
            break
    run_dir.write_checkpoint(s.arrays(), time=s.N / model.freq, cycle=s.N,
                             extra={**s.scalars(), "just_jumped": int(model._just_jumped)})
    run_dir.write_state(s.N, s.arrays(), time=s.N / model.freq)
    run_dir.close()
    run_dir.update_manifest(status=status, cycles=s.N, crack_length=s.a, jumps=s.jumps,
                            peak_solves=s.peak_solves, capped=s.capped,
                            wall_seconds=round(_time.time() - t0, 1))
    log(f"{case.name}: {status} at N = {s.N}, a = {s.a * 1000:.1f} um, {simulated} simulated cycles")
    return run_dir.path
