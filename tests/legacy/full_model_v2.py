"""
Paper 1, v2: the A7.7 model extended with (i) a coverage-dependent fatigue threshold
alpha_T(theta) = alpha_T0 (1 - chi_f theta), (ii) load ratio R > 0 with Carrara's loading-only
accumulation, and (iii) an adaptive cycle jump between growth bursts.

Settings (environment variables, defaults reproduce A7.7):
  PF_GC (N/mm, 0.285)  PF_ELL (mm, 0.005)  PF_BAND (mm, refined band radius, 0.12)
  PF_R (load ratio, 0)  PF_CHIF (chi_f, 0)  PF_JUMP (tau, max relative drop of G_d per jump; 0 = off)
  PF_JUMPD (delta, max increase of the local damage estimate 2H/(G_d/ell + 2H) per jump; overrides PF_JUMP)
  PF_AT0 (alpha_T0 in MPa; default G_c/(12 ell))  PF_NMAX (real cycles, 10^7)
Cycle jump: after a cycle with no crack advance and small change of d, the per-cycle increment of
alpha_bar is extrapolated over dN cycles, dN chosen so that f(alpha_bar) drops by at most tau at any
unbroken point; hydrogen is advanced over the same time with the cycle-mean hydrostatic stress.

Original A7.7 description:

  mechanics : J2 plasticity, linear kinematic hardening, effective-stress concept:
              sigma = g(d) sigma_eff(eps - eps_p),  g = (1-d)^2 + k   (Q4 B-bar)
  damage    : AT2 phase field, driving force = tensile ELASTIC energy (Amor split)
              (Gd/ell + 2H) d - div(Gd ell grad d) = 2H,  Gd = fC(C) f(alpha_bar) Gc
  fatigue   : alpha = g psi_e+ at the peak, alpha_bar += alpha per cycle (R = 0)
  hydrogen  : dC/dt = div(D grad C) - div(D Vh/(RT) C grad sigma_h), lumped mass,
              crack faces (theta = pi, and nodes with d > 0.95) in chemical
              equilibrium: C = C_env exp(Vh sigma_h/(RT))
Specimen : half of a circular region R = 50 mm around the initial tip, symmetry on
           theta = 0, K-field displacements on the outer edge, K(t) = K_max s(t).
Each cycle: n_inc increments (mechanics + hydrogen); staggered damage at the peak.

Usage : python full_model_boundary_layer.py <K_max MPa sqrt(m)> <fbar | none> [N_max]
Output: bl_<K>_<case>.csv  (N, a_mm, Cpeak/Cenv ahead of tip)
Parameters are ILLUSTRATIVE (low Gc, small ell) so that growth is resolved quickly.
"""
import os
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, splu

E, nu, sy0, Hh = 210.0e3, 0.3, 448.0, 2000.0
Gc = float(os.environ.get("PF_GC", 0.285)); ell = float(os.environ.get("PF_ELL", 0.005)); k_res = 1e-7
alpha_T0 = float(os.environ.get("PF_AT0", Gc / (12 * ell)))
R_load = float(os.environ.get("PF_R", 0.0)); chi_f = float(os.environ.get("PF_CHIF", 0.0))
TAU = float(os.environ.get("PF_JUMP", 0.0)); DELTA = float(os.environ.get("PF_JUMPD", 0.0)); BAND = float(os.environ.get("PF_BAND", 0.12))
D, Vh, Rg, Tk = 0.0127, 2000.0, 8314.0, 293.0
beta0 = Vh / (Rg * Tk)
chi = 0.89
C_env = float(os.environ.get("PF_CENV", 0.1))                # wppm, environment hydrogen (A7.7 default 0.1)
E_LM = float(os.environ.get("PF_EB", 30.0e3))              # J/mol, Langmuir-McLean binding energy (default 30 kJ/mol)
b_LM = np.exp(-E_LM / (8.314 * Tk))
K_max = float(sys.argv[1]) * np.sqrt(1000.0)          # MPa sqrt(mm)
hydrogen = sys.argv[2] != "none"
fbar = float(sys.argv[2]) if hydrogen else 0.0
N_max = int(float(os.environ.get("PF_NMAX", 1e7)))
w_ref = 0.010
freq = fbar * D / w_ref ** 2 if hydrogen else 1.0
n_inc = int(os.environ.get("PF_NINC", 10))                          # load increments per cycle (even)
G = E / (2 * (1 + nu)); Kb = E / (3 * (1 - 2 * nu)); kap = 3 - 4 * nu; lam = Kb - 2 * G / 3

# ---------------- mesh: fine uniform rings along the crack path ----------------
R = 50.0
hstep = ell / float(os.environ.get("PF_HFAC", 2))                  # h = ell/2 by default (mesh study: ell/4)
r_fine = np.arange(hstep, BAND + 1e-9, hstep)
r_coarse = r_fine[-1] * (R / r_fine[-1]) ** (np.arange(1, 31) / 30)
r = np.r_[0.0, r_fine, r_coarse]
n_t = 48
th = np.pi * (np.arange(n_t + 1) / n_t) ** 1.3                      # finer near theta = 0
nodes, nid = [[0.0, 0.0]], {}
for i in range(1, len(r)):
    for j, t in enumerate(th):
        nid[(i, j)] = len(nodes); nodes.append([r[i] * np.cos(t), r[i] * np.sin(t)])
p = np.array(nodes)
el = np.array([[0 if i == 0 else nid[(i, j)], nid[(i + 1, j)], nid[(i + 1, j + 1)],
                0 if i == 0 else nid[(i, j + 1)]] for i in range(len(r) - 1) for j in range(n_t)])
ne, nn = len(el), len(p)
gp = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / np.sqrt(3)
Ng = np.array([0.25 * np.array([(1 - a) * (1 - b), (1 + a) * (1 - b), (1 + a) * (1 + b), (1 - a) * (1 + b)]) for a, b in gp])
dNdx = np.zeros((ne, 4, 2, 4)); wdet = np.zeros((ne, 4))
for e in range(ne):
    xe = p[el[e]]
    for g, (xi, eta) in enumerate(gp):
        dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                              [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        J = dN @ xe
        dNdx[e, g] = np.linalg.solve(J, dN); wdet[e, g] = np.linalg.det(J)
B = np.zeros((ne, 4, 4, 8))
B[:, :, 0, 0::2] = dNdx[:, :, 0]; B[:, :, 1, 1::2] = dNdx[:, :, 1]
B[:, :, 3, 0::2] = dNdx[:, :, 1]; B[:, :, 3, 1::2] = dNdx[:, :, 0]
bvol = B[:, :, 0] + B[:, :, 1]
bavg = np.einsum("eg,egj->ej", wdet, bvol) / wdet.sum(1)[:, None]
for k in range(3):
    B[:, :, k] += (bavg[:, None, :] - bvol) / 3
dofs = np.stack([2 * el[:, k // 2] + k % 2 for k in range(8)], axis=1)
rows8 = np.repeat(dofs, 8, axis=1).ravel(); cols8 = np.tile(dofs, (1, 8)).ravel()
rows4 = np.repeat(el, 4, axis=1).ravel(); cols4 = np.tile(el, (1, 4)).ravel()

Ivol = np.array([1, 1, 1, 0.0]); Idev = np.diag([1, 1, 1, 0.5]) - np.outer(Ivol, Ivol) / 3
Ce = Kb * np.outer(Ivol, Ivol) + 2 * G * Idev


def ret_map(eps, epsp, alpha):
    """J2, linear kinematic hardening (verified in A7.6)."""
    ee = eps - epsp
    s_tr = 2 * G * (ee @ Idev.T); p_ = Kb * (ee @ Ivol)
    xi = s_tr - alpha
    x2 = xi[..., 0] ** 2 + xi[..., 1] ** 2 + xi[..., 2] ** 2 + 2 * xi[..., 3] ** 2
    seq = np.sqrt(1.5 * x2); f = seq - sy0; yld = f > 0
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


def psi_e_plus(ee):
    """Amor split of the ELASTIC strain energy; ee Voigt (xx, yy, zz, engineering xy)."""
    tr = ee[..., 0] + ee[..., 1] + ee[..., 2]
    dev2 = (ee[..., 0] - tr / 3) ** 2 + (ee[..., 1] - tr / 3) ** 2 + (ee[..., 2] - tr / 3) ** 2 + 0.5 * ee[..., 3] ** 2
    return 0.5 * Kb * np.maximum(tr, 0) ** 2 + G * dev2


outer = np.array([nid[(len(r) - 1, j)] for j in range(n_t + 1)])
sym = np.r_[0, [nid[(i, 0)] for i in range(1, len(r))]]
face = np.r_[0, [nid[(i, n_t)] for i in range(1, len(r))]]
fixed = np.unique(np.r_[2 * outer, 2 * outer + 1, 2 * sym + 1])
free = np.setdiff1d(np.arange(2 * nn), fixed)
uKx = np.sqrt(R / (2 * np.pi)) / (2 * G) * np.cos(th / 2) * (kap - np.cos(th))
uKy = np.sqrt(R / (2 * np.pi)) / (2 * G) * np.sin(th / 2) * (kap - np.cos(th))
area_node = np.bincount(el.ravel(), np.repeat(wdet.sum(1) / 4, 4), nn)
mlump = np.bincount(el.ravel(), np.einsum("gi,eg->ei", Ng, wdet).ravel(), nn)
x_sym = p[sym, 0]; order = np.argsort(x_sym); sym_s, x_s = sym[order], x_sym[order]


def solve_mech(Kload, u, d, epsp, alpha):
    u = u.copy(); u[2 * outer] = Kload * uKx; u[2 * outer + 1] = Kload * uKy; u[2 * sym + 1] = 0.0
    g = (1 - np.einsum("gi,ei->eg", Ng, d[el])) ** 2 + k_res

    def resid(uu):
        eps = np.einsum("egij,ej->egi", B, uu[dofs])
        se, Ct, a1, a2 = ret_map(eps, epsp, alpha)
        sig = g[..., None] * se
        Rv = np.bincount(dofs.ravel(), np.einsum("egij,egi,eg->ej", B, sig, wdet).ravel(), 2 * nn)
        return Rv, se, Ct, a1, a2, eps
    out = resid(u); res0 = res = np.linalg.norm(out[0][free])
    for it in range(60):
        if res < 1e-9 * max(res0, 1.0) or res < 1e-8:
            break
        Ke = np.einsum("egki,egkl,eglj,eg->eij", B, g[..., None, None] * out[2], B, wdet)
        Kg = sp.csr_matrix((Ke.ravel(), (rows8, cols8)), shape=(2 * nn, 2 * nn))
        du = -spsolve(Kg[free][:, free].tocsc(), out[0][free]); lam_ = 1.0
        while True:
            ut = u.copy(); ut[free] += lam_ * du; o2 = resid(ut); r2 = np.linalg.norm(o2[0][free])
            if r2 < res or lam_ < 1e-3:
                break
            lam_ *= 0.5
        u, out, res = ut, o2, r2
    if res > 1e-6 * max(res0, 1.0) and res > 1e-6:
        raise RuntimeError(f"mechanics did not converge at K = {Kload:.1f}: {res:.2e}")
    se, epsp_n, alpha_n, eps = out[1], out[3], out[4], out[5]
    sh_e = (g * (se[..., 0] + se[..., 1] + se[..., 2]) / 3 * wdet).sum(1) / wdet.sum(1)
    sh_n = np.bincount(el.ravel(), np.repeat(sh_e * wdet.sum(1) / 4, 4), nn) / area_node
    psi = psi_e_plus(eps - epsp_n)
    return u, epsp_n, alpha_n, sh_n, psi, g


def solve_damage(H, Gd, d_floor):
    a = Gd / ell + 2 * H; b = Gd * ell
    Ke = np.einsum("eg,gi,gj,eg->eij", a, Ng, Ng, wdet) + np.einsum("eg,egai,egaj,eg->eij", b, dNdx, dNdx, wdet)
    rhs = np.bincount(el.ravel(), np.einsum("eg,gi,eg->ei", 2 * H, Ng, wdet).ravel(), nn)
    d = spsolve(sp.csr_matrix((Ke.ravel(), (rows4, cols4)), shape=(nn, nn)).tocsc(), rhs)
    return np.clip(np.maximum(d, d_floor), 0.0, 1.0)


Kd = D * np.einsum("egai,egaj,eg->eij", dNdx, dNdx, wdet)


def hydrogen_step(C, sh_n, d, dt):
    gs = np.einsum("egai,ei->ega", dNdx, sh_n[el])
    A = Kd - D * beta0 * np.einsum("ega,egai,gj,eg->eij", gs, dNdx, Ng, wdet)
    M = sp.csr_matrix((A.ravel(), (rows4, cols4)), shape=(nn, nn)) + sp.diags(mlump / dt)
    bnd = np.unique(np.r_[face, outer, np.where(d > 0.95)[0]])
    inn = np.setdiff1d(np.arange(nn), bnd)
    Cn = C.copy(); Cn[bnd] = np.exp(beta0 * sh_n[bnd])           # normalised by C_env
    rhs = mlump[inn] / dt * C[inn] - M[inn][:, bnd] @ Cn[bnd]
    Cn[inn] = spsolve(M[inn][:, inn].tocsc(), rhs)
    return Cn


def crack_tip(d):
    ds_ = d[sym_s]; k = np.where(ds_ > 0.95)[0]
    if len(k) == 0:
        return 0.0
    i = k.max()
    if i + 1 < len(ds_) and ds_[i + 1] < 0.95:
        return x_s[i] + (ds_[i] - 0.95) / (ds_[i] - ds_[i + 1]) * (x_s[i + 1] - x_s[i])
    return x_s[i]


def f_fat(ab, aT):
    return np.where(ab <= aT, 1.0, (2 * aT / (ab + aT)) ** 2)


def coverage(Cg):
    x = 5.54e-5 * Cg
    return x / (x + b_LM)


def K_of(N, k):
    """Load at increment k of cycle N: cycle between K_min = R K_max and K_max; cycle 1 ramps up from 0."""
    if N == 1 and k <= n_inc // 2:
        return K_max * 0.5 * (1 - np.cos(2 * np.pi * k / n_inc))
    Kmin = R_load * K_max
    return Kmin + (K_max - Kmin) * 0.5 * (1 - np.cos(2 * np.pi * k / n_inc))


# ---------------- cycle loop ----------------
u = np.zeros(2 * nn); d = np.zeros(nn); C = np.ones(nn)
epsp = np.zeros((ne, 4, 4)); alpha = np.zeros((ne, 4, 4))
H = np.zeros((ne, 4)); abar = np.zeros((ne, 4)); aT = np.full((ne, 4), alpha_T0)
dt = 1.0 / (freq * n_inc)
PF_TOL = float(os.environ.get("PF_TOL", 1e-4))
PF_MAXPASS = int(os.environ.get("PF_MAXPASS", 200))
case = os.environ.get("PF_CASE", f"v2_K{sys.argv[1]}_{'fbar' + sys.argv[2] if hydrogen else 'noH'}")
passes, capped, jumps = [], 0, 0
hist = []; N = 0; a = 0.0; alpha_prev = None; just_jumped = False
CKPT_SAVE = os.environ.get("PF_SAVE", case + ".npz"); CKPT_LOAD = os.environ.get("PF_LOAD", "")
if CKPT_LOAD:                                                         # restart from a saved state
    z = np.load(CKPT_LOAD, allow_pickle=True)
    u, d, C, epsp, alpha, H, abar, aT = (z[k] for k in ("u", "d", "C", "epsp", "alpha", "H", "abar", "aT"))
    N, a, jumps = int(z["N"]), float(z["a"]), int(z["jumps"]); alpha_prev = z["alpha_prev"]
    hist = [tuple(r) for r in z["hist"]]; passes = list(z["passes"])
    print("restarted from", CKPT_LOAD, "at N =", N, flush=True)
    _sc = float(os.environ.get("PF_ABAR_SCALE", "1"))
    if _sc != 1.0:                                                    # similarity-mapped start (see paper, Prop. 3)
        abar = abar * _sc; print("fatigue history scaled by", _sc, flush=True)
while N < N_max:
    N += 1
    d_start, abar_start, a_start = d.copy(), abar.copy(), a
    sh_sum = np.zeros(nn)
    for k in range(1, n_inc + 1):
        Kk = K_of(N, k)
        if k == n_inc // 2:                                           # peak: staggered
            for it in range(PF_MAXPASS):
                u_t, ep_t, al_t, sh_n, psi, g = solve_mech(Kk, u, d, epsp, alpha)
                H = np.maximum(H, psi)
                if hydrogen:
                    th_g = coverage(np.einsum("gi,ei->eg", Ng, C[el]) * C_env)
                    fC = 1 - chi * th_g; aT = alpha_T0 * np.maximum(1 - chi_f * th_g, 1e-3)
                else:
                    fC = 1.0
                d_new = solve_damage(H, fC * f_fat(abar, aT) * Gc, d_start)
                change = np.abs(d_new - d).max(); d = d_new
                if change < PF_TOL:
                    break
            passes.append(it + 1); capped += int(change >= PF_TOL)
            u_t, ep_t, al_t, sh_n, psi, g = solve_mech(Kk, u, d, epsp, alpha)
        else:
            u_t, ep_t, al_t, sh_n, psi, g = solve_mech(Kk, u, d, epsp, alpha)
        a_now = g * psi                                               # Carrara: accumulate loading increments
        abar += a_now if alpha_prev is None else np.maximum(a_now - alpha_prev, 0.0)
        alpha_prev = a_now
        u, epsp, alpha = u_t, ep_t, al_t
        sh_sum += sh_n
        if hydrogen:
            C = hydrogen_step(C, sh_n, d, dt)
            if k == n_inc // 2:
                C_pk = C.copy()
    a = crack_tip(d)
    ahead = sym_s[x_s >= a]
    hist.append((N, a, C_pk[ahead].max() if hydrogen else 1.0))
    # ---- adaptive cycle jump ----
    was_jump = just_jumped; just_jumped = False
    unbroken = d_start < 0.95
    dd_max = np.abs(d - d_start)[unbroken].max() if unbroken.any() else 0.0
    if (TAU > 0 or DELTA > 0) and N >= 3 and (a - a_start) < 0.125 * ell and (DELTA > 0 or dd_max < 0.01) and not was_jump:
        dA = abar - abar_start
        dg = np.einsum("gi,ei->eg", Ng, d[el])
        live = (dA > 1e-9 * dA.max()) & (dg < 0.95)
        if live.any():
            if DELTA > 0:                                             # cap the local damage increase at DELTA
                fCa = fC if np.ndim(fC) else np.full_like(abar, fC)
                Gd_now = fCa * f_fat(abar, aT) * Gc
                d_loc = 2 * H / (Gd_now / ell + 2 * H)
                live &= d_loc < 0.9
                d_new = np.minimum(d_loc + DELTA, 0.95)
                f_tgt = np.clip(2 * H * ell * (1 / d_new - 1) / (fCa * Gc), 1e-12, 1.0)
                target = np.where(f_tgt < 1.0, 2 * aT / np.sqrt(f_tgt) - aT, abar)
                target = np.maximum(target, abar + dA)                # at least one cycle
            else:
                base = np.maximum(abar + aT, 2 * aT)
                target = base / np.sqrt(1 - TAU) - aT
            dN = int(np.floor(((target - abar)[live] / dA[live]).min()))
            if DELTA > 0 and dd_max > 0:
                dN = min(dN, int(np.floor(DELTA / dd_max)))     # nonlocal check: measured damage rate
            dN = min(dN, N_max - N)
            if dN >= 2:
                abar += dN * dA; N += dN; jumps += 1; just_jumped = True
                d = solve_damage(H, fC * f_fat(abar, aT) * Gc, d)   # bring d in line with the jumped history
                if hydrogen:
                    C = hydrogen_step(C, sh_sum / n_inc, d, dN / freq)
                hist.append((N, a, hist[-1][2]))
    if len(passes) % 20 == 0:
        np.savez(CKPT_SAVE, u=u, d=d, C=C, epsp=epsp, alpha=alpha, H=H, abar=abar, aT=aT, N=N, a=a, jumps=jumps,
                 alpha_prev=alpha_prev, hist=np.array(hist), passes=np.array(passes))
    if len(hist) % 5 == 0:
        np.savetxt(case + ".csv", np.array(hist), delimiter=",", header="N,a_mm,Cpeak_over_Cenv", comments="")
    if len(hist) % 10 == 0 or N == 1:
        print(f"{case}: N = {N:9d}  a = {a * 1000:7.1f} um  max d = {d.max():.3f}  jumps = {jumps}"
              f"  max abar/aT = {(abar / aT).max():.2f}  max H = {H.max():.3f}", flush=True)
    if a > float(os.environ.get("PF_AMAX", 0.8 * BAND)):
        break
np.savetxt(case + ".csv", np.array(hist), delimiter=",", header="N,a_mm,Cpeak_over_Cenv", comments="")
print("saved", case + ".csv")
print(f"staggered audit: peak solves {len(passes)}, mean passes {np.mean(passes):.1f}, max passes {max(passes)},"
      f" capped {capped}; cycle jumps {jumps}; simulated cycles {len(passes)}; real cycles {N}")
