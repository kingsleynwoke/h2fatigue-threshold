"""
v4: final model for the thesis paper (all fixes of the self-review).

Fields: u (P1 vector), phi (P1; 1 intact, 0 broken), c (P1), mu_phi (P1), mu_c (P1), P (DG0, 3 components).
Energy W = W_el + W_frac + W_H + W_p:
  W_el   = (delta + phi^2) psi+(eps_e) + psi-(eps_e), Amor split, stiffness E(c) = E0 [1 + alphaE (c - c0)/c0]
  eps_e  = eps(u) - (beta/3)(c - c0) I - P
  W_frac = f(abar) Gc(c) (3/8) [(1 - phi)/eps + eps |grad phi|^2]                       (AT1: elastic threshold)
           Gc(c) = g0 (1 - chi theta), theta = c/(c + K_theta)  (coverage law, Martinez-Paneda et al. 2018)
           f(abar) = 1 if abar <= aT, (2 aT/(abar + aT))^2 otherwise                   (Carrara et al. 2020 fatigue)
           abar = accumulated increase of alpha = (delta + phi^2) psi+ during loading; aT = aT0 (1 - chi_f theta)
  W_H    = k1 [c ln c + (cs - c) ln(cs - c)] + k2 |grad c|^2
  W_p    = Hk/2 P:P
Evolution: equilibrium; dphi/dt = -m(c) <mu_phi>+ (m = m0 + m1 <c - c0>+); dc/dt = div(D c grad mu_c);
           dP/dt = -(1/eta) <|devM| - sqrt(2/3) sy(c)> devM/|devM|, M = dW/dP, sy(c) = sy0 max(1 - kappa <c - c0>+/c0, 0.5)
Loading: u = (0, +-U(t)) on top/bottom; cyclic between R Umax and Umax, or a monotonic ramp (--ramp).
Restartable: checkpoint every --ckpt seconds and on SIGTERM; a rerun with the same --tag resumes.
"""
import argparse, time, csv, os, signal
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl, basix.ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver

p = argparse.ArgumentParser()
A = p.add_argument
A("--tag", required=True)
A("--N", type=int, default=100); A("--Tcyc", type=float, default=3e-4); A("--nsub", type=int, default=20)
A("--Umax", type=float, default=0.3); A("--R", type=float, default=0.1); A("--ramp", action="store_true")
A("--hold", action="store_true")                     # follow the first half cycle, then hold U = Umax
A("--E0", type=float, default=1.0); A("--nu", type=float, default=0.3); A("--alphaE", type=float, default=0.0)
A("--g0", type=float, default=0.1); A("--eps", type=float, default=0.04); A("--delta", type=float, default=1e-4)
A("--toughness", choices=["coverage", "const"], default="coverage"); A("--chi", type=float, default=0.89)
A("--theta0", type=float, default=0.17)                    # coverage at c0 (sets K_theta)
A("--fatigue", type=int, default=1); A("--aT0", type=float, default=None); A("--chi_f", type=float, default=0.0)
A("--m0", type=float, default=20000.0); A("--m1", type=float, default=0.0); A("--heal", action="store_true")
A("--c0", type=float, default=1.0); A("--cs", type=float, default=20.0); A("--beta", type=float, default=0.02)
A("--k1", type=float, default=0.01); A("--k2", type=float, default=2e-5); A("--D", type=float, default=500.0)
A("--plastic", type=int, default=1); A("--sy0", type=float, default=0.3); A("--Hk", type=float, default=0.1)
A("--eta", type=float, default=1e-6); A("--kappa", type=float, default=0.0)
A("--hx", type=float, default=0.02); A("--ny", type=int, default=40); A("--qdeg", type=int, default=2)
A("--phibound", type=int, default=0)                 # 1: damage stops where phi <= 0 (keeps phi >= 0)
A("--pvariation", choices=["all", "uc"], default="all")  # added after publication: "uc" removes dF/dP from
                                                     # the P equation (the corrected form of the package)
A("--every", type=int, default=200); A("--ckpt", type=float, default=300.0)
a = p.parse_args()
aT0 = a.aT0 if a.aT0 is not None else a.g0 / (12 * a.eps)
comm = MPI.COMM_WORLD
L, H, notch_h, notch_a = 4.0, 1.0, 0.1, 0.2
T_total = a.N * a.Tcyc

# ---------------- mesh ----------------
nx = int(round(L / a.hx))
msh0 = mesh.create_rectangle(comm, [np.array([0.0, -H]), np.array([L, H])], [nx, a.ny],
                             cell_type=mesh.CellType.triangle, diagonal=mesh.DiagonalType.left_right)
x = msh0.geometry.x; s = x[:, 1] / H; x[:, 1] = H * s * (0.3 + 0.7 * s ** 2)
tdim = msh0.topology.dim
mid = mesh.compute_midpoints(msh0, tdim, np.arange(msh0.topology.index_map(tdim).size_local, dtype=np.int32))
keep = np.where(~((np.abs(mid[:, 1]) < notch_h * (1 - mid[:, 0] / notch_a)) & (mid[:, 0] < notch_a)))[0].astype(np.int32)
msh = mesh.create_submesh(msh0, tdim, keep)[0]

# ---------------- spaces ----------------
P1 = basix.ufl.element("Lagrange", msh.basix_cell(), 1)
P1v = basix.ufl.element("Lagrange", msh.basix_cell(), 1, shape=(2,))
DG0 = basix.ufl.element("DG", msh.basix_cell(), 0)
W = fem.functionspace(msh, basix.ufl.mixed_element([P1v, P1, P1, P1, P1, DG0, DG0, DG0]))
w, w_old = fem.Function(W), fem.Function(W)
u, phi, c, mphi, mc, pxx, pyy, pxy = ufl.split(w)
_, phi_o, c_o, _, _, pxx_o, pyy_o, pxy_o = ufl.split(w_old)
_, vphi, vc, xphi, xc, qxx, qyy, qxy = ufl.TestFunctions(W)
Q0 = fem.functionspace(msh, DG0)
fdeg, abar, aprev = fem.Function(Q0), fem.Function(Q0), fem.Function(Q0)
fdeg.x.array[:] = 1.0
for target in (w, w_old):
    target.sub(1).interpolate(lambda X: 1.0 - np.exp(-((X[0] - notch_a) ** 2 + X[1] ** 2) / a.eps))
    target.sub(2).interpolate(lambda X: np.full(X.shape[1], a.c0))
    target.x.scatter_forward()

# ---------------- energy ----------------
dxq = ufl.dx(metadata={"quadrature_degree": a.qdeg})
dt_c = fem.Constant(msh, 1.0)
Ec = a.E0 * (1 + a.alphaE * (c - a.c0) / a.c0)
lam = Ec * a.nu / ((1 + a.nu) * (1 - 2 * a.nu)); mu_s = Ec / (2 * (1 + a.nu)); K = lam + 2 * mu_s / 3
e2 = ufl.sym(ufl.grad(u)); hH = a.beta / 3 * (c - a.c0)
Pt = ufl.variable(ufl.as_matrix([[pxx, pxy, 0], [pxy, pyy, 0], [0, 0, -pxx - pyy]]))
ee = ufl.as_matrix([[e2[0, 0] - hH, e2[0, 1], 0], [e2[1, 0], e2[1, 1] - hH, 0], [0, 0, -hH]]) - Pt
tr = ufl.tr(ee); dev = ee - tr / 3 * ufl.Identity(3)
sm = 2e-3
sabs = lambda z: ufl.sqrt(z ** 2 + sm ** 2)
pos = lambda z: (z + sabs(z)) / 2; neg = lambda z: (z - sabs(z)) / 2
psi_p = K / 2 * pos(tr) ** 2 + mu_s * ufl.inner(dev, dev)
psi_n = K / 2 * neg(tr) ** 2
Kth = a.c0 * (1 - a.theta0) / a.theta0
theta = c / (c + Kth)
Gc = a.g0 * (1 - a.chi * theta) if a.toughness == "coverage" else a.g0
W_el = (a.delta + phi ** 2) * psi_p + psi_n
W_frac = fdeg * Gc * 3.0 / 8.0 * ((1 - phi) / a.eps + a.eps * ufl.inner(ufl.grad(phi), ufl.grad(phi)))
cl = ufl.max_value(c, 1e-8); csl = ufl.max_value(a.cs - c, 1e-8)
W_H = a.k1 * (c * ufl.ln(cl) + (a.cs - c) * ufl.ln(csl)) + a.k2 * ufl.inner(ufl.grad(c), ufl.grad(c))
W_p = 0.5 * a.Hk * ufl.inner(Pt, Pt)
Fint = (W_el + W_frac + W_H + W_p) * dxq
M = ufl.diff(W_el + W_p, Pt)
devM = M - ufl.tr(M) / 3 * ufl.Identity(3)
nM = ufl.sqrt(ufl.inner(devM, devM) + 1e-12)
sy = a.sy0 * ufl.max_value(1 - a.kappa * ufl.max_value(c - a.c0, 0.0) / a.c0, 0.5)
ov = nM - np.sqrt(2.0 / 3.0) * sy
rate = (ov + ufl.sqrt(ov ** 2 + sm ** 2)) / 2 / (a.eta * nM)
alpha_expr = (a.delta + phi ** 2) * psi_p                     # fatigue history driver

du = ufl.TrialFunction(W)
dFdw = ufl.derivative(Fint, w, ufl.TestFunction(W))
if a.pvariation == "uc":
    dFdw = dFdw - ufl.inner(M, ufl.as_matrix([[qxx, qxy, 0], [qxy, qyy, 0], [0, 0, -qxx - qyy]])) * dxq
Xs = ufl.SpatialCoordinate(msh)
mob = (a.m0 + a.m1 * ufl.max_value(c_o - a.c0, 0.0)) * ufl.conditional(ufl.lt(abs(Xs[1]), 0.9), 1.0, 0.0)
drive = mphi if a.heal else ufl.max_value(mphi, 0.0)
if a.phibound:
    drive = drive * ufl.conditional(ufl.gt(phi_o, 0.0), 1.0, 0.0)
Rres = (dFdw - (mphi * vphi + mc * vc) * dxq
        + ((phi - phi_o) / dt_c * xphi + mob * drive * xphi) * dxq
        + ((c - c_o) / dt_c * xc + a.D * c_o * ufl.inner(ufl.grad(mc), ufl.grad(xc))) * dxq)
if a.plastic:
    Rres = Rres + (((pxx - pxx_o) / dt_c + rate * devM[0, 0]) * qxx + ((pyy - pyy_o) / dt_c + rate * devM[1, 1]) * qyy
                   + ((pxy - pxy_o) / dt_c + rate * devM[0, 1]) * qxy) * dxq
else:
    Rres = Rres + (pxx * qxx + pyy * qyy + pxy * qxy) * dxq
J = ufl.derivative(Rres, w, du)

# ---------------- loading ----------------
def U_of(t):
    if a.ramp:
        return a.Umax * t / T_total
    if a.hold and t >= a.Tcyc / 2:                          # hold at the first peak
        return a.Umax
    return a.Umax * ((1 + a.R) / 2 - (1 - a.R) / 2 * np.cos(2 * np.pi * t / a.Tcyc))
fdim = tdim - 1
V0, _ = W.sub(0).collapse()
top = mesh.locate_entities_boundary(msh, fdim, lambda X: np.isclose(X[1], H))
bot = mesh.locate_entities_boundary(msh, fdim, lambda X: np.isclose(X[1], -H))
g_top, g_bot = fem.Function(V0), fem.Function(V0)
bcs = [fem.dirichletbc(g_top, fem.locate_dofs_topological((W.sub(0), V0), fdim, top), W.sub(0)),
       fem.dirichletbc(g_bot, fem.locate_dofs_topological((W.sub(0), V0), fdim, bot), W.sub(0))]
def set_load(t):
    U = U_of(t)
    g_top.interpolate(lambda X: np.vstack((0 * X[0], np.full(X.shape[1], U))))
    g_bot.interpolate(lambda X: np.vstack((0 * X[0], np.full(X.shape[1], -U))))

problem = NonlinearProblem(Rres, w, bcs=bcs, J=J)
def make_solver():
    sol = NewtonSolver(comm, problem)
    sol.rtol, sol.atol, sol.max_it = 1e-6, 1e-10, 25
    sol.convergence_criterion = "residual"; sol.error_on_nonconvergence = False
    ksp = sol.krylov_solver; opts = PETSc.Options(); pre = ksp.getOptionsPrefix()
    opts[f"{pre}ksp_type"] = "preonly"; opts[f"{pre}pc_type"] = "lu"; opts[f"{pre}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()
    return sol
solver = make_solver()

E_form = fem.form(Fint)
lift = fem.Function(W); lift.sub(0).interpolate(lambda X: np.vstack((0 * X[0], X[1])))
React_form = fem.form(ufl.derivative(Fint, w, lift))
alpha_ex = fem.Expression(alpha_expr, Q0.element.interpolation_points())
theta_ex = fem.Expression(theta, Q0.element.interpolation_points())
Vphi, map_phi = W.sub(1).collapse(); xd = Vphi.tabulate_dof_coordinates()
band = np.where(np.abs(xd[:, 1]) < 0.5)[0]
_, map_c = W.sub(2).collapse()
anow, thq = fem.Function(Q0), fem.Function(Q0)

def crack_len():
    bro = band[w.x.array[map_phi][band] < 0.5]
    return max(0.0, xd[bro, 0].max() - notch_a) if len(bro) else 0.0

def update_fatigue():
    anow.interpolate(alpha_ex)
    abar.x.array[:] += np.maximum(anow.x.array - aprev.x.array, 0.0)     # loading increments only
    aprev.x.array[:] = anow.x.array
    if a.fatigue:
        thq.interpolate(theta_ex)
        aT = aT0 * np.maximum(1 - a.chi_f * thq.x.array, 1e-3)
        ab = abar.x.array
        fdeg.x.array[:] = np.where(ab <= aT, 1.0, (2 * aT / (ab + aT)) ** 2)

# ---------------- restart ----------------
ck = a.tag + "_ckpt.npz"
dt_max = a.Tcyc / a.nsub
t, n, dt, snaps, rows = 0.0, 0, dt_max / 4, set(), []
if os.path.exists(a.tag + "_final.npz"):
    print(f"{a.tag}: already finished", flush=True); raise SystemExit
if os.path.exists(ck):
    z = np.load(ck)
    w.x.array[:] = z["w"]; w_old.x.array[:] = z["w"]; abar.x.array[:] = z["abar"]; aprev.x.array[:] = z["aprev"]
    fdeg.x.array[:] = z["fdeg"]; t, n, dt = float(z["t"]), int(z["n"]), float(z["dt"]); snaps = set(z["snaps"].tolist())
    rows = [tuple(r) for r in z["rows"]]
    print(f"{a.tag}: resumed at t = {t:.4e} (cycle {t / a.Tcyc:.2f})", flush=True)
HEAD = ["t", "cycle", "crack_length", "c_max", "f_min", "energy", "reaction", "U", "newton_its", "dt"]
fh = open(a.tag + ".csv", "w", newline=""); wr = csv.writer(fh)      # rewritten from the history kept in the checkpoint
wr.writerow(HEAD); wr.writerows(rows)

def save_ckpt():
    fh.flush()
    tmp = a.tag + "_ckpt_tmp.npz"
    np.savez(tmp, w=w.x.array, abar=abar.x.array, aprev=aprev.x.array, fdeg=fdeg.x.array, t=t, n=n, dt=dt,
             snaps=np.array(sorted(snaps), dtype=int), rows=np.array(rows, dtype=float).reshape(-1, len(HEAD)))
    os.replace(tmp, ck)

stop = {"flag": False}
signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
t0 = last_ck = time.time()
snap_every = max(1, a.N // 10)
while t < T_total - 1e-14:
    dt = min(dt, T_total - t)
    dt_c.value = dt
    set_load(t + dt)
    try:
        it, conv = solver.solve(w)
    except RuntimeError:
        it, conv = -1, False
        solver = make_solver()
    cc = w.x.array[map_c]
    if (not conv) or it == 0 or (not np.isfinite(w.x.array).all()) or cc.min() <= 0 or cc.max() >= a.cs:
        w.x.array[:] = w_old.x.array; w.x.scatter_forward(); dt *= 0.5
        if (not np.isfinite(cc).all()) or it <= 0:
            solver = make_solver()
        if dt < 1e-11:
            print(f"{a.tag}: time step collapsed at t = {t:.4e}", flush=True); break
        continue
    t += dt; n += 1
    w_old.x.array[:] = w.x.array
    update_fatigue()
    E = fem.assemble_scalar(E_form); Rf = fem.assemble_scalar(React_form)
    acr = crack_len()
    row = (t, t / a.Tcyc, acr, cc.max(), fdeg.x.array.min(), E, Rf, U_of(t), it, dt)
    rows.append(row); wr.writerow(row)
    k = int(t / a.Tcyc + 1e-9)
    if k % snap_every == 0 and k not in snaps:
        snaps.add(k)
        np.savez(f"{a.tag}_cyc{k:04d}.npz", x=xd, phi=w.x.array[map_phi], c=w.x.array[map_c])
    if n % a.every == 0:
        print(f"{a.tag}: step {n} cycle {t / a.Tcyc:7.2f} a={acr:.3f} cmax={cc.max():.2f} fmin={fdeg.x.array.min():.3f} "
              f"its={it} dt={dt:.2e} wall {time.time() - t0:.0f}s", flush=True)
    dt = min(dt * 1.2, dt_max) if it <= 3 else (dt * 0.8 if it > 5 else dt)
    if time.time() - last_ck > a.ckpt:
        save_ckpt(); last_ck = time.time()
    if stop["flag"]:
        save_ckpt(); print(f"{a.tag}: stopped on request at cycle {t / a.Tcyc:.2f}", flush=True); fh.close(); raise SystemExit
    if acr > L - notch_a - 0.3:
        print(f"{a.tag}: crack reached the far end", flush=True); break
fh.close()
np.savez(f"{a.tag}_final.npz", x=xd, phi=w.x.array[map_phi], c=w.x.array[map_c], t=t,
         rows=np.array(rows, dtype=float).reshape(-1, len(HEAD)))
if os.path.exists(ck): os.remove(ck)
print(f"{a.tag}: done, {n} steps, {time.time() - t0:.0f} s", flush=True)
