"""The few FEniCSx calls that differ between versions 0.9, 0.10 and 0.11, in one place.

Colab installs the latest FEniCSx through FEM on Colab, while the paper runs used 0.9, so the
package supports all three; CI tests each of them. Everything else is the same in both versions.
"""
from __future__ import annotations


def model_to_mesh(model, comm, rank=0, gdim=2):
    """Mesh, cell tags and facet tags from a Gmsh model (dolfinx.io.gmshio in 0.9, .gmsh in 0.10)."""
    try:
        from dolfinx.io import gmsh as gmsh_io
    except ImportError:
        from dolfinx.io import gmshio as gmsh_io
    data = gmsh_io.model_to_mesh(model, comm, rank, gdim=gdim)
    return data[0], data[1], data[2]


def interpolation_points(space):
    """Interpolation points of a function space (a method in 0.9, a property in 0.10)."""
    points = space.element.interpolation_points
    return points() if callable(points) else points


class Newton:
    """Newton's method for F(u) = 0: full steps, LU factorisation with MUMPS, and convergence when
    the residual norm is below atol, or below rtol times the norm of the first Newton update (the
    test of dolfinx.nls.petsc.NewtonSolver, used for the paper runs).

    FEniCSx 0.10 and later: PETSc SNES through dolfinx.fem.petsc.NonlinearProblem (the current
    interface; dolfinx.nls.petsc.NewtonSolver is deprecated there). FEniCSx 0.9, which has no such
    class: dolfinx.nls.petsc.NewtonSolver, the solver of that version. Both apply the same method.
    """

    def __init__(self, F, u, bcs, J, rtol, atol, max_it):
        from dolfinx.fem import petsc as fem_petsc

        if hasattr(fem_petsc, "NewtonSolverNonlinearProblem"):
            options = {"snes_type": "newtonls", "snes_linesearch_type": "basic",
                       "snes_rtol": rtol, "snes_atol": atol, "snes_stol": 0.0, "snes_max_it": max_it,
                       "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
            self._problem = fem_petsc.NonlinearProblem(F, u, bcs=bcs, J=J, petsc_options=options,
                                                       petsc_options_prefix=f"h2f_newton_{id(self)}_")
            self._problem.solver.setConvergenceTest(_newton_solver_test, args=(rtol, atol, {}))
            self._u = None
        else:
            from dolfinx.nls.petsc import NewtonSolver
            from petsc4py import PETSc

            self._problem = fem_petsc.NonlinearProblem(F, u, bcs=bcs, J=J)
            solver = NewtonSolver(u.function_space.mesh.comm, self._problem)
            solver.rtol, solver.atol, solver.max_it = rtol, atol, max_it
            solver.convergence_criterion = "residual"
            solver.error_on_nonconvergence = False
            ksp = solver.krylov_solver
            opts = PETSc.Options()
            prefix = ksp.getOptionsPrefix()
            opts[f"{prefix}ksp_type"] = "preonly"
            opts[f"{prefix}pc_type"] = "lu"
            opts[f"{prefix}pc_factor_mat_solver_type"] = "mumps"
            ksp.setFromOptions()
            self._solver, self._u = solver, u

    def solve(self):
        """Solve from the current values of u; return (iterations, converged)."""
        if self._u is not None:
            iterations, converged = self._solver.solve(self._u)
            return int(iterations), bool(converged)
        self._problem.solve()
        snes = self._problem.solver
        return int(snes.getIterationNumber()), snes.getConvergedReason() > 0


def _newton_solver_test(snes, iteration, norms, rtol, atol, first):
    """SNES convergence test equal to that of NewtonSolver: |F| < atol, or |F| / |du_1| < rtol,
    where du_1 is the first Newton update. SNES itself stops at max_it and on NaN."""
    from petsc4py import PETSc

    _, step_norm, f_norm = norms
    reason = PETSc.SNES.ConvergedReason
    if iteration == 1:
        first["du"] = step_norm
    if f_norm < atol:
        return reason.CONVERGED_FNORM_ABS
    if iteration >= 1 and first["du"] > 0 and f_norm / first["du"] < rtol:
        return reason.CONVERGED_FNORM_RELATIVE
    return reason.ITERATING


def collapse(subspace):
    """Collapsed subspace and its index map into the parent space, as a flat integer array
    (0.11 wraps the map in a list)."""
    import numpy as np
    space, index_map = subspace.collapse()
    return space, np.asarray(index_map, dtype=np.int64).reshape(-1)


def geometry_dofmap(msh):
    """Cell-to-node map of the mesh geometry (geometry.dofmap, deprecated in 0.11 for dofmaps[0])."""
    dofmaps = getattr(msh.geometry, "dofmaps", None)
    return dofmaps[0] if dofmaps is not None else msh.geometry.dofmap
