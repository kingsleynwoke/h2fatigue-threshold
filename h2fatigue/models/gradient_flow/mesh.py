"""Meshes of the notched specimen (geometry in h2fatigue.models.specimen).

Meshers, chosen with model_options["mesher"] (see build at the end of this file):

* "thesis" (default): the thesis code create_mesh(dv) in FEniCSx. Used for the campaign runs
  and, with dv = 4, 8, 16, for the mesh convergence study.
* "band": the same refinement method with the element size set to h_over_ell x eps.
* "gmsh": unstructured triangles with a Gmsh size field around the crack path.
* "structured": the graded structured mesh of the paper's FEniCSx script (he_gf_v4.py), with
  the notch cells removed. Kept so that the paper's gradient-flow runs can be reproduced.
"""
from __future__ import annotations

import numpy as np
from mpi4py import MPI

from ..specimen import H, L, NOTCH_DEPTH, NOTCH_HALF_WIDTH  # noqa: F401  (re-exported)


def element_size(msh):
    """Size of each triangle as sqrt(2 x area): the leg of a right isosceles triangle of the
    same area, so that a structured mesh with spacing h gives exactly h."""
    x = msh.geometry.x[:, :2]
    from .compat import geometry_dofmap
    cells = geometry_dofmap(msh)
    a, b, c = x[cells[:, 0]], x[cells[:, 1]], x[cells[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    return np.sqrt(2.0 * area)


def gmsh_mesh(h_fine, band=0.5, h_coarse=0.1, comm=MPI.COMM_WORLD):
    """Unstructured mesh with element size h_fine in |y| < band (and a smooth transition)."""
    import gmsh
    from .compat import model_to_mesh

    started_here = not gmsh.isInitialized()
    if started_here:
        gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("notched_specimen")
    if comm.rank == 0:
        occ = gmsh.model.occ
        rect = occ.addRectangle(0.0, -H, 0.0, L, 2 * H)
        p = [occ.addPoint(0.0, -NOTCH_HALF_WIDTH, 0.0), occ.addPoint(NOTCH_DEPTH, 0.0, 0.0),
             occ.addPoint(0.0, NOTCH_HALF_WIDTH, 0.0)]
        lines = [occ.addLine(p[0], p[1]), occ.addLine(p[1], p[2]), occ.addLine(p[2], p[0])]
        notch = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        occ.cut([(2, rect)], [(2, notch)])
        occ.synchronize()
        surf = gmsh.model.getEntities(2)
        gmsh.model.addPhysicalGroup(2, [s[1] for s in surf], 1, "specimen")
        top, bottom = [], []
        for dim, tag in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(dim, tag)
            if abs(y0 - H) < 1e-9 and abs(y1 - H) < 1e-9:
                top.append(tag)
            elif abs(y0 + H) < 1e-9 and abs(y1 + H) < 1e-9:
                bottom.append(tag)
        gmsh.model.addPhysicalGroup(1, top, 1, "top")
        gmsh.model.addPhysicalGroup(1, bottom, 2, "bottom")
        # size field: fine in the band around the crack path, smooth growth outside
        box = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box, "VIn", h_fine)
        gmsh.model.mesh.field.setNumber(box, "VOut", h_coarse)
        gmsh.model.mesh.field.setNumber(box, "XMin", NOTCH_DEPTH - band)
        gmsh.model.mesh.field.setNumber(box, "XMax", L)
        gmsh.model.mesh.field.setNumber(box, "YMin", -band)
        gmsh.model.mesh.field.setNumber(box, "YMax", band)
        gmsh.model.mesh.field.setNumber(box, "Thickness", 4 * band)
        gmsh.model.mesh.field.setAsBackgroundMesh(box)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)          # Frontal-Delaunay
        gmsh.model.mesh.generate(2)
    msh, cell_tags, facet_tags = model_to_mesh(gmsh.model, comm, 0, gdim=2)
    gmsh.model.remove()
    if started_here:
        gmsh.finalize()
    return msh, facet_tags


def thesis_mesh(dv=8, scal=1.0, passes=5, comm=MPI.COMM_WORLD):
    """The mesh of the thesis code (create_mesh), in FEniCSx.

    Same steps as the FEniCS version with mshr and its FEniCSx translation: the seven-point
    polygon of the notched specimen meshed with element size 2H/dv, then `passes` refinements of
    every cell whose midpoint lies in |y| < scal, halving scal after each pass (1, 0.5, 0.25, ...).
    Each pass halves the element size near the crack line. Unlike the other meshers, the element
    size does not follow epsilon; check_resolution reports whether it is fine enough.
    """
    import gmsh
    from dolfinx import mesh as dmesh
    from .compat import model_to_mesh

    started_here = not gmsh.isInitialized()
    if started_here:
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("thesis_specimen")
    if comm.rank == 0:
        geo = gmsh.model.geo
        corners = [(0, -NOTCH_HALF_WIDTH), (0, -H), (L, -H), (L, H), (0, H), (0, NOTCH_HALF_WIDTH), (NOTCH_DEPTH, 0)]
        pts = [geo.addPoint(x, y, 0, 2 * H / dv) for x, y in corners]
        lines = [geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        surface = geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [surface], 1)
        gmsh.model.mesh.generate(2)
    msh = model_to_mesh(gmsh.model, comm, 0, gdim=2)[0]
    gmsh.model.remove()
    if started_here:
        gmsh.finalize()
    tdim = msh.topology.dim
    for _ in range(passes):
        cells = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
        mid = dmesh.compute_midpoints(msh, tdim, cells)
        msh.topology.create_entities(1)
        msh.topology.create_connectivity(tdim, 1)
        edges = dmesh.compute_incident_entities(msh.topology, cells[np.abs(mid[:, 1]) < scal], tdim, 1)
        msh = dmesh.refine(msh, edges)[0]
        scal *= 0.5
    return msh, None


def check_resolution(msh, eps, ratio=0.5, half_width_factor=2.0):
    """Largest element size in the damage zone (|y| < 2 eps ahead of the notch) and whether it
    is at most ratio x eps. The AT1 damage profile reaches 2 eps on each side of the crack."""
    from dolfinx import mesh as dmesh

    tdim = msh.topology.dim
    cells = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
    mid = dmesh.compute_midpoints(msh, tdim, cells)
    zone = (np.abs(mid[:, 1]) < half_width_factor * eps) & (mid[:, 0] > NOTCH_DEPTH)
    local = float(element_size(msh)[zone].max()) if zone.any() else 0.0
    h_max = msh.comm.allreduce(local, op=MPI.MAX)
    return h_max, h_max <= ratio * eps * (1 + 1e-9)


def band_refined_mesh(h_fine, h_coarse=0.25, band=0.25, min_band=0.12, comm=MPI.COMM_WORLD, max_passes=8):
    """The thesis mesh method in FEniCSx: a coarse mesh, then local refinement in shrinking bands.

    Gmsh draws the specimen with the V-notch at element size h_coarse (mshr, used in the thesis,
    no longer exists). FEniCSx then refines every cell whose midpoint lies in |y| < band and
    halves the band after each pass, as in the thesis (0.25, 0.125, ...), but never below
    `min_band`, so that the whole damage zone (a few epsilon wide) gets the finest elements.
    Passes stop when every element within |y| < min_band ahead of the notch has a size
    (see element_size) of at most h_fine.
    """
    from dolfinx import mesh as dmesh

    msh, _ = gmsh_mesh(h_fine=h_coarse, band=band, h_coarse=h_coarse, comm=comm)
    tdim = msh.topology.dim
    scal = band
    for _ in range(max_passes):
        ncells = msh.topology.index_map(tdim).size_local
        all_cells = np.arange(ncells, dtype=np.int32)
        mid = dmesh.compute_midpoints(msh, tdim, all_cells)
        core = (np.abs(mid[:, 1]) < min_band) & (mid[:, 0] > NOTCH_DEPTH)
        size = element_size(msh)
        if size[core].max() <= h_fine * (1 + 1e-9):
            break
        # refine cells in the band that are still larger than the target
        cells = np.flatnonzero((np.abs(mid[:, 1]) < scal) & (size > h_fine)).astype(np.int32)
        msh.topology.create_connectivity(tdim, 1)
        edges = dmesh.compute_incident_entities(msh.topology, cells, tdim, 1)
        msh = dmesh.refine(msh, edges)[0]
        scal = max(scal / 2, min_band)
    return msh, None


def structured_mesh(hx=0.02, ny=40, comm=MPI.COMM_WORLD):
    """The graded structured mesh of he_gf_v4.py (paper runs), notch cells removed."""
    from dolfinx import mesh

    nx = int(round(L / hx))
    msh0 = mesh.create_rectangle(comm, [np.array([0.0, -H]), np.array([L, H])], [nx, ny],
                                 cell_type=mesh.CellType.triangle, diagonal=mesh.DiagonalType.left_right)
    x = msh0.geometry.x
    s = x[:, 1] / H
    x[:, 1] = H * s * (0.3 + 0.7 * s ** 2)
    tdim = msh0.topology.dim
    mid = mesh.compute_midpoints(msh0, tdim, np.arange(msh0.topology.index_map(tdim).size_local, dtype=np.int32))
    keep = np.where(~((np.abs(mid[:, 1]) < NOTCH_HALF_WIDTH * (1 - mid[:, 0] / NOTCH_DEPTH))
                      & (mid[:, 0] < NOTCH_DEPTH)))[0].astype(np.int32)
    return mesh.create_submesh(msh0, tdim, keep)[0], None


def build(name, eps, h_over_ell, band, options, comm=MPI.COMM_WORLD):
    """Build the mesh named in the case. Each entry maps a mesher name to how it is called."""
    builders = {
        "thesis": lambda: thesis_mesh(options.get("thesis_dv", 8), options.get("thesis_scal", 1.0),
                                      options.get("thesis_passes", 5), comm=comm),
        "band": lambda: band_refined_mesh(eps * h_over_ell, min_band=3 * eps, comm=comm),
        "gmsh": lambda: gmsh_mesh(eps * h_over_ell, band=max(band, 3 * eps), comm=comm),
        "structured": lambda: structured_mesh(options.get("structured_hx", 0.02),
                                              options.get("structured_ny", 40), comm=comm),
    }
    if name not in builders:
        raise ValueError(f"unknown mesher '{name}'; choose one of {sorted(builders)}")
    return builders[name]()
