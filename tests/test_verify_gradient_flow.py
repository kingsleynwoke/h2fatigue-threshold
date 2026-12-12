"""The analysis functions of the verification studies, on synthetic run folders (NumPy only)."""
import json

import numpy as np
import pytest

from h2fatigue.records import RunFolder, write_h5
from h2fatigue.verify import gradient_flow as v


def unit_square(n):
    xs = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    coords = np.c_[X.ravel(), Y.ravel()]
    idx = lambda i, j: i * (n + 1) + j  # noqa: E731
    cells = []
    for i in range(n):
        for j in range(n):
            cells += [[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)], [idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]]
    return coords, np.array(cells)


def test_p1_matrices_integrate_exactly():
    coords, cells = unit_square(8)
    M, K = v._p1_matrices(coords, cells)
    one = np.ones(len(coords))
    assert one @ (M @ one) == pytest.approx(1.0)          # area
    x = coords[:, 0]
    assert x @ (M @ x) == pytest.approx(1 / 3)            # integral of x^2
    assert x @ (K @ x) == pytest.approx(1.0)              # integral of |grad x|^2
    assert np.allclose(K @ one, 0.0)


def fake_run(path, n, coords, cells, period=1.0, err=1.0):
    run = RunFolder(path)
    (path / "parameters.json").write_text(json.dumps({"stepping": {"steps_per_cycle_min": n},
                                                      "loading": {"period": period}}))
    write_h5(path / "mesh.h5", {"p1_coords": coords, "p1_cells": cells})
    for k in range(1, 9):
        t = k / 8
        phi = np.sin(np.pi * coords[:, 0]) * t + err / n * coords[:, 1]   # error proportional to dt
        run.write_state(t, {"phi": phi, "c": 1 + 0.5 * phi}, time=t * period)


def test_temporal_convergence_recovers_first_order(tmp_path):
    coords, cells = unit_square(6)
    dirs = []
    for n in (8, 16, 32, 512):
        d = tmp_path / f"n{n}"
        fake_run(d, n, coords, cells)
        dirs.append(d)
    rows = v.temporal_convergence(dirs)
    assert [r["steps_per_cycle"] for r in rows] == [8, 16, 32]
    assert rows[-1]["phi_L2L2_order"] == pytest.approx(1.0, abs=0.1)
    assert rows[-1]["c_L2H1_order"] == pytest.approx(1.0, abs=0.1)


def test_energy_balance_and_rescaling(tmp_path):
    cols = ["time", "cycle", "crack_length", "c_max", "f_min", "energy", "reaction", "load", "newton_iterations", "dt"]
    for name in ("a", "b"):
        run = RunFolder(tmp_path / name, columns=cols)
        cyc = np.linspace(0.05, 2.0, 40)
        U = 0.5 * (1 - np.cos(2 * np.pi * cyc))
        rising = np.sin(2 * np.pi * cyc) > 0
        for c, u, up in zip(cyc, U, rising):
            # elastic energy plus a dissipative (hysteretic) part of the reaction: work > energy change
            run.append({"time": c, "cycle": c, "crack_length": 0.0, "c_max": 1.0, "f_min": 1.0,
                        "energy": 0.5 * u ** 2, "reaction": u + (0.1 if up else -0.1), "load": u,
                        "newton_iterations": 2, "dt": 0.05})
        run.close()
    rows = v.energy_balance(tmp_path / "a")
    assert [r["cycle"] for r in rows] == [1, 2]
    assert all(r["holds"] for r in rows)
    chk = v.rescaling_check(tmp_path / "a", tmp_path / "b")
    assert chk["energy_max_relative_difference"] == 0.0


def _grid(nx, ny, x1=1.0, y0=-0.5, y1=0.5):
    """Linear triangles on a rectangle [0, x1] x [y0, y1]."""
    x, y = np.meshgrid(np.linspace(0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
    coords = np.column_stack([x.ravel(), y.ravel()])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    cells = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    return coords, cells


def _at1_crack(dist, eps):
    """AT1 optimal profile across a crack: damage (1 - dist/(2 eps))^2 within 2 eps."""
    return 1.0 - np.clip(1.0 - dist / (2 * eps), 0.0, None) ** 2


def test_crack_surface_gives_the_length_of_a_straight_crack_and_counts_branches():
    eps = 0.04
    coords, cells = _grid(200, 200)
    x, y = coords[:, 0], coords[:, 1]
    # straight crack through the whole width: total length 1 (ends at the boundaries)
    straight = _at1_crack(np.abs(y), eps)
    assert v.crack_surface(coords, cells, straight, eps) == pytest.approx(1.0, rel=0.03)
    # two parallel cracks: twice the length, although the tip position is the same
    two = np.minimum(_at1_crack(np.abs(y - 0.2), eps), _at1_crack(np.abs(y + 0.2), eps))
    assert v.crack_surface(coords, cells, two, eps) == pytest.approx(2.0, rel=0.03)


def test_spatial_convergence_compares_the_peak_concentration_at_the_same_extension(tmp_path):
    """A finer mesh that has not reached crack_stop yet counts once it has passed the largest
    extension; its peak concentration is taken up to that extension like on the other meshes."""
    cols = ["time", "cycle", "crack_length", "c_max", "f_min", "energy", "reaction", "load", "newton_iterations", "dt"]
    dirs = []
    for dv, end in ((4, 30.0), (8, 30.0), (16, 15.0)):     # dv16 stopped early, after N_1 = 10
        d = tmp_path / f"dv{dv}"
        run = RunFolder(d, columns=cols)
        for c in np.arange(0.0, end + 1e-9, 0.5):
            run.append({"time": c, "cycle": c, "crack_length": 0.1 * c, "c_max": 1.0 + 0.1 * c, "f_min": 1.0,
                        "energy": 0.0, "reaction": 0.0, "load": 0.0, "newton_iterations": 2, "dt": 0.5})
        run.close()
        (d / "parameters.json").write_text(json.dumps({"model_options": {"mesher": "thesis", "thesis_dv": dv}}))
        dirs.append(d)
    rows = v.spatial_convergence(dirs)
    assert [r["N_1"] for r in rows] == pytest.approx([10.0, 10.0, 10.0])
    assert [r["c_max_to_N_1"] for r in rows] == pytest.approx([2.0, 2.0, 2.0])   # not 4.0 for dv4 and dv8
