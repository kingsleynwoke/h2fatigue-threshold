"""Small independent equivalence and checkpoint tests of the compiled path."""

import os
import shutil
import subprocess

import numpy as np
import pytest

from analysis.grid import ROOT, BandModel, BoundaryLayerModel, Case
from analysis.grid_state import restore, save


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        pytest.skip("A C++17 compiler is required for the native comparison")
    tmp = tmp_path_factory.mktemp("gridkernel")
    lib = tmp / "grid_kernel.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(ROOT / "analysis/grid_kernel.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    return lib


def small(name):
    case = Case.load(ROOT / f"cases/controls/{name}.json")
    case.mesh.band = 0.08
    case.model_options.update(n_theta=12, n_coarse=10)
    return case


@pytest.mark.parametrize("name", ["virginAir", "virgin0", "virgin1"])
def test_sparse_and_banded_steps(native, name):
    case = small(name)
    slow = BoundaryLayerModel(case)
    fast = BandModel(case, library=native)
    s = slow.initial_state()
    f = fast.initial_state()
    for _ in range(4):
        r1 = slow.cycle(s)
        r2 = fast.cycle(f)
        assert [x["cycle"] for x in r1] == [x["cycle"] for x in r2]
        for k in s.ARRAYS:
            u, v = getattr(s, k), getattr(f, k)
            assert np.linalg.norm(u - v) < 1.0e-6 * max(1.0, np.linalg.norm(u))
    assert fast.worst < 1e-6 and np.any(f.epsp != 0)


def test_restored_branch(native, tmp_path):
    case = small("virgin0")
    m = BandModel(case, library=native)
    s = m.initial_state()
    record = []
    for i in range(3):
        record.extend(m.cycle(s))
    assert m._just_jumped
    path = tmp_path / "state.npz"
    save(path, m, s, record, 3)
    replica = BandModel(case, library=native)
    initial, r, n = restore(path, replica)
    assert n == 3 and record == r and replica._just_jumped
    assert m.cycle(s) == replica.cycle(initial)
    for k in s.ARRAYS:
        np.testing.assert_array_equal(getattr(s, k), getattr(initial, k))
