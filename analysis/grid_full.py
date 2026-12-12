"""Reproduce the refinement study sequentially in a clean working copy.

Run from the root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
Use a POSIX host with a C++17 compiler. No shared library is distributed.
"""

import os
import subprocess
from pathlib import Path

from .grid import run
from .grid_check import compare
from .grid_plot import draw
from .grid_summary import HIST, TRIALS, D, main, save
from .regrow import resume


def build():
    source = Path(__file__).with_name("grid_kernel.cpp")
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            "-std=c++17",
            str(source),
            "-o",
            str(source.with_suffix(".so")),
        ],
        check=True,
    )


if __name__ == "__main__":
    build()
    D.mkdir(exist_ok=True, parents=True)
    save("solver_check", list(compare()))
    for suffix in HIST.values():
        for mode in "AFR":
            run(mode + "_" + suffix)
    run("R_10_48_4_0")
    for suffix in TRIALS.values():
        resume(suffix, ["fixed", "increment", "current"])
    main()
    draw()
