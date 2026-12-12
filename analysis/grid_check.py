"""Cross-check free DOFs, quadrature histories and displacements against sparse LU."""

import csv

import numpy as np

from .grid import BoundaryLayerModel, D, model


def compare():
    for label in ("A_10_48_4_50", "R_5_48_4_50"):
        fast = model(label)
        original = BoundaryLayerModel(fast.case)
        u, v = original.initial_state(), fast.initial_state()
        for k in range(3):
            sparse = original.cycle(u)
            band = fast.cycle(v)
            assert [r["cycle"] for r in sparse] == [r["cycle"] for r in band]
            for name in u.ARRAYS:
                a, b = getattr(u, name), getattr(v, name)
                diff = np.linalg.norm(a - b)
                size = np.linalg.norm(a)
                rel = diff / max(size, 1.0e-14)
                yield {
                    "case": label,
                    "cycle": u.N,
                    "field": name,
                    "absolute": diff,
                    "norm": size,
                    "relative": rel,
                }
                assert rel < 1.0e-6 or diff < 1.0e-10, (name, rel)
            print(label, k + 1, u.N, flush=True)


if __name__ == "__main__":
    data = list(compare())
    with (D / "solver_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
