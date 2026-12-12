"""Extract the first resolved cycle of either retained-history CLI run."""

import csv

import numpy as np

from .core import ROOT


def first(name):
    with (ROOT / "runs" / name / "record.csv").open() as f:
        row = next(csv.DictReader(f))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        assert float(row["cycle"]) == int(z["N"]) + 1 and int(row["jumps"]) == int(
            z["jumps"]
        )
        row.update(
            advance_um=1000 * (float(row["crack_length"]) - float(z["a"])),
            capped=int(int(row["staggered_passes"]) >= 200),
        )
    dest = ROOT / "results" / "one_cycle"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        first(name)
