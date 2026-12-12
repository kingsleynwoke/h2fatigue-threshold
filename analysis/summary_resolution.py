"""Combine the recorded four-step baselines with the new eight- and sixteen-step trials."""

import csv

from .core import ROOT


def read_one(p):
    with p.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one cycle from {p}")
    return rows[0]


def collect():
    results = ROOT / "results"
    cases = ["air10", "satT", "satC", "retain0", "retain1"]
    rows = []
    for name in cases:
        row = {"case": name, "solver_16": "standard"}
        base = read_one(results / "one_cycle" / f"{name}.csv")
        for n in (4, 8, 16):
            if n == 4 and name.startswith("retain"):
                r = base
            elif n == 16 and name == "retain1":
                r = read_one(results / "retry" / "retain1_16.csv")
                assert r["case"] == name and int(r["increments"]) == n
                assert int(r["max_iterations_allowed"]) == 180
                row["solver_16"] = "extended budget"
            else:
                r = read_one(results / "resolution" / f"{name}_{n}.csv")
                assert int(r["increments"]) == n and name == r["case"]
            assert (
                int(r["capped"]) == 0
                and int(r["cycle"]) == 20388
                and int(r["jumps"]) == 188
            )
            if n == 4:
                assert abs(float(r["advance_um"]) - float(base["advance_um"])) < 1e-8
            row[f"advance_{n}_um"] = float(r["advance_um"])
            row[f"passes_{n}"] = int(r["staggered_passes"])
        row["difference_4_16_um"] = abs(row["advance_4_um"] - row["advance_16_um"])
        row["difference_8_16_um"] = abs(row["advance_8_um"] - row["advance_16_um"])
        rows.append(row)
    return rows
