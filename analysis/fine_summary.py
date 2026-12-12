"""Audit mechanical traces and calculate differences for the two retained histories."""

import csv
from math import isclose, isfinite

from .core import ROOT
from .summary_resolution import read_one


def collect():
    root = ROOT / "results"
    output = []
    for case in ("retain0", "retain1"):
        previous = None
        for n in (8, 16, 32, 64):
            retry = case == "retain1" and n == 16
            source = root / ("fine" if n >= 32 else "retry" if retry else "resolution")
            r = read_one(source / f"{case}_{n}.csv")
            assert r["case"] == case and int(r["increments"]) == n
            assert int(r["cycle"]) == 20388 and int(r["jumps"]) == 188
            assert int(r["capped"]) == 0
            passes = int(r["staggered_passes"])
            x = float(r["advance_um"])
            h = float(r["integrated_history_increment"])
            assert isfinite(x) and isfinite(h) and h > 0
            item = {
                "case": case,
                "steps": n,
                "advance_um": x,
                "history_N": h,
                "passes": passes,
                "absolute_change_um": "",
                "abs_relative_change_pct": "",
                "solves": "",
                "extended": "",
                "maximum_iterations": "",
                "worst_scaled_residual": "",
            }
            if previous is not None:
                item["absolute_change_um"] = abs(x - previous[0])
                item["abs_relative_change_pct"] = 100 * abs(h - previous[1]) / h
            previous = (x, h)
            if retry or n >= 32:
                trace = source / (
                    "mechanics.csv" if retry else f"{case}_{n}_mechanics.csv"
                )
                with trace.open() as f:
                    calls = list(csv.DictReader(f))
                assert len(calls) == n + passes
                assert [int(r["call"]) for r in calls] == list(range(1, n + passes + 1))
                peak = max(float(r["K_MPa_sqrt_mm"]) for r in calls)
                assert isclose(peak, 20 * 1000**0.5)
                assert (
                    sum(isclose(float(r["K_MPa_sqrt_mm"]), peak) for r in calls)
                    == passes + 1
                )
                for c in calls:
                    scale = max(float(c["initial_norm"]), 1.0)
                    assert 0 <= float(c["final_norm"]) <= 1e-6 * scale
                    assert isclose(
                        float(c["scaled_final_norm"]), float(c["final_norm"]) / scale
                    )
                    if int(c["iterations"]) > 60:
                        assert float(c["norm_after_60"]) > 1e-6 * scale
                item.update(
                    solves=len(calls),
                    extended=sum(int(c["iterations"]) > 60 for c in calls),
                    maximum_iterations=max(int(c["iterations"]) for c in calls),
                    worst_scaled_residual=max(
                        float(c["scaled_final_norm"]) for c in calls
                    ),
                )
            output.append(item)
    return output


if __name__ == "__main__":
    rows = collect()
    with (ROOT / "results/fine/summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
