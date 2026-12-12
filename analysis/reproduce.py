"""Recompute all passage times and field diagnostics. Run from repository root."""

import csv

import numpy as np

from h2fatigue.hydrogen import coverage

from .core import ROOT, Q, first_passage, frozen, mean_passage

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def traces():
    for path in [
        ROOT / "data/air10_ref.csv",
        *sorted((ROOT / "data/x65_rerun").glob("*.csv")),
    ]:
        if path.stem == "summary":
            continue
        r = np.genfromtxt(path, delimiter=",", names=True)
        if path.stem == "air10_ref":
            n, a = r["N"], r["a_mm"]
        else:
            n, a = r["cycle"], r["crack_length"]
        assert np.all(np.diff(n) > 0)
        yield path.stem, (n.astype(int), a)


def extract():
    data = dict(traces())
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        prefix = z["hist"]
        tip = float(z["a"])
        t0 = int(z["N"])
    n, a = data["air10_ref"]
    k = len(prefix)
    assert np.array_equal(n[:k], prefix[:, 0])
    assert np.allclose(a[:k], prefix[:, 1], rtol=0, atol=1e-14)
    assert np.array_equal(n[k:], data["air10"][0][: len(n) - k])
    mismatch = np.max(abs(a[k:] - data["air10"][1][: len(n) - k]))
    print(
        "Air prefix, overlapping suffix, max difference (mm):", k, len(n) - k, mismatch
    )
    events = []
    passages = []
    sensitivity = []
    for name, (n, a) in data.items():
        start = 0 if n[0] == 1 else t0
        n = np.r_[start, n] - start
        a = np.r_[0 if start == 0 else tip, a]
        data[name] = (n, a)
        ix = np.flatnonzero(np.diff(a) > 0.005) + 1
        for tol in [0.0025, 0.005, 0.01]:
            j = np.flatnonzero(np.diff(a) > tol) + 1
            assert np.array_equal(j, ix)
            assert np.all(n[j] - n[j - 1] == 1)
        for i, j in enumerate(ix):
            events.append(
                {
                    "case": name,
                    "event": i + 1,
                    "cycle": n[j],
                    "interval": n[j] - (n[ix[i - 1]] if i else 0),
                    "before": a[j - 1],
                    "after": a[j],
                }
            )
        for target in range(10, 451):
            passages.append(
                {
                    "case": name,
                    "um": target,
                    "elapsed": first_passage(n, a, target / 1000),
                }
            )
    write("events.csv", events)
    write("passages.csv", passages)
    for air, h in [
        ("air10", "satT"),
        ("air10", "satC"),
        ("air15", "satC15"),
        ("air10", "e40"),
        ("air10", "e45"),
        ("air10_ref", "scrC_h2"),
    ]:
        for u in range(10, 451):
            na = first_passage(*data[air], u / 1000)
            nh = first_passage(*data[h], u / 1000)
            if np.isfinite(na + nh) and nh > 0:
                sensitivity.append(
                    {
                        "air": air,
                        "case": h,
                        "um": u,
                        "air_cycles": na,
                        "h_cycles": nh,
                        "ratio": na / nh,
                    }
                )
    write("ratios.csv", sensitivity)
    return data, sensitivity


def main():
    data, sensitivity = extract()
    windows = []
    for air, h in [
        ("air10", "satT"),
        ("air10", "satC"),
        ("air15", "satC15"),
        ("air10", "e40"),
        ("air10", "e45"),
        ("air10_ref", "scrC_h2"),
        ("air10_ref", "scrC_h4"),
    ]:
        for l, u in [(50, 250), (100, 250), (100, 450), (150, 400), (200, 450)]:
            if min(data[air][1].max(), data[h][1].max()) < u / 1000:
                continue
            av, bv = [mean_passage(*data[k], l / 1000, u / 1000) for k in (air, h)]
            windows.append(
                {
                    "air": air,
                    "case": h,
                    "left": l,
                    "right": u,
                    "air_mean": av,
                    "h_mean": bv,
                    "ratio": av / bv,
                }
            )
    write("windows.csv", windows)
    rows, shares, *_ = frozen()
    from .bound import check_bound

    write("bound.csv", check_bound())
    write("frozen.csv", rows)
    write(
        "weights.csv",
        [{"unmatched": shares[0], "intermediate": shares[1], "large": shares[2]}],
    )
    print("Three energy shares:", np.round(shares, 9))
    for key in ("satT", "satC", "satC15", "e40", "e45", "scrC_h2"):
        rr = [v for v in sensitivity if v["case"] == key and v["um"] >= 100]
        print(
            key,
            [(r["um"], round(r["ratio"], 4)) for r in rr if r["um"] % 50 == 0],
            "range",
            min(r["ratio"] for r in rr),
            max(r["ratio"] for r in rr),
        )
    for key in ["satT", "satC"]:
        r = [v["ratio"] for v in sensitivity if v["case"] == key and v["um"] >= 100]
        z = int(key == "satC")
        ref = Q ** (-z - 0.5)
        print(key, "within 5%:", sum(abs(np.array(r) / ref - 1) <= 0.05), "of", len(r))
    bind = []
    for e in [40, 45, 60]:
        theta = coverage(0.01717, 1000 * e, 293)
        q = 1 - 0.89 * theta
        bind.append({"binding": e, "theta": theta, "q": q, "scale": q**-1.5})
    write("coverage.csv", bind)
    from .contours import main as contour_figure
    from .obstacle import evaluate
    from .plots import render
    from .summary_resolution import collect

    render(data, sensitivity)
    contour_figure()
    write("obstacle.csv", evaluate())
    write("resolution_summary.csv", collect())


if __name__ == "__main__":
    main()
