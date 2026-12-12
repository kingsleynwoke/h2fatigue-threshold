"""Re-read raw files for the refinement comparisons in Paper 2."""

import csv
import itertools

import numpy as np

from .contours import excess, tip
from .core import ROOT, first_passage, mean_passage

D = ROOT / "results/grid"
SW = D / "regrown"
HIST = {
    "reference": "10_48_4_50",
    "radial": "5_48_4_50",
    "steps": "10_48_8_50",
    "jump": "10_48_4_25",
}
TRIALS = {**HIST, "angular": "10_72_4_50"}
RULES = {"F": "fixed", "I": "increment", "R": "current"}


def save(name, records):
    with (D / (name + ".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def cyclic(treatment, setting):
    tag = treatment + "_" + HIST[setting]
    raw = read(D / (tag + ".csv"))
    n = raw["cycle"]
    a = raw["crack_length"] * 1000
    assert n[0] == 1 and np.all(np.diff(n) > 0) and a[-1] >= 250
    assert np.isfinite(a).all() and np.all(raw["worst"] <= 1.0e-6)
    passes = raw["staggered_passes"]
    assert np.all(passes < 800) and np.all(passes >= 0)
    steps = int(tag.split("_")[3])
    assert np.sum(passes) + steps * np.sum(passes > 0) == raw["solves"][-1]
    jumps = int(np.sum(passes == 0))
    assert raw["jumps"][-1] == jumps and np.all(np.diff(n, prepend=0)[passes > 0] == 1)
    events = np.flatnonzero(np.diff(a, prepend=0.0) > 5.0)
    assert np.all(n[events] - n[events - 1] == 1) and np.all(passes[events] > 0)
    t = mean_passage(n, a, 100.0, 250.0)
    # Independent quadrature on the breakpoints of the staircase.
    z = np.unique(np.clip(np.r_[a, 100, 250], 100, 250))
    check = (
        sum(
            (r - l) * first_passage(n, a, (l + r) / 2) for l, r in itertools.pairwise(z)
        )
        / 150.0
    )
    assert abs(check - t) < 1.0e-8
    bursts = []
    for j, k in enumerate(events, 1):
        field = D / (tag + "_N" + str(n[k]) + ".npz")
        with np.load(field, allow_pickle=False) as g:
            pos = g["p"] * 1000
            d = g["d"][g["ligament"]]
            assert abs(tip(pos, d, 0.95) - a[k]) < 1.0e-7
            bursts.append(
                {
                    "case": tag,
                    "number": j,
                    "N": n[k],
                    "a_um": a[k],
                    "change_um": a[k] - a[k - 1],
                    "passes": passes[k],
                    "face_max": g["d"][g["face"]].max(),
                }
            )
    return {
        "case": tag,
        "setting": setting,
        "mode": treatment,
        "first_N": n[events[0]],
        "event_count": len(events),
        "N100": first_passage(n, a, 100),
        "N250": first_passage(n, a, 250),
        "mean_N": t,
        "traversal_N": first_passage(n, a, 250) - first_passage(n, a, 100),
        "resolved": int(np.sum(passes > 0)),
        "jumps": jumps,
        "solves": raw["solves"][-1],
        "newton": raw["newton"][-1],
        "worst": raw["worst"][-1],
        "peak_max": passes.max(),
        "peak_over_200": np.sum(passes > 200),
        "extra": raw["extensions"][-1],
    }, bursts


def cycles():
    rows, bursts, stats = [], [], []
    for name in HIST:
        fields = {}
        for mode in "AFR":
            record, events = cyclic(mode, name)
            rows.append(record)
            bursts += events
            fields[mode] = record
        summary = {"setting": name}
        for key in ["first_N", "mean_N", "traversal_N"]:
            for mode in "FR":
                summary[key + "_" + mode] = fields["A"][key] / fields[mode][key]
        stats.append(summary)
    for trial in stats:
        for mode in "FR":
            key = "mean_N_" + mode
            trial["relative_pct_" + mode] = 100 * (trial[key] / stats[0][key] - 1)
    return rows, bursts, stats


def resumed(setting):
    tag = TRIALS[setting]
    air = read(SW / (tag + "_air.csv"))
    assert air["cycle"][-1] == 20387 and air["staggered_passes"][-1] > 0
    assert air["worst"].max() <= 1.0e-6 and np.max(air["staggered_passes"]) < 800
    out = {
        "setting": setting,
        "tag": tag,
        "air_pass_max": max(air["staggered_passes"]),
        "start_um": air["crack_length"][-1] * 1000.0,
    }
    cuts = np.arange(900, 991) / 1000.0
    positions = {}
    for key, mode in RULES.items():
        field = SW / (tag + "_" + mode)
        row = read(field.with_suffix(".csv"))
        assert row["last_change"] < 1.0e-4 and row["worst"] <= 1.0e-6
        assert int(row["solves"]) == int(row["passes"]) + int(tag.split("_")[2])
        with np.load(field.with_suffix(".npz"), allow_pickle=False) as f:
            if key == "F":
                shared = [
                    f[k] for k in ("qpeak", "prepeak", "d0", "ligament", "face", "p")
                ]
            else:
                for k, v in zip(
                    ("qpeak", "prepeak", "d0", "ligament", "face", "p"),
                    shared,
                    strict=True,
                ):
                    np.testing.assert_array_equal(f[k], v)
            p = f["p"]
            ix = f["ligament"]
            v = f["d0"][ix]
            u = f["d"][ix]
            assert np.all(f["d"] >= f["d0"]) and np.max(f["d"]) <= 1
            assert np.isclose(tip(p, v, 0.95), out["start_um"])
            positions[key] = np.array([tip(p, u, t) - tip(p, v, t) for t in cuts])
            k = np.flatnonzero(np.isclose(p, 300))[0] + 1
            integral = excess(p[:k], u[:k], v[:k])
            assert abs(integral - row["integral_um"]) < 1.0e-7
            shift = positions[key][50]
            assert abs(shift - row["advance_um"]) < 1.0e-7
            face = max(f["d"][f["face"]])
            assert np.isclose(face, row["face_max"])
            last = np.flatnonzero(u > 0.95)[-1]
            out["shift_" + key] = shift
            out["integral_" + key] = integral
            out["maxface_" + key] = face
            out["minligament_" + key] = u[: last + 1].min()
            out["edge_" + key] = float(row["edge_level"])
            out["passes_" + key] = int(row["passes"])
    out["R_minus_I"] = out["shift_R"] - out["shift_I"]
    out["gap_min"] = min(positions["R"] - positions["I"])
    out["gap_max"] = max(positions["R"] - positions["I"])
    return out


def comparison():
    stats = []
    for case, ref in [
        ("R_10_48_4_50", "data/x65_rerun/scrC_h2.csv"),
        ("R_5_48_4_50", "data/x65_rerun/scrC_h4.csv"),
        ("F_10_48_4_50", "results/first_event/virgin0.csv"),
        ("R_10_48_4_25", "results/first_event/halfJump1.csv"),
    ]:
        a = read(D / (case + ".csv"))
        b = read(ROOT / ref)
        k = min(len(a), len(b))
        assert np.array_equal(a["cycle"][:k], b["cycle"][:k])
        stats.append(
            {
                "case": case,
                "reference": ref,
                "rows": k,
                "through": a["cycle"][k - 1],
                "max_um": max(abs(a["crack_length"][:k] - b["crack_length"][:k]))
                * 1000,
                "max_pass_difference": max(
                    abs(a["staggered_passes"][:k] - b["staggered_passes"][:k])
                ),
            }
        )
    return stats


def nojump():
    """Compare the first resolved burst at three cycle-jump limits."""
    rows = []
    for limit in [0, 50, 25]:
        tag = f"R_10_48_4_{limit}"
        raw = read(D / (tag + ".csv"))
        a = raw["crack_length"] * 1000
        i = np.flatnonzero(np.diff(a, prepend=0) > 5.0)[0]
        n = int(raw["cycle"][i])
        assert i > 0 and raw["cycle"][i - 1] == n - 1 and raw["staggered_passes"][i] > 0
        assert np.max(raw["worst"][: i + 1]) <= 1.0e-6
        with np.load(D / (tag + f"_N{n}.npz"), allow_pickle=False) as z:
            assert abs(tip(z["p"] * 1000, z["d"][z["ligament"]], 0.95) - a[i]) < 1.0e-7
        if limit == 0:
            baseline = n
            assert np.array_equal(raw["cycle"], np.arange(1, n + 1))
            assert not raw["jumps"].any() and np.all(raw["staggered_passes"] > 0)
            assert np.max(raw["staggered_passes"]) < 800
            assert raw["solves"][i] == 4 * n + sum(raw["staggered_passes"])
        rows.append(
            {
                "limit": limit / 1000.0,
                "cycle": n,
                "position_um": a[i],
                "signed_pct": 100 * (n / baseline - 1),
                "resolved": int(np.sum(raw["staggered_passes"][: i + 1] > 0)),
                "solves": raw["solves"][i],
            }
        )
    return rows


def main():
    rows, events, ratios = cycles()
    restarts = [resumed(key) for key in TRIALS]
    save("histories", rows)
    save("bursts", events)
    save("matched", ratios)
    save("restart", restarts)
    save("replication", comparison())
    save("no_skip", nojump())
    print("Complete histories:", len(rows), "Resumed cycles:", 3 * len(restarts))
    print("Largest history residual:", max(r["worst"] for r in rows))
    print("Maximum peak passes:", max(r["peak_max"] for r in rows))


if __name__ == "__main__":
    main()
