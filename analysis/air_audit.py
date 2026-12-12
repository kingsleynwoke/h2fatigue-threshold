"""Recompute schedule compatibility and restart diagnostics from saved outputs."""

import csv

import numpy as np

from .air_replay import OUT, ROOT, RULES, SOURCE, VARIANTS, State, read_archive
from .contours import excess, tip


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sequence(y):
    gaps = np.diff(y)
    assert np.all(gaps > 0) and np.all(gaps == gaps.astype(int))
    jumps = np.flatnonzero(gaps > 1)
    assert np.all(np.diff(jumps) >= 2)
    anomalies = np.flatnonzero(np.diff(jumps) == 2)
    return [
        dict(
            jump_from=int(y[jumps[k]]),
            jump_to=int(y[jumps[k] + 1]),
            next_resolved=int(y[jumps[k] + 2]),
            next_jump_to=int(y[jumps[k] + 3]),
        )
        for k in anomalies
    ]


def schedule():
    y, p, a = read_archive()
    r = np.loadtxt(ROOT / "data/air10_ref.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(y, r[: len(y), 0])
    np.testing.assert_allclose(a, r[: len(y), 1], atol=1.0e-14, rtol=0.0)
    assert not sequence(r[len(y) - 1 :, 0])
    issues = sequence(y)
    assert len(issues) == 138
    assert len(y) - len(p) == 188
    assert not sequence(r[:, 0])[len(issues) :]
    for path in (ROOT / "results/grid").glob("[AFR]_*.csv"):
        assert not sequence(np.genfromtxt(path, delimiter=",", names=True)["cycle"])
    return issues


def measure(timing):
    path = OUT / timing
    y, passes, a = read_archive()
    tab = np.genfromtxt(path / "replay.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(tab["cycle"], y)
    jump = np.diff(y, prepend=0) > 1
    np.testing.assert_array_equal(tab["is_jump"], jump)
    np.testing.assert_array_equal(tab["passes_saved"][~jump], passes)
    np.testing.assert_array_equal(tab["a_saved_mm"], a)
    assert np.all(tab["passes_replay"][jump] == 0)
    assert np.all(tab["passes_replay"][~jump] > 0)
    assert tab["worst_scaled_residual"].max() <= 1.0e-6
    wrong = tab["passes_saved"] != tab["passes_replay"]
    movement = tab["a_replay_mm"] * 1000
    events = np.flatnonzero(np.diff(movement, prepend=0) > 5)
    with (
        np.load(path / "state.npz", allow_pickle=False) as g,
        np.load(SOURCE, allow_pickle=False) as ref,
    ):
        assert g["N"] == ref["N"] and g["jumps"] == ref["jumps"] and g["capped"] == 0
        assert np.isclose(g["a"] * 1000, movement[-1])
        fields = np.genfromtxt(
            path / "fields.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
        )
        for row, key in zip(fields, State.ARRAYS, strict=True):
            assert row["field"] == key
            error = np.linalg.norm(g[key] - ref[key])
            assert np.isclose(error, row["l2"], atol=1.0e-13, rtol=1.0e-9)
            assert np.isclose(
                error / max(1.0e-14, np.linalg.norm(ref[key])),
                row["relative_l2"],
                atol=1.0e-13,
                rtol=1.0e-9,
            )
        result = dict(
            timing=timing,
            wrong_pass_counts=int(wrong.sum()),
            first_pass_mismatch=int(y[wrong][0]) if wrong.any() else 0,
            first_burst_cycle=int(y[events[0]]) if len(events) else 0,
            final_um=movement[-1],
            error_um=movement[-1] - 1000 * ref["a"],
            max_abs_damage_error=float(np.max(abs(g["d"] - ref["d"]))),
            relative_damage_error=np.linalg.norm(g["d"] - ref["d"])
            / np.linalg.norm(ref["d"]),
        )
        for mode, letter in zip(RULES, "FIR", strict=True):
            base = path / ("10_48_4_50_" + mode)
            row = np.genfromtxt(
                base.with_suffix(".csv"),
                names=True,
                delimiter=",",
                dtype=None,
                encoding="utf-8",
            )
            assert row["last_change"] < 1.0e-4 and row["worst"] <= 1.0e-6
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as f:
                np.testing.assert_array_equal(g["d"], f["d0"])
                assert np.all(f["d"] >= g["d"])
                if letter == "F":
                    q = f["qpeak"]
                    inc = f["prepeak"]
                else:
                    np.testing.assert_array_equal(q, f["qpeak"])
                    np.testing.assert_array_equal(inc, f["prepeak"])
                p = f["p"]
                ix = f["ligament"]
                v = f["d0"][ix]
                u = f["d"][ix]
                start = tip(p, v, 0.95)
                shift = tip(p, u, 0.95) - start
                assert (
                    abs(start - movement[-1]) < 1.0e-7
                    and abs(shift - row["advance_um"]) < 1.0e-7
                )
                assert np.isclose(p[30], 300.0)
                assert abs(excess(p[:31], u[:31], v[:31]) - row["integral_um"]) < 1.0e-7
                result[letter + "_um"] = float(shift)
        result["gap_um"] = result["R_um"] - result["I_um"]
    return result


def main():
    issues = schedule()
    write(OUT / "schedule_conflicts.csv", issues)
    rows = [measure(mode) for mode in VARIANTS]
    write(OUT / "summary.csv", rows)
    print(len(issues), "overlapping pairs of jumps with one intervening resolved cycle")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
