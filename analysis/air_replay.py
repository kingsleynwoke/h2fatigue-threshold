"""Audit the archived air checkpoint using cycle indices only as replay inputs."""

import csv
from copy import deepcopy

import numpy as np

from h2fatigue import fatigue
from h2fatigue.models.boundary_layer.model import State

from . import regrow
from .grid import ROOT, BandModel, configuration

OUT = ROOT / "results" / "air_replay"
SOURCE = ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz"
VARIANTS = ("immediate", "deferred")
RULES = ("fixed", "increment", "current")


class ScheduledAir(BandModel):
    """Prescribe the recorded gaps. The two variants differ only in damage timing."""

    def _jump(self, s, d_start, abar_start, a_start, fC, sh_sum):
        assert not self.hydrogen
        count = self.jumplist.get(s.N, 0)
        if count == 0:
            return False
        assert count >= 2
        s.abar += count * (s.abar - abar_start)
        s.N += count
        s.jumps += 1
        if self.timing == "immediate":
            s.d = self.solve_damage(
                s.H, fC * fatigue.degradation(s.abar, s.aT) * self.Gc, s.d
            )
        return True


def read_archive():
    with np.load(SOURCE, allow_pickle=False) as g:
        y = g["hist"][:, 0].astype(int)
        assert np.array_equal(y, g["hist"][:, 0]) and y[0] == 1
        assert np.all(np.diff(y) > 0)
        assert len(y) == len(g["passes"]) + int(g["jumps"])
        assert np.sum(np.diff(y) > 1) == int(g["jumps"])
        assert y[-1] == int(g["N"])
        return y, g["passes"], g["hist"][:, 1]


def replay(timing):
    assert timing in VARIANTS
    out = OUT / timing
    out.mkdir(parents=True, exist_ok=True)
    y, passes, target = read_archive()
    m = ScheduledAir(configuration("A_10_48_4_50"))
    m.timing = timing
    m.opt["staggered_max_passes"] = 800
    m.jumplist = {int(a): int(b - a) for a, b in zip(y[:-1], y[1:]) if b - a > 1}
    s = m.initial_state()
    i = 0
    with (out / "replay.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "cycle",
                "is_jump",
                "passes_saved",
                "passes_replay",
                "a_saved_mm",
                "a_replay_mm",
                "worst_scaled_residual",
            ]
        )
        for j, p in enumerate(passes):
            rows = m.cycle(s)
            assert s.capped == 0
            for k, r in enumerate(rows):
                assert y[i] == r["cycle"]
                w.writerow(
                    [
                        y[i],
                        k,
                        p if not k else 0,
                        r["staggered_passes"],
                        target[i],
                        r["crack_length"],
                        m.worst,
                    ]
                )
                i += 1
            f.flush()
            if j % 20 == 0:
                print(j, s.N, s.a, m.iterations, flush=True)
    assert i == len(y) and s.N == int(y[-1]) and s.jumps == len(m.jumplist)
    with (
        np.load(SOURCE, allow_pickle=False) as g,
        (out / "fields.csv").open("w", newline="") as f,
    ):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["field", "absolute_max", "l2", "reference_l2", "relative_l2"])
        for key in s.ARRAYS:
            a, b = getattr(s, key), g[key]
            v = np.linalg.norm(a - b)
            size = np.linalg.norm(b)
            w.writerow([key, np.max(abs(a - b)), v, size, v / max(size, 1.0e-14)])
    np.savez_compressed(out / "state.npz", **s.arrays(), **s.scalars())


def switch(timing):
    assert timing in VARIANTS
    folder = OUT / timing
    with np.load(folder / "state.npz", allow_pickle=False) as g:
        state = State(
            **{k: g[k] for k in State.ARRAYS},
            N=int(g["N"]),
            a=float(g["a"]),
            jumps=int(g["jumps"]),
        )
    assert state.N == 20387
    for mode in RULES:
        regrow.switch("10_48_4_50", mode, deepcopy(state), output=folder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["replay", "switch", "both"])
    parser.add_argument("timing", choices=VARIANTS)
    args = parser.parse_args()
    if args.stage in ("replay", "both"):
        replay(args.timing)
    if args.stage in ("switch", "both"):
        switch(args.timing)
