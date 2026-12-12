"""Check the first eligible adaptive jump after the last incompatible jump pair."""

import sys

import numpy as np

from .air_replay import OUT, ScheduledAir, configuration, read_archive
from .grid import model


def check(regenerate=False):
    path = OUT / "deferred" / "cycle_13124.npz"
    y, _, _ = read_archive()
    i = np.flatnonzero(y == 13124).item()
    if regenerate:
        m = ScheduledAir(configuration("A_10_48_4_50"))
        m.timing = "deferred"
        m.jumplist = {
            int(a): int(b - a)
            for a, b in zip(y[:i], y[1 : i + 1], strict=True)
            if b - a > 1
        }
        s = m.initial_state()
        while s.N < 13124:
            m.cycle(s)
        assert s.N == 13124 and s.jumps == 139 and s.capped == 0
        np.savez_compressed(path, **s.arrays(), **s.scalars())
    controller = model("A_10_48_4_50")
    with np.load(path, allow_pickle=False) as g:
        s = controller.state_from(dict(g), dict(g))
    assert s.N == 13124 and s.jumps == 139 and s.capped == 0
    controller._just_jumped = True
    (first,) = controller.cycle(s)
    second, jump = controller.cycle(s)
    assert first["cycle"] == y[i + 1] and second["cycle"] == y[i + 2]
    print("Recorded skip", int(y[i + 3] - y[i + 2]))
    print("Computed skip", jump["cycle"] - second["cycle"])
    assert controller.worst <= 1.0e-6 and not s.capped


if __name__ == "__main__":
    check("--regenerate" in sys.argv)
