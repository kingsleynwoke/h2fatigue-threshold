"""Schedule compatibility, replay channels and final state checks."""

import numpy as np
import pytest

from analysis.air_audit import OUT, VARIANTS, measure, schedule, sequence
from analysis.air_replay import SOURCE, read_archive


def test_forbidden_pair():
    assert not sequence(np.array([1, 2, 3, 1868, 1869, 1870, 1873]))
    assert sequence(np.array([1, 2, 3, 1868, 1869, 1873])) == [
        dict(jump_from=3, jump_to=1868, next_resolved=1869, next_jump_to=1873)
    ]


def test_checkpoint_schedule():
    y, p, _ = read_archive()
    with np.load(SOURCE) as g:
        assert len(y) == 428 and len(p) == 240 and int(g["jumps"]) == 188
    issues = schedule()
    assert len(issues) == 138
    assert issues[-1]["next_jump_to"] == 13124
    assert issues[0]["jump_from"] == 3 and issues[0]["jump_to"] == 1868
    # Count the ordinary cycles between consecutive jumps independently.
    gaps = np.diff(y)
    positions = np.where(gaps > 1)[0]
    assert sum(
        np.count_nonzero(gaps[i + 1 : j] == 1) == 1
        for i, j in zip(positions[:-1], positions[1:])
    ) == len(issues)


@pytest.mark.parametrize("timing", VARIANTS)
def test_recorded_replays(timing):
    row = measure(timing)
    assert row["wrong_pass_counts"] > 0 and row["max_abs_damage_error"] > 0
    table = np.genfromtxt(
        OUT / "summary.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
    )
    (match,) = table[table["timing"] == timing]
    for key, value in row.items():
        if key != "timing":
            assert match[key] == pytest.approx(value, rel=1.0e-9, abs=1.0e-13)
