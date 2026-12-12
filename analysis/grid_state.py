"""Private, restartable cache for long histories."""

import json

import numpy as np

from h2fatigue.models.boundary_layer.model import State


def save(path, m, state, records, count):
    temp = path.with_suffix(".tmp.npz")
    extra = {
        k: getattr(m, k)
        for k in ("calls", "iterations", "worst", "max_it", "extra", "_just_jumped")
    }
    np.savez(
        temp,
        **state.arrays(),
        **state.scalars(),
        history=json.dumps(records),
        iteration=count,
        diagnostics=json.dumps(extra),
    )
    temp.replace(path)


def restore(path, m):
    with np.load(path, allow_pickle=False) as f:
        s = m.state_from(
            {k: f[k] for k in State.ARRAYS},
            {k: f[k].item() for k in ("N", "jumps", "peak_solves", "capped", "a")},
        )
        for k, v in json.loads(str(f["diagnostics"])).items():
            setattr(m, k, v)
        return s, json.loads(str(f["history"])), int(f["iteration"])
