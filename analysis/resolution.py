"""Refine only the first resumed cycle, with exactly the same air checkpoint."""

import csv
import sys

import numpy as np

from h2fatigue.config import Case
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel, State

from .core import ROOT


def refine(name, n, model_cls=BoundaryLayerModel):
    folder = "controls" if name.startswith("retain") else "x65"
    case = Case.load(ROOT / "cases" / folder / f"{name}.json")
    case.stepping.steps_per_cycle_min = n
    case.model_options["cycle_jump_delta"] = 0.0
    model = model_cls(case)
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        state = model.state_from(
            {k: z[k] for k in State.ARRAYS},
            {k: z[k].item() for k in ("N", "a", "jumps")},
        )
    before = state.a
    state.abar *= model.opt["abar_scale"]
    old = state.abar.copy()
    d0 = state.d.copy()
    rec = model.cycle(state)[0]
    assert state.N == 20388 and not state.capped
    rec.update(
        case=name,
        increments=n,
        advance_um=1000 * (state.a - before),
        max_damage_rise=np.max(state.d - d0),
        integrated_history_increment=np.sum((state.abar - old) * model.wdet),
        capped=state.capped,
    )
    return rec


if __name__ == "__main__":
    dest = ROOT / "results" / "resolution"
    dest.mkdir(exist_ok=True, parents=True)
    for name in sys.argv[1:] or ["air10", "satT", "satC", "retain0", "retain1"]:
        for n in [8, 16] if name.startswith("retain") else [4, 8, 16]:
            path = dest / f"{name}_{n}.csv"
            r = refine(name, n)
            with path.open("w", newline="") as f:
                out = csv.DictWriter(f, fieldnames=r.keys())
                out.writeheader()
                out.writerow(r)
            print(name, n, r, flush=True)
