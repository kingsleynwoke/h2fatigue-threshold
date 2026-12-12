"""One-cycle replay, with no cycle jumps, including two new matching controls."""

import csv
import sys

import numpy as np

from h2fatigue.config import Case
from h2fatigue.models.boundary_layer.model import BoundaryLayerModel, State

from .core import ROOT, Q, history


def run(name):
    src = {
        "air10": "air10",
        "satT": "satT",
        "satC": "satC",
        "retain0": "satT",
        "retain1": "satC",
        "match0": "satT",
        "match1": "satC",
    }[name]
    model = BoundaryLayerModel(Case.load(ROOT / f"cases/x65/{src}.json"))
    model.opt["cycle_jump_delta"] = 0.0
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        state = model.state_from(
            {k: z[k] for k in State.ARRAYS},
            {k: z[k].item() for k in ("N", "a", "jumps")},
        )
    if name.startswith("match"):
        x = state.abar / model.alpha_T0
        # Continuous choice below the branch boundary. All such y <= Q**z give Gd/G0=Q.
        state.abar = model.alpha_T0 * np.where(
            x < 2 / np.sqrt(Q) - 1,
            Q**model.zeta * x / (2 / np.sqrt(Q) - 1),
            history(x, Q, model.zeta),
        )
    elif not name.startswith("retain"):
        state.abar *= model.opt["abar_scale"]
    before = state.a
    rec = model.cycle(state)[0]
    rec.update(advance_um=1000 * (rec["crack_length"] - before), capped=state.capped)
    return rec


if __name__ == "__main__":
    dest = ROOT / "results" / "one_cycle"
    dest.mkdir(exist_ok=True, parents=True)
    for name in sys.argv[1:] or [
        "air10",
        "satT",
        "satC",
        "match0",
        "match1",
        "retain0",
        "retain1",
    ]:
        row = run(name)
        print(name, row, flush=True)
        with (dest / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            w.writeheader()
            w.writerow(row)
