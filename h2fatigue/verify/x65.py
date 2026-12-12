"""Study B1: compare boundary_layer runs with the X65 run records published with the paper.

The published records (h2fatigue/data/x65/reference/<name>.csv, columns N, a_mm, C_peak/C_env)
start with the history of the air precrack. Only the cycles after the start of the run are
compared.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import DATA, post
from ..records import read_record

REFERENCE = DATA / "x65" / "reference"
REFERENCE_NAMES = {"air10": "air10_ref"}


def load_reference(name):
    path = REFERENCE / f"{REFERENCE_NAMES.get(name, name)}.csv"
    d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0], d[:, 1]


def compare(run_dir):
    """Growth rate and cycles reached by a run and by the published record of the same name."""
    run_dir = Path(run_dir)
    params = json.loads((run_dir / "parameters.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    name = params["name"]
    rec = read_record(run_dir / "record.csv")
    if len(rec["cycle"]) == 0:
        return {"name": name, "status": manifest.get("status"), "note": "no steps recorded yet"}
    N, a = rec["cycle"], rec["crack_length"]
    N_ref, a_ref = load_reference(name)
    n0 = manifest.get("start_cycle", 0)
    keep = N_ref > n0
    N_ref, a_ref = N_ref[keep], a_ref[keep]
    a_max = min(a[-1], a_ref[-1])                     # compare over the common crack range
    m, m_ref = a <= a_max, a_ref <= a_max
    rate = post.growth_rate(N[m], a[m])
    rate_ref = post.growth_rate(N_ref[m_ref], a_ref[m_ref])
    return {
        "name": name,
        "status": manifest.get("status"),
        "common_crack_range_mm": [float(min(a[0], a_ref[0])), float(a_max)],
        "rate_mm_per_cycle": rate,
        "rate_reference": rate_ref,
        "rate_difference_percent": 100.0 * (rate / rate_ref - 1.0) if rate_ref else np.nan,
        "cycles_to_common_range": float(N[m][-1]),
        "cycles_reference": float(N_ref[m_ref][-1]),
    }
