"""Tables and figures of the paper from finished run folders."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import post
from .records import read_record


def gradient_flow_table(runs_dir, reference="gf_air", extensions=(0.2, 1.0)):
    """Table 4 of Landmark 2: cycles to grow the crack by 0.2 and 1.0, peak concentration, acceleration."""
    rows = []
    for d in sorted(Path(runs_dir).iterdir()):
        if not (d / "record.csv").exists():
            continue
        params = json.loads((d / "parameters.json").read_text())
        if params.get("model") != "gradient_flow":
            continue
        rec = read_record(d / "record.csv")
        if len(rec["cycle"]) == 0:
            continue
        status = json.loads((d / "manifest.json").read_text()).get("status", "")
        row = {"case": params["name"], "status": status,
               "couplings": ", ".join(params["model_options"].get("couplings", [])) if params["hydrogen"]["enabled"] else "none",
               "zeta": params["fatigue"]["zeta"],
               "c_max_over_c0": float(rec["c_max"].max() / params["model_options"].get("c0", 1.0))}
        for da in extensions:
            row[f"N_{da:g}"] = post.cycles_to_extension(rec["cycle"], rec["crack_length"], da)
        rows.append(row)
    ref = next((r for r in rows if r["case"] == reference), None)
    key = f"N_{extensions[-1]:g}"
    for r in rows:
        r["acceleration"] = ref[key] / r[key] if ref and r[key] and np.isfinite(r[key]) else np.nan
    return rows


def print_table(rows):
    if not rows:
        print("no finished runs found")
        return
    keys = list(rows[0])
    print("  ".join(f"{k:>14s}" for k in keys))
    for r in rows:
        print("  ".join(f"{v:14.4g}" if isinstance(v, (float, np.floating)) else f"{str(v)[:14]:>14s}" for v in r.values()))


def plot_crack_curves(runs_dir, path=None):
    """Crack extension against load cycles for every run folder (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=150)
    for d in sorted(Path(runs_dir).iterdir()):
        if (d / "record.csv").exists():
            rec = read_record(d / "record.csv")
            if len(rec["cycle"]) == 0:
                continue
            ax.plot(rec["cycle"], post.extension(rec["crack_length"]), label=d.name, lw=1.2)
    ax.set_xlabel("load cycles")
    ax.set_ylabel("crack extension")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    if path:
        fig.savefig(path)
        fig.savefig(Path(path).with_suffix(".pdf"))
    return fig
