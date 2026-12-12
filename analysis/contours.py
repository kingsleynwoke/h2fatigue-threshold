"""Measure the last crossing and excess damage on the piecewise-linear ligament."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .core import ROOT, frozen
from .plots import grey, ink, orange, panels, teal


def tip(p, d, t):
    idx = np.flatnonzero(d > t)
    if not len(idx):
        return 0.0
    k = idx[-1]
    if k == len(d) - 1:
        return p[-1]
    return p[k] + (p[k + 1] - p[k]) * (d[k] - t) / (d[k] - d[k + 1])


def excess(p, u, v):
    # Positive nodal increments in this calculation make piecewise-linear integration exact.
    assert min(u - v) >= -1.0e-13
    return 0.5 * np.dot(np.diff(p), (u - v)[1:] + (u - v)[:-1])


def metrics():
    _, _, p, v, fields, *_ = frozen()
    p = p * 1000
    assert abs(p[30] - 300.0) < 1.0e-8
    cases = []
    for name, d in fields.items():
        for k in range(900, 991):
            t = k / 1000
            before = tip(p, v, t)
            end = tip(p, d, t)
            cases.append(
                {
                    "case": name,
                    "cutoff": t,
                    "initial_um": before,
                    "final_um": end,
                    "advance_um": end - before,
                    "excess_um": excess(p[:31], d[:31], v[:31]),
                }
            )
    return p, v, cases


def main():
    p, v, cases = metrics()
    with (ROOT / "results/contours.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0].keys())
        writer.writeheader()
        writer.writerows(cases)
    plt.rcParams.update(
        {
            "font.size": 8.6,
            "legend.fontsize": 7.7,
            "font.family": "DejaVu Sans",
            "axes.labelcolor": ink,
            "axes.edgecolor": grey,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
            "legend.frameon": False,
            "axes.linewidth": 0.7,
            "pdf.use14corefonts": False,
            "lines.linewidth": 1.65,
        }
    )
    fig, (a, b) = panels(["Saved air state", "Retained history after one solve"], 2.7)
    a.plot(p[:9], v[:9], "-o", color=ink, ms=4)
    a.axhline(0.95, color=orange, lw=1, ls="--")
    a.axvline(tip(p, v, 0.95), color=grey, lw=0.8, ls=":")
    a.annotate(
        "Last crossing",
        xy=(tip(p, v, 0.95), 0.95),
        xytext=(43, 0.81),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": grey},
    )
    a.set(
        xlim=(-2, 80),
        ylim=(0, 1.08),
        xlabel="Position along ligament (µm)",
        ylabel="Damage at ligament nodes",
    )
    for key, label, c, ls in [
        ("Retained, scaled", "Scaled threshold", teal, "-"),
        ("Retained, fixed", "Fixed threshold", orange, "--"),
    ]:
        sub = [r for r in cases if r["case"] == key]
        b.plot(
            [r["cutoff"] for r in sub],
            [r["advance_um"] for r in sub],
            color=c,
            label=label,
            ls=ls,
        )
    b.axvline(0.95, color=grey, ls=":", lw=1)
    b.set(
        xlim=(0.9, 0.99),
        ylim=(0, 270),
        xlabel="Damage cutoff",
        ylabel="Movement of last crossing (µm)",
    )
    b.set_xticks([0.90, 0.92, 0.95, 0.97, 0.99])
    b.legend(loc="center left")
    fig.savefig(
        ROOT / "results/figures/contours.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
