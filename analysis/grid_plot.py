"""Ligament profiles and shifts from newly grown matched air states."""

import numpy as np

from .grid_summary import ROOT, RULES, SW, TRIALS, tip
from .plots import blue, grey, ink, orange, panels, plt, teal


def profiles(setting):
    data = {}
    for rule, name in RULES.items():
        with np.load(
            SW / (TRIALS[setting] + "_" + name + ".npz"), allow_pickle=False
        ) as g:
            data[rule] = g["d"][g["ligament"]]
            data["Air"] = g["d0"][g["ligament"]]
            p = g["p"]
    return p, data


def draw(settings=tuple(TRIALS)):
    plt.rcParams.update(
        {
            "font.size": 8.4,
            "axes.labelcolor": ink,
            "font.family": "DejaVu Sans",
            "axes.edgecolor": grey,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.65,
            "legend.fontsize": 7.3,
            "legend.frameon": False,
        }
    )
    fig, (a, b) = panels(
        ["Damage after the switch", "Effect of the cutoff"], height=2.8
    )
    p, u = profiles("reference")
    a.axhline(0.95, lw=0.95, ls=":", color=grey)
    a.plot(p, u["Air"], lw=1.2, color=grey, ls="--", label="Before switch")
    a.plot(p, u["F"], lw=1.4, color=teal, label="Fixed")
    a.plot(
        p,
        u["I"],
        lw=0,
        marker="o",
        ms=3,
        mec=blue,
        mfc="white",
        mew=0.7,
        label="Incremental",
    )
    a.plot(p, u["R"], lw=1.4, color=orange, label="Retrospective")
    a.set(
        xlim=(0, 300),
        ylim=(0, 1.04),
        xlabel=r"Distance from original tip ($\mu$m)",
        ylabel="Damage $d$",
    )
    a.set_xticks(np.arange(0, 301, 50))
    a.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.275),
        columnspacing=1.2,
        handlelength=1.8,
        borderaxespad=0.0,
    )
    cuts = np.arange(900, 991) / 1000.0
    shifts = []
    for name in settings:
        p, u = profiles(name)
        shifts.append([tip(p, u["R"], c) - tip(p, u["I"], c) for c in cuts])
    b.fill_between(
        cuts,
        np.min(shifts, axis=0),
        np.max(shifts, axis=0),
        color="#afd7dc",
        label="Range over all settings",
    )
    b.plot(cuts, shifts[0], color=ink, lw=1.4, label="Reference setting")
    b.axvline(0.95, lw=0.9, ls=":", color=grey)
    b.scatter([0.95], [shifts[0][50]], color=ink, s=13, zorder=3)
    b.set(
        xlim=(0.9, 0.99),
        xlabel="Damage cutoff",
        ylabel=r"Extra movement under R ($\mu$m)",
    )
    b.set_xticks([0.90, 0.92, 0.94, 0.95, 0.97, 0.99])
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.275), borderaxespad=0.0)
    fig.savefig(ROOT / "results/figures/regrown.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
