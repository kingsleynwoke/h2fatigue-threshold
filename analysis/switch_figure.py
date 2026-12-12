"""Vector contours from subdividing the original bilinear quadrilaterals."""

import csv

import numpy as np

from .core import ROOT, BoundaryLayerModel, Case, degradation
from .obstacle import solve, system
from .plots import grey, ink, orange, plt, teal


def sample(m, values, n=10):
    # All rings through 340 micrometres, with the collapsed tip correctly repeated.
    ids = np.array(
        [
            [0 if i == 0 else m.mesh.nid[i, j] for j in range(len(m.mesh.th))]
            for i in range(35)
        ]
    )

    def refine(x):
        a, b = x.shape
        u = np.arange((a - 1) * n + 1) / n
        v = np.arange((b - 1) * n + 1) / n
        data = np.array([np.interp(u, np.arange(a), col) for col in x.T])
        return np.array([np.interp(v, np.arange(b), row) for row in data.T])

    return tuple(
        refine(v[ids]) for v in (1000 * m.mesh.p[:, 0], 1000 * m.mesh.p[:, 1], values)
    )


def main():
    m = BoundaryLayerModel(Case.load(ROOT / "cases/controls/retain1.json"))
    with np.load(ROOT / "h2fatigue/data/x65/precrack_air_dK10.npz") as z:
        old, H, x = z["d"], z["H"], z["abar"] / m.alpha_T0
    with (ROOT / "results/switch/exposure.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["solution"] == "constrained"]
    plt.rcParams.update(
        {
            "font.size": 8.3,
            "font.family": "DejaVu Sans",
            "axes.labelcolor": ink,
            "axes.edgecolor": grey,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.65,
            "legend.fontsize": 7.4,
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(
        2,
        2,
        figsize=(6.6, 4.14),
        gridspec_kw={"height_ratios": [1.45, 1]},
        layout="constrained",
    )
    for axis, title in zip(
        ax.ravel(),
        [
            "(a)  Damage along the ligament",
            "(b)  Damage on the crack face",
            "(c)  Fixed and incremental,  $q=0.11$",
            "(d)  Retrospective,  $q=0.11$",
        ],
    ):
        axis.set_title(title, loc="left", fontsize=9.2, weight="bold", pad=6)
        for side in ["top", "right"]:
            axis.spines[side].set_visible(False)
        axis.tick_params(length=2.2)
    for i, (mode, opt) in enumerate(
        [
            ("fixed", {"color": teal, "ls": "--", "label": "Fixed and incremental"}),
            ("current", {"color": orange, "ls": "-", "label": "Retrospective"}),
        ]
    ):
        sub = [r for r in rows if r["mode"] == mode]
        for j, key in enumerate(["excess_um", "face_max"]):
            a = ax[0, j]
            a.plot(
                [float(r["q"]) for r in sub],
                [float(r[key]) for r in sub],
                lw=1.6,
                **opt,
            )
            a.set_xlim(0.10, 1)
            a.set_xticks([0.11, 0.3, 0.5, 0.7, 1])
            a.set_xticklabels(["0.11", "0.3", "0.5", "0.7", "1"])
            a.set_xlabel(r"Retained energy fraction $q$")
            a.grid(axis="y", color="#d9e3e7", lw=0.5)
            a.set_axisbelow(True)
        gd = 0.11 * degradation(x if not i else x / 0.11, 1.0)
        clipped = m.solve_damage(H, gd * m.Gc, old)
        d, _ = solve(*system(m, H, gd), old, clipped)
        assert abs(d[m.face].max() - float(sub[0]["face_max"])) < 1e-10
        X, Y, Z = sample(m, d)
        levels = [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0]
        pal = ["#f0f5f7", "#c3e1e3", "#72bec2", "#26838c", "#184864", "#bf4615"]
        a = ax[1, i]
        contour = a.contourf(X, Y, Z, levels=levels, colors=pal, antialiased=False)
        a.plot(
            [-45, 0],
            [0, 0],
            lw=3,
            color="#101b23",
            clip_on=False,
            solid_capstyle="butt",
        )
        a.set_xlim(-45, 280)
        a.set_ylim(0, 115)
        a.set_xticks([0, 50, 100, 150, 200, 250])
        a.set_yticks([0, 50, 100])
        a.set_aspect("equal")
        a.set_xlabel(r"Distance ahead of tip ($\mu$m)")
        a.set_ylabel(r"Height ($\mu$m)")
    ax[0, 0].set_ylabel(r"Damage integral $I_d$ ($\mu$m)")
    ax[0, 0].set_ylim(0, 235)
    ax[0, 0].legend(loc="upper right", borderaxespad=0.3)
    ax[0, 1].set_ylabel(r"Maximum damage $d$")
    ax[0, 1].set_ylim(0, 1.08)
    ax[0, 1].axhline(0.95, lw=0.85, color=grey, ls=":")
    ax[0, 1].text(0.97, 0.90, r"$d=0.95$", ha="right", va="top", color=grey, fontsize=8)
    ax[0, 1].plot(
        [0.22, 0.23],
        [float(r["face_max"]) for r in sub if r["q"] in ("0.22", "0.23")],
        "o",
        ms=2.7,
        color=orange,
    )
    colorbar = fig.colorbar(
        contour,
        ax=ax[1, :],
        orientation="horizontal",
        aspect=46,
        shrink=0.8,
        pad=0.04,
        ticks=levels,
        spacing="uniform",
    )
    colorbar.ax.tick_params(length=2, pad=2)
    colorbar.set_label("Damage $d$", labelpad=1)
    fig.savefig(ROOT / "results/figures/switch.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
