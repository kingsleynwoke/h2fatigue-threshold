"""Vector figures with fixed dimensions and accessible line styles."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from h2fatigue.fatigue import degradation

from .core import ROOT, Q, frozen, history

ink = "#17354b"
teal = "#007669"
orange = "#b54412"
grey = "#536b7a"
blue = "#3B63A6"


def panels(labels, height=2.65):
    fig, ax = plt.subplots(1, len(labels), figsize=(6.55, height), layout="constrained")
    for i, (a, label) in enumerate(zip(ax, labels)):
        a.set_title(
            "(" + chr(97 + i) + ")  " + label,
            loc="left",
            pad=8,
            fontsize=9.6,
            color=ink,
            weight="bold",
        )
        a.grid(True, axis="y", color="#d9e3e7", lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(length=2.5)
        for side in ["top", "right"]:
            a.spines[side].set_visible(False)
    return fig, ax


def render(data, sensitivity):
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
    path = ROOT / "results" / "figures"
    path.mkdir(exist_ok=True)

    def save(name):
        fig.savefig(
            path / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)

    fig, (a, b) = panels(
        ["Resistance at equal history", "Matching the air coefficient"]
    )
    x = np.geomspace(0.04, 100, 1400)
    for name, q, z, c, ls in [
        ("Air", 1, 0, ink, "-"),
        ("Fixed threshold", Q, 0, orange, "--"),
        ("Scaled threshold", Q, 1, teal, "-."),
    ]:
        a.loglog(x, q * degradation(x, q**z), color=c, ls=ls, label=name)
    a.set(
        xlabel=r"Accumulated history, $\bar{\alpha}/T_0$",
        ylabel=r"Coefficient, $G_d/G_0$",
        ylim=(2e-7, 1.8),
    )
    a.legend(loc="lower left")
    h = 2 / Q**0.5 - 1
    x = np.linspace(0, 32, 2200)
    b.axvspan(0, h, color="#e7eef1")
    b.plot(x, x * Q**0.5, "--", color=orange, label="Proportional rule")
    b.plot(x, history(x, Q, 0), color=teal, label="Exact active branch")
    b.plot([h, h], [0, 1], color=teal)
    b.text(h / 2, 5.7, "No match", rotation=90, ha="center", va="center", color=grey)
    b.set(
        xlabel=r"Air history, $x$",
        ylabel=r"Hydrogen history, $y/q^\zeta$",
        xlim=(0, 32),
        ylim=(0, 12),
    )
    b.legend(loc="lower right")
    save("matching")
    _rows, _shares, pos, _old, fields, x, w = frozen()
    fig, (a, b) = panels(["Where the crack energy lies", "Frozen damage update"], 2.72)
    xx = x.ravel()
    idx = np.argsort(xx)
    a.plot(xx[idx], 100 * np.cumsum(w.ravel()[idx]), color=ink)
    for wall, label, t in [(h, "5.03", -1), ((Q**-0.5 - 1) / 0.05, "40.30", 1)]:
        a.axvline(wall, color=orange, lw=1, ls="--")
        a.text(wall + 2, 91 if t < 0 else 15, label, color=orange)
    a.set(
        xlabel=r"Air history, $x$",
        ylabel="Cumulative energy share (%)",
        xlim=(0, 85),
        ylim=(0, 103),
    )
    for k, c, ls in [
        ("Retained, scaled", teal, "-"),
        ("Retained, fixed", orange, "--"),
        ("Rescaled", blue, "-."),
        ("Air", ink, ":"),
    ]:
        b.plot(pos * 1000, fields[k], color=c, ls=ls, label=k)
    b.axhline(0.95, color=grey, lw=0.7)
    b.set(
        xlim=(0, 310),
        ylim=(0, 1.05),
        xlabel="Position along ligament (µm)",
        ylabel="Damage after projection",
    )
    b.legend(
        loc="center right",
        bbox_to_anchor=(1, 0.61),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
    )
    save("checkpoint")
    fig, (a, b) = panels(["Zero fatigue history", "After the air precrack"], 2.85)
    for ax, keys in [
        (
            a,
            [
                ("air10_ref", 1, "Air", ink, "-"),
                ("scrC_h2", Q**-1.5, "Scaled, coarse", teal, "--"),
                ("scrC_h4", Q**-1.5, "Scaled, refined", orange, ":"),
            ],
        ),
        (
            b,
            [
                ("air10", 1, "Air", ink, "-"),
                ("satT", Q**-0.5, "Fixed", orange, "--"),
                ("satC", Q**-1.5, "Scaled", teal, "-."),
            ],
        ),
    ]:
        for k, r, label, c, ls in keys:
            n, tip = data[k]
            ax.step(
                n * r / 1000,
                tip * 1000,
                where="post",
                color=c,
                ls=ls,
                label=label,
                lw=1.5,
            )
            ax.plot(n[-1] * r / 1000, tip[-1] * 1000, "o", color=c, ms=3)
        ax.set(
            xlabel="Rescaled cycles (thousands)",
            ylabel="Tip position (µm)",
            xlim=(0, 54 if ax == a else 48),
            ylim=(0, 420 if ax == a else 565),
        )
        ax.legend(loc="upper left")
    save("histories")
    fig, axes = panels(["Fixed threshold", "Scaled threshold"], 2.45)
    for ax, k, r, c in zip(axes, ["satT", "satC"], [Q**-0.5, Q**-1.5], [orange, teal]):
        s = [p for p in sensitivity if p["case"] == k and p["um"] >= 100]
        ax.step([p["um"] for p in s], [p["ratio"] for p in s], color=c, where="mid")
        ax.axhline(r, color=ink, ls="--", lw=1)
        ax.set(
            xlim=(100, 450), xlabel="Target position (µm)", ylabel="Passage-time ratio"
        )
        ax.set_ylim((1.9, 5.8) if k == "satT" else (18, 86))
        ax.text(
            360,
            r - 0.05 if k == "satT" else r - 1.3,
            f"Scale {r:.2f}",
            va="top",
            ha="right",
            color=ink,
            fontsize=7.6,
        )
    save("targets")
