"""Figure 3 of the paper, drawn from output/robustness_float.json.

(a) Families F_eps that lie in an orbit A for eps > 0 and in a smaller orbit B for
    eps = 0: answer of the floating-point mode as a function of eps.
(b) Random perturbations of relative size delta of maps in the 18 orbits other than
    f1, f1_0 and f17:
    shares of the four possible answers.

Requires matplotlib.  Run robustness_float.py first.

Usage:  python fig_robustness.py
Output: output/Figure_3.pdf
"""

from __future__ import annotations

import json
import math
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUTPUT_DIR
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

# Colours: categorical slots 1-4 of a palette checked for colour-vision deficiency
# (adjacent pairs in the stacking order of panel b, all pairs for the three used in panel a).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TOL = 1e-10

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
    }
)


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def panel_families(ax, rows):
    colours = {"A": BLUE, "uncertain": ORANGE, "B": AQUA}
    height = 0.62
    for i, row in enumerate(rows):
        logs = [math.log10(e) for e in row["eps"]]  # decreasing
        edges = [logs[0] + (logs[0] - logs[1]) / 2]
        edges += [(a + b) / 2 for a, b in pairwise(logs)]
        edges += [logs[-1] - (logs[-2] - logs[-1]) / 2]
        y = len(rows) - 1 - i
        start = 0
        outcomes = row["outcomes"]
        for j in range(1, len(outcomes) + 1):
            if j == len(outcomes) or outcomes[j] != outcomes[start]:
                left, right = edges[j], edges[start]
                colour = colours.get(outcomes[start], YELLOW)
                ax.add_patch(
                    Rectangle(
                        (left + 0.025, y - height / 2),
                        right - left - 0.05,
                        height,
                        facecolor=colour,
                        linewidth=0,
                    )
                )
                start = j
        ax.text(-16.55, y, f"{row['A']} → {row['B']}", ha="right", va="center", color=INK)
    ax.plot([math.log10(TOL)] * 2, [-0.5, len(rows) - 0.5], color=INK, linewidth=0.6)
    ax.text(math.log10(TOL), len(rows) - 0.45, "τ", ha="center", va="bottom", color=INK)
    ax.set_xlim(-16.4, -0.6)
    ax.set_ylim(-0.6, len(rows) + 0.2)
    ax.set_yticks([])
    ax.set_xticks(range(-16, 0, 2))
    ax.set_xticklabels([f"$10^{{{k}}}$" for k in range(-16, 0, 2)])
    ax.set_xlabel("ε", color=INK_SECONDARY)
    style(ax)
    handles = [
        Patch(facecolor=AQUA, label="limit orbit B"),
        Patch(facecolor=ORANGE, label="uncertain"),
        Patch(facecolor=BLUE, label="orbit A of the family"),
    ]
    if any(o.startswith("other") for row in rows for o in row["outcomes"]):
        handles.append(Patch(facecolor=YELLOW, label="another orbit"))
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=4,
        frameon=False,
        handlelength=1.0,
        handleheight=0.9,
        columnspacing=1.4,
        labelcolor=INK_SECONDARY,
    )
    ax.set_title("(a)", loc="left", x=-0.2, y=1.01, color=INK, fontsize=8, fontweight="bold")


def panel_perturbations(ax, table):
    deltas = [d for d in next(iter(table.values())) if float(d) > 0]
    deltas.sort(key=float)
    keys = [("perturbed", BLUE), ("uncertain", ORANGE), ("unperturbed", AQUA), ("other", YELLOW)]
    orbits = [o for o in table if o not in ("f1", "f1_0")]
    width = 0.56
    ax.set_xlim(-0.7, len(deltas) - 0.3)
    ax.set_ylim(0, 1.0)
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    aspect = ((1.0 - 0.0) / box.height) / (
        (len(deltas) - 0.3 + 0.7) / box.width
    )  # y units per x unit on screen
    for i, delta in enumerate(deltas):
        totals = {k: sum(table[o][delta].get(k, 0) for o in orbits) for k, _ in keys}
        n = sum(totals.values())
        clip = FancyBboxPatch(
            (i - width / 2, -0.2),
            width,
            1.2,
            boxstyle="round,pad=0,rounding_size=0.11",
            mutation_aspect=aspect,
            transform=ax.transData,
            facecolor="none",
            edgecolor="none",
        )
        ax.add_patch(clip)
        bottom = 0.0
        for key, colour in keys:
            share = totals[key] / n
            if share > 0:
                gap = 0.006 if bottom > 0 else 0.0
                bar = Rectangle(
                    (i - width / 2, bottom + gap), width, share - gap, facecolor=colour, linewidth=0
                )
                ax.add_patch(bar)
                bar.set_clip_path(clip)
            bottom += share
    ax.set_xticks(range(0, len(deltas), 2))
    ax.set_xticklabels(
        [f"$10^{{{round(math.log10(float(deltas[i])))}}}$" for i in range(0, len(deltas), 2)]
    )
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "50%", "100%"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$\sigma$", color=INK_SECONDARY)
    style(ax)
    position = [float(d) for d in deltas].index(TOL) if TOL in [float(d) for d in deltas] else None
    if position is not None:
        ax.text(position, 1.02, "τ", ha="center", va="bottom", color=INK)
    handles = [
        Patch(facecolor=AQUA, label="orbit of the unperturbed map"),
        Patch(facecolor=ORANGE, label="uncertain"),
        Patch(facecolor=BLUE, label="certified orbit of the perturbed input"),
        Patch(facecolor=YELLOW, label="another orbit (numerical)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.07),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        handleheight=0.9,
        columnspacing=1.4,
        labelcolor=INK_SECONDARY,
    )
    ax.set_title("(b)", loc="left", x=-0.2, y=1.17, color=INK, fontsize=8, fontweight="bold")


def main() -> None:
    data = json.loads((OUTPUT_DIR / "robustness_float.json").read_text(encoding="utf-8"))
    fig, (ax_a, ax_b) = plt.subplots(
        2,
        1,
        figsize=(5.4, 4.5),
        gridspec_kw={
            "height_ratios": [1.6, 1.0],
            "hspace": 0.72,
            "left": 0.17,
            "right": 0.98,
            "top": 0.92,
            "bottom": 0.095,
        },
    )
    panel_families(ax_a, data["boundary"])
    panel_perturbations(ax_b, data["perturbation"])
    path = OUTPUT_DIR / "Figure_3.pdf"
    fig.savefig(path)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
