"""Figure 1 of the paper: components of quadplane and the flow of a classification.

The figure is a diagram (no data).  Requires matplotlib.

Usage:  python fig_architecture.py
Output: output/Figure_1.pdf
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUTPUT_DIR
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#191919"
INK_SECONDARY = "#666666"
RULE = "#c2c2c2"
FLOW_FILL = "#cce3fd"  # classification path (one hue, light step)
FLOW_EDGE = "#257de0"
AUX_FILL = "#f4f4f4"  # components that are not on the classification path

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, lines=(), fill=FLOW_FILL, edge=FLOW_EDGE):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.8",
            linewidth=0.8,
            facecolor=fill,
            edgecolor=edge,
        )
    )
    top = y + h - 1.9
    ax.text(x + w / 2, top, title, ha="center", va="top", color=INK, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            top - 4.0 - 3.2 * i,
            line,
            ha="center",
            va="top",
            color=INK_SECONDARY,
            fontsize=6.6,
        )


def arrow(ax, start, end, color=FLOW_EDGE):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.9,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def main() -> None:
    width, height = 137.0, 80.0  # drawing units; 137 units = 5.4 in
    fig = plt.figure(figsize=(5.4, 5.4 * height / width))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    # classification path (left and centre)
    box(
        ax,
        1,
        68,
        93,
        11,
        "QuadraticMap  f = (g, h)",
        ["12 real coefficients: integers, fractions or floats"],
    )
    box(
        ax,
        1,
        51,
        93,
        11,
        "invariants",
        ["Jacobian J(f);  matrices \u03a6\u2081, \u03a6\u2082, \u03a8\u2081"],
    )
    box(
        ax,
        1,
        24.5,
        45,
        17.5,
        "exact backend",
        ["rational input;", "every test decided", "in \u211a (SymPy)"],
    )
    box(
        ax,
        49,
        24.5,
        45,
        17.5,
        "floating-point backend",
        ["exact orbit of the stored", "numbers; orbit at tolerance \u03c4", "(integer arithmetic)"],
    )
    box(
        ax,
        1,
        1,
        93,
        17.5,
        "ClassificationResult",
        [
            "orbit identifiers (complex and real)",
            "confidence: exact | certified | numerical | uncertain",
            "certificate: matrices, determinants, ranks; diagnostics: status of tests",
        ],
    )
    arrow(ax, (47.5, 68), (47.5, 62.4))
    arrow(ax, (23.5, 51), (23.5, 42.4))
    arrow(ax, (71.5, 51), (71.5, 42.4))
    arrow(ax, (23.5, 24.5), (23.5, 18.9))
    arrow(ax, (71.5, 24.5), (71.5, 18.9))
    ax.text(
        47.5,
        46.6,
        "classify(f, field=..., mode=...)",
        ha="center",
        va="center",
        color=INK,
        fontsize=6.6,
        family="DejaVu Sans Mono",
    )

    # components outside the classification path (right)
    box(
        ax,
        100,
        51,
        36,
        28,
        "derived geometry",
        [
            "critical set C(f):",
            "type of the conic, lines;",
            "ideals of the critical",
            "values and discriminant,",
            "exact (SymPy)",
        ],
        fill=AUX_FILL,
        edge=RULE,
    )
    box(
        ax,
        100,
        24.5,
        36,
        17.5,
        "orbit catalogue",
        ["21 normal forms;", "dimension, properness,", "complex preimages (μ)"],
        fill=AUX_FILL,
        edge=RULE,
    )
    box(
        ax,
        100,
        1,
        36,
        17.5,
        "affine tools",
        ["Affine2;", "composition L \u2218 f \u2218 R"],
        fill=AUX_FILL,
        edge=RULE,
    )
    arrow(ax, (94, 73.5), (99.6, 73.5), color=INK_SECONDARY)

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "Figure_1.pdf"
    fig.savefig(path)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
