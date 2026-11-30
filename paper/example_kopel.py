"""Worked example of Section 3.1 of the paper: Kopel's duopoly map (Figure 2).

    T(x, y) = ((1 - rho1) x + rho1 mu1 y (1 - y),  (1 - rho2) y + rho2 mu2 x (1 - x))

(a) The invariant functions of the package are applied to symbolic coefficients; the
    factorised determinants give the orbit for all parameter values.
(b) The exact classifier is run on a grid of rational parameter values.
(c) For rho1 = rho2 = 1/2, mu1 = mu2 = 3: type and equation of the critical set
    (compared with the hyperbola of Bischi and Kopel), polynomial of the critical
    values, its singular points (compared with their cusp point), and exact numbers
    of real preimages at three points.
(d) Figure 2: critical set and critical values.

Requires SymPy and matplotlib.

Usage:  python example_kopel.py
Output: output/example_kopel.json, output/Figure_2.pdf and a summary on stdout.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as Fr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp
from common import OUTPUT_DIR, save_json

from quadplane import (
    Coeffs,
    Field,
    Mode,
    QuadraticMap,
    classify,
    critical_analyze,
    critical_set,
    critical_values,
    jacobian_coeffs,
    phi1_det,
    phi2_det,
    psi1_matrix,
)

BLUE, INK, INK_SECONDARY, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def kopel(rho1, mu1, rho2, mu2) -> QuadraticMap:
    # coefficients of x^2, xy, y^2, x, y, 1
    g = Coeffs(0, 0, -rho1 * mu1, 1 - rho1, rho1 * mu1, 0)
    h = Coeffs(-rho2 * mu2, 0, 0, rho2 * mu2, 1 - rho2, 0)
    return QuadraticMap(g=g, h=h)


def symbolic_invariants() -> dict:
    rho1, rho2, mu1, mu2 = sp.symbols("rho1 rho2 mu1 mu2")
    f = kopel(rho1, mu1, rho2, mu2)
    j = jacobian_coeffs(f.g, f.h)
    psi = sp.Matrix(psi1_matrix(f.g, f.h))
    minors = [
        sp.factor(psi.extract([0, 1, 2], [c for c in range(4) if c != skip]).det())
        for skip in range(4)
    ]
    return {
        "det_phi1": str(sp.factor(phi1_det(j.a, j.b, j.c))),
        "det_phi2": str(sp.factor(phi2_det(j.a, j.b, j.c, j.d, j.e, j.f))),
        "minors_of_psi1": [str(m) for m in minors],
    }


def grid_classification() -> dict:
    rhos = [Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1), Fr(99, 100)]
    mus = [Fr(2), Fr(3), Fr(7, 2), Fr(4)]
    counts, mismatches = Counter(), 0
    for r1 in rhos:
        for r2 in rhos:
            for m1 in mus:
                for m2 in mus:
                    orbit = classify(
                        kopel(r1, m1, r2, m2), field=Field.REAL, mode=Mode.EXACT
                    ).orbit_id_real
                    expected = {0: "f1", 1: "f3", 2: "f4"}[(r1 == 1) + (r2 == 1)]
                    counts[orbit] += 1
                    mismatches += orbit != expected
    return {
        "parameter_values": sum(counts.values()),
        "orbits": dict(counts),
        "mismatches_with_the_rule": mismatches,
    }


def real_preimages(f: QuadraticMap, point) -> int:
    """Number of real solutions of f(x, y) = point (exact; h must be linear in y)."""
    x, y = sp.symbols("x y")
    g = sum(sp.Rational(c) * m for c, m in zip(f.g, (x**2, x * y, y**2, x, y, 1), strict=True))
    h = sum(sp.Rational(c) * m for c, m in zip(f.h, (x**2, x * y, y**2, x, y, 1), strict=True))
    y_of_x = sp.solve(sp.Eq(h, point[1]), y)[0]  # h is linear in y
    quartic = sp.Poly(sp.together(g.subs(y, y_of_x) - point[0]).as_numer_denom()[0], x)
    return int(quartic.count_roots())


def instance() -> tuple[dict, QuadraticMap]:
    alpha, mu = Fr(1, 2), Fr(3)
    f = kopel(alpha, mu, alpha, mu)
    conic = critical_analyze(f, field=Field.REAL, mode=Mode.EXACT)
    values = critical_values(f, field=Field.REAL, mode=Mode.EXACT)
    (curve,) = values.generators
    real_singular = [p for p in values.singularities if all(sp.im(c) == 0 for c in p)]
    k = (
        (alpha * (mu + 1) - 1) * (alpha * mu + 3 * (1 - alpha)) / (4 * alpha * mu)
    )  # cusp of Bischi and Kopel (2001), (B.6)
    # critical hyperbola of Bischi and Kopel (2001), (B.5): (x - 1/2)(y - 1/2) = c0
    c0 = (1 - alpha) ** 2 / (4 * alpha**2 * mu**2)
    hyperbola = (0, 1, 0, -Fr(1, 2), -Fr(1, 2), Fr(1, 4) - c0)  # x^2, xy, y^2, x, y, 1
    computed = tuple(Fr(str(v)) for v in critical_set(f, mode=Mode.EXACT).as_coeffs())
    factor = computed[1] / hyperbola[1]
    assert factor != 0 and all(c == factor * b for c, b in zip(computed, hyperbola, strict=True))
    assert len(real_singular) == 1 and all(c == sp.Rational(str(k)) for c in real_singular[0])
    points = {
        "(1/4, 1/4)": (sp.Rational(1, 4),) * 2,
        "(3/5, 3/5)": (sp.Rational(3, 5),) * 2,
        "(9/10, 9/10)": (sp.Rational(9, 10),) * 2,
    }
    data = {
        "parameters": "rho1 = rho2 = 1/2, mu1 = mu2 = 3",
        "orbit": classify(f, field=Field.REAL, mode=Mode.EXACT).orbit_id_real,
        "critical_set": conic.kind.value,
        "critical_set_equation_over_hyperbola_of_bischi_kopel": str(factor),
        "critical_values_polynomial": str(curve.as_expr()),
        "degree": int(curve.total_degree()),
        "irreducible_over_Q": bool(curve.is_irreducible),
        "singular_points": [str(p) for p in values.singularities],
        "real_singular_points": [str(p) for p in real_singular],
        "cusp_from_closed_formula": str((k, k)),
        "real_preimages": {name: real_preimages(f, p) for name, p in points.items()},
    }
    return data, f


def figure(f: QuadraticMap, preimages: dict) -> None:
    import numpy as np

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
            "ytick.major.size": 2.5,
        }
    )
    c0 = 1.0 / 36.0  # (x - 1/2)(y - 1/2) = (1 - rho1)(1 - rho2) / (4 rho1 rho2 mu1 mu2)
    t = np.concatenate([np.geomspace(1e-3, 3.0, 2000)])
    branches = [(0.5 + s * t, 0.5 + s * c0 / t) for s in (1.0, -1.0)]

    def evaluate(p, x, y):
        monomials = (x * x, x * y, y * y, x, y, 1.0)
        return sum(float(c) * m for c, m in zip(p, monomials, strict=True))

    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(5.4, 2.55),
        gridspec_kw={"wspace": 0.3, "left": 0.11, "right": 0.985, "top": 0.9, "bottom": 0.16},
    )
    for x, y in branches:
        left.plot(x, y, color=BLUE, linewidth=1.4, solid_capstyle="round")
        right.plot(
            evaluate(f.g, x, y),
            evaluate(f.h, x, y),
            color=BLUE,
            linewidth=1.4,
            solid_capstyle="round",
        )
    left.set_xlim(-0.5, 1.5)
    left.set_ylim(-0.5, 1.5)
    left.set_xlabel("x", color=INK_SECONDARY)
    left.set_ylabel("y", color=INK_SECONDARY)
    left.set_title("critical set C(T)", loc="left", color=INK, fontsize=7.5)
    right.set_xlim(-0.6, 1.1)
    right.set_ylim(-0.6, 1.1)
    right.set_xlabel("u", color=INK_SECONDARY)
    right.set_ylabel("v", color=INK_SECONDARY)
    right.set_title("critical values T(C(T))", loc="left", color=INK, fontsize=7.5)
    right.plot(
        [0.5],
        [0.5],
        marker="o",
        markersize=4.5,
        color=INK,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=5,
    )
    right.annotate("S", (0.5, 0.5), xytext=(0.40, 0.56), color=INK)
    marked = ((0.25, 0.25), (0.6, 0.6), (0.9, 0.9))
    for n, (px, py) in zip(preimages.values(), marked, strict=True):
        right.plot([px], [py], marker="o", markersize=2.6, color=INK_SECONDARY, zorder=4)
        right.annotate(str(n), (px, py), xytext=(px + 0.035, py - 0.075), color=INK)
    for ax in (left, right):
        ax.set_aspect("equal")
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    path = OUTPUT_DIR / "Figure_2.pdf"
    fig.savefig(path)
    print(f"written: {path}")


def main() -> None:
    symbolic = symbolic_invariants()
    grid = grid_classification()
    data, f = instance()
    path = save_json(
        "example_kopel", {"symbolic_invariants": symbolic, "grid": grid, "instance": data}
    )
    print("symbolic invariants:", symbolic)
    print("grid:", grid)
    for key, value in data.items():
        print(f"{key}: {value}")
    print(f"written: {path}")
    figure(f, data["real_preimages"])


if __name__ == "__main__":
    main()
