"""A family from the literature (Section 4 of the paper).

Generalized distance-squared mappings of the plane (Ichiki, Nishimura, Oset Sinha and
Ruas, Adv. Geom. 16 (2016) 189-198):

    G(x, y) = (a00 (x - x0)^2 + a01 (y - y0)^2,  a10 (x - x1)^2 + a11 (y - y1)^2),

with a matrix A = (aij) with nonzero entries and points p0 = (x0, y0), p1 = (x1, y1).

(a) Symbolic: the invariant functions of the package are applied to the coefficients of
    G with symbols a00, ..., y1 (as for Kopel's map in example_kopel.py).  The factorised
    det Phi1, det Phi2 and 3x3 minors of Psi1 give, by Table 2 of the paper, for all real
    parameter values with a00 a01 a10 a11 != 0 and det A != 0, the rule

    (x0 - x1)(y0 - y1) != 0             ->  f1
    (x0 - x1)(y0 - y1) = 0, p0 != p1     ->  f3
    p0 = p1                              ->  f4

    The script checks the factorisations that this conclusion uses.
(b) Scan (a check of (a) with the exact classifier): all members with a matrix of rank
    two with entries in {-2, -1, 1, 2}, p0 = (0, 0) and ten points p1: seven in general
    position, two on the lines x1 = x0 or y1 = y0, and p1 = p0.

Usage:  python example_distance_squared.py
Output: output/example_distance_squared.json and a summary on stdout.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as Fr
from itertools import product

import sympy as sp
from common import save_json

from quadplane import (
    Coeffs,
    Field,
    Mode,
    QuadraticMap,
    classify,
    jacobian_coeffs,
    phi1_det,
    phi2_det,
    psi1_matrix,
)

ENTRIES = (-2, -1, 1, 2)
P0 = (Fr(0), Fr(0))
POINTS = [
    (Fr(1), Fr(1)),
    (Fr(2), Fr(-1)),
    (Fr(-1), Fr(3)),
    (Fr(1, 2), Fr(2, 3)),
    (Fr(3), Fr(1)),
    (Fr(-2), Fr(-5)),
    (Fr(7, 3), Fr(-1, 4)),  # general position
    (Fr(1), Fr(0)),
    (Fr(0), Fr(-2)),  # on the lines x1 = x0 or y1 = y0
    (Fr(0), Fr(0)),  # p1 = p0
]


def component(ax, ay, px, py) -> Coeffs:
    """ax (x - px)^2 + ay (y - py)^2 as coefficients of x^2, xy, y^2, x, y, 1."""
    return Coeffs(ax, 0, ay, -2 * ax * px, -2 * ay * py, ax * px * px + ay * py * py)


def symbolic() -> dict:
    a00, a01, a10, a11, x0, y0, x1, y1 = sp.symbols("a00 a01 a10 a11 x0 y0 x1 y1")
    f = QuadraticMap(g=component(a00, a01, x0, y0), h=component(a10, a11, x1, y1))
    j = jacobian_coeffs(f.g, f.h)
    det_a = a00 * a11 - a01 * a10
    det1 = sp.factor(phi1_det(j.a, j.b, j.c))
    det2 = sp.factor(phi2_det(j.a, j.b, j.c, j.d, j.e, j.f))
    psi = sp.Matrix(psi1_matrix(f.g, f.h))
    minors = [
        sp.factor(psi.extract([0, 1, 2], [c for c in range(4) if c != skip]).det())
        for skip in range(4)
    ]
    # The facts used for the rule in the docstring:
    assert sp.expand(det1 + 16 * det_a**2) == 0  # det Phi1 = -16 (det A)^2 < 0
    assert sp.expand(det2 + 128 * a00 * a01 * a10 * a11 * det_a * (x0 - x1) * (y0 - y1)) == 0
    assert sp.expand(minors[0] + 8 * a01 * a10 * a11 * (y0 - y1)) == 0
    assert sp.expand(minors[1] + 8 * a00 * a10 * a11 * (x0 - x1)) == 0
    return {
        "det_phi1": str(det1),
        "det_phi2": str(det2),
        "minors_of_psi1": [str(m) for m in minors],
    }


def main() -> None:
    invariants = symbolic()
    counts, mismatches = Counter(), []
    for a00, a01, a10, a11 in product(ENTRIES, repeat=4):
        if a00 * a11 - a01 * a10 == 0:
            continue
        for p1 in POINTS:
            g = QuadraticMap(g=component(a00, a01, *P0), h=component(a10, a11, *p1))
            orbit = classify(g, field=Field.REAL, mode=Mode.EXACT).orbit_id_real
            if p1 == P0:
                position, expected = "p0 = p1", "f4"
            elif (P0[0] - p1[0]) * (P0[1] - p1[1]) == 0:
                position, expected = "special position", "f3"
            else:
                position, expected = "general position", "f1"
            counts[(position, orbit)] += 1
            if orbit != expected:
                mismatches.append((a00, a01, a10, a11, p1, orbit))
    table = {f"{position}: {orbit}": n for (position, orbit), n in sorted(counts.items())}
    path = save_json(
        "example_distance_squared",
        {
            "symbolic_invariants": invariants,
            "maps": sum(counts.values()),
            "orbits": table,
            "mismatches_with_the_rule": len(mismatches),
        },
    )
    print(f"symbolic invariants: {invariants}")
    print(f"maps classified: {sum(counts.values())}")
    for key, n in table.items():
        print(f"  {key}: {n}")
    print(f"mismatches with the rule: {len(mismatches)}")
    print(f"written: {path}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
