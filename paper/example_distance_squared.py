"""Scan of a family from the literature (Section 4 of the paper).

Generalized distance-squared mappings of the plane (Ichiki, Nishimura, Oset Sinha and
Ruas, Adv. Geom. 16 (2016) 189-198):

    G(x, y) = (a00 (x - x0)^2 + a01 (y - y0)^2,  a10 (x - x1)^2 + a11 (y - y1)^2),

with a matrix A = (aij) with nonzero entries and points p0 = (x0, y0), p1 = (x1, y1).
The script classifies all members with a matrix of rank two with entries in
{-2, -1, 1, 2}, p0 = (0, 0) and ten points p1, and compares the orbit with the rule

    (x0 - x1)(y0 - y1) != 0             ->  f1
    (x0 - x1)(y0 - y1) = 0, p0 != p1     ->  f3
    p0 = p1                              ->  f4

Usage:  python example_distance_squared.py
Output: output/example_distance_squared.json and a summary on stdout.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as Fr
from itertools import product

from common import save_json

from quadplane import Coeffs, Field, Mode, QuadraticMap, classify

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


def main() -> None:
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
            "maps": sum(counts.values()),
            "orbits": table,
            "mismatches_with_the_rule": len(mismatches),
        },
    )
    print(f"maps classified: {sum(counts.values())}")
    for key, n in table.items():
        print(f"  {key}: {n}")
    print(f"mismatches with the rule: {len(mismatches)}")
    print(f"written: {path}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
