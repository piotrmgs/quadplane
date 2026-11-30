"""Critical set, critical values and discriminant of a map (exact mode).

Run from the repository root, after installing the package (see README.md):

    python examples/03_critical_values.py

Requires SymPy.
"""

from __future__ import annotations

import sympy as sp

from quadplane import (
    Field,
    Mode,
    classify,
    critical_analyze,
    critical_values,
    discriminant,
    map_from_expr,
)
from quadplane.cas import expr_from_map, jacobian_expr


def main() -> None:
    x, y, u, v = sp.symbols("x y u v")

    f = map_from_expr("6*x^2 + 8*x*y + 3*y^2 + 5*x + 5*y + 3", "-3*x^2 - 2*x*y + 7*x + 4*y - 4")
    print("map:", f)
    print("orbit:", classify(f, mode=Mode.EXACT).best_orbit_id())

    # Critical set: the conic J(f) = 0.
    crit = critical_analyze(f, field=Field.REAL)
    print("\nJacobian:", jacobian_expr(f, x, y))
    print("critical set:", crit.kind.value)

    # Critical values: an equation of the closure of f(C(f)) in the (u, v)-plane.
    cv = critical_values(f)
    (p,) = cv.generators
    print("\ncritical values:", cv.kind.value, "of degree", cv.degree)
    print("equation:", p.as_expr(), "= 0")
    print("singular points:")
    for point in cv.singularities:
        print("   ", point)

    # Check: p(g, h) is divisible by J, i.e. p vanishes on f(C(f)).
    g, h = expr_from_map(f, x, y)
    value = sp.expand(p.as_expr().subs({u: g, v: h}, simultaneous=True))
    print("p(g, h) mod J =", sp.rem(value, jacobian_expr(f, x, y), x, y))

    # A map that is not proper: over C the discriminant also contains the points
    # over which preimages escape to infinity.
    f5 = map_from_expr("x^2 - x", "x*y")
    print("\nmap:", f5)
    cv = critical_values(f5)
    print("critical values:", [q.as_expr() for q in cv.generators])
    print("   curve:", cv.principal_curve.as_expr(), "= 0, isolated points:", cv.isolated_points)
    disc = discriminant(f5, field=Field.COMPLEX)
    print("discriminant over C:", [q.as_expr() for q in disc.generators])


if __name__ == "__main__":
    main()
