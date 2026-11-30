"""Check of the exact critical values and discriminants on non-canonical inputs.

For f' = L o f o R the critical values satisfy f'(C(f')) = L(f(C(f))), and the same
holds for the discriminant.  For random rational conjugates f' of every real normal
form f the script checks, with Groebner bases, that the ideal returned by the package
for f' is the image under L of the ideal returned for f, and that its generators vanish
at exact critical values L(f(p)), p a rational point of C(f).

Usage:  python check_geometry.py [conjugates_per_form]
Output: output/check_geometry.json and a summary on stdout.
"""

from __future__ import annotations

import random
import sys
from fractions import Fraction as Fr

import sympy as sp
from common import compose, random_affine, save_json, to_map

from quadplane import (
    ORBIT_IDS_REAL,
    Field,
    Mode,
    critical_values,
    discriminant,
    orbit_representative,
)

SEED = 20261130


def normal_form(oid):
    rep = orbit_representative(oid)
    return (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))


def evaluate(p, x, y):
    a, b, c, d, e, f = p
    return a * x * x + b * x * y + c * y * y + d * x + e * y + f


def jacobian(f, x, y):
    (a1, b1, c1, d1, e1, _), (a2, b2, c2, d2, e2, _) = f
    gx, gy = 2 * a1 * x + b1 * y + d1, b1 * x + 2 * c1 * y + e1
    hx, hy = 2 * a2 * x + b2 * y + d2, b2 * x + 2 * c2 * y + e2
    return gx * hy - gy * hx


def rational_critical_points(f, limit=12):
    """Some rational points of C(f), found by scanning a small grid of rational numbers."""
    grid = sorted({Fr(p, q) for p in range(-6, 7) for q in (1, 2, 3, 4)})
    points = [(x, y) for x in grid for y in grid if jacobian(f, x, y) == 0]
    step = max(1, len(points) // limit)
    return points[::step][:limit]


def rational(q: Fr):
    return sp.Rational(q.numerator, q.denominator)


def image_ideal(generators, L):
    """Reduced Groebner basis of { p(L(u, v)) : p in generators } in Q[u, v]."""
    u, v = sp.symbols("u v")
    (l11, l12), (l21, l22) = L[0]
    t1, t2 = L[1]
    lu = rational(l11) * u + rational(l12) * v + rational(t1)
    lv = rational(l21) * u + rational(l22) * v + rational(t2)
    exprs = []
    for p in generators:
        expr = p.as_expr() if hasattr(p, "as_expr") else sp.sympify(p)
        gu, gv = p.gens if hasattr(p, "gens") else (u, v)
        exprs.append(sp.expand(expr.subs({gu: lu, gv: lv}, simultaneous=True)))
    if not exprs or all(e == 0 for e in exprs):
        return ()
    return tuple(sp.groebner(exprs, u, v, order="lex", domain="QQ").exprs)


def basis(generators):
    identity = (((Fr(1), Fr(0)), (Fr(0), Fr(1))), (Fr(0), Fr(0)))
    return image_ideal(generators, identity)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    rng = random.Random(SEED)
    functions = {
        "critical_values (real)": lambda m: critical_values(m, field=Field.REAL, mode=Mode.EXACT),
        "discriminant (complex)": lambda m: discriminant(m, field=Field.COMPLEX, mode=Mode.EXACT),
    }
    counts = {name: {"conjugates": 0, "ideal_is_image_under_L": 0} for name in functions}
    points_tested = points_ok = 0
    failures = []
    for oid in ORBIT_IDS_REAL:
        f = normal_form(oid)
        reference = {name: basis(fn(to_map(f)).generators) for name, fn in functions.items()}
        points = rational_critical_points(f)
        for _ in range(n):
            L, R = random_affine(rng), random_affine(rng)
            conj = to_map(compose(L, f, R))
            for name, fn in functions.items():
                generators = fn(conj).generators
                counts[name]["conjugates"] += 1
                # p in I(f')  <=>  p o L in I(f)
                same = image_ideal(generators, L) == reference[name]
                counts[name]["ideal_is_image_under_L"] += same
                if not same:
                    failures.append((oid, name))
                if name.startswith("critical_values"):
                    (l11, l12), (l21, l22) = L[0]
                    for x, y in points:
                        gu, gv = evaluate(f[0], x, y), evaluate(f[1], x, y)
                        cu, cv = l11 * gu + l12 * gv + L[1][0], l21 * gu + l22 * gv + L[1][1]
                        values = [
                            p.as_expr().subs(
                                dict(zip(p.gens, (rational(cu), rational(cv)), strict=True))
                            )
                            for p in generators
                        ]
                        points_tested += 1
                        points_ok += all(val == 0 for val in values)
    summary = {
        "seed": SEED,
        "conjugates_per_form": n,
        "counts": counts,
        "exact_critical_values_tested": points_tested,
        "exact_critical_values_on_returned_set": points_ok,
        "failures": failures,
    }
    path = save_json("check_geometry", summary)
    for name, c in counts.items():
        print(
            f"{name}: ideal of L o f o R is the image under L of the ideal of f for "
            f"{c['ideal_is_image_under_L']} of {c['conjugates']} conjugates"
        )
    print(f"generators vanish at {points_ok} of {points_tested} exact critical values")
    print(f"written: {path}")
    if failures or points_ok != points_tested:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
