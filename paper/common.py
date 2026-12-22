"""Helpers shared by the scripts in this folder.

A quadratic polynomial a*x^2 + b*x*y + c*y^2 + d*x + e*y + f is stored as the tuple
(a, b, c, d, e, f) and a map f = (g, h) as a pair of such tuples.  An affine map
z -> M z + t is stored as (M, t) with M a 2x2 nested tuple.

The composition L o f o R is implemented here from scratch with exact rational
arithmetic, so that the checks in this folder do not depend on the composition code
of the package they are testing.
"""

from __future__ import annotations

import json
import platform
import random
import sys
from fractions import Fraction as Fr
from functools import cache
from pathlib import Path

import quadplane
from quadplane import Coeffs, Field, QuadraticMap

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# ----------------------------------------------------------------------------
# Exact composition L o f o R
# ----------------------------------------------------------------------------
def precompose(p, R):
    """Coefficients of p(R(x, y)) for a quadratic polynomial p and an affine map R."""
    a, b, c, d, e, f = p
    (r11, r12), (r21, r22) = R[0]
    s1, s2 = R[1]
    # x -> r11 x + r12 y + s1,  y -> r21 x + r22 y + s2
    return (
        a * r11 * r11 + b * r11 * r21 + c * r21 * r21,
        2 * a * r11 * r12 + b * (r11 * r22 + r12 * r21) + 2 * c * r21 * r22,
        a * r12 * r12 + b * r12 * r22 + c * r22 * r22,
        2 * a * r11 * s1 + b * (r11 * s2 + r21 * s1) + 2 * c * r21 * s2 + d * r11 + e * r21,
        2 * a * r12 * s1 + b * (r12 * s2 + r22 * s1) + 2 * c * r22 * s2 + d * r12 + e * r22,
        a * s1 * s1 + b * s1 * s2 + c * s2 * s2 + d * s1 + e * s2 + f,
    )


def compose(L, f, R):
    """Return L o f o R for a pair f = (g, h) of coefficient tuples."""
    g = precompose(f[0], R)
    h = precompose(f[1], R)
    (l11, l12), (l21, l22) = L[0]
    t1, t2 = L[1]
    new_g = tuple(l11 * u + l12 * v for u, v in zip(g, h, strict=True))
    new_h = tuple(l21 * u + l22 * v for u, v in zip(g, h, strict=True))
    return ((*new_g[:5], new_g[5] + t1), (*new_h[:5], new_h[5] + t2))


# ----------------------------------------------------------------------------
# Random data (always from an explicitly seeded generator)
# ----------------------------------------------------------------------------
def random_rational(rng: random.Random, num: int = 6, den: int = 5) -> Fr:
    return Fr(rng.randint(-num, num), rng.randint(1, den))


def random_affine(rng: random.Random, num: int = 6, den: int = 5):
    """Random invertible affine map with rational entries p/q, |p| <= num, 1 <= q <= den."""
    while True:
        m = tuple(tuple(random_rational(rng, num, den) for _ in range(2)) for _ in range(2))
        if m[0][0] * m[1][1] - m[0][1] * m[1][0] != 0:
            return (m, (random_rational(rng, num, den), random_rational(rng, num, den)))


def random_conjugate(f, rng: random.Random, num: int = 6, den: int = 5):
    """L o f o R for random rational affine maps L and R."""
    return compose(random_affine(rng, num, den), f, random_affine(rng, num, den))


# ----------------------------------------------------------------------------
# Conversions to and from the package's types
# ----------------------------------------------------------------------------
def to_map(f, convert=None) -> QuadraticMap:
    """Build a quadplane.QuadraticMap from a pair of coefficient tuples."""
    conv = convert if convert is not None else (lambda v: v)
    return QuadraticMap(Coeffs(*map(conv, f[0])), Coeffs(*map(conv, f[1])))


def from_map(qm: QuadraticMap, convert=Fr):
    """Pair of coefficient tuples of a quadplane.QuadraticMap."""
    return (tuple(convert(v) for v in qm.g.as_tuple()), tuple(convert(v) for v in qm.h.as_tuple()))


def exact_value_of_floats(f):
    """The rational numbers represented exactly by the binary floating-point coefficients."""
    return tuple(tuple(Fr(float(v)) for v in p) for p in f)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def environment() -> dict:
    try:
        import sympy

        sympy_version = sympy.__version__
    except ImportError:  # the exact backend is optional
        sympy_version = None
    return {
        "quadplane": quadplane.__version__,
        "python": platform.python_version(),
        "sympy": sympy_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def save_json(name: str, data: dict) -> Path:
    """Write output/<name>.json (with the software environment) and return its path."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"{name}.json"
    payload = {"script": Path(sys.argv[0]).name, "environment": environment(), **data}
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path


# ----------------------------------------------------------------------------
# Thin wrappers around the public API used by several scripts
# ----------------------------------------------------------------------------
def exact_orbit(f, field) -> str:
    """Orbit of a map with rational coefficients, decided by the exact backend."""
    from quadplane import Mode, classify

    return classify(to_map(f), field=field, mode=Mode.EXACT).best_orbit_id()


def float_outcome(f, field):
    """(reported orbit, confidence, exact orbit of the stored numbers) in floating-point mode."""
    from quadplane import Mode, classify

    result = classify(to_map(f, float), field=field, mode=Mode.FLOAT)
    return result.best_orbit_id(), result.confidence.value, result.exact_orbit_id()


def complex_id(orbit_id: str) -> str:
    """Complex orbit containing a real orbit (drops the suffix of the second real form)."""
    return orbit_id.removesuffix("_0")


# Closure order of the complex orbits: COVERS[a] lists orbits b of the next lower level with b
# contained in the closure of a.  Sources: Fig. 1 of Farnik and Jelonek (2017) and, for f5 -> f9,
# f6 -> f10 and f8 -> f10, the families CLOSURE_FAMILIES.
# These are relations between COMPLEX orbits; relations between real orbits are not used.
COVERS = {
    "f1": ("f2", "f3"),
    "f2": ("f5", "f7"),
    "f3": ("f4", "f5", "f7"),
    "f4": ("f6", "f9"),
    "f5": ("f6", "f8", "f9"),
    "f6": ("f10", "f11", "f13"),
    "f7": ("f8", "f9"),
    "f8": ("f10", "f11", "f13"),
    "f9": ("f10",),
    "f10": ("f11", "f12", "f14"),
    "f11": ("f15",),
    "f12": ("f16",),
    "f13": ("f14",),
    "f14": ("f15",),
    "f15": ("f16",),
    "f16": ("f17",),
    "f17": (),
}


# (big, small): maps that lie in the orbit big for e != 0 and in the orbit small for e = 0.
# For e != 0 the members of a family are equivalent to each other (replace x by x/e, then y by
# y + (1 - 1/e^2) x in the last two, and take linear combinations of the components).
CLOSURE_FAMILIES = {
    ("f5", "f9"): lambda e: ((1, 0, 0, 0, 0, 0), (0, e, 0, 0, 1, 0)),  # (x^2, y + e xy)
    # (x + e x^2/2, y + e xy + x^2/2)
    ("f6", "f10"): lambda e: ((e / 2, 0, 0, 1, 0, 0), (Fr(1, 2), e, 0, 0, 1, 0)),
    ("f8", "f10"): lambda e: ((0, 0, 0, 1, 0, 0), (1, e, 0, 0, 1, 0)),  # (x, x^2 + y + e xy)
}


@cache
def check_closure_families() -> None:
    """Verify CLOSURE_FAMILIES with the exact backend (runs once)."""
    for (big, small), family in CLOSURE_FAMILIES.items():
        assert small in COVERS[big]
        assert exact_orbit(family(Fr(0)), Field.COMPLEX) == small
        assert all(exact_orbit(family(Fr(1, 10**k)), Field.COMPLEX) == big for k in range(10))


def in_complex_closure(small: str, big: str) -> bool:
    """
    Is the complex orbit of `small` contained in the closure of the complex orbit of `big`?

    Real orbit identifiers are first replaced by their complex orbits (suffix _0 dropped),
    so the answer concerns complex orbits only.
    """
    check_closure_families()
    small, big = complex_id(small), complex_id(big)
    if small == big:
        return True
    return any(in_complex_closure(small, mid) for mid in COVERS[big])


# ----------------------------------------------------------------------------
# The bound of Section 2.2, re-implemented: a quantity q is carried as
# (q(z), [theta_i dq/dz_i (z)], omega(q), rho(q)) in the notation of the paper; the scripts
# name the first-order term omega "sigma" in their JSON output.  The values may be fractions
# or, for the worked example, SymPy expressions in the tolerance.
# ----------------------------------------------------------------------------
def q_coefficient(value, i, radius, n=10):
    """The coefficient z_i: gradient theta_i e_i, omega = theta_i, rho = 0."""
    w = [0] * n
    w[i] = radius
    return (value, w, radius, 0)


def q_add(x, y, sign=1):
    w = [a + sign * b for a, b in zip(x[1], y[1], strict=True)]
    return (x[0] + sign * y[0], w, sum(abs(a) for a in w), x[3] + y[3])


def q_scale(k, x):
    return (k * x[0], [k * a for a in x[1]], abs(k) * x[2], abs(k) * x[3])


def q_mul(x, y, parts=None, name=""):
    """rho(ab) = |a(z)| rho(b) + |b(z)| rho(a) + Delta(a) Delta(b); the three terms are
    stored in parts[name] if parts is given."""
    w = [x[0] * b + y[0] * a for a, b in zip(x[1], y[1], strict=True)]
    terms = (abs(x[0]) * y[3], abs(y[0]) * x[3], (x[2] + x[3]) * (y[2] + y[3]))
    if parts is not None:
        parts[name] = terms
    return (x[0] * y[0], w, sum(abs(a) for a in w), sum(terms))


def jacobian_with_bounds(z, radii):
    """A, ..., F as quantities, by the formulas used by quadplane."""
    q = [q_coefficient(v, i, r) for i, (v, r) in enumerate(zip(z, radii, strict=True))]
    a1, b1, c1, d1, e1, a2, b2, c2, d2, e2 = q

    def det2(a, b, c, d):
        return q_add(q_mul(a, d), q_mul(b, c), -1)

    A = q_scale(2, det2(a1, b1, a2, b2))
    B = q_scale(4, det2(a1, c1, a2, c2))
    C = q_scale(2, det2(b1, c1, b2, c2))
    D = q_add(
        q_add(q_scale(2, q_mul(a1, e2)), q_mul(d1, b2)),
        q_add(q_scale(2, q_mul(a2, e1)), q_mul(d2, b1)),
        -1,
    )
    E = q_add(
        q_add(q_scale(2, q_mul(d1, c2)), q_mul(b1, e2)),
        q_add(q_scale(2, q_mul(d2, c1)), q_mul(b2, e1)),
        -1,
    )
    F = det2(d1, e1, d2, e2)
    return A, B, C, D, E, F


def det_phi1_with_bound(jac):
    A, B, C = jac[:3]
    return q_add(q_scale(4, q_mul(A, C)), q_mul(B, B), -1)


def det_phi2_with_bound(jac, parts=None):
    """2 [A (4CF - E^2) + B (DE - BF) - C D^2]; parts collects the terms of rho."""
    A, B, C, D, E, F = jac
    inner1 = q_add(q_scale(4, q_mul(C, F, parts, "C*F")), q_mul(E, E, parts, "E*E"), -1)
    t1 = q_mul(A, inner1, parts, "A*(4CF-E^2)")
    inner2 = q_add(q_mul(D, E, parts, "D*E"), q_mul(B, F, parts, "B*F"), -1)
    t2 = q_mul(B, inner2, parts, "B*(DE-BF)")
    t3 = q_mul(C, q_mul(D, D, parts, "D*D"), parts, "C*D^2")
    return q_scale(2, q_add(q_add(t1, t2), t3, -1))


def degenerate_parabola_with_bound(jac):
    """The pair (BD - 2AE, 2CD - BE) tested on the branch det Phi1 = 0, (A, B, C) != 0."""
    A, B, C, D, E, _ = jac
    return (
        q_add(q_mul(B, D), q_scale(2, q_mul(A, E)), -1),
        q_add(q_scale(2, q_mul(C, D)), q_mul(B, E), -1),
    )


# ----------------------------------------------------------------------------
# det Phi2 and its change on a perturbation box (used for the orbit f15)
# ----------------------------------------------------------------------------
def jacobian_coefficients(z):
    """(A, B, C, D, E, F) of J(f) for the non-constant coefficients z = (a1..e1, a2..e2)."""
    a1, b1, c1, d1, e1, a2, b2, c2, d2, e2 = z
    return (
        2 * (a1 * b2 - a2 * b1),
        4 * (a1 * c2 - a2 * c1),
        2 * (b1 * c2 - b2 * c1),
        2 * (a1 * e2 - a2 * e1) + d1 * b2 - d2 * b1,
        2 * (d1 * c2 - d2 * c1) + b1 * e2 - b2 * e1,
        d1 * e2 - d2 * e1,
    )


def det_phi2(z):
    """det Phi2 = 2 [A (4CF - E^2) + B (DE - BF) - C D^2] (the formula used by quadplane)."""
    A, B, C, D, E, F = jacobian_coefficients(z)
    return 2 * (A * (4 * C * F - E * E) + B * (D * E - B * F) - C * D * D)


def box_radii(z, tol):
    """Radii of the perturbation box: tol times the largest |coefficient| of g, of h."""
    sg, sh = max(abs(v) for v in z[:5]), max(abs(v) for v in z[5:])
    return [tol * sg] * 5 + [tol * sh] * 5


def taylor_change_bound(z, radii):
    """
    Bound on |det Phi2(z + d) - det Phi2(z)| over the box |d_i| <= radii[i].

    The polynomial det Phi2(z + d) is expanded exactly in d (SymPy, rational arithmetic);
    the bound is the sum of |c_alpha| radii^alpha over its monomials d^alpha of degree
    >= 1 (a centred form).  Returns the bound and its parts by degree, as fractions.
    """
    import sympy as sp

    d = sp.symbols("d0:10")
    shifted = [sp.Rational(v.numerator, v.denominator) + di for v, di in zip(z, d, strict=True)]
    poly = sp.Poly(sp.expand(det_phi2(shifted)), *d, domain="QQ")
    by_degree: dict[int, Fr] = {}
    for monomial, coeff in poly.terms():
        degree = sum(monomial)
        if degree == 0:
            continue
        term = abs(Fr(int(coeff.p), int(coeff.q)))
        for r, k in zip(radii, monomial, strict=True):
            term *= r**k
        by_degree[degree] = by_degree.get(degree, Fr(0)) + term
    return sum(by_degree.values(), Fr(0)), dict(sorted(by_degree.items()))
