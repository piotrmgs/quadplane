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
from pathlib import Path

import quadplane
from quadplane import Coeffs, QuadraticMap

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


# Closure order of the complex orbits, transcribed from Fig. 1 of Farnik and Jelonek (2017):
# COVERS[a] lists the orbits b of the next lower level with b contained in the closure of a.
COVERS = {
    "f1": ("f2", "f3"),
    "f2": ("f5", "f7"),
    "f3": ("f4", "f5", "f7"),
    "f4": ("f6", "f9"),
    "f5": ("f6", "f8"),
    "f6": ("f11", "f13"),
    "f7": ("f8", "f9"),
    "f8": ("f11", "f13"),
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


def in_closure(small: str, big: str) -> bool:
    """Is the complex orbit `small` contained in the closure of the complex orbit `big`?"""
    small, big = complex_id(small), complex_id(big)
    if small == big:
        return True
    return any(in_closure(small, mid) for mid in COVERS[big])
