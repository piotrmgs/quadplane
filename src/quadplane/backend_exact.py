"""
Exact backend: SymPy-based predicates over the rational numbers.

Provided here:

* conversion of common numeric types to SymPy rationals without rounding,
* the exact rank of small matrices,
* the predicates used by the classification: a binary quadratic form is a
  square, a linear form divides a quadratic form, two plane vectors are
  parallel, and the sign of a rational number.

Nothing in this module uses a tolerance or a numerical approximation.  A value
that cannot be represented exactly is either reported as ``None`` (functions
ending in ``_maybe``) or rejected with an exception.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

from .cas import require_sympy, sympy_available
from .coef import Coeffs
from .exceptions import ExactConversionError
from .quadratic_map import QuadraticMap

Sym = Any


# ----------------------------- conversion to rationals -----------------------------


def to_rational_maybe(x: Any, *, max_denominator: int) -> Sym | None:
    """
    Convert ``x`` to a SymPy rational without rounding, or return ``None``.

    Accepted:

    * ``int`` and other integer types (e.g. NumPy integers),
    * ``fractions.Fraction``,
    * ``decimal.Decimal`` (the exact decimal value),
    * SymPy ``Integer`` / ``Rational``,
    * ``float`` and NumPy floats: only if finite and equal to a binary rational
      with denominator at most ``max_denominator``.

    A float such as ``0.1`` is *not* the rational 1/10; its exact binary value
    has a denominator of 2**55 and is rejected for the default bound.  No
    attempt is made to guess the intended rational.
    """
    if not sympy_available():
        return None
    sp = require_sympy()

    if isinstance(x, (sp.Integer, sp.Rational)):
        return sp.Rational(x)

    if isinstance(x, bool):
        return sp.Integer(int(x))
    if isinstance(x, int):
        return sp.Integer(x)
    if isinstance(x, Fraction):
        return sp.Rational(x.numerator, x.denominator)
    if isinstance(x, Decimal):
        if not x.is_finite():
            return None
        num, den = x.as_integer_ratio()
        return sp.Rational(num, den)

    # NumPy scalars are recognised without importing NumPy.
    if type(x).__module__ == "numpy":
        if isinstance(x, numbers.Integral):
            return sp.Integer(int(x))
        if isinstance(x, numbers.Real):
            x = float(x)

    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        num, den = x.as_integer_ratio()
        if den <= int(max_denominator):
            return sp.Rational(num, den)
        return None

    return None


def coeffs_to_QQ_maybe(c: Coeffs[Any], *, max_denominator: int) -> Coeffs[Sym] | None:
    """Convert the coefficients to SymPy rationals, or return ``None``."""
    vals = []
    for v in c.as_tuple():
        rv = to_rational_maybe(v, max_denominator=max_denominator)
        if rv is None:
            return None
        vals.append(rv)
    return Coeffs.from_iterable(vals)


def map_to_QQ_maybe(f: QuadraticMap[Any], *, max_denominator: int) -> QuadraticMap[Sym] | None:
    """Convert a map to SymPy rational coefficients, or return ``None``."""
    g = coeffs_to_QQ_maybe(f.g, max_denominator=max_denominator)
    if g is None:
        return None
    h = coeffs_to_QQ_maybe(f.h, max_denominator=max_denominator)
    if h is None:
        return None
    return QuadraticMap(g=g, h=h)


def require_QQ_map(f: QuadraticMap[Any], *, max_denominator: int) -> QuadraticMap[Sym]:
    """
    Convert a map to SymPy rational coefficients.

    Raises
    ------
    MissingOptionalDependencyError
        If SymPy is not installed.
    ExactConversionError
        If a coefficient cannot be converted without rounding.
    """
    require_sympy()
    q = map_to_QQ_maybe(f, max_denominator=max_denominator)
    if q is None:
        raise ExactConversionError.cannot_convert_to_QQ(
            operation="conversion of the map",
            max_denominator=max_denominator,
        )
    return q


# ----------------------------- polynomials over Q -----------------------------


@dataclass(frozen=True, slots=True)
class QQPolyContext:
    """The variables ``x``, ``y`` and the coefficient domain of Q[x, y]."""

    x: Sym
    y: Sym
    domain: Sym

    @classmethod
    def default(cls) -> QQPolyContext:
        sp = require_sympy()
        x, y = sp.symbols("x y")
        return cls(x=x, y=y, domain=sp.QQ)

    def gens(self) -> tuple[Sym, Sym]:
        return (self.x, self.y)


def poly_QQ(expr: Sym, *, ctx: QQPolyContext | None = None) -> Sym:
    """``expr`` as a SymPy ``Poly`` in Q[x, y]; raises ExactConversionError if impossible."""
    sp = require_sympy()
    if ctx is None:
        ctx = QQPolyContext.default()
    try:
        return sp.Poly(expr, ctx.x, ctx.y, domain=ctx.domain)
    except Exception as ex:
        raise ExactConversionError(
            "The expression is not a polynomial with rational coefficients.",
            hint="Provide rational coefficients.",
            context={"operation": "poly_QQ"},
        ) from ex


# ----------------------------- exact linear algebra -----------------------------


def rank_exact(matrix: Sequence[Sequence[Sym]]) -> int:
    """Rank of a matrix with rational entries."""
    sp = require_sympy()
    return int(sp.Matrix(matrix).rank())


# ----------------------------- predicates -----------------------------


def quadratic_form_discriminant(g2: Sequence[Sym]) -> Sym:
    """Discriminant ``b^2 - 4ac`` of the binary quadratic form ``a x^2 + b x y + c y^2``."""
    a, b, c = g2[0], g2[1], g2[2]
    return b * b - 4 * a * c


def is_quadratic_form_square(g2: Sequence[Sym]) -> bool:
    """A binary quadratic form is (a constant times) a square iff its discriminant is 0."""
    sp = require_sympy()
    disc = sp.simplify(quadratic_form_discriminant(g2))
    return bool(disc == 0)


def linear_divides_homog_quadratic(g2: Sequence[Sym], lin: Sequence[Sym]) -> bool:
    """The nonzero linear form ``d x + e y`` divides ``a x^2 + b x y + c y^2``
    iff the form vanishes at ``(e, -d)``, i.e. ``a e^2 - b d e + c d^2 = 0``.

    The zero linear form divides nothing.
    """
    sp = require_sympy()
    a, b, c = g2[0], g2[1], g2[2]
    d, e = lin[0], lin[1]
    if sp.simplify(d) == 0 and sp.simplify(e) == 0:
        return False
    val = a * e * e - b * d * e + c * d * d
    return bool(sp.simplify(val) == 0)


def are_parallel_2d(v: Sequence[Sym], w: Sequence[Sym]) -> bool:
    """Two plane vectors are parallel iff their cross product vanishes."""
    sp = require_sympy()
    v0, v1 = v[0], v[1]
    w0, w1 = w[0], w[1]
    cross = v0 * w1 - v1 * w0
    return bool(sp.simplify(cross) == 0)


def sign_in_QQ(q: Sym) -> int | None:
    """Sign (-1, 0, 1) of a rational number; ``None`` if ``q`` is not rational."""
    sp = require_sympy()
    try:
        qq = sp.Rational(q)
    except Exception:
        return None

    if qq > 0:
        return 1
    if qq < 0:
        return -1
    return 0


__all__ = [
    "QQPolyContext",
    "are_parallel_2d",
    "coeffs_to_QQ_maybe",
    "is_quadratic_form_square",
    "linear_divides_homog_quadratic",
    "map_to_QQ_maybe",
    "poly_QQ",
    "quadratic_form_discriminant",
    "rank_exact",
    "require_QQ_map",
    "sign_in_QQ",
    "to_rational_maybe",
]
