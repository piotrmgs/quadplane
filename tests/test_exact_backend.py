"""Exact predicates and conversions (SymPy rationals)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from quadplane import Coeffs, ExactConversionError, QuadraticMap
from quadplane.backend_exact import (
    QQPolyContext,
    are_parallel_2d,
    coeffs_to_QQ_maybe,
    is_quadratic_form_square,
    linear_divides_homog_quadratic,
    map_to_QQ_maybe,
    poly_QQ,
    quadratic_form_discriminant,
    rank_exact,
    require_QQ_map,
    sign_in_QQ,
    to_rational_maybe,
)

sp = pytest.importorskip("sympy")

BOUND = 1 << 20


def test_conversion_to_rationals_never_rounds() -> None:
    assert to_rational_maybe(3, max_denominator=BOUND) == sp.Integer(3)
    assert to_rational_maybe(True, max_denominator=BOUND) == sp.Integer(1)
    assert to_rational_maybe(Fraction(3, 7), max_denominator=BOUND) == sp.Rational(3, 7)
    assert to_rational_maybe(Decimal("0.25"), max_denominator=BOUND) == sp.Rational(1, 4)
    assert to_rational_maybe(Decimal("0.1"), max_denominator=BOUND) == sp.Rational(1, 10)
    assert to_rational_maybe(sp.Rational(5, 9), max_denominator=BOUND) == sp.Rational(5, 9)
    assert to_rational_maybe(0.5, max_denominator=BOUND) == sp.Rational(1, 2)
    assert to_rational_maybe(-0.375, max_denominator=BOUND) == sp.Rational(-3, 8)

    # 0.1 is the binary number 3602879701896397 / 2**55.
    assert to_rational_maybe(0.1, max_denominator=BOUND) is None
    assert to_rational_maybe(0.1, max_denominator=2**55) == sp.Rational(3602879701896397, 2**55)

    for value in (float("nan"), float("inf"), "1/2", None, 1 + 2j, sp.sqrt(2), sp.Float(0.5)):
        assert to_rational_maybe(value, max_denominator=BOUND) is None


def test_numpy_scalars_are_accepted() -> None:
    np = pytest.importorskip("numpy")
    assert to_rational_maybe(np.int32(-4), max_denominator=BOUND) == sp.Integer(-4)
    assert to_rational_maybe(np.float32(0.75), max_denominator=BOUND) == sp.Rational(3, 4)
    assert to_rational_maybe(np.float64(0.1), max_denominator=BOUND) is None


def test_map_conversion() -> None:
    f = QuadraticMap(g=Coeffs(1, 0.5, Fraction(1, 3), 0, 0, 0), h=Coeffs(0, 0, 0, 1, 0, 0))
    q = require_QQ_map(f, max_denominator=BOUND)
    assert q.g.as_tuple() == (1, sp.Rational(1, 2), sp.Rational(1, 3), 0, 0, 0)
    assert all(isinstance(c, sp.Rational) for c in q.g.as_tuple() + q.h.as_tuple())
    assert map_to_QQ_maybe(f, max_denominator=BOUND) == q
    assert coeffs_to_QQ_maybe(f.h, max_denominator=BOUND) == q.h

    bad = QuadraticMap(g=Coeffs(0.1, 0, 0, 0, 0, 0), h=Coeffs(0, 0, 0, 0, 0, 0))
    assert map_to_QQ_maybe(bad, max_denominator=BOUND) is None
    with pytest.raises(ExactConversionError) as excinfo:
        require_QQ_map(bad, max_denominator=BOUND)
    assert "without rounding" in str(excinfo.value)
    assert excinfo.value.context["max_denominator"] == BOUND


def test_polynomials_over_the_rationals() -> None:
    ctx = QQPolyContext.default()
    x, y = ctx.gens()
    P = poly_QQ(2 * x * y + sp.Rational(1, 3), ctx=ctx)
    assert P.domain == sp.QQ
    assert poly_QQ(x**2).gens == (x, y)
    with pytest.raises(ExactConversionError):
        poly_QQ(sp.sqrt(2) * x + 1, ctx=ctx)


def test_rank() -> None:
    assert rank_exact([[1, 2], [2, 4]]) == 1
    assert rank_exact(((0, 0), (0, 0))) == 0
    assert rank_exact(((2, 0, 0, 0), (0, 0, 0, 2), (0, 1, 0, 0))) == 3
    assert rank_exact(sp.Matrix([[1, 2, 3], [2, 4, 6], [1, 0, 1]])) == 2


def test_quadratic_form_predicates() -> None:
    # x^2 + 2xy + y^2 = (x + y)^2;  x^2 + y^2 and x^2 - y^2 are not squares.
    assert quadratic_form_discriminant([1, 2, 1]) == 0
    assert quadratic_form_discriminant([1, 0, 1]) == -4
    assert is_quadratic_form_square([1, 2, 1])
    assert is_quadratic_form_square([-3, 0, 0])
    assert is_quadratic_form_square([0, 0, 0])
    assert not is_quadratic_form_square([1, 0, 1])
    assert not is_quadratic_form_square([1, 0, -1])

    # x^2 - y^2 = (x - y)(x + y)
    q = [1, 0, -1]
    assert linear_divides_homog_quadratic(q, [1, 1])
    assert linear_divides_homog_quadratic(q, [-2, 2])
    assert not linear_divides_homog_quadratic(q, [1, 2])
    assert not linear_divides_homog_quadratic(q, [0, 0])


def test_parallel_vectors_and_signs() -> None:
    assert are_parallel_2d([1, 2], [2, 4])
    assert are_parallel_2d([0, 0], [3, 5])
    assert not are_parallel_2d([1, 2], [2, 5])
    assert sign_in_QQ(sp.Rational(3, 4)) == 1
    assert sign_in_QQ(sp.Rational(-1, 2)) == -1
    assert sign_in_QQ(0) == 0
    assert sign_in_QQ(sp.sqrt(2)) is None
