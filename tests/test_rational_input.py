"""Exact numbers in FLOAT mode: rational coefficients are not rounded.

``int``, ``Fraction``, ``Decimal`` and SymPy rationals are used as they are;
only floats are binary64 numbers.  The orbit reported as "stored input" is then
the orbit of the map the user built.
"""

from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction

import pytest

from helpers import cast, random_conjugate
from quadplane import (
    ORBIT_IDS_REAL,
    ClassifierConfig,
    Coeffs,
    Confidence,
    Conic,
    ExactConversionError,
    Field,
    InvalidMapError,
    Mode,
    QuadraticMap,
    classify,
    critical_analyze,
    critical_set,
    critical_type,
    orbit_representative,
)
from quadplane.backend_float import exact_ratios, ratio_to_float


def test_large_integers_are_not_rounded() -> None:
    # g - 10^17 h = x^2, so the map is equivalent to (x^2, x*y): orbit f6.
    # Rounded to binary64, 10^17 + 1 becomes 10^17 and the map falls into f13.
    f = QuadraticMap(Coeffs(10**17 + 1, 10**17, 0, 0, 0, 0), Coeffs(1, 1, 0, 0, 0, 0))
    res = classify(f)
    assert res.exact_orbit_id_real == "f6"
    # A relative difference of 1e-17 is below the default tolerance.
    assert (res.orbit_id_real, res.confidence) == ("f13", Confidence.NUMERICAL)
    assert str(res) == "orbit f13 over R (numerical); stored input: f6; candidates: f6, f13"
    for tol in (0, 1e-20):
        sharp = classify(f, ClassifierConfig(tol=tol))
        assert (sharp.orbit_id_real, sharp.confidence) == ("f6", Confidence.CERTIFIED)
    assert critical_analyze(f, mode=Mode.FLOAT).exact_kind.value == "double_line"
    # The same numbers given as floats are the rounded map.
    rounded = classify(cast(f, float))
    assert rounded.exact_orbit_id_real == "f13"

    g = QuadraticMap(Coeffs(2**53 + 1, 2**53, 0, 0, 0, 0), Coeffs(1, 1, 0, 0, 0, 0))
    assert classify(g).exact_orbit_id_real == "f6"


def test_fractions_are_not_rounded() -> None:
    third = Fraction(1, 3)
    f = QuadraticMap(
        Coeffs(third, third, 0, 0, 0, 0), Coeffs(third + Fraction(1, 10**20), third, 0, 0, 0, 0)
    )
    res = classify(f)
    assert res.exact_orbit_id_real == "f6"
    # The difference 1e-20 is below the default tolerance: f6 is the orbit of the input,
    # the answer at the tolerance is the smaller orbit of the nearby map with equal parts.
    assert (res.orbit_id_real, res.confidence) == ("f13", Confidence.NUMERICAL)
    assert classify(f, ClassifierConfig(tol=0)).orbit_id_real == "f6"

    # ((x + 3y)^2 / 7, 0) is in f15 exactly; with floats the stored quadratic form is definite.
    square = Coeffs(Fraction(1, 7), Fraction(6, 7), Fraction(9, 7), 0, 0, 0)
    exact = classify(QuadraticMap(square, Coeffs(0, 0, 0, 0, 0, 0)))
    assert (exact.orbit_id_real, exact.exact_orbit_id_real) == ("f15", "f15")
    assert exact.confidence is Confidence.CERTIFIED
    floats = classify(cast(QuadraticMap(square, Coeffs(0, 0, 0, 0, 0, 0)), float))
    assert floats.orbit_id_real == "f15" and floats.confidence is Confidence.NUMERICAL
    assert floats.exact_orbit_id_real != "f15"


def test_decimals_are_exact() -> None:
    # 0.1 x^2 + 0.6 xy + 0.9 y^2 = (x + 3y)^2 / 10 as decimal numbers.
    f = QuadraticMap(
        Coeffs(Decimal("0.1"), Decimal("0.6"), Decimal("0.9"), 0, 0, 0), Coeffs(0, 0, 0, 0, 0, 0)
    )
    res = classify(f)
    assert (res.orbit_id_real, res.confidence) == ("f15", Confidence.CERTIFIED)
    as_floats = classify(QuadraticMap(Coeffs(0.1, 0.6, 0.9, 0, 0, 0), Coeffs(0, 0, 0, 0, 0, 0)))
    assert as_floats.confidence is Confidence.NUMERICAL
    assert as_floats.exact_orbit_id_real == "f13_0"
    # Numbers far outside the float range are fine when they are exact.
    huge = QuadraticMap(
        Coeffs(Decimal("1e400"), 0, 0, 0, 10**400, 0),
        Coeffs(0, 0, Fraction(10**400, 3), Decimal("2e400"), 0, 0),
    )
    res = classify(huge)
    assert (res.orbit_id_real, res.confidence) == ("f1", Confidence.CERTIFIED)
    assert res.certificate.float.psi1[0][0] == float("inf")  # float view of 2 * 1e400
    assert critical_type(huge) == "hyperbola"


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_rational_conjugates_keep_their_orbit_without_rounding(orbit_id: str) -> None:
    """Random rational conjugates (not representable in binary64) in FLOAT mode."""
    rng = random.Random(f"rational-{orbit_id}")
    for _ in range(12):
        F = random_conjugate(orbit_representative(orbit_id), rng, num=9, den=9)
        res = classify(F)
        assert res.exact_orbit_id_real == orbit_id
        assert (res.orbit_id_real, res.confidence) == (orbit_id, Confidence.CERTIFIED)
        over_c = classify(F, field=Field.COMPLEX)
        assert over_c.exact_orbit_id_complex == orbit_id.removesuffix("_0")
        # Multiplying the components by arbitrary nonzero rationals changes nothing.
        scaled = QuadraticMap(
            g=Coeffs(*(c * Fraction(-3, 7) for c in F.g)), h=Coeffs(*(c * 10**30 for c in F.h))
        )
        scaled_res = classify(scaled)
        assert scaled_res.orbit_id_real == orbit_id
        assert scaled_res.diagnostics["tests"] == res.diagnostics["tests"]


def test_float_mode_agrees_with_exact_mode_on_rational_input() -> None:
    pytest.importorskip("sympy")
    rng = random.Random(77)
    for _ in range(60):
        F = random_conjugate(orbit_representative(rng.choice(ORBIT_IDS_REAL)), rng, num=12, den=11)
        exact = classify(F, mode=Mode.EXACT)
        assert classify(F, ClassifierConfig(tol=0)).orbit_id_real == exact.orbit_id_real
        assert classify(F).exact_orbit_id_real == exact.orbit_id_real
        assert critical_analyze(F, mode=Mode.FLOAT).exact_kind is critical_analyze(F).kind


def test_sympy_and_numpy_numbers() -> None:
    sp = pytest.importorskip("sympy")
    f = QuadraticMap(
        Coeffs(sp.Rational(1, 3), sp.Rational(1, 3), 0, 0, 0, 0),
        Coeffs(sp.Rational(1, 3) + sp.Rational(1, 10**20), sp.Integer(1) / 3, 0, 0, 0, 0),
    )
    assert classify(f).exact_orbit_id_real == "f6"
    # Irrational numbers are rounded to binary64.
    root = QuadraticMap(Coeffs(sp.sqrt(2), 0, 0, 0, 1, 0), Coeffs(0, 0, 1, 1, 0, 0))
    assert classify(root).orbit_id_real == "f1"
    assert exact_ratios([sp.sqrt(2)], operation="test") == [float(sp.sqrt(2)).as_integer_ratio()]
    with pytest.raises(InvalidMapError, match="too large"):
        classify(QuadraticMap(Coeffs(sp.Float("1e400"), 0, 0, 0, 1, 0), Coeffs(0, 0, 1, 1, 0, 0)))
    for infinite in (sp.oo, -sp.oo, sp.zoo):
        with pytest.raises(InvalidMapError, match="is not a finite number"):
            classify(QuadraticMap(Coeffs(infinite, 0, 0, 0, 1, 0), Coeffs(0, 0, 1, 1, 0, 0)))


def test_exact_ratios() -> None:
    values = [3, True, 0.1, Fraction(2, 6), Decimal("0.25"), Decimal("1e-3")]
    assert exact_ratios(values, operation="test") == [
        (3, 1),
        (1, 1),
        (0.1).as_integer_ratio(),
        (1, 3),
        (1, 4),
        (1, 1000),
    ]
    assert ratio_to_float((1, 3)) == 1 / 3
    assert ratio_to_float((-(10**400), 1)) == float("-inf")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "x", -1e-3, 1.0, 2])
def test_invalid_tolerance(bad: object) -> None:
    f = orbit_representative("f1")
    with pytest.raises(ValueError, match="tol"):
        classify(f, ClassifierConfig(tol=bad))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "x", 0.5, 0])
def test_invalid_uncertainty_band(bad: object) -> None:
    f = orbit_representative("f1")
    with pytest.raises(ValueError, match="uncertainty_band"):
        classify(f, ClassifierConfig(uncertainty_band=bad))  # type: ignore[arg-type]


def test_non_finite_decimal_in_exact_mode() -> None:
    pytest.importorskip("sympy")
    f = QuadraticMap(Coeffs(Decimal("NaN"), 0, 0, 0, 1, 0), Coeffs(0, 0, 1, 1, 0, 0))
    with pytest.raises(ExactConversionError):
        classify(f, mode=Mode.EXACT)


# ----------------------------------------------------------------------------
# Critical set of maps with very small or very large coefficients
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-170, 1e-300, 5e-324, 1e160, 1e200, 1e300])
def test_critical_set_does_not_underflow_or_overflow(scale: float) -> None:
    f = QuadraticMap(Coeffs(scale, 0, 0, 0, scale, 0), Coeffs(0, 0, scale, scale, 0, 0))
    assert critical_type(f) == "hyperbola"
    assert str(critical_analyze(f, mode="float")) == "hyperbola over R (certified)"
    conic = critical_set(f)
    coeffs = conic.as_coeffs().as_tuple()
    assert all(c == c and abs(c) != float("inf") for c in coeffs)
    # J = scale^2 (4xy - 1), returned up to a power of two.
    assert coeffs[1] != 0 and coeffs[5] == -coeffs[1] / 4
    assert coeffs[0] == coeffs[2] == coeffs[3] == coeffs[4] == 0
    analysis = conic.analyze(mode="float")
    assert analysis.kind.value == "hyperbola" and analysis.confidence == "certified"


def test_critical_set_is_unchanged_for_ordinary_sizes() -> None:
    f = QuadraticMap(Coeffs(1, 0, 0, 0, -1, 0), Coeffs(0, 0, 1, 2, 0, 0))
    assert critical_set(f).as_coeffs() == Coeffs(0.0, 4.0, 0.0, 0.0, 0.0, 2.0)
    assert all(isinstance(c, float) for c in critical_set(f).as_coeffs())


def test_critical_set_with_coefficients_of_incompatible_sizes() -> None:
    # J = 4*s*xy - 1/s with s = 1e-200: the two coefficients differ by a factor 4e-400.
    s = 1e-200
    f = QuadraticMap(Coeffs(s, 0, 0, 0, 1 / s, 0), Coeffs(0, 0, s, 1 / s, 0, 0))
    assert critical_analyze(f, mode="float").exact_kind.value == "hyperbola"
    with pytest.raises(InvalidMapError, match="range of binary64"):
        critical_set(f)


def test_conic_with_exact_coefficients() -> None:
    # x^2 + 6xy + 9y^2 - 7 = 0 divided by 7: parallel lines, exactly.
    seventh = Fraction(1, 7)
    conic = Conic(Coeffs(seventh, 6 * seventh, 9 * seventh, 0, 0, -1))
    analysis = conic.analyze(mode=Mode.FLOAT)
    assert analysis.kind.value == "parallel_lines" and analysis.confidence == "certified"
    assert analysis.conic is conic
    rounded = Conic(Coeffs(1 / 7, 6 / 7, 9 / 7, 0.0, 0.0, -1.0)).analyze(mode=Mode.FLOAT)
    assert rounded.confidence == "numerical" and rounded.kind.value == "parallel_lines"
