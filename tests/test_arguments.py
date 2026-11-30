"""Arguments in alternative or wrong form: strings for modes and fields, lists for
coefficients, objects that are not maps.  Wrong input must give a clear error of the
package, never a silently different computation."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from quadplane import (
    Coeffs,
    Confidence,
    Conic,
    Field,
    InvalidMapError,
    Mode,
    NotSupportedError,
    QuadplaneError,
    QuadraticMap,
    classify,
    critical_analyze,
    critical_set,
    critical_type,
    orbit_representative,
)
from quadplane.types import as_field, as_mode

F1 = orbit_representative("f1")
# (x^2 - y^2, x*y): the critical set 2x^2 + 2y^2 = 0 is a point over R and two lines over C.
F4_0 = orbit_representative("f4_0")


# ----------------------------------------------------------------------------
# mode and field
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Mode.EXACT, Mode.EXACT),
        ("exact", Mode.EXACT),
        (" Exact ", Mode.EXACT),
        ("FLOAT", Mode.FLOAT),
        (Mode.FLOAT, Mode.FLOAT),
    ],
)
def test_as_mode(value: object, expected: Mode) -> None:
    assert as_mode(value) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Field.REAL, Field.REAL),
        ("R", Field.REAL),
        ("r", Field.REAL),
        ("real", Field.REAL),
        ("C", Field.COMPLEX),
        ("Complex", Field.COMPLEX),
        (Field.COMPLEX, Field.COMPLEX),
    ],
)
def test_as_field(value: object, expected: Field) -> None:
    assert as_field(value) is expected


@pytest.mark.parametrize("bad", ["exakt", "", "R", None, 1, True, Field.REAL])
def test_unknown_mode(bad: object) -> None:
    with pytest.raises(NotSupportedError, match="Unknown mode") as info:
        as_mode(bad)
    assert info.value.hint is not None and "Mode.EXACT" in info.value.hint
    with pytest.raises(NotSupportedError):
        classify(F1, mode=bad)  # type: ignore[arg-type]
    with pytest.raises(NotSupportedError):
        critical_analyze(F1, mode=bad)  # type: ignore[arg-type]
    with pytest.raises(NotSupportedError):
        critical_set(F1, mode=bad)  # type: ignore[arg-type]
    with pytest.raises(NotSupportedError):
        Conic(Coeffs(1, 0, 1, 0, 0, -1)).analyze(mode=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["Q", "", "exact", None, 0, Mode.EXACT])
def test_unknown_field(bad: object) -> None:
    with pytest.raises(NotSupportedError, match="Unknown field"):
        as_field(bad)
    with pytest.raises(NotSupportedError):
        classify(F1, field=bad)  # type: ignore[arg-type]
    with pytest.raises(NotSupportedError):
        critical_type(F1, field=bad)  # type: ignore[arg-type]


def test_classify_accepts_strings_for_mode_and_field() -> None:
    pytest.importorskip("sympy")
    exact = classify(F4_0, mode="exact")
    assert exact.mode is Mode.EXACT and exact.confidence is Confidence.EXACT
    assert exact.orbit_id_real == "f4_0"
    assert classify(F4_0).mode is Mode.FLOAT
    assert classify(F4_0, mode="float").mode is Mode.FLOAT

    over_c = classify(F4_0, field="C")
    assert over_c.input_field is Field.COMPLEX
    assert (over_c.orbit_id_complex, over_c.orbit_id_real) == ("f4", None)
    assert classify(F4_0, field="complex", mode="EXACT").orbit_id_complex == "f4"
    assert classify(F4_0, field="R").orbit_id_real == "f4_0"


def test_critical_set_functions_accept_strings() -> None:
    assert critical_type(F4_0, field="R") == "point"
    assert critical_type(F4_0, field="C") == "intersecting_lines"
    assert critical_type(F4_0, field=Field.COMPLEX) == "intersecting_lines"
    float_analysis = critical_analyze(F4_0, mode="float", field="C")
    assert float_analysis.mode is Mode.FLOAT and float_analysis.field is Field.COMPLEX
    assert float_analysis.kind.value == "intersecting_lines"
    assert critical_set(F1, mode="float").as_coeffs() == Coeffs(0.0, 4.0, 0.0, 0.0, 0.0, -1.0)

    pytest.importorskip("sympy")
    exact_analysis = critical_analyze(F4_0, mode="exact", field="C")
    assert exact_analysis.mode is Mode.EXACT and exact_analysis.kind.value == "intersecting_lines"
    assert critical_analyze(F4_0, mode="exact").kind.value == "point"
    assert critical_set(F1, mode="exact").as_coeffs() == Coeffs(0, 4, 0, 0, 0, -1)
    conic = Conic(Coeffs(1, 0, 1, 0, 0, 0))
    assert conic.analyze(mode="exact", field="c").kind.value == "intersecting_lines"
    assert conic.analyze(mode="float", field="r").kind.value == "point"
    assert conic.quad_matrix2(mode="float") == ((1.0, 0.0), (0.0, 1.0))
    assert conic.factor_lines_exact(field="R") is None
    lines = conic.factor_lines_exact(field="C")
    assert lines is not None and len(lines) == 2


def test_discriminant_functions_accept_strings() -> None:
    pytest.importorskip("sympy")
    from quadplane import (
        critical_values,
        critical_values_for_orbit,
        discriminant,
        discriminant_for_orbit,
    )

    f5 = orbit_representative("f5")  # not proper: the complex discriminant is larger
    real = [p.as_expr() for p in critical_values(f5).generators]
    cplx = [p.as_expr() for p in discriminant(f5, field=Field.COMPLEX).generators]
    assert real != cplx
    assert [p.as_expr() for p in discriminant(f5, field="R").generators] == real
    assert [p.as_expr() for p in discriminant(f5, field="C").generators] == cplx
    assert [p.as_expr() for p in discriminant(f5, mode="exact", field="c").generators] == cplx
    assert [p.as_expr() for p in critical_values(f5, mode="exact").generators] == real
    assert [p.as_expr() for p in discriminant_for_orbit("f5", field="C").generators] == cplx
    assert [p.as_expr() for p in discriminant_for_orbit("f5", field="R").generators] == real
    assert critical_values_for_orbit("f5", field="C").field is Field.COMPLEX

    for call in (critical_values, discriminant):
        with pytest.raises(NotSupportedError, match="requires mode=exact"):
            call(f5, mode="float")
        with pytest.raises(NotSupportedError, match="requires mode=exact"):
            call(f5, mode=Mode.FLOAT)
        with pytest.raises(NotSupportedError, match="Unknown mode"):
            call(f5, mode="fast")  # type: ignore[arg-type]
        with pytest.raises(NotSupportedError, match="Unknown field"):
            call(f5, field="Q")  # type: ignore[arg-type]
        with pytest.raises(NotSupportedError, match="Unknown orbit identifier"):
            call(f5, orbit_id="f18")
    for table in (critical_values_for_orbit, discriminant_for_orbit):
        with pytest.raises(NotSupportedError, match="Unknown orbit identifier"):
            table("f18")
        with pytest.raises(NotSupportedError, match="Unknown orbit identifier"):
            table(5)  # type: ignore[arg-type]
        assert table(" F5 ").orbit_id == "f5"


# ----------------------------------------------------------------------------
# maps
# ----------------------------------------------------------------------------


def test_six_numbers_are_converted_to_coeffs() -> None:
    reference = QuadraticMap(g=Coeffs(1, 0, 0, 0, 1, 0), h=Coeffs(0, 0, 1, 1, 0, 0))
    assert QuadraticMap(g=[1, 0, 0, 0, 1, 0], h=(0, 0, 1, 1, 0, 0)) == reference  # type: ignore[arg-type]
    assert QuadraticMap([1, 0, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0]) == reference  # type: ignore[arg-type]
    from_fractions = QuadraticMap(g=[Fraction(1, 2)] * 6, h=range(6))  # type: ignore[arg-type]
    assert isinstance(from_fractions.g, Coeffs) and isinstance(from_fractions.h, Coeffs)
    assert from_fractions.h.as_tuple() == (0, 1, 2, 3, 4, 5)
    assert classify(QuadraticMap(g=[1, 0, 0, 0, 1, 0], h=[0, 0, 1, 1, 0, 0])).orbit_id_real == "f1"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1, 0, 0],
        "x^2+y",
        "abcdef",
        None,
        3,
        {"a": 1},
        {1, 2, 3, 4, 5, 6},
        b"abcdef",
        [],
    ],
)
def test_invalid_components(bad: object) -> None:
    good = Coeffs(1, 0, 0, 0, 1, 0)
    for kwargs in ({"g": bad, "h": good}, {"g": good, "h": bad}):
        with pytest.raises(InvalidMapError, match="six numbers") as info:
            QuadraticMap(**kwargs)  # type: ignore[arg-type]
        assert info.value.hint is not None and "Coeffs(a, b, c, d, e, f)" in info.value.hint


@pytest.mark.parametrize("bad", [None, (F1.g, F1.h), [1, 2, 3], "x^2 + y", 5, F1.g])
def test_functions_require_a_map(bad: object) -> None:
    calls = [classify, critical_type, critical_set, critical_analyze]
    try:
        import sympy  # noqa: F401
    except ImportError:
        pass
    else:
        from quadplane import critical_values, discriminant

        calls += [critical_values, discriminant]
    for call in calls:
        with pytest.raises(InvalidMapError, match="expects a QuadraticMap") as info:
            call(bad)  # type: ignore[operator]
        assert isinstance(info.value, QuadplaneError) and isinstance(info.value, ValueError)


@pytest.mark.parametrize(
    ("bad", "fragment"),
    [
        (None, "is not a real number"),
        (1j, "is not a real number"),
        ("abc", "is not a real number"),
        ("1", "is not a real number"),
        (b"1", "is not a real number"),
        (float("nan"), "is not a finite number"),
        (float("inf"), "is not a finite number"),
        (Decimal("NaN"), "is not a finite number"),
        (Decimal("-Infinity"), "is not a finite number"),
    ],
)
def test_float_mode_names_the_offending_coefficient(bad: object, fragment: str) -> None:
    f = QuadraticMap(g=Coeffs(1, 0, 0, 0, bad, 0), h=Coeffs(0, 0, 1, 1, 0, 0))
    for call in (classify, critical_type, critical_set):
        with pytest.raises(InvalidMapError, match=fragment):
            call(f)
    with pytest.raises(InvalidMapError, match=fragment):
        Conic(Coeffs(1, 0, 0, 0, bad, 0)).analyze(mode=Mode.FLOAT)


# ----------------------------------------------------------------------------
# readable summaries
# ----------------------------------------------------------------------------


def test_summaries_of_results() -> None:
    assert str(classify(F1)) == "orbit f1 over R (certified); stored input: f1"
    assert str(classify(F4_0, field="C")) == "orbit f4 over C (certified); stored input: f4"
    eps = 1e-12
    near_f4 = QuadraticMap(g=Coeffs(1, 0, 0, 0, eps, 0), h=Coeffs(0, 0, 1, eps, 0, 0))
    assert str(classify(near_f4)) == (
        "orbit f4 over R (numerical); stored input: f1; candidates: f1, f4"
    )
    analysis = critical_analyze(F1, mode=Mode.FLOAT)
    assert analysis.confidence is Confidence.CERTIFIED and analysis.confidence == "certified"
    assert str(analysis) == "hyperbola over R (certified)"
    assert str(critical_analyze(F4_0, mode="float", field="C")) == (
        "intersecting lines over C (certified)"
    )
    # x^2 + t*y^2 - 1 = 0 with a tiny t: a pair of parallel lines at the tolerance.
    almost = Conic(Coeffs(1.0, 0.0, 1e-13, 0.0, 0.0, -1.0)).analyze(mode=Mode.FLOAT)
    assert str(almost) == "parallel lines over R (numerical); stored input: ellipse"


def test_summaries_of_exact_results() -> None:
    pytest.importorskip("sympy")
    from quadplane import critical_values, discriminant

    assert str(classify(F1, mode=Mode.EXACT)) == "orbit f1 over R (exact)"
    analysis = critical_analyze(F1)
    assert analysis.confidence is Confidence.EXACT and analysis.confidence.value == "exact"
    assert str(analysis) == "hyperbola over R (exact)"
    assert str(critical_values(orbit_representative("f2"))) == (
        "curve of degree 3, 1 singular point; ideal generated by 4*u**3 - 27*v**2"
    )
    assert str(critical_values(F1)).startswith("curve of degree 4, 3 singular points; ideal")
    assert str(critical_values(orbit_representative("f5"))) == (
        "curve of degree 1, 1 isolated point; ideal generated by 4*u**2 + u, 4*u*v + v"
    )
    assert str(critical_values(orbit_representative("f10"))) == "empty set"
    assert str(critical_values(orbit_representative("f6"))) == (
        "finite set {(0, 0)}; ideal generated by u, v**2"
    )
    assert str(discriminant(orbit_representative("f8"), field="C")) == (
        "curve of degree 1; ideal generated by u"
    )


def test_note_when_the_lines_are_not_rational() -> None:
    pytest.importorskip("sympy")
    # J = 2x^2 - 4y^2: two real lines with slopes +-1/sqrt(2).
    f = QuadraticMap(g=Coeffs(1, 0, 2, 0, 0, 0), h=Coeffs(0, 1, 0, 0, 0, 0))
    real = critical_analyze(f)
    assert real.kind.value == "intersecting_lines" and real.factors is None
    assert real.notes == "the equations of the lines do not have coefficients in Q"
    cplx = critical_analyze(f, field="C")
    assert cplx.factors is None and cplx.notes.endswith("in Q(i)")
    assert critical_analyze(f, with_factors=False).notes == ""
    # x^2 - 2 = 0: two parallel lines x = +-sqrt(2).
    parallel = Conic(Coeffs(1, 0, 0, 0, 0, -2)).analyze(mode=Mode.EXACT)
    assert parallel.kind.value == "parallel_lines" and parallel.factors is None
    assert parallel.notes == "the equations of the lines do not have coefficients in Q"
    # Rational lines: no note.
    rational = Conic(Coeffs(1, 0, -4, 0, 0, 0)).analyze(mode=Mode.EXACT)
    assert rational.factors is not None and rational.notes == ""
