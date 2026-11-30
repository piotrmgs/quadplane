"""The critical set C(f) = {J(f) = 0}."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from helpers import cast, random_conjugate
from quadplane import (
    ORBIT_IDS_REAL,
    Coeffs,
    ConicFloatConfig,
    ConicKind,
    CriticalConfig,
    ExactConversionError,
    Field,
    InvalidMapError,
    Mode,
    QuadraticMap,
    critical_analyze,
    critical_set,
    critical_type,
    jacobian_coeffs,
    orbit_representative,
)

K = ConicKind

# Type of the critical set of each orbit over R (Farnik-Jelonek, Section 1).
REAL_KINDS = {
    "f1": K.HYPERBOLA,
    "f1_0": K.ELLIPSE,
    "f2": K.PARABOLA,
    "f3": K.INTERSECTING_LINES,
    "f4": K.INTERSECTING_LINES,
    "f4_0": K.POINT,
    "f5": K.PARALLEL_LINES,
    "f6": K.DOUBLE_LINE,
    "f7": K.LINE,
    "f7_0": K.LINE,
    "f8": K.LINE,
    "f9": K.LINE,
    "f10": K.EMPTY,
    "f11": K.PLANE,
    "f12": K.EMPTY,
    "f13": K.PLANE,
    "f13_0": K.PLANE,
    "f14": K.PLANE,
    "f15": K.PLANE,
    "f16": K.PLANE,
    "f17": K.PLANE,
}


def _complex_kind(orbit_id: str) -> ConicKind:
    return K.INTERSECTING_LINES if orbit_id == "f4_0" else REAL_KINDS[orbit_id]


def test_float_kind_of_normal_forms(orbit_id: str, normal_form: QuadraticMap[int]) -> None:
    a = critical_analyze(normal_form, field=Field.REAL, mode=Mode.FLOAT)
    assert (a.kind, a.exact_kind, a.confidence) == (
        REAL_KINDS[orbit_id],
        REAL_KINDS[orbit_id],
        "certified",
    )
    assert critical_type(normal_form) == REAL_KINDS[orbit_id].value  # FLOAT is the default
    c = critical_analyze(normal_form, field=Field.COMPLEX, mode=Mode.FLOAT)
    assert c.kind is _complex_kind(orbit_id)


def test_exact_kind_of_normal_forms(orbit_id: str, normal_form: QuadraticMap[int]) -> None:
    pytest.importorskip("sympy")
    a = critical_analyze(normal_form, field=Field.REAL)  # EXACT is the default
    assert (a.mode, a.confidence, a.kind) == (Mode.EXACT, "exact", REAL_KINDS[orbit_id])
    assert critical_type(normal_form, mode=Mode.EXACT) == REAL_KINDS[orbit_id].value
    assert (
        critical_type(normal_form, field=Field.COMPLEX, mode=Mode.EXACT)
        == _complex_kind(orbit_id).value
    )


def test_critical_set_is_the_jacobian_conic(normal_form: QuadraticMap[int]) -> None:
    expected = jacobian_coeffs(normal_form.g, normal_form.h).as_tuple()
    conic = critical_set(normal_form)  # FLOAT
    assert conic.as_coeffs().as_tuple() == tuple(float(c) for c in expected)
    assert all(isinstance(c, float) for c in conic.as_coeffs().as_tuple())
    pytest.importorskip("sympy")
    assert critical_set(normal_form, mode=Mode.EXACT).as_coeffs().as_tuple() == expected


def test_float_critical_set_is_correctly_rounded() -> None:
    # A = 2 a1 b2 - 2 a2 b1 with a1 b2 = 0.1 * 0.3 and a2 b1 = 0.7 * 0.9.
    f = QuadraticMap(g=Coeffs(0.1, 0.9, 0.0, 0.0, 0.0, 0.0), h=Coeffs(0.7, 0.3, 0.0, 0.0, 0.0, 0.0))
    exact = 2 * Fraction(0.1) * Fraction(0.3) - 2 * Fraction(0.7) * Fraction(0.9)
    assert float(exact) == critical_set(f).A


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_kind_is_invariant_under_conjugation(orbit_id: str) -> None:
    """C(L o f o R) is the preimage of C(f) under R, so its type does not change."""
    rng = random.Random(f"critical-{orbit_id}")
    f = orbit_representative(orbit_id)
    for _ in range(6):
        F = random_conjugate(f, rng, num=4, den=1)
        a = critical_analyze(cast(F, float), mode=Mode.FLOAT)
        assert (a.kind, a.confidence) == (REAL_KINDS[orbit_id], "certified")


def test_exact_and_float_agree_on_rational_conjugates() -> None:
    pytest.importorskip("sympy")
    rng = random.Random(41)
    for _ in range(40):
        oid = rng.choice(ORBIT_IDS_REAL)
        F = random_conjugate(orbit_representative(oid), rng, num=5, den=4)
        for field in (Field.REAL, Field.COMPLEX):
            exact = critical_analyze(F, field=field, mode=Mode.EXACT, with_factors=False)
            expected = REAL_KINDS[oid] if field is Field.REAL else _complex_kind(oid)
            assert exact.kind is expected
            flt = critical_analyze(cast(F, float), field=field, mode=Mode.FLOAT)
            # The rational conjugate is rounded when stored; the reported kind is
            # still the one of the unrounded map unless the result is uncertain.
            if flt.confidence != "uncertain":
                assert flt.kind is expected
            assert expected.value in flt.invariants["candidates"]


def test_exact_line_factors_of_the_critical_set() -> None:
    sp = pytest.importorskip("sympy")
    x, y = sp.symbols("x y")
    for oid, n_factors in (("f3", 2), ("f4", 2), ("f5", 2), ("f6", 1), ("f9", 1)):
        a = critical_analyze(orbit_representative(oid), mode=Mode.EXACT, with_factors=True)
        assert a.factors is not None and len(a.factors) == n_factors
        A, B, C, D, E, F = a.conic.as_coeffs().as_tuple()
        Q = sp.Poly(A * x**2 + B * x * y + C * y**2 + D * x + E * y + F, x, y, domain=sp.QQ)
        for line in a.factors:
            assert Q.rem(sp.Poly(line.a * x + line.b * y + line.c, x, y, domain=sp.QQ)).is_zero


def test_perturbations_are_measured_on_the_map() -> None:
    # (x^2 + y, y^2 + eps*x) has J = 4xy - eps: two lines for eps = 0.
    def analyze(eps: float, tol: float) -> tuple[ConicKind, ConicKind, str]:
        f = QuadraticMap(
            g=Coeffs(1.0, 0.0, 0.0, 0.0, 1.0, 0.0), h=Coeffs(0.0, 0.0, 1.0, eps, 0.0, 0.0)
        )
        cfg = CriticalConfig(float_cfg=ConicFloatConfig(tol=tol))
        a = critical_analyze(f, mode=Mode.FLOAT, cfg=cfg)
        return a.kind, a.exact_kind, a.confidence

    assert analyze(1e-3, 1e-10) == (K.HYPERBOLA, K.HYPERBOLA, "certified")
    assert analyze(1e-13, 1e-10) == (K.INTERSECTING_LINES, K.HYPERBOLA, "numerical")
    assert analyze(1e-13, 0.0) == (K.HYPERBOLA, K.HYPERBOLA, "certified")
    assert analyze(1e-10, 1e-10)[2] == "uncertain"


def test_invalid_input() -> None:
    bad = QuadraticMap(g=Coeffs(float("inf"), 0, 0, 0, 0, 0), h=Coeffs(0, 0, 0, 0, 0, 0))
    with pytest.raises(InvalidMapError):
        critical_set(bad)
    with pytest.raises(InvalidMapError):
        critical_analyze(bad, mode=Mode.FLOAT)
    pytest.importorskip("sympy")
    tenth = QuadraticMap(g=Coeffs(0.1, 0, 0, 0, 0, 0), h=Coeffs(0, 0, 0, 0, 0, 0))
    with pytest.raises(ExactConversionError):
        critical_set(tenth, mode=Mode.EXACT)
    cfg = CriticalConfig(exact_max_denominator=2**60)
    assert critical_set(tenth, mode=Mode.EXACT, cfg=cfg).A == 0
