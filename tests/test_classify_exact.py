"""EXACT classification: normal forms, invariance under L o f o R, input handling."""

from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction

import pytest

from helpers import cast, random_conjugate, strip_real_suffix
from quadplane import (
    ORBIT_IDS_REAL,
    Affine2,
    ClassifierConfig,
    Coeffs,
    Confidence,
    ExactConversionError,
    Field,
    Mode,
    QuadraticMap,
    classify,
    conjugate_map,
    orbit_representative,
)

sp = pytest.importorskip("sympy")


def _qm(g: tuple[object, ...], h: tuple[object, ...]) -> QuadraticMap[object]:
    return QuadraticMap(g=Coeffs(*g), h=Coeffs(*h))


def test_normal_forms_over_the_reals(orbit_id: str, normal_form: QuadraticMap[int]) -> None:
    res = classify(normal_form, field=Field.REAL, mode=Mode.EXACT)
    assert res.confidence is Confidence.EXACT
    assert res.is_exact()
    assert res.orbit_id_real == orbit_id
    assert res.orbit_id_complex == strip_real_suffix(orbit_id)
    assert res.best_orbit_id() == orbit_id
    assert res.exact_orbit_id() == orbit_id
    assert res.candidates == (orbit_id,)
    assert res.certificate.exact is not None


def test_normal_forms_over_the_complex_numbers(
    orbit_id: str, normal_form: QuadraticMap[int]
) -> None:
    res = classify(normal_form, field=Field.COMPLEX, mode=Mode.EXACT)
    assert res.orbit_id_real is None
    assert res.orbit_id_complex == strip_real_suffix(orbit_id)
    assert res.best_orbit_id() == strip_real_suffix(orbit_id)
    assert res.candidates == (strip_real_suffix(orbit_id),)


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_orbit_is_invariant_under_random_rational_conjugation(orbit_id: str) -> None:
    """``L o f o R`` (composition implemented in tests/helpers.py) stays in the orbit.

    Fixed seed; integer and rational ``L``, ``R``; both fields.
    """
    rng = random.Random(f"exact-{orbit_id}")
    f = orbit_representative(orbit_id)
    for k in range(20):
        den = 1 if k % 2 == 0 else 5
        F = random_conjugate(f, rng, num=6, den=den)
        res = classify(F, field=Field.REAL, mode=Mode.EXACT)
        assert res.orbit_id_real == orbit_id
        res_c = classify(F, field=Field.COMPLEX, mode=Mode.EXACT)
        assert res_c.orbit_id_complex == strip_real_suffix(orbit_id)


def test_orbit_is_invariant_under_the_package_composition(
    orbit_id: str, normal_form: QuadraticMap[int]
) -> None:
    L = Affine2.from_parts(((2, 1), (1, 1)), (3, -2))
    R = Affine2.from_parts(((1, -2), (3, 5)), (-1, 4))
    F = conjugate_map(normal_form, L, R)
    assert classify(F, mode=Mode.EXACT).orbit_id_real == orbit_id


@pytest.mark.parametrize(
    ("g", "h", "expected"),
    [
        # Maps with a constant or repeated component: the second component is
        # reduced modulo the first one before Theorems 2.14-2.15 are applied.
        ((0, 0, 0, 1, 0, 0), (0, 0, 0, 2, 0, 0), "f16"),  # (x, 2x)
        ((1, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 1), "f14"),  # (x^2 + y, 1)
        ((1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 5), "f15"),  # (x^2, 5)
        ((0, 0, 0, 0, 0, 1), (1, 0, 0, 0, 1, 0), "f14"),  # (1, x^2 + y)
        ((0, 0, 0, 0, 0, 7), (0, 0, 0, 0, 0, -3), "f17"),  # constant map
        ((1, 2, 1, 0, 0, 0), (2, 4, 2, 1, 1, 0), "f11"),  # ((x+y)^2, 2(x+y)^2 + x + y)
        ((1, 2, 1, 0, 0, 0), (2, 4, 2, 1, 0, 0), "f9"),  # ((x+y)^2, 2(x+y)^2 + x)
    ],
)
def test_degenerate_inputs(g: tuple[int, ...], h: tuple[int, ...], expected: str) -> None:
    assert classify(_qm(g, h), field=Field.COMPLEX, mode=Mode.EXACT).orbit_id_complex == expected


def test_real_orbits_are_separated_by_signs() -> None:
    # det Phi1 > 0 (critical set a circle) versus det Phi1 < 0 (a hyperbola).
    assert (
        classify(_qm((1, 0, -1, 1, 0, 0), (0, 2, 0, 0, -1, 0)), mode=Mode.EXACT).orbit_id_real
        == "f1_0"
    )
    assert (
        classify(_qm((1, 0, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0)), mode=Mode.EXACT).orbit_id_real == "f1"
    )
    # (x^2 - 2y^2, x): indefinite quadratic part; (x^2 + 2y^2, x): definite.
    assert (
        classify(_qm((1, 0, -2, 0, 0, 0), (0, 0, 0, 1, 0, 0)), mode=Mode.EXACT).orbit_id_real
        == "f7"
    )
    assert (
        classify(_qm((1, 0, 2, 0, 0, 0), (0, 0, 0, 1, 0, 0)), mode=Mode.EXACT).orbit_id_real
        == "f7_0"
    )
    assert (
        classify(
            _qm((1, 0, 2, 0, 0, 0), (0, 0, 0, 1, 0, 0)), field=Field.COMPLEX, mode=Mode.EXACT
        ).orbit_id_complex
        == "f7"
    )


def test_certificate_holds_exact_invariants() -> None:
    f = orbit_representative("f1")
    cert = classify(f, mode=Mode.EXACT).certificate.exact
    assert cert is not None
    assert cert.jacobian.as_tuple() == (0, 4, 0, 0, 0, -1)  # J = 4xy - 1
    assert cert.det_phi1 == -16
    assert cert.det_phi2 == 32
    assert (cert.rank_phi1, cert.rank_phi2, cert.rank_psi1) == (2, 3, 3)


def test_accepted_coefficient_types() -> None:
    values = [
        (1, 0, 0, 0, 1, 0),
        (Fraction(1), 0, 0, 0, Fraction(1), 0),
        (Decimal("1"), 0, 0, 0, Decimal("1.0"), 0),
        (sp.Integer(1), 0, 0, 0, sp.Rational(1), 0),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        (True, False, False, False, True, False),
    ]
    for g in values:
        res = classify(_qm(g, (0, 0, 1, 1, 0, 0)), mode=Mode.EXACT)
        assert res.orbit_id_real == "f1"


def test_floats_are_never_rounded() -> None:
    # 0.5 is a binary rational with a small denominator; 0.1 is not.
    ok = _qm((0.5, 0, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0))
    assert classify(ok, mode=Mode.EXACT).orbit_id_real == "f1"

    bad = _qm((0.1, 0, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0))
    with pytest.raises(ExactConversionError):
        classify(bad, mode=Mode.EXACT)
    # The exact binary value of 0.1 is accepted when the bound is raised.
    res = classify(bad, ClassifierConfig(exact_max_denominator=2**60), mode=Mode.EXACT)
    assert res.orbit_id_real == "f1"

    for value in (float("nan"), float("inf"), "1", None, 1j, sp.sqrt(2)):
        with pytest.raises(ExactConversionError):
            classify(_qm((value, 0, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0)), mode=Mode.EXACT)


def test_very_large_coefficients() -> None:
    huge = 10**400
    res = classify(_qm((huge, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)), mode=Mode.EXACT)
    assert res.orbit_id_real == "f15"
    # The float view of the certificate cannot hold 2*10**400.
    assert res.certificate.float.psi1[0][0] == float("inf")


def test_float_view_of_the_certificate() -> None:
    f = cast(orbit_representative("f2"), Fraction)
    cert = classify(f, mode=Mode.EXACT).certificate
    assert cert.exact is not None
    assert cert.float.det_phi2 == float(cert.exact.det_phi2)
    assert cert.float.jacobian.as_tuple() == tuple(float(c) for c in cert.exact.jacobian.as_tuple())
    assert cert.float.rank_phi2 == cert.exact.rank_phi2
