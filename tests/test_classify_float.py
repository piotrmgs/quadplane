"""FLOAT classification: meaning of the confidence levels, invariance, robustness."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from helpers import cast, conj, random_conjugate, strip_real_suffix
from quadplane import (
    ORBIT_IDS_COMPLEX,
    ORBIT_IDS_REAL,
    ClassifierConfig,
    Coeffs,
    Confidence,
    Field,
    InvalidMapError,
    Mode,
    QuadraticMap,
    classify,
    orbit_info,
    orbit_representative,
)

# Fixed dense perturbation direction with integer coefficients.
P_G = (1.0, -2.0, 3.0, 1.0, 2.0, 0.0)
P_H = (-1.0, 1.0, 2.0, -3.0, 1.0, 0.0)


def _qm(g: tuple[float, ...], h: tuple[float, ...]) -> QuadraticMap[float]:
    return QuadraticMap(g=Coeffs(*g), h=Coeffs(*h))


def _perturbed(f: QuadraticMap[float], eps: float) -> QuadraticMap[float]:
    return _qm(
        tuple(a + eps * p for a, p in zip(f.g.as_tuple(), P_G, strict=True)),
        tuple(a + eps * p for a, p in zip(f.h.as_tuple(), P_H, strict=True)),
    )


def _summary(res: object) -> tuple[object, ...]:
    """Everything that must be equal for two equivalent inputs."""
    r = res
    tests = tuple(
        (t["name"], t["status"], t["exact_nonzero"], t["margin"]) for t in r.diagnostics["tests"]
    )  # type: ignore[attr-defined]
    return (
        r.orbit_id_complex,  # type: ignore[attr-defined]
        r.orbit_id_real,  # type: ignore[attr-defined]
        r.exact_orbit_id_complex,  # type: ignore[attr-defined]
        r.exact_orbit_id_real,  # type: ignore[attr-defined]
        r.confidence,  # type: ignore[attr-defined]
        r.candidates,  # type: ignore[attr-defined]
        tests,
    )


# ----------------------------------------------------------------------------
# Normal forms and the result object
# ----------------------------------------------------------------------------


def test_normal_forms_are_certified(orbit_id: str, normal_form: QuadraticMap[int]) -> None:
    res = classify(normal_form, field=Field.REAL, mode=Mode.FLOAT)
    assert res.mode is Mode.FLOAT
    assert res.confidence is Confidence.CERTIFIED
    assert res.is_certified() and not res.is_numerical() and not res.is_uncertain()
    assert res.orbit_id_real == res.exact_orbit_id_real == orbit_id
    assert res.orbit_id_complex == res.exact_orbit_id_complex == strip_real_suffix(orbit_id)
    assert res.best_orbit_id() == res.exact_orbit_id() == orbit_id
    assert res.candidates == (orbit_id,)
    assert res.orbit_id_real_candidates is None
    assert res.certificate.exact is None

    res_c = classify(normal_form, field=Field.COMPLEX, mode=Mode.FLOAT)
    assert res_c.orbit_id_real is None and res_c.exact_orbit_id_real is None
    assert res_c.best_orbit_id() == strip_real_suffix(orbit_id)
    assert res_c.candidates == (strip_real_suffix(orbit_id),)


def test_float_is_the_default_mode() -> None:
    res = classify(orbit_representative("f1"))
    assert res.mode is Mode.FLOAT
    assert res.input_field is Field.REAL


def test_certificate_and_diagnostics() -> None:
    res = classify(orbit_representative("f1"))
    cert = res.certificate.float
    assert cert.jacobian.as_tuple() == (0.0, 4.0, 0.0, 0.0, 0.0, -1.0)  # J = 4xy - 1
    assert cert.phi1 == ((0.0, 4.0), (4.0, 0.0))
    assert cert.det_phi1 == -16.0
    assert cert.det_phi2 == 32.0
    assert (cert.rank_phi1, cert.rank_phi2, cert.rank_psi1) == (2, 3, 3)

    diag = res.diagnostics
    assert diag["mode"] == "float" and diag["field"] == "R"
    assert diag["tol"] == 1e-10 and diag["uncertainty_band"] == 5.0
    assert diag["uncertain"] is False and diag["uncertain_reasons"] == ()
    assert [t["name"] for t in diag["tests"]] == ["det_phi1", "det_phi2"]
    for t in diag["tests"]:
        assert set(t) == {"name", "status", "exact_nonzero", "margin", "bound"}
        assert t["status"] == "nonzero" and t["exact_nonzero"] is True
        assert t["margin"] > 1e8


def test_constant_terms_do_not_matter(normal_form: QuadraticMap[int]) -> None:
    shifted = QuadraticMap(
        g=Coeffs(*normal_form.g.as_tuple()[:5], 12345.0),
        h=Coeffs(*normal_form.h.as_tuple()[:5], -1e30),
    )
    assert _summary(classify(shifted)) == _summary(classify(normal_form))


# ----------------------------------------------------------------------------
# The exact layer: orbit of the stored binary input
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_exactly_representable_conjugates_are_certified(orbit_id: str) -> None:
    """Integer and dyadic conjugates are stored exactly, so the exact orbit is known."""
    rng = random.Random(f"float-{orbit_id}")
    f = orbit_representative(orbit_id)
    for k in range(20):
        F = random_conjugate(f, rng, num=5, den=1)
        if k % 2:
            F = cast(F, lambda c: c / 8)
        res = classify(cast(F, float), field=Field.REAL)
        assert res.exact_orbit_id_real == orbit_id
        assert res.exact_orbit_id_complex == strip_real_suffix(orbit_id)
        assert res.confidence is Confidence.CERTIFIED
        assert res.orbit_id_real == orbit_id


def test_exact_layer_agrees_with_exact_mode_on_the_stored_numbers() -> None:
    """exact_orbit_id equals Mode.EXACT applied to the binary values of the floats."""
    pytest.importorskip("sympy")
    rng = random.Random(11)
    for i in range(150):
        f = orbit_representative(rng.choice(ORBIT_IDS_REAL))
        F = cast(random_conjugate(f, rng, num=6, den=7), float)
        if i % 3 == 0:
            F = _perturbed(F, 10.0 ** -rng.randint(3, 17))
        res = classify(F, field=Field.REAL)
        exact = classify(cast(F, Fraction), field=Field.REAL, mode=Mode.EXACT)
        assert res.exact_orbit_id_real == exact.orbit_id_real
        assert res.exact_orbit_id_complex == exact.orbit_id_complex
        cert = exact.certificate.exact
        assert cert is not None
        fl = res.certificate.float
        assert (fl.rank_phi1, fl.rank_phi2, fl.rank_psi1) == (
            cert.rank_phi1,
            cert.rank_phi2,
            cert.rank_psi1,
        )
        assert fl.det_phi2 == float(cert.det_phi2)


def test_zero_tolerance_returns_the_exact_orbit() -> None:
    cfg = ClassifierConfig(tol=0.0)
    rng = random.Random(12)
    for _ in range(60):
        f = orbit_representative(rng.choice(ORBIT_IDS_REAL))
        F = _perturbed(cast(random_conjugate(f, rng, num=4, den=3), float), 1e-14)
        res = classify(F, cfg)
        assert res.confidence is Confidence.CERTIFIED
        assert res.orbit_id_real == res.exact_orbit_id_real
        assert res.candidates == (res.orbit_id_real,)


# ----------------------------------------------------------------------------
# Invariance under scalings by powers of two
# ----------------------------------------------------------------------------


def test_small_coefficients_are_not_mistaken_for_zero() -> None:
    res = classify(_qm((0.0, 1e-6, 0.0, 0.0, 0.0, 0.0), (0.0,) * 6))  # (1e-6 xy, 0)
    assert (res.orbit_id_real, res.confidence) == ("f13", Confidence.CERTIFIED)
    res = classify(_qm((0.0, 0.0, 0.0, 1e-9, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 1e-9, 0.0)))
    assert (res.orbit_id_real, res.confidence) == ("f12", Confidence.CERTIFIED)
    res = classify(_qm((1e-300, 0.0, 0.0, 0.0, 1e-300, 0.0), (0.0, 0.0, 1e300, 1e300, 0.0, 0.0)))
    assert (res.orbit_id_real, res.confidence) == ("f1", Confidence.CERTIFIED)


@pytest.mark.parametrize("k", [-1000, -60, -40, -30, -20, -10, 10, 20, 30, 40, 1000])
def test_global_scaling_by_a_power_of_two(k: int, normal_form: QuadraticMap[int]) -> None:
    scaled = cast(normal_form, lambda c: float(c) * 2.0**k)
    assert _summary(classify(scaled)) == _summary(classify(normal_form))


def test_independent_scaling_of_the_two_components() -> None:
    rng = random.Random(13)
    for _ in range(100):
        f = orbit_representative(rng.choice(ORBIT_IDS_REAL))
        F = cast(random_conjugate(f, rng, num=5, den=4), float)
        if rng.random() < 0.5:
            F = _perturbed(F, 10.0 ** -rng.randint(6, 14))
        p, q = rng.randint(-200, 200), rng.randint(-200, 200)
        scaled = QuadraticMap(
            g=Coeffs(*(c * 2.0**p for c in F.g.as_tuple())),
            h=Coeffs(*(c * 2.0**q for c in F.h.as_tuple())),
        )
        for field in (Field.REAL, Field.COMPLEX):
            assert _summary(classify(scaled, field=field)) == _summary(classify(F, field=field))


def test_exchanging_the_components_does_not_change_the_result() -> None:
    rng = random.Random(14)
    for _ in range(60):
        f = orbit_representative(rng.choice(ORBIT_IDS_REAL))
        F = cast(random_conjugate(f, rng, num=5, den=4), float)
        swapped = QuadraticMap(g=F.h, h=F.g)
        a, b = classify(F), classify(swapped)
        assert (a.orbit_id_real, a.exact_orbit_id_real, a.confidence, a.candidates) == (
            b.orbit_id_real,
            b.exact_orbit_id_real,
            b.confidence,
            b.candidates,
        )


# ----------------------------------------------------------------------------
# Exact but ill-conditioned equivalences: a certified result is never wrong
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("k", [5, 10, 15, 20, 25, 30, 40])
def test_ill_conditioned_exact_conjugations(k: int, orbit_id: str) -> None:
    f = cast(orbit_representative(orbit_id), Fraction)
    s = Fraction(1, 2**k)
    identity = [[1, 0], [0, 1]]
    variants = [
        (identity, [[1, 0], [0, s]]),  # y -> 2^-k y
        ([[1, 0], [0, s]], identity),  # second component scaled by 2^-k
        (identity, [[1, Fraction(2**k)], [0, 1]]),  # shear x -> x + 2^k y
        ([[1, 0], [1, s]], identity),  # second component replaced by g + 2^-k h
    ]
    for L, R in variants:
        exact_map = conj(f, L, [0, 0], R, [0, 0])
        F = cast(exact_map, float)
        if cast(F, Fraction) != exact_map:
            continue  # a coefficient such as 2^60 - 1 is not a binary64 number
        res = classify(F, field=Field.REAL)
        # The conjugate is stored exactly, so the exact layer must find the orbit.
        assert res.exact_orbit_id_real == orbit_id
        if res.confidence is Confidence.CERTIFIED:
            assert res.orbit_id_real == orbit_id
        else:
            assert orbit_id in res.candidates
            # The reported orbit is never larger than the true one.
            reported = orbit_info(res.orbit_id_real, field=Field.REAL)
            assert reported.dimension <= orbit_info(orbit_id, field=Field.REAL).dimension


def test_diagonal_scaling_of_the_target_is_harmless(orbit_id: str) -> None:
    f = cast(orbit_representative(orbit_id), Fraction)
    for k in (10, 30, 60):
        L = [[Fraction(1, 2**k), 0], [0, Fraction(2**k)]]
        F = cast(conj(f, L, [0, 0], [[1, 0], [0, 1]], [0, 0]), float)
        res = classify(F)
        assert (res.orbit_id_real, res.confidence) == (orbit_id, Confidence.CERTIFIED)


# ----------------------------------------------------------------------------
# NUMERICAL and UNCERTAIN results
# ----------------------------------------------------------------------------


def test_rounded_decimal_input_is_reported_as_numerical() -> None:
    # 0.1 (x + 3y)^2 is a square, but 0.1, 0.6, 0.9 are rounded to binary numbers
    # for which b^2 - 4ac is not exactly zero.
    f = _qm((0.1, 0.6, 0.9, 0.0, 0.0, 0.0), (0.0,) * 6)
    res = classify(f)
    assert res.confidence is Confidence.NUMERICAL and res.is_numerical()
    assert res.orbit_id_real == "f15"
    assert res.exact_orbit_id_real in {"f13", "f13_0"}
    assert set(res.candidates) == {"f15", res.exact_orbit_id_real}
    assert res.orbit_id_real_candidates == res.candidates
    # 0.1 (x + y)^2 is a square also after rounding: 0.2 is exactly twice 0.1.
    res = classify(_qm((0.1, 0.2, 0.1, 0.0, 0.0, 0.0), (0.0,) * 6))
    assert (res.orbit_id_real, res.confidence) == ("f15", Confidence.CERTIFIED)


def test_family_approaching_f4() -> None:
    """f4 + eps*P is in the generic orbit for every eps > 0.

    Far from f4 the result is the certified generic orbit, close to it the
    result is "numerically f4", and in between it is uncertain; the stored
    input is always recognised as generic.
    """
    f4 = cast(orbit_representative("f4"), float)
    levels = []
    for j in range(2, 17):
        res = classify(_perturbed(f4, 10.0**-j))
        assert res.exact_orbit_id_real == "f1"
        if res.confidence is Confidence.CERTIFIED:
            assert res.orbit_id_real == "f1"
        elif res.confidence is Confidence.NUMERICAL:
            assert res.orbit_id_real == "f4"
            assert set(res.candidates) == {"f1", "f4"}
        else:
            # f4 is a candidate unless a test certified on the box rules it out
            assert "f1" in res.candidates
            assert "f4" in res.candidates or "f4" in res.diagnostics["excluded"]
            assert res.diagnostics["uncertain"] is True
            assert res.diagnostics["uncertain_reasons"]
        levels.append(res.confidence)

    # Monotone transition: certified ... uncertain ... numerical.
    order = {Confidence.CERTIFIED: 0, Confidence.UNCERTAIN: 1, Confidence.NUMERICAL: 2}
    ranks = [order[c] for c in levels]
    assert ranks == sorted(ranks)
    assert levels[0] is Confidence.CERTIFIED  # eps = 1e-2
    assert levels[5] is Confidence.CERTIFIED  # eps = 1e-7 >> tol
    assert levels[-1] is Confidence.NUMERICAL  # eps = 1e-16 << tol
    assert Confidence.UNCERTAIN in levels


def test_tolerance_controls_the_transition() -> None:
    F = _perturbed(cast(orbit_representative("f4"), float), 1e-7)
    assert classify(F, ClassifierConfig(tol=1e-10)).confidence is Confidence.CERTIFIED
    loose = classify(F, ClassifierConfig(tol=1e-4))
    assert (loose.orbit_id_real, loose.confidence) == ("f4", Confidence.NUMERICAL)
    assert loose.exact_orbit_id_real == "f1"


def test_rounded_conjugates_of_degenerate_orbits() -> None:
    """Rational conjugates are rounded when stored as floats.

    The reported orbit must be the orbit of the unrounded map whenever the
    result is not uncertain, although the stored input is usually generic.
    """
    rng = random.Random(15)
    counts = {c: 0 for c in Confidence}
    for _ in range(300):
        oid = rng.choice(ORBIT_IDS_REAL)
        F = random_conjugate(orbit_representative(oid), rng, num=6, den=7)
        res = classify(cast(F, float))
        counts[res.confidence] += 1
        if res.confidence is not Confidence.UNCERTAIN:
            assert res.orbit_id_real == oid
        assert oid in res.candidates
    assert counts[Confidence.NUMERICAL] > 50
    assert counts[Confidence.CERTIFIED] > 50
    assert counts[Confidence.UNCERTAIN] <= 3


@pytest.mark.parametrize(
    ("orbit_id", "expected"),
    [("f11", "f1"), ("f13", "f1_0"), ("f13_0", "f1"), ("f14", "f1")],
)
def test_generic_maps_near_a_map_with_vanishing_jacobian(orbit_id: str, expected: str) -> None:
    """A perturbation of size 2^-20 of a map with J = 0 is generic and certified.

    All coefficients of the Jacobian are then of size 1e-6 and det Phi2 is of
    size 1e-18.  The bound of the higher-order terms is built from the exact
    values of the intermediate quantities, so it is small as well, and the
    decision rests on the first-order term.
    """
    base = cast(
        conj(
            cast(orbit_representative(orbit_id), Fraction),
            [[2, 1], [1, 3]],
            [1, -2],
            [[1, 2], [3, -1]],
            [1, -1],
        ),
        float,
    )
    d = 2.0**-20
    F = _qm(
        tuple(c + d * p for c, p in zip(base.g.as_tuple(), (1, 0, -1, 0, 1, 0), strict=True)),
        tuple(c + d * p for c, p in zip(base.h.as_tuple(), (0, 1, 1, -1, 0, 0), strict=True)),
    )
    res = classify(F)
    assert (res.orbit_id_real, res.confidence) == (expected, Confidence.CERTIFIED)
    margins = {t["name"]: t["margin"] for t in res.diagnostics["tests"]}
    assert margins["det_phi2"] > 50


def test_certified_generic_orbit_is_stable_in_the_whole_box() -> None:
    """CERTIFIED f1/f1_0: every map within the tolerance has the same orbit."""
    rng = random.Random(16)
    cfg = ClassifierConfig(tol=1e-3)
    exact = ClassifierConfig(tol=0.0)
    checked = 0
    for _ in range(60):
        oid = rng.choice(("f1", "f1_0"))
        F = cast(random_conjugate(orbit_representative(oid), rng, num=3, den=2), float)
        res = classify(F, cfg)
        if res.confidence is not Confidence.CERTIFIED:
            continue
        sg = max(abs(c) for c in F.g.as_tuple()[:5])
        sh = max(abs(c) for c in F.h.as_tuple()[:5])
        for _ in range(10):
            moved = QuadraticMap(
                g=Coeffs(*(c + 0.999e-3 * sg * rng.uniform(-1, 1) for c in F.g.as_tuple())),
                h=Coeffs(*(c + 0.999e-3 * sh * rng.uniform(-1, 1) for c in F.h.as_tuple())),
            )
            # The constant terms were perturbed too; they are irrelevant.
            assert classify(moved, exact).orbit_id_real == oid
            checked += 1
    assert checked >= 200


def test_undecided_sign_matters_only_over_the_reals(monkeypatch: pytest.MonkeyPatch) -> None:
    """An undecided sign makes the real answer uncertain and leaves the complex one alone."""
    from quadplane import classification
    from quadplane.backend_float import TreeEvaluation

    def fake_tree(ev: object, tree: object) -> TreeEvaluation:
        return TreeEvaluation(
            exact=("f7", "f7"),
            at_tolerance=("f7", "f7"),
            borderline=False,
            undecided_signs=("disc_quadratic",),
            candidates=frozenset({("f7", "f7"), ("f7", "f7_0")}),
            tests=(),
        )

    monkeypatch.setattr(classification, "evaluate_tree", fake_tree)
    # The fake tree is not computed from the input; for the normal form of f7 the real
    # tests would exclude f7_0 (its discriminant is certified positive).
    monkeypatch.setattr(classification, "excluded_orbits", lambda ev, orbits: {})
    f = cast(orbit_representative("f7"), float)
    real = classify(f, field=Field.REAL)
    assert real.confidence is Confidence.UNCERTAIN
    assert real.candidates == ("f7", "f7_0")
    assert real.diagnostics["uncertain_reasons"] == ("disc_quadratic: sign not decided",)
    cplx = classify(f, field=Field.COMPLEX)
    assert cplx.confidence is Confidence.CERTIFIED
    assert cplx.candidates == ("f7",) and cplx.diagnostics["uncertain"] is False


def test_borderline_real_sign_lists_both_real_orbits() -> None:
    # (x^2 + eps*y^2 + y, xy + x): det Phi1 = -4*eps^2... the conic changes type with eps.
    tol = ClassifierConfig(tol=1e-6)
    seen = set()
    for eps in (1e-2, 1e-5, 3e-6, 1e-6, 3e-7, 1e-9, 0.0, -1e-9, -1e-6, -1e-2):
        f = _qm((1.0, 0.0, eps, 0.0, 1.0, 0.0), (0.0, 1.0, 0.0, 1.0, 0.0, 0.0))
        res = classify(f, tol)
        seen.add((res.confidence, res.orbit_id_real))
        if res.confidence is Confidence.UNCERTAIN:
            assert {"f1", "f1_0"} & set(res.candidates)
            assert "f2" in res.candidates or "f2" in res.diagnostics["excluded"]
    assert (Confidence.CERTIFIED, "f1") in seen or (Confidence.CERTIFIED, "f1_0") in seen
    assert (Confidence.CERTIFIED, "f2") in seen


# ----------------------------------------------------------------------------
# Input handling
# ----------------------------------------------------------------------------


def test_input_types() -> None:
    from decimal import Decimal

    g = (Fraction(1, 3), 0, 0, 0, Decimal("1.5"), 7)
    h = (0, 0, True, 2, 0, 0)
    res = classify(_qm(g, h))  # type: ignore[arg-type]
    assert res.orbit_id_real == "f1"

    numpy = pytest.importorskip("numpy")
    arr_g = numpy.array([1, 0, 0, 0, 1, 0], dtype=numpy.float32)
    arr_h = numpy.array([0, 0, 1, 1, 0, 0], dtype=numpy.int64)
    res = classify(QuadraticMap.from_coeff_lists(arr_g, arr_h))
    assert (res.orbit_id_real, res.confidence) == ("f1", Confidence.CERTIFIED)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc", "1.5", None, 1j])
def test_invalid_coefficients(bad: object) -> None:
    f = _qm((bad, 0.0, 0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 1.0, 1.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(InvalidMapError):
        classify(f)


@pytest.mark.parametrize(
    "cfg",
    [
        ClassifierConfig(tol=-1e-3),
        ClassifierConfig(tol=1.0),
        ClassifierConfig(uncertainty_band=0.5),
    ],
)
def test_invalid_configuration(cfg: ClassifierConfig) -> None:
    with pytest.raises(ValueError):
        classify(orbit_representative("f1"), cfg)


def test_candidates_are_sorted_like_the_catalog() -> None:
    f4 = cast(orbit_representative("f4"), float)
    res = classify(_perturbed(f4, 1e-10), field=Field.REAL)
    assert list(res.candidates) == sorted(res.candidates, key=ORBIT_IDS_REAL.index)
    res = classify(_perturbed(f4, 1e-10), field=Field.COMPLEX)
    assert list(res.candidates) == sorted(res.candidates, key=ORBIT_IDS_COMPLEX.index)
