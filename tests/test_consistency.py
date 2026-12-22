"""FLOAT answers are consistent with the tests that are nonzero on the perturbation box.

``quadplane.backend_float.ORBIT_SIGNS`` lists, for each real orbit, the tests whose
components vanish, or have a fixed sign, at every map of the orbit, and
``ORBIT_PAIR_SIGNS`` and ``ORBIT_TRIPLE_SIGNS`` the pairs and triples of components whose
product has a fixed sign there.
The first tests below prove these tables: every listed entry is a polynomial identity
in the entries of the affine maps ``L``, ``R`` (checked with SymPy), and every
component that is not listed takes both signs at explicit maps of the orbit.  The
other tests check that ``classify`` and ``critical_analyze`` never report, or list as
a candidate, an orbit (or a type of critical set) that the tests exclude, and that ``f2``
is not a numerical answer if ``det Phi2``, which is nonzero on ``f2``, is judged zero.
"""

from __future__ import annotations

import random
from fractions import Fraction
from functools import cache
from typing import Any

import pytest

from helpers import cast, random_conjugate, strip_real_suffix
from quadplane import (
    ORBIT_IDS_REAL,
    ClassifierConfig,
    Coeffs,
    Confidence,
    Conic,
    ConicKind,
    Field,
    Mode,
    QuadraticMap,
    classify,
    critical_analyze,
    orbit_representative,
)
from quadplane.backend_float import (
    COMPONENTS,
    CRITICAL_SET_TYPES,
    ORBIT_PAIR_SIGNS,
    ORBIT_SIGNS,
    ORBIT_TRIPLE_SIGNS,
    SIGN_TESTS,
    InvariantEvaluator,
    Status,
    conic_tree,
    evaluate_tree,
    exact_ratios,
    excluded_orbits,
    orbit_tree,
)


def _evaluator(f: QuadraticMap[Any], tol: Fraction = Fraction(0)) -> InvariantEvaluator:
    g = exact_ratios(f.g.as_tuple()[:5], operation="test")
    h = exact_ratios(f.h.as_tuple()[:5], operation="test")
    return InvariantEvaluator(g, h, tol=tol, band=Fraction(5))


def _values(f: QuadraticMap[Any]) -> dict[str, list[int]]:
    """Exact values (up to positive factors) of the components of every test."""
    ev = _evaluator(f)
    return {name: [t[0] for t in ev._components(name)] for name in SIGN_TESTS}


def _sign(v: Any) -> int:
    return 1 if v > 0 else -1 if v < 0 else 0


def _qm(g: tuple[float, ...], h: tuple[float, ...]) -> QuadraticMap[float]:
    return QuadraticMap(g=Coeffs(*g), h=Coeffs(*h))


# ----------------------------------------------------------------------------
# The table of signs
# ----------------------------------------------------------------------------


def test_the_tables_cover_every_orbit_and_test() -> None:
    assert set(ORBIT_SIGNS) == set(ORBIT_PAIR_SIGNS) == set(CRITICAL_SET_TYPES)
    assert set(ORBIT_SIGNS) == set(ORBIT_IDS_REAL)
    values = _values(orbit_representative("f1"))
    assert set(COMPONENTS) == set(SIGN_TESTS) == set(values)
    for name in SIGN_TESTS:
        assert len(COMPONENTS[name]) == len(values[name])
    for orbit_id in ORBIT_IDS_REAL:
        rules = ORBIT_SIGNS[orbit_id]
        assert set(rules) <= set(SIGN_TESTS)
        assert set(rules.values()) <= {"0", "+", "-"}
        pairs = set()
        for (n1, j1), (n2, j2), mark in ORBIT_PAIR_SIGNS[orbit_id]:
            # Pair relations are listed only for components without a sign of their own.
            assert n1 not in rules and n2 not in rules and mark in "+-"
            assert j1 < len(COMPONENTS[n1]) and j2 < len(COMPONENTS[n2])
            pairs |= {((n1, j1), (n2, j2)), ((n2, j2), (n1, j1))}
        for components, mark in ORBIT_TRIPLE_SIGNS[orbit_id]:
            # ... and triples only for such components, no two of which form a listed pair.
            assert mark in "+-" and len(set(components)) == 3
            for name, j in components:
                assert name not in rules and j < len(COMPONENTS[name])
            assert not any((a, b) in pairs for a in components for b in components)


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_listed_signs_hold_and_the_others_occur(orbit_id: str) -> None:
    """Listed entries hold at random maps of the orbit; unlisted ones take both signs."""
    rules = ORBIT_SIGNS[orbit_id]
    rng = random.Random(f"signs-{orbit_id}")
    nf = orbit_representative(orbit_id)
    seen: dict[tuple[str, int], set[int]] = {}
    for k in range(40):
        f = nf if k == 0 else random_conjugate(nf, rng, num=3, den=2)
        for name, values in _values(f).items():
            for j, v in enumerate(values):
                rule = rules.get(name)
                if rule == "0":
                    assert v == 0, (name, j)
                elif rule == "+":
                    assert v >= 0, (name, j)
                elif rule == "-":
                    assert v <= 0, (name, j)
                elif v != 0:
                    seen.setdefault((name, j), set()).add(_sign(v))
    for name in SIGN_TESTS:
        if name not in rules:
            for j in range(len(_values(nf)[name])):
                assert seen.get((name, j)) == {-1, 1}, (name, j)


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_listed_triple_signs_hold_at_random_maps(orbit_id: str) -> None:
    rng = random.Random(f"triples-{orbit_id}")
    nf = orbit_representative(orbit_id)
    for k in range(40):
        values = _values(nf if k == 0 else random_conjugate(nf, rng, num=3, den=2))
        for components, mark in ORBIT_TRIPLE_SIGNS[orbit_id]:
            product = 1
            for name, j in components:
                product *= _sign(values[name][j])
            assert product != (-1 if mark == "+" else 1), components


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_listed_pair_signs_hold_at_random_maps(orbit_id: str) -> None:
    rng = random.Random(f"pairs-{orbit_id}")
    nf = orbit_representative(orbit_id)
    for k in range(40):
        values = _values(nf if k == 0 else random_conjugate(nf, rng, num=3, den=2))
        for (n1, j1), (n2, j2), mark in ORBIT_PAIR_SIGNS[orbit_id]:
            product = _sign(values[n1][j1]) * _sign(values[n2][j2])
            assert product != (-1 if mark == "+" else 1), (n1, j1, n2, j2)


@cache
def _symbolic_components(orbit_id: str) -> tuple[dict[str, list[Any]], tuple[Any, ...]]:
    """Components of every test of L o N o R for the normal form N and symbolic L, R.

    The arithmetic of the evaluator only adds and multiplies; with empty gradients it
    evaluates the tests in any commutative ring, here polynomials in the entries of L, R.
    """
    import sympy as sp

    from quadplane.backend_float import _Evaluator

    x, y = sp.symbols("x y")
    gens = sp.symbols("l11 l12 l21 l22 m11 m12 m21 m22 s1 s2")
    l11, l12, l21, l22, m11, m12, m21, m22, s1, s2 = gens
    X, Y = m11 * x + m12 * y + s1, m21 * x + m22 * y + s2
    nf = orbit_representative(orbit_id)
    parts = []
    for p in (nf.g, nf.h):
        a, b, c, d, e, k = p.as_tuple()
        parts.append(a * X**2 + b * X * Y + c * Y**2 + d * X + e * Y + k)
    rows = []
    for u, v in ((l11, l12), (l21, l22)):
        poly = sp.Poly(sp.expand(u * parts[0] + v * parts[1]), x, y)
        rows.append([poly.coeff_monomial(m) for m in (x**2, x * y, y**2, x, y)])
    ev = InvariantEvaluator.__new__(InvariantEvaluator)
    _Evaluator.__init__(ev, Fraction(1))
    ev._jac_factor = 1
    ev.a1, ev.b1, ev.c1, ev.d1, ev.e1 = ((v, [], 0, 0) for v in rows[0])
    ev.a2, ev.b2, ev.c2, ev.d2, ev.e2 = ((v, [], 0, 0) for v in rows[1])
    comps = {name: [t[0] for t in ev._components(name)] for name in SIGN_TESTS}
    return comps, gens


@cache
def _factor_list(expr: Any, gens: tuple[Any, ...]) -> Any:
    import sympy as sp

    return sp.factor_list(expr, *gens)


def _has_sign(gens: tuple[Any, ...], *exprs: Any) -> int:
    """+1 (-1) if the product of ``exprs`` is >= 0 (<= 0) for all real values of ``gens``
    because it factors into a constant, even powers, and polynomials with only even
    monomials and coefficients of one sign; 0 if the factorization does not show it."""
    import sympy as sp

    sign = 1
    exponents: dict[Any, int] = {}
    for expr in exprs:
        const, factors = _factor_list(expr, gens)
        sign *= _sign(const)
        for factor, exponent in factors:
            exponents[factor] = exponents.get(factor, 0) + exponent
    for factor, exponent in exponents.items():
        if exponent % 2 == 0:
            continue
        terms = sp.Poly(factor, *gens).terms()
        if not all(all(k % 2 == 0 for k in monomial) for monomial, _ in terms):
            return 0
        coefficient_signs = {_sign(c) for _, c in terms}
        if len(coefficient_signs) != 1:
            return 0
        sign *= coefficient_signs.pop()
    return sign


def test_listed_signs_are_polynomial_identities() -> None:
    """Every entry of ORBIT_SIGNS holds identically on the orbit (proof by computation)."""
    sp = pytest.importorskip("sympy")
    l11, l12, l21, l22, m11, m12, m21, m22, s1, s2 = sp.symbols(
        "l11 l12 l21 l22 m11 m12 m21 m22 s1 s2"
    )
    k = (l11 * l22 - l12 * l21) * (m11 * m22 - m12 * m21)
    lagrange = (m11 * s2 - m21 * s1) ** 2 + (m12 * s2 - m22 * s1) ** 2
    # D^2 + E^2 - 4F(A + C) for J = 4xy (f3, f4), J = 2(x^2 + y^2) (f4_0) and J = y - x (f7).
    sums_of_squares = {
        "f3": 16 * k**2 * lagrange,
        "f4": 16 * k**2 * lagrange,
        "f4_0": -16 * k**2 * lagrange,
        "f7": k**2 * ((m21 - m11) ** 2 + (m22 - m12) ** 2),
    }
    checked = 0
    for orbit_id in ORBIT_IDS_REAL:
        comps, gens = _symbolic_components(orbit_id)
        for name, rule in ORBIT_SIGNS[orbit_id].items():
            for expr in map(sp.expand, comps[name]):
                if rule == "0":
                    assert expr == 0, (orbit_id, name)
                elif name == "parallel_lines" and orbit_id in sums_of_squares:
                    assert sp.expand(expr - sums_of_squares[orbit_id]) == 0, orbit_id
                else:
                    assert _has_sign(gens, expr) == (1 if rule == "+" else -1), (orbit_id, name)
                checked += 1
    assert checked == 362


def test_listed_pair_signs_are_polynomial_identities() -> None:
    """Every entry of ORBIT_PAIR_SIGNS: the product has the sign shown by its factorization."""
    pytest.importorskip("sympy")
    checked = 0
    for orbit_id in ORBIT_IDS_REAL:
        if not ORBIT_PAIR_SIGNS[orbit_id]:
            continue
        comps, gens = _symbolic_components(orbit_id)
        for (n1, j1), (n2, j2), mark in ORBIT_PAIR_SIGNS[orbit_id]:
            sign = _has_sign(gens, comps[n1][j1], comps[n2][j2])
            assert sign == (1 if mark == "+" else -1), (orbit_id, n1, j1, n2, j2)
            checked += 1
    assert checked == 81


def test_listed_triple_signs_are_polynomial_identities() -> None:
    """Every entry of ORBIT_TRIPLE_SIGNS: the product has the sign shown by its factorization."""
    pytest.importorskip("sympy")
    checked = 0
    for orbit_id in ORBIT_IDS_REAL:
        if not ORBIT_TRIPLE_SIGNS[orbit_id]:
            continue
        comps, gens = _symbolic_components(orbit_id)
        for components, mark in ORBIT_TRIPLE_SIGNS[orbit_id]:
            exprs = [comps[name][j] for name, j in components]
            assert _has_sign(gens, *exprs) == (1 if mark == "+" else -1), (orbit_id, components)
            checked += 1
    assert checked == 152


def test_critical_set_types_are_those_of_the_conic_tree() -> None:
    rng = random.Random(21)
    for orbit_id in ORBIT_IDS_REAL:
        nf = orbit_representative(orbit_id)
        for k in range(10):
            f = nf if k == 0 else random_conjugate(nf, rng, num=4, den=3)
            assert evaluate_tree(_evaluator(f), conic_tree).exact == CRITICAL_SET_TYPES[orbit_id]


def test_certified_signs_of_a_test() -> None:
    ev = _evaluator(orbit_representative("f1"), tol=Fraction(1, 10**10))
    out = ev.outcome("det_phi1")  # det Phi1 = -16
    assert out.status is Status.NONZERO and out.certified_signs == (-1,)
    out = ev.outcome("jac_quadratic")  # (A, B, C) = (0, 4, 0)
    assert out.status is Status.NONZERO and out.certified_signs == (0, 1, 0)
    out = _evaluator(orbit_representative("f2"), tol=Fraction(1, 10**10)).outcome("det_phi1")
    assert out.status is Status.ZERO and out.certified_signs == (0,)


# ----------------------------------------------------------------------------
# Maps whose orbit at the tolerance is excluded
# ----------------------------------------------------------------------------


def _map_with_det_phi1_positive(t: float) -> QuadraticMap[float]:
    """(x^2 - t y^2 + 2x, x^2 + t xy - t y^2 + 2x + t(1 - t) y), in f1_0 with det Phi1 = 16 t^3."""
    return _qm((1.0, 0.0, -t, 2.0, 0.0, 0.0), (1.0, t, -t, 2.0, t * (1 - t), 0.0))


def test_map_with_det_phi1_positive_is_certified_with_the_exact_taylor_bound() -> None:
    """t = 2^-13: the bound propagated through the formula of det Phi2 is too large to decide
    det Phi2 != 0 (version 1.1.0 then reached f3, which needs det Phi1 < 0); the bound of the
    exact Taylor expansion decides it, and every map of the box lies in f1_0."""
    f = _map_with_det_phi1_positive(2.0**-13)
    res = classify(f)
    tests = [(t["name"], t["status"], t["bound"]) for t in res.diagnostics["tests"]]
    assert tests == [("det_phi1", "nonzero", "propagated"), ("det_phi2", "nonzero", "taylor")]
    assert (res.orbit_id_real, res.confidence, res.candidates) == (
        "f1_0",
        Confidence.CERTIFIED,
        ("f1_0",),
    )
    res_c = classify(f, field=Field.COMPLEX)
    assert (res_c.orbit_id_complex, res_c.confidence) == ("f1", Confidence.CERTIFIED)
    crit = critical_analyze(f, mode=Mode.FLOAT)
    assert (crit.kind, crit.confidence) == (ConicKind.ELLIPSE, Confidence.CERTIFIED)
    for tol in (1e-13, 0.0):
        res = classify(f, ClassifierConfig(tol=tol))
        assert (res.orbit_id_real, res.confidence) == ("f1_0", Confidence.CERTIFIED)


def test_f3_is_excluded_when_det_phi1_is_positive_on_the_box() -> None:
    """t = 2^-16: det Phi2 is zero and the minors of Psi1 borderline, which reaches f3; but
    det Phi1 > 0 on the whole box and det Phi1 < 0 on every real map of f3."""
    f = _map_with_det_phi1_positive(2.0**-16)
    res = classify(f)
    tests = [(t["name"], t["status"]) for t in res.diagnostics["tests"]]
    assert tests == [("det_phi1", "nonzero"), ("det_phi2", "zero"), ("psi1_minors", "borderline")]
    assert res.exact_orbit_id_real == "f1_0"
    assert (res.orbit_id_real, res.confidence) == ("f1_0", Confidence.UNCERTAIN)
    assert res.candidates == ("f1_0", "f4_0")
    assert res.diagnostics["excluded"] == {"f3": "det Phi1 > 0 on the box, but det Phi1 <= 0 on f3"}
    assert "f3 reached at the tolerance is excluded" in res.diagnostics["uncertain_reasons"]

    res_c = classify(f, field=Field.COMPLEX)
    assert (res_c.orbit_id_complex, res_c.confidence) == ("f1", Confidence.UNCERTAIN)
    assert res_c.candidates == ("f1", "f4")
    assert set(res_c.diagnostics["excluded"]) == {"f3"}


def test_f3_is_never_reported_along_the_family() -> None:
    """det Phi1 = 16 t^3 > 0 for every t > 0, so no member lies in f3."""
    for k in range(1, 41):
        f = _map_with_det_phi1_positive(2.0**-k)
        for field in (Field.REAL, Field.COMPLEX):
            res = classify(f, field=field)
            assert res.best_orbit_id() != "f3" and "f3" not in res.candidates, (k, field)


def test_nearby_map_of_a_smaller_orbit_is_detected_not_recovered() -> None:
    """(x^2 + 2^-40 y, y^2) lies in f3; (x^2, y^2), in f4, differs from it by 2^-40."""
    f = _qm((1.0, 0.0, 0.0, 0.0, 2.0**-40, 0.0), (0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
    res = classify(f)
    assert res.exact_orbit_id_real == "f3"
    assert (res.orbit_id_real, res.confidence) == ("f4", Confidence.NUMERICAL)
    assert res.candidates == ("f3", "f4")
    assert res.diagnostics["excluded"] == {}
    res = classify(f, ClassifierConfig(tol=1e-13))
    assert (res.orbit_id_real, res.confidence) == ("f3", Confidence.CERTIFIED)


# Perturbed rational conjugates of normal forms, rounded to floats (found by a random search).
F13_0_PERTURBED = _qm(
    (
        12.704166664209753,
        37.49999999717046,
        41.66666666716916,
        -7.222222218602973,
        -19.99999999966471,
        6.085185182337635,
    ),
    (
        -68.60249999337614,
        -202.50000000032236,
        -225.0000000071672,
        38.99999999728848,
        107.99999998989308,
        -14.531428554947363,
    ),
)
F9_PERTURBED = _qm(
    (
        13.714285597737517,
        -3.918367364647297,
        0.2798833516869749,
        3.695237981010445,
        -0.7231292937246883,
        -0.8968254456354603,
    ),
    (
        63.99999964887273,
        -18.285713799373113,
        1.3061222251864775,
        14.66666632658552,
        -1.1190475393418269,
        1.5555550954549069,
    ),
)


def test_f8_is_excluded_when_the_discriminant_is_negative_on_the_box() -> None:
    """The tests at the tolerance lead to f8, whose quadratic forms have a real linear
    factor, hence a discriminant >= 0; a discriminant is negative on the box."""
    res = classify(F13_0_PERTURBED)
    tests = [(t["name"], t["status"]) for t in res.diagnostics["tests"]]
    assert tests[-2:] == [("disc_quadratic", "nonzero"), ("null_direction", "zero")]
    assert res.exact_orbit_id_real == "f1"
    assert (res.orbit_id_real, res.confidence) == ("f1", Confidence.UNCERTAIN)
    assert "f8" not in res.candidates and "f1" in res.candidates
    assert res.diagnostics["excluded"]["f8"] == (
        "b1^2 - 4a1c1 < 0 on the box, but b1^2 - 4a1c1 >= 0 on f8"
    )


def test_a_test_off_the_decision_path_can_exclude_the_orbit() -> None:
    """The tests at the tolerance lead to f5 (det Phi1 judged zero), but det Phi2, which
    vanishes on f5, is nonzero on the whole box."""
    res = classify(F9_PERTURBED)
    assert [t["name"] for t in res.diagnostics["tests"]] == [
        "det_phi1",
        "jac_quadratic",
        "degenerate_parabola",
        "psi1_minors",
    ]
    assert (res.orbit_id_real, res.confidence) == ("f1", Confidence.UNCERTAIN)
    assert res.candidates == ("f1",)
    assert res.diagnostics["excluded"] == {"f5": "det Phi2 != 0 on the box, but det Phi2 = 0 on f5"}
    crit = critical_analyze(F9_PERTURBED, mode=Mode.FLOAT)
    assert (crit.kind, crit.confidence) == (ConicKind.HYPERBOLA, Confidence.UNCERTAIN)


# A rounded perturbation of a conjugate of (x^2, 0); the stored input lies in f1.
F15_PERTURBED = _qm(
    (
        5.99999998504633,
        1.7142857099652051,
        0.12244897928192652,
        3.9999999936475668,
        0.5714285706247803,
        0.41666666629667914,
    ),
    (
        1.6000000026834695,
        0.45714285657797027,
        0.03265306115590172,
        1.0666666650436105,
        0.15238095203751337,
        4.177777773040791,
    ),
)


@pytest.mark.parametrize("band", [1.0, 1.5, 2.0, 5.0])
def test_f6_is_excluded_by_a_relation_of_three_components(band: float) -> None:
    """A < 0, a1d2 - a2d1 < 0 and 2a2e2 - b2d2 > 0 on the whole box (each with margin > 1),
    while their product is <= 0 at every map of f6; version 1.1.0 and the pair rule
    reported f6 (numerical) for band <= 2 and listed it as a candidate for band 5."""
    res = classify(F15_PERTURBED, ClassifierConfig(uncertainty_band=band))
    assert res.exact_orbit_id_real == "f1"
    assert res.orbit_id_real != "f6" and "f6" not in res.candidates
    assert res.diagnostics["excluded"]["f6"] == (
        "A < 0, a1d2 - a2d1 < 0, 2a2e2 - b2d2 > 0 on the box, "
        "but A*(a1d2 - a2d1)*(2a2e2 - b2d2) <= 0 on f6"
    )


# ----------------------------------------------------------------------------
# f2 is not reported as numerical when the test of det Phi2, nonzero on f2, is zero
# ----------------------------------------------------------------------------

F2_NEEDS_DET_PHI2 = "f2 reached at the tolerance requires det Phi2 != 0, but det_phi2 is zero"


def _crossing_lines(eps: float) -> QuadraticMap[float]:
    """(x^2 - x, xy + eps y^2), in f3 for eps != 0 and in f5 for eps = 0."""
    return _qm((1.0, 0.0, 0.0, -1.0, 0.0, 0.0), (0.0, 1.0, eps, 0.0, 0.0, 0.0))


def test_no_map_has_the_outcomes_that_lead_to_f2_and_det_phi2_zero() -> None:
    """det Phi1 = det Phi2 = 0 imply BD - 2AE = 2CD - BE = 0."""
    sp = pytest.importorskip("sympy")
    A, B, C, D, E, F = sp.symbols("A B C D E F")
    det1 = 4 * A * C - B**2
    det2 = sp.Matrix([[2 * A, B, D], [B, 2 * C, E], [D, E, 2 * F]]).det()
    assert sp.expand(2 * A * det2 - det1 * (4 * A * F - D**2) + (B * D - 2 * A * E) ** 2) == 0
    assert sp.expand(2 * C * det2 - det1 * (4 * C * F - E**2) + (2 * C * D - B * E) ** 2) == 0


@pytest.mark.parametrize("band", [1.0, 5.0])
def test_f2_with_det_phi2_zero_is_uncertain(band: float) -> None:
    """For 2^-18 >= eps >= 2^-28 the tests find det Phi1 = 0 and a parabola, although the
    stored input has det Phi2 = 0 and the critical set is a pair of lines."""
    for k in range(18, 29):
        f = _crossing_lines(2.0**-k)
        res = classify(f, ClassifierConfig(uncertainty_band=band))
        tests = [(t["name"], t["status"]) for t in res.diagnostics["tests"]]
        assert tests == [
            ("det_phi1", "zero"),
            ("jac_quadratic", "nonzero"),
            ("degenerate_parabola", "nonzero"),
            ("det_phi2", "zero"),
        ]
        assert res.exact_orbit_id_real == "f3"
        assert (res.orbit_id_real, res.confidence) == ("f3", Confidence.UNCERTAIN)
        assert res.candidates == ("f1", "f1_0", "f2", "f3")
        assert res.diagnostics["uncertain_reasons"] == (F2_NEEDS_DET_PHI2,)

        res_c = classify(f, ClassifierConfig(uncertainty_band=band), field=Field.COMPLEX)
        assert (res_c.orbit_id_complex, res_c.confidence) == ("f3", Confidence.UNCERTAIN)
        assert res_c.candidates == ("f1", "f2", "f3")
        crit = critical_analyze(f, mode=Mode.FLOAT)
        assert (crit.kind, crit.confidence) == (ConicKind.INTERSECTING_LINES, Confidence.UNCERTAIN)


def test_f2_with_det_phi2_zero_for_a_generic_input() -> None:
    """The same map with one coefficient changed by 2^-44: the stored input lies in f1."""
    g, h = _crossing_lines(2.0**-20).g.as_tuple(), _crossing_lines(2.0**-20).h.as_tuple()
    res = classify(_qm((*g[:4], 2.0**-44, 0.0), h))
    assert res.exact_orbit_id_real == "f1"
    assert (res.orbit_id_real, res.confidence) == ("f1", Confidence.UNCERTAIN)
    assert res.candidates == ("f1", "f1_0", "f2", "f3")


def test_a_stored_input_in_f2_is_still_certified() -> None:
    """(x^2 - eps^2 y^2 - x, xy + eps y^2) lies in f2, although det Phi2 is zero at the
    tolerance; the orbit of the stored input is a fact."""
    eps = 2.0**-20
    f = _qm((1.0, 0.0, -eps * eps, -1.0, 0.0, 0.0), (0.0, 1.0, eps, 0.0, 0.0, 0.0))
    assert _evaluator(f, tol=Fraction(1, 10**10)).outcome("det_phi2").status is Status.ZERO
    for field in (Field.REAL, Field.COMPLEX):
        res = classify(f, field=field)
        assert (res.best_orbit_id(), res.confidence) == ("f2", Confidence.CERTIFIED)


# Families in an orbit with rank Phi1 < 2 or rank Phi2 < 3 that approach a smaller orbit.
_FAMILIES = (
    lambda e: ((1, 0, 0, -1, 0, 0), (0, 1, e, 0, 0, 0)),  # f3 -> f5
    lambda e: ((1, 0, 0, 0, e, 0), (0, 0, 1, 0, 0, 0)),  # f3 -> f4
    lambda e: ((1, 0, 0, -1, e, 0), (0, 1, 0, 0, 0, 0)),  # f2 -> f5
    lambda e: ((1, 0, 0, -e, 0, 0), (0, 1, 0, 0, 0, 0)),  # f5 -> f6
    lambda e: ((0, 1, 0, 0, 0, 0), (0, 0, 0, 1, e, 0)),  # f7 -> f8
    lambda e: ((0, 0, 0, 1, 0, 0), (1, e, 0, 0, 0, 0)),  # f8 -> f11
)


def test_ranks_of_a_numerical_answer_near_a_map_of_smaller_rank() -> None:
    """If the box of radius tol/band around the input contains a map with rank Phi1 < 2
    (rank Phi2 < 3), a numerical answer is an orbit with rank Phi1 < 2 (rank Phi2 < 3)."""
    rng = random.Random(2)
    radius = Fraction(1, 10**10) / 5
    ranks = {oid: _evaluator(orbit_representative(oid)).exact_ranks() for oid in ORBIT_IDS_REAL}
    numerical = corrected = 0
    for family in _FAMILIES:
        for k in range(4, 45, 2):
            g, h = family(Fraction(1, 2**k))
            f0 = random_conjugate(QuadraticMap(Coeffs(*g), Coeffs(*h)), rng, num=4, den=3)
            r1, r2, _ = _evaluator(f0).exact_ranks()
            assert r1 < 2 or r2 < 3
            moved = []
            for p in (f0.g.as_tuple(), f0.h.as_tuple()):
                size = max(map(abs, p[:5])) * radius * Fraction(99, 100)
                q = [v + size * Fraction(rng.randint(-100, 100), 100) for v in p]
                scale = max(map(abs, q[:5]))
                assert all(abs(v - w) <= radius * scale for v, w in zip(p[:5], q[:5], strict=True))
                moved.append(Coeffs(*q))
            for f in (f0, QuadraticMap(*moved)):
                for field in (Field.REAL, Field.COMPLEX):
                    res = classify(f, field=field)
                    corrected += F2_NEEDS_DET_PHI2 in res.diagnostics["uncertain_reasons"]
                    if res.confidence is not Confidence.NUMERICAL:
                        continue
                    numerical += 1
                    reported = ranks[res.best_orbit_id()]
                    assert r1 == 2 or reported[0] < 2, (family(0), k, str(res))
                    assert r2 == 3 or reported[1] < 3, (family(0), k, str(res))
    assert numerical > 100 and corrected > 10


def test_imaginary_conics_are_still_reported_for_conics() -> None:
    """Only the critical set of a map is restricted; a conic is analysed as before."""
    analysis = Conic(Coeffs(1, 0, 1, 0, 0, 1)).analyze(mode=Mode.FLOAT)  # x^2 + y^2 + 1
    assert (analysis.kind, analysis.confidence) == (ConicKind.EMPTY, Confidence.CERTIFIED)
    assert analysis.invariants["excluded"] == ()


# ----------------------------------------------------------------------------
# No answer contradicts a test that is nonzero on the box
# ----------------------------------------------------------------------------


def _perturbed_inputs() -> list[QuadraticMap[float]]:
    rng = random.Random(31)
    maps = []
    for orbit_id in ORBIT_IDS_REAL:
        nf = orbit_representative(orbit_id)
        for _ in range(4):
            f = cast(random_conjugate(nf, rng, num=6, den=7), float)
            for delta in (0.0, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7):
                maps.append(
                    QuadraticMap(
                        g=Coeffs(*(c + delta * rng.uniform(-1, 1) for c in f.g.as_tuple())),
                        h=Coeffs(*(c + delta * rng.uniform(-1, 1) for c in f.h.as_tuple())),
                    )
                )
    return maps


def test_no_answer_contradicts_a_nonzero_test() -> None:
    changed = 0
    for f in _perturbed_inputs():
        excluded = excluded_orbits(_evaluator(f, tol=Fraction(1, 10**10)))
        res = classify(f)
        assert res.exact_orbit_id_real not in excluded
        assert res.orbit_id_real not in excluded
        assert not set(res.candidates) & set(excluded)
        assert {res.orbit_id_real, res.exact_orbit_id_real} <= set(res.candidates)
        reached = evaluate_tree(_evaluator(f, tol=Fraction(1, 10**10)), orbit_tree).at_tolerance
        changed += reached[1] in excluded

        res_c = classify(f, field=Field.COMPLEX)
        excluded_c = {
            strip_real_suffix(oid)
            for oid in excluded
            if all(
                r in excluded
                for r in ORBIT_IDS_REAL
                if strip_real_suffix(r) == strip_real_suffix(oid)
            )
        }
        assert res_c.orbit_id_complex not in excluded_c
        assert not set(res_c.candidates) & excluded_c

        possible = {CRITICAL_SET_TYPES[oid] for oid in ORBIT_IDS_REAL if oid not in excluded}
        crit = critical_analyze(f, mode=Mode.FLOAT)
        assert crit.kind.value in {types[1] for types in possible}
        assert set(crit.invariants["candidates"]) <= {types[1] for types in possible}
        crit_c = critical_analyze(f, mode=Mode.FLOAT, field=Field.COMPLEX)
        assert crit_c.kind.value in {types[0] for types in possible}
    assert changed > 0  # the inputs do contain answers that the rule corrects


# ----------------------------------------------------------------------------
# The critical set reported in FLOAT mode is that of the reported orbit
# ----------------------------------------------------------------------------


def test_critical_set_of_the_family_follows_the_classification() -> None:
    """t = 2^-16: classify gives f1_0 (uncertain, candidates f1_0, f4_0); the critical set is
    the ellipse of f1_0, uncertain, with the point of f4_0 as the other candidate."""
    f = _map_with_det_phi1_positive(2.0**-16)
    crit = critical_analyze(f, mode=Mode.FLOAT)
    assert (crit.kind, crit.exact_kind, crit.confidence) == (
        ConicKind.ELLIPSE,
        ConicKind.ELLIPSE,
        Confidence.UNCERTAIN,
    )
    assert crit.invariants["orbit"] == "f1_0"
    assert crit.invariants["candidates"] == ("ellipse", "point")


def test_critical_set_follows_the_classification() -> None:
    maps = [_map_with_det_phi1_positive(2.0**-k) for k in range(1, 41)]
    maps += _perturbed_inputs()[::3]
    for f in maps:
        res = classify(f)
        crit = critical_analyze(f, mode=Mode.FLOAT)
        assert crit.confidence is res.confidence
        assert crit.invariants["orbit"] == res.orbit_id_real
        assert crit.kind.value == CRITICAL_SET_TYPES[res.orbit_id_real][1]
        assert crit.exact_kind is not None
        assert crit.exact_kind.value == CRITICAL_SET_TYPES[res.exact_orbit_id_real][1]
        expected = {CRITICAL_SET_TYPES[oid][1] for oid in res.candidates}
        assert set(crit.invariants["candidates"]) == expected

        res_c = classify(f, field=Field.COMPLEX)
        crit_c = critical_analyze(f, mode=Mode.FLOAT, field=Field.COMPLEX)
        assert crit_c.confidence is res_c.confidence
        forms = [r for r in ORBIT_IDS_REAL if strip_real_suffix(r) == res_c.orbit_id_complex]
        assert crit_c.kind.value in {CRITICAL_SET_TYPES[r][0] for r in forms}
