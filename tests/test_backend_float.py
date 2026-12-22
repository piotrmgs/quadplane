"""Unit tests of the FLOAT backend: exact evaluation and perturbation bounds."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from helpers import random_conjugate
from quadplane import (
    ORBIT_IDS_REAL,
    Coeffs,
    jacobian_coeffs,
    orbit_representative,
    phi1_matrix,
    phi2_matrix,
    psi1_matrix,
)
from quadplane.backend_float import (
    TEST_DESCRIPTIONS,
    ConicEvaluator,
    InvariantEvaluator,
    Num,
    Status,
    _Evaluator,
    _int_rank,
    conic_tree,
    evaluate_tree,
    orbit_tree,
    to_fraction,
)

MAP_TESTS = (
    "det_phi1",
    "jac_quadratic",
    "det_phi2",
    "degenerate_parabola",
    "psi1_minors",
    "jac_linear",
    "jac_constant",
    "quadratic_parts",
    "linear_parts",
    "disc_quadratic",
    "null_direction",
    "mixed_minors",
    "hess_on_linear",
)
CONIC_TESTS = (
    "det_phi1",
    "jac_quadratic",
    "det_phi2",
    "degenerate_parabola",
    "jac_linear",
    "jac_constant",
    "jac_trace",
    "parallel_lines",
)
JACOBIAN_QUANTITIES = ("A", "B", "C", "D", "E", "F", "det_phi1", "det_phi2")


def _evaluator(g: list[float], h: list[float], tol: Fraction | float = 0) -> InvariantEvaluator:
    return InvariantEvaluator(g, h, tol=to_fraction(tol), band=Fraction(5))


def _random_coefficients(rng: random.Random) -> tuple[list[float], list[float]]:
    """Dyadic coefficients; about one case in three is a conjugate of a normal form."""
    if rng.random() < 0.35:
        f = random_conjugate(orbit_representative(rng.choice(ORBIT_IDS_REAL)), rng, num=3)
        return [float(c) for c in f.g.as_tuple()[:5]], [float(c) for c in f.h.as_tuple()[:5]]

    def coeff() -> float:
        return rng.randint(-64, 64) / 16.0

    return [coeff() for _ in range(5)], [coeff() for _ in range(5)]


def test_every_test_name_is_documented() -> None:
    assert set(MAP_TESTS) | set(CONIC_TESTS) == set(TEST_DESCRIPTIONS)


def test_to_fraction_reads_floats_as_decimals() -> None:
    assert to_fraction(1e-10) == Fraction(1, 10**10)
    assert to_fraction(5.0) == 5
    assert to_fraction(Fraction(1, 3)) == Fraction(1, 3)
    assert to_fraction(0) == 0


def test_int_rank() -> None:
    assert _int_rank([[0, 0], [0, 0]]) == 0
    assert _int_rank([[1, 2], [2, 4]]) == 1
    assert _int_rank([[1, 2], [3, 4]]) == 2
    assert _int_rank([[2, 0, 0, 1], [0, -2, 1, 0], [0, 0, 0, 0]]) == 2
    assert _int_rank([[0, 0, 5], [0, 3, 1], [7, 1, 1]]) == 3
    assert _int_rank([[1, 2, 3], [2, 4, 6], [1, 0, 1]]) == 2


def test_exact_values_match_the_definitions() -> None:
    g = [0.5, -1.25, 3.0, 2.0, -0.75]
    h = [1.5, 0.25, -2.0, 0.125, 4.0]
    a1, b1, c1, d1, e1 = (Fraction(v) for v in g)
    a2, b2, c2, d2, e2 = (Fraction(v) for v in h)
    A = 2 * a1 * b2 - 2 * a2 * b1
    B = 4 * a1 * c2 - 4 * a2 * c1
    C = 2 * b1 * c2 - 2 * b2 * c1
    D = 2 * a1 * e2 + d1 * b2 - 2 * a2 * e1 - d2 * b1
    E = 2 * d1 * c2 + b1 * e2 - 2 * d2 * c1 - b2 * e1
    F = d1 * e2 - d2 * e1
    det1 = 4 * A * C - B * B
    det2 = 2 * A * (4 * C * F - E * E) - B * (2 * B * F - D * E) + D * (B * E - 2 * C * D)
    ev = _evaluator(g, h)
    expected = dict(zip(JACOBIAN_QUANTITIES, (A, B, C, D, E, F, det1, det2), strict=True))
    for name, value in expected.items():
        assert ev.exact_value(name) == value
        assert ev.float_value(name) == float(value)


def test_exact_values_do_not_depend_on_the_tolerance() -> None:
    g = [0.3, -1.7, 2.9, 0.1, -0.6]
    h = [1.1, 0.7, -2.3, 0.9, 4.2]
    reference = _evaluator(g, h, 0)
    for tol in (1e-12, 1e-6, 0.25):
        ev = _evaluator(g, h, tol)
        for name in JACOBIAN_QUANTITIES:
            assert ev.exact_value(name) == reference.exact_value(name)


def test_zero_tolerance_gives_exact_statuses() -> None:
    rng = random.Random(1)
    for _ in range(50):
        g, h = _random_coefficients(rng)
        ev = _evaluator(g, h, 0)
        for name in MAP_TESTS:
            out = ev.outcome(name)
            assert out.status is (Status.NONZERO if out.exact_nonzero else Status.ZERO)


# Degrees of every component of every test in the coefficients of g and of h.
BIDEGREES: dict[str, list[tuple[int, int]]] = {
    "det_phi1": [(2, 2)],
    "jac_quadratic": [(1, 1)] * 3,
    "det_phi2": [(3, 3)],
    "degenerate_parabola": [(2, 2)] * 2,
    "psi1_minors": [(2, 1), (2, 1), (1, 2), (1, 2)],
    "jac_linear": [(1, 1)] * 2,
    "jac_constant": [(1, 1)],
    "quadratic_parts": [(1, 0)] * 3 + [(0, 1)] * 3,
    "linear_parts": [(1, 0)] * 2 + [(0, 1)] * 2,
    "disc_quadratic": [(2, 0), (0, 2)],
    "null_direction": [(3, 2), (2, 3)],
    "mixed_minors": [(1, 1)] * 6,
    "hess_on_linear": [(2, 0)] * 2 + [(0, 2)] * 2,
}


def _values_and_bounds(ev: InvariantEvaluator, name: str) -> list[tuple[Fraction, Fraction]]:
    """Exact value and bound Delta of every component of a test, in the units of the input."""
    kg, kh = ev._factors
    out = []
    for comp, (i, j) in zip(ev._components(name), BIDEGREES[name], strict=True):
        unit = kg**i * kh**j
        out.append((Fraction(comp[0], unit), Fraction(ev._delta(comp), unit)))
    return out


@pytest.mark.parametrize("tol", [Fraction(1, 8), Fraction(1, 1024), Fraction(1, 2**40)])
def test_bound_holds_for_perturbations_inside_the_box(tol: Fraction) -> None:
    """|p(z + d) - p(z)| <= Delta for every component p of every test.

    Coefficients, tolerance and perturbations are dyadic, so that the perturbed
    inputs are exact floats and both sides can be compared as rationals.
    """
    rng = random.Random(2)
    checked = 0
    for _ in range(40):
        g, h = _random_coefficients(rng)
        ev = _evaluator(g, h, tol)
        reference = {name: _values_and_bounds(ev, name) for name in MAP_TESTS}
        sg = max(abs(v) for v in g)
        sh = max(abs(v) for v in h)
        for _ in range(8):
            # corners of the box and random interior points on a dyadic grid
            steps = [
                rng.choice((-64, 64)) if rng.random() < 0.5 else rng.randint(-64, 64)
                for _ in range(10)
            ]
            gp = [v + float(tol) * sg * k / 64 for v, k in zip(g, steps[:5], strict=True)]
            hp = [v + float(tol) * sh * k / 64 for v, k in zip(h, steps[5:], strict=True)]
            moved = _evaluator(gp, hp, 0)
            for name in JACOBIAN_QUANTITIES:
                degree = {"det_phi1": 2, "det_phi2": 3}.get(name, 1)
                delta = Fraction(ev._delta(getattr(ev, name)), ev._jac_factor**degree)
                change = abs(moved.exact_value(name) - ev.exact_value(name))
                assert change <= delta
            for name in MAP_TESTS:
                for (value, delta), (moved_value, _) in zip(
                    reference[name], _values_and_bounds(moved, name), strict=True
                ):
                    assert abs(moved_value - value) <= delta, name
                    checked += 1
    assert checked > 10_000


def test_units_of_the_components_match_the_definitions() -> None:
    """The values returned by ``_values_and_bounds`` are the invariants themselves."""
    g = [0.5, -1.25, 3.0, 2.0, -0.75]
    h = [1.5, 0.25, -2.0, 0.125, 4.0]
    a1, b1, c1, d1, e1 = (Fraction(v) for v in g)
    a2, b2, c2, d2, e2 = (Fraction(v) for v in h)
    ev = _evaluator(g, h, Fraction(1, 1024))
    D = ev.exact_value("D")
    E = ev.exact_value("E")
    expected = {
        "quadratic_parts": [a1, b1, c1, a2, b2, c2],
        "linear_parts": [d1, e1, d2, e2],
        "disc_quadratic": [b1 * b1 - 4 * a1 * c1, b2 * b2 - 4 * a2 * c2],
        "hess_on_linear": [
            2 * a1 * e1 - b1 * d1,
            b1 * e1 - 2 * c1 * d1,
            2 * a2 * e2 - b2 * d2,
            b2 * e2 - 2 * c2 * d2,
        ],
        "mixed_minors": [
            a1 * d2 - d1 * a2,
            a1 * e2 - e1 * a2,
            b1 * d2 - d1 * b2,
            b1 * e2 - e1 * b2,
            c1 * d2 - d1 * c2,
            c1 * e2 - e1 * c2,
        ],
        "null_direction": [
            a1 * E * E - b1 * E * D + c1 * D * D,
            a2 * E * E - b2 * E * D + c2 * D * D,
        ],
        "det_phi1": [ev.exact_value("det_phi1")],
        "det_phi2": [ev.exact_value("det_phi2")],
        "jac_quadratic": [ev.exact_value(k) for k in "ABC"],
        "jac_linear": [D, E],
        "jac_constant": [ev.exact_value("F")],
        "degenerate_parabola": [
            ev.exact_value("B") * D - 2 * ev.exact_value("A") * E,
            2 * ev.exact_value("C") * D - ev.exact_value("B") * E,
        ],
    }
    for name, values in expected.items():
        assert [v for v, _ in _values_and_bounds(ev, name)] == values, name
    # The minors of Psi1, computed from the matrix by cofactor expansion.
    zero = Fraction(0)
    psi = psi1_matrix(Coeffs(a1, b1, c1, d1, e1, zero), Coeffs(a2, b2, c2, d2, e2, zero))

    def det3(cols: tuple[int, int, int]) -> Fraction:
        m = [[Fraction(psi[r][c]) for c in cols] for r in range(3)]
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    minors = [det3(cols) for cols in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    assert [v for v, _ in _values_and_bounds(ev, "psi1_minors")] == minors


def test_nonzero_status_is_stable_inside_the_box() -> None:
    """A test reported NONZERO keeps its sign for every sampled map of the box."""
    rng = random.Random(3)
    checked = 0
    for _ in range(120):
        g, h = _random_coefficients(rng)
        tol = rng.choice((1e-2, 1e-4, 1e-8))
        ev = _evaluator(g, h, tol)
        sg = max(abs(v) for v in g)
        sh = max(abs(v) for v in h)
        stable = [name for name in MAP_TESTS if ev.outcome(name).status is Status.NONZERO]
        for _ in range(6):
            gp = [v + 0.999 * tol * sg * rng.uniform(-1, 1) for v in g]
            hp = [v + 0.999 * tol * sh * rng.uniform(-1, 1) for v in h]
            moved = _evaluator(gp, hp, 0)
            for name in stable:
                out = moved.outcome(name)
                assert out.exact_nonzero
                if name in ("det_phi1", "det_phi2", "jac_constant"):
                    assert out.sign == ev.outcome(name).sign
                checked += 1
    assert checked > 1000


def test_vanishing_invariants_of_a_nearby_map_are_reported_zero() -> None:
    """If a map f0 with p(f0) = 0 lies in Box(z, tol/band), the test for p at z is ZERO.

    Delta is a polynomial in the radius of the box without constant term and
    with non-negative coefficients, so Delta(tol/band) <= Delta(tol)/band.
    """
    rng = random.Random(6)
    tol, band = Fraction(1, 2**20), Fraction(4)
    inner = float(tol / band)
    checked = 0
    for oid in ORBIT_IDS_REAL:
        for _ in range(6):
            f0 = random_conjugate(orbit_representative(oid), rng, num=3)
            g0 = [float(c) for c in f0.g.as_tuple()[:5]]
            h0 = [float(c) for c in f0.h.as_tuple()[:5]]
            base = InvariantEvaluator(g0, h0, tol=Fraction(0), band=band)
            vanishing = [name for name in MAP_TESTS if not base.outcome(name).exact_nonzero]
            sg = max(abs(v) for v in g0)
            sh = max(abs(v) for v in h0)
            # dyadic perturbation of relative size at most 115/128 of the inner box
            g = [v + inner * sg * rng.randint(-115, 115) / 128 for v in g0]
            h = [v + inner * sh * rng.randint(-115, 115) / 128 for v in h0]
            ev = InvariantEvaluator(g, h, tol=tol, band=band)
            for name in vanishing:
                assert ev.outcome(name).status is Status.ZERO, (oid, name)
                checked += 1
    assert checked > 300


def test_first_order_term_dominates_for_small_tolerance() -> None:
    """For det Phi1 of f1 = (x^2 + y, y^2 + x): B = 4 a1 c2 - 4 a2 c1 = 4, A = C = 0.

    det Phi1 = 4AC - B^2 = -16 and its gradient with respect to the coefficients
    has the non-zero entries d/da1 = d/dc2 = -32 (through B); the other
    derivatives vanish because A = C = 0.  With s_g = s_h = 1 the first-order
    bound is 64*tol, so the margin tends to 16 / (64*tol).
    """
    g = [1.0, 0.0, 0.0, 0.0, 1.0]
    h = [0.0, 0.0, 1.0, 1.0, 0.0]
    tol = 1e-9
    out = _evaluator(g, h, tol).outcome("det_phi1")
    assert out.sign == -1
    assert out.margin == pytest.approx(16 / (64 * tol), rel=1e-6)


def test_outcome_is_invariant_under_power_of_two_scaling_of_the_components() -> None:
    rng = random.Random(4)
    for _ in range(30):
        g, h = _random_coefficients(rng)
        ev = _evaluator(g, h, 1e-10)
        scaled = _evaluator([v * 2.0**37 for v in g], [v * 2.0**-51 for v in h], 1e-10)
        for name in MAP_TESTS:
            assert scaled.outcome(name) == ev.outcome(name)


def test_orbit_tree_on_normal_forms() -> None:
    for oid in ORBIT_IDS_REAL:
        f = orbit_representative(oid)
        ev = _evaluator(
            [float(c) for c in f.g.as_tuple()[:5]], [float(c) for c in f.h.as_tuple()[:5]]
        )
        te = evaluate_tree(ev, orbit_tree)
        assert te.exact[1] == oid
        assert te.at_tolerance == te.exact
        assert not te.borderline
        assert te.candidates == frozenset({te.exact})


def _rank_by_elimination(rows: tuple[tuple[int, ...], ...]) -> int:
    """Rank over Q by Gaussian elimination with fractions (reference implementation)."""
    m = [[Fraction(x) for x in row] for row in rows]
    rank = 0
    for col in range(len(m[0])):
        pivot = next((i for i in range(rank, len(m)) if m[i][col] != 0), None)
        if pivot is None:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        for i in range(len(m)):
            if i != rank and m[i][col] != 0:
                factor = m[i][col] / m[rank][col]
                m[i] = [a - factor * b for a, b in zip(m[i], m[rank], strict=True)]
        rank += 1
    return rank


def test_exact_ranks_match_gaussian_elimination() -> None:
    rng = random.Random(5)
    maps = [orbit_representative(oid) for oid in ORBIT_IDS_REAL]
    maps += [random_conjugate(f, rng, num=3) for f in list(maps)]
    for f in maps:
        j = jacobian_coeffs(f.g, f.h)
        expected = (
            _rank_by_elimination(phi1_matrix(j.a, j.b, j.c)),
            _rank_by_elimination(phi2_matrix(j.a, j.b, j.c, j.d, j.e, j.f)),
            _rank_by_elimination(psi1_matrix(f.g, f.h)),
        )
        ev = _evaluator(
            [float(c) for c in f.g.as_tuple()[:5]], [float(c) for c in f.h.as_tuple()[:5]]
        )
        assert ev.exact_ranks() == expected


def test_exact_ranks_of_some_normal_forms() -> None:
    # f1: all matrices of full rank; f4 = (x^2, y^2): J = 4xy and Psi1 has a zero row;
    # f17 = (0, 0): everything vanishes.
    expected = {"f1": (2, 3, 3), "f4": (2, 2, 2), "f6": (1, 1, 2), "f17": (0, 0, 0)}
    for oid, ranks in expected.items():
        f = orbit_representative(oid)
        ev = _evaluator(
            [float(c) for c in f.g.as_tuple()[:5]], [float(c) for c in f.h.as_tuple()[:5]]
        )
        assert ev.exact_ranks() == ranks, oid


def test_candidates_cover_both_outcomes_of_a_borderline_test() -> None:
    # (x^2 + y, y^2 + eps*x): det Phi2 = 32*eps (f1 for eps != 0, f3 for eps = 0).
    tol = Fraction(1, 2**20)
    seen = set()
    for k in range(10, 34):
        eps = 2.0**-k
        ev = InvariantEvaluator(
            [1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, eps, 0.0], tol=tol, band=Fraction(4)
        )
        te = evaluate_tree(ev, orbit_tree)
        assert te.exact == ("f1", "f1")
        status = ev.outcome("det_phi2").status
        seen.add(status)
        if status is Status.NONZERO:
            assert te.at_tolerance == ("f1", "f1") and not te.borderline
        elif status is Status.ZERO:
            assert te.at_tolerance == ("f3", "f3") and not te.borderline
            assert te.candidates == frozenset({("f1", "f1"), ("f3", "f3")})
        else:
            assert te.borderline
            assert te.candidates == frozenset({("f1", "f1"), ("f3", "f3")})
    assert seen == {Status.NONZERO, Status.BORDERLINE, Status.ZERO}


class _TableEvaluator(_Evaluator):
    """Evaluator with prescribed components ``(v, w, sigma, rho)``; unlisted tests vanish."""

    def __init__(self, table: dict[str, list[Num]]) -> None:
        super().__init__(Fraction(5))
        self._table = table

    def _components(self, name: str) -> list[Num]:
        return self._table.get(name, [(0, [0], 0, 0)])


def test_sign_is_undecided_when_components_disagree() -> None:
    """Two components that are clearly nonzero but of opposite signs: no decided sign."""
    plus: Num = (100, [1], 1, 0)  # margin 100
    minus: Num = (-100, [1], 1, 0)
    branch = {"jac_linear": [plus], "null_direction": [plus]}  # A = B = C = 0, (D, E) != 0

    agree = evaluate_tree(_TableEvaluator({**branch, "disc_quadratic": [minus, minus]}), orbit_tree)
    assert agree.at_tolerance == ("f7", "f7_0")
    assert not agree.borderline and agree.undecided_signs == () and not agree.uncertain
    assert agree.candidates == frozenset({("f7", "f7_0")})

    # A component that is zero at the tolerance does not disturb the sign.
    tiny: Num = (1, [1], 100, 0)  # margin 0.01
    mixed = evaluate_tree(_TableEvaluator({**branch, "disc_quadratic": [minus, tiny]}), orbit_tree)
    assert mixed.at_tolerance == ("f7", "f7_0") and not mixed.uncertain

    conflict = _TableEvaluator({**branch, "disc_quadratic": [plus, minus]})
    out = conflict.outcome("disc_quadratic")
    assert out.status is Status.NONZERO and out.sign_conflict
    te = evaluate_tree(conflict, orbit_tree)
    assert not te.borderline
    assert te.undecided_signs == ("disc_quadratic",) and te.uncertain
    assert te.candidates == frozenset({("f7", "f7"), ("f7", "f7_0")})


def test_conic_evaluator_values_and_tree() -> None:
    ev = ConicEvaluator([1.0, 0.0, 1.0, 0.0, 0.0, -1.0], tol=Fraction(0), band=Fraction(5))
    assert ev.exact_value("det_phi1") == 4
    assert ev.exact_value("det_phi2") == -8
    assert ev.exact_phi_ranks() == (2, 3)
    assert evaluate_tree(ev, conic_tree).exact == ("ellipse", "ellipse")

    cases = {
        (0, 0, 0, 0, 0, 0): ("plane", "plane"),
        (0, 0, 0, 0, 0, 3): ("empty", "empty"),
        (0, 0, 0, 1, 2, 3): ("line", "line"),
        (1, 0, -1, 0, 0, 1): ("hyperbola", "hyperbola"),
        (0, 1, 0, 0, 0, 0): ("intersecting_lines", "intersecting_lines"),
        (1, 0, 1, 0, 0, 0): ("intersecting_lines", "point"),
        (1, 0, 1, 0, 0, 1): ("ellipse", "empty"),
        (-2, 0, -3, 0, 0, 1): ("ellipse", "ellipse"),
        (1, 0, 0, 0, -1, 0): ("parabola", "parabola"),
        (1, 2, 1, 2, 2, 1): ("double_line", "double_line"),
        (1, 0, 0, 0, 0, -2): ("parallel_lines", "parallel_lines"),
        (0, 0, 1, 0, 0, 2): ("parallel_lines", "empty"),
    }
    for coeffs, expected in cases.items():
        ev = ConicEvaluator([float(c) for c in coeffs], tol=Fraction(0), band=Fraction(5))
        assert evaluate_tree(ev, conic_tree).exact == expected, coeffs


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        InvariantEvaluator([1.0] * 5, [1.0] * 5, tol=Fraction(-1), band=Fraction(5))
    with pytest.raises(ValueError):
        InvariantEvaluator([1.0] * 5, [1.0] * 5, tol=Fraction(0), band=Fraction(1, 2))
    with pytest.raises(ValueError):
        ConicEvaluator([1.0] * 6, tol=Fraction(-1), band=Fraction(5))


# ----------------------------------------------------------------------------
# The bound of the exact Taylor expansion
# ----------------------------------------------------------------------------


def _taylor_value(poly: object, u: list[Fraction]) -> Fraction:
    """Value of a ``_Taylor`` polynomial at the point ``u`` (8 bits per exponent)."""
    total = Fraction(0)
    for key, c in poly.terms.items():  # type: ignore[attr-defined]
        term = Fraction(c)
        for i, ui in enumerate(u):
            term *= ui ** ((key >> (8 * i)) & 255)
        total += term
    return total


def _fractions(rng: random.Random) -> tuple[list[Fraction], list[Fraction]]:
    g, h = _random_coefficients(rng)
    return [Fraction(v) for v in g], [Fraction(v) for v in h]


def _moved(
    g: list[Fraction], h: list[Fraction], tol: Fraction, u: list[Fraction]
) -> InvariantEvaluator:
    """The evaluator at z + d with d_i = tol * s * u_i (s = s_g or s_h)."""
    sg = max(abs(v) for v in g)
    sh = max(abs(v) for v in h)
    gp = [v + tol * sg * ui for v, ui in zip(g, u[:5], strict=True)]
    hp = [v + tol * sh * ui for v, ui in zip(h, u[5:], strict=True)]
    return InvariantEvaluator(gp, hp, tol=Fraction(0), band=Fraction(5))


def test_taylor_expansion_is_exact() -> None:
    """The expansion, evaluated at u, is the component at the perturbed coefficients."""
    rng = random.Random(41)
    tol = Fraction(1, 64)
    checked = 0
    for _ in range(12):
        g, h = _fractions(rng)
        if max(map(abs, g)) == 0 or max(map(abs, h)) == 0:
            continue
        ev = InvariantEvaluator(g, h, tol=tol, band=Fraction(5))
        kg, kh = ev._factors
        for _ in range(3):
            u = [Fraction(rng.randint(-8, 8), 8) for _ in range(10)]
            moved = _moved(g, h, tol, u)
            mg, mh = moved._factors
            for name in MAP_TESTS:
                for poly, comp, (i, j) in zip(
                    ev._taylor_components(name),
                    moved._components(name),
                    BIDEGREES[name],
                    strict=True,
                ):
                    expected = Fraction(comp[0], mg**i * mh**j)
                    assert _taylor_value(poly, u) / (kg**i * kh**j) == expected, name
                    checked += 1
    assert checked > 1000


def test_taylor_bound_is_sound_and_not_larger_than_the_propagated_bound() -> None:
    """sum |c_alpha| bounds |p(z + d) - p(z)| at all vertices and random points of the box,
    and never exceeds Delta = sigma + rho."""
    rng = random.Random(42)
    tol = Fraction(1, 32)
    vertices = [[Fraction(1 - 2 * ((k >> i) & 1)) for i in range(10)] for k in range(1024)]
    checked = 0
    for n in range(6):
        g, h = _fractions(rng)
        if max(map(abs, g)) == 0 or max(map(abs, h)) == 0:
            continue
        ev = InvariantEvaluator(g, h, tol=tol, band=Fraction(5))
        kg, kh = ev._factors
        bounds = {}
        for name in MAP_TESTS:
            for k, (poly, comp, (i, j)) in enumerate(
                zip(ev._taylor_components(name), ev._components(name), BIDEGREES[name], strict=True)
            ):
                assert poly.bound() <= ev._delta(comp), name
                unit = kg**i * kh**j
                bounds[(name, k)] = (Fraction(comp[0], unit), Fraction(poly.bound(), unit))
        points = vertices if n < 2 else []
        points = points + [
            [Fraction(rng.randint(-16, 16), 16) for _ in range(10)] for _ in range(20)
        ]
        for u in points:
            moved = _moved(g, h, tol, u)
            mg, mh = moved._factors
            for name in MAP_TESTS:
                for k, (comp, (i, j)) in enumerate(
                    zip(moved._components(name), BIDEGREES[name], strict=True)
                ):
                    value, bound = bounds[(name, k)]
                    assert abs(Fraction(comp[0], mg**i * mh**j) - value) <= bound, name
                    checked += 1
    assert checked > 50_000


def test_taylor_bound_shrinks_at_least_linearly_with_the_tolerance() -> None:
    """Delta_T(tol / b) <= Delta_T(tol) / b for b >= 1, as used for property (G3)."""
    rng = random.Random(43)
    tol, band = Fraction(1, 2**20), Fraction(5)
    for _ in range(20):
        g, h = _fractions(rng)
        if max(map(abs, g)) == 0 or max(map(abs, h)) == 0:
            continue
        outer = InvariantEvaluator(g, h, tol=tol, band=band)
        inner = InvariantEvaluator(g, h, tol=tol / band, band=band)
        for name in MAP_TESTS:
            for p_out, p_in, (i, j) in zip(
                outer._taylor_components(name),
                inner._taylor_components(name),
                BIDEGREES[name],
                strict=True,
            ):
                kg, kh = outer._factors
                lg, lh = inner._factors
                big = Fraction(p_out.bound(), kg**i * kh**j)
                small = Fraction(p_in.bound(), lg**i * lh**j)
                assert small <= big / band, name


def test_taylor_bound_is_used_only_where_it_can_decide() -> None:
    """A perturbation of size 1e-7 of a conjugate of f15 (orbit f1): Delta of det Phi2 is
    dominated by its higher-order part; the exact expansion decides det Phi2 != 0."""
    g = [-6.09279077164978e-07, 9.119480137131955e-07, -10.666665964970562]
    g += [6.541916729649565e-07, -3.0476184066636587]
    h = [-4.563601024811146e-07, 3.0474144579151223e-07, 12.0000005565473]
    h += [8.511560591792332e-07, 3.428572340693232]
    ev = _evaluator(g, h, Fraction(1, 10**10))
    assert ev.outcome("det_phi1").bound == "propagated"  # decided by Delta itself
    out = ev.outcome("det_phi2")
    assert (out.status, out.bound) == (Status.NONZERO, "taylor")
    comp = ev.det_phi2
    assert 0.0102 < abs(comp[0]) / ev._delta(comp) < 0.0103  # zero with Delta alone
    assert 77 < out.margin < 78


def test_taylor_expansion_of_a_conic_is_exact() -> None:
    rng = random.Random(44)
    tol = Fraction(1, 64)
    degree = {"det_phi1": 2, "det_phi2": 3, "degenerate_parabola": 2, "parallel_lines": 2}
    checked = 0
    for _ in range(20):
        c = [Fraction(rng.randint(-64, 64), 16) for _ in range(6)]
        if max(map(abs, c)) == 0:
            continue
        ev = ConicEvaluator(c, tol=tol, band=Fraction(5))
        s = max(map(abs, c))
        u = [Fraction(rng.randint(-8, 8), 8) for _ in range(6)]
        moved = ConicEvaluator(
            [v + tol * s * ui for v, ui in zip(c, u, strict=True)],
            tol=Fraction(0),
            band=Fraction(5),
        )
        for name in CONIC_TESTS:
            d = degree.get(name, 1)
            for poly, comp, moved_comp in zip(
                ev._taylor_components(name),
                ev._components(name),
                moved._components(name),
                strict=True,
            ):
                expected = Fraction(moved_comp[0], moved._jac_factor**d)
                assert _taylor_value(poly, u) / ev._jac_factor**d == expected, name
                assert poly.bound() <= ev._delta(comp), name
                checked += 1
    assert checked > 100
