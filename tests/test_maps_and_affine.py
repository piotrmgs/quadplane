"""Polynomials, maps, invariants and the affine action L o f o R."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from helpers import conj, random_conjugate
from quadplane import (
    Affine2,
    Coeffs,
    QuadraticMap,
    conjugate_map,
    det2,
    det3,
    eval_quadratic,
    jacobian_coeffs,
    orbit_representative,
    phi1_det,
    phi1_from_jacobian,
    phi1_matrix,
    phi2_det,
    phi2_from_jacobian,
    phi2_matrix,
    phi3_matrix,
    phi4_matrix,
    postcompose_map,
    precompose_map,
    psi1_matrix,
)
from quadplane.affine2 import precompose_coeffs

G = Coeffs(1, 2, 3, 5, 7, 11)
H = Coeffs(13, 17, 19, 23, 29, 31)
POINTS = [(-2, 3), (0, 0), (4, -1), (Fraction(1, 3), Fraction(-5, 7))]


# ----------------------------- Coeffs -----------------------------


def test_coeffs_basic_operations() -> None:
    p = Coeffs(2, 3, 5, 7, 11, 13)
    assert p.as_tuple() == (2, 3, 5, 7, 11, 13)
    assert tuple(p) == p.as_tuple()
    assert Coeffs.from_iterable([2, 3, 5, 7, 11, 13]) == p
    assert p.linear_part() == (7, 11)
    assert p.constant_term() == 13
    assert p.hessian() == ((4, 3), (3, 10)) == p.quadratic_form_matrix()
    with pytest.raises(ValueError):
        Coeffs.from_iterable([1, 2, 3])

    for x, y in POINTS:
        expected = 2 * x * x + 3 * x * y + 5 * y * y + 7 * x + 11 * y + 13
        assert p.evaluate(x, y) == expected == eval_quadratic(p, x, y)
        assert p.gradient(x, y) == (4 * x + 3 * y + 7, 3 * x + 10 * y + 11)

    q = Coeffs(6, 5, 4, 3, 2, 1)
    x, y = 2, -3
    assert p.add(q).evaluate(x, y) == p.evaluate(x, y) + q.evaluate(x, y)
    assert p.sub(q).evaluate(x, y) == p.evaluate(x, y) - q.evaluate(x, y)
    assert p.scaled(-4).evaluate(x, y) == -4 * p.evaluate(x, y)


@pytest.mark.parametrize(
    ("coeffs", "text"),
    [
        ((1, 0, 0, 0, 1, 0), "x^2 + y"),
        ((0, 2, 0, 0, -1, 0), "2*x*y - y"),
        ((1, 0, -1, 1, 0, 0), "x^2 - y^2 + x"),
        ((0, 0, 0, 0, 0, 0), "0"),
        ((0, 0, 0, 0, 0, -3), "-3"),
        ((-1, 0, 0, 0, 0, 5), "-x^2 + 5"),
        ((Fraction(1, 2), -1, 0, Fraction(-3, 4), 0, 0), "(1/2)*x^2 - x*y - (3/4)*x"),
        ((0.5, 0, 0, 0, 0, 0), "0.5*x^2"),
    ],
)
def test_coeffs_to_string(coeffs: tuple[object, ...], text: str) -> None:
    assert Coeffs(*coeffs).to_string() == text
    assert str(Coeffs(*coeffs)) == text


def test_coeffs_to_string_with_other_variable_names() -> None:
    assert Coeffs(1, 1, 0, 0, 2, 0).to_string("s", "t") == "s^2 + s*t + 2*t"


# ----------------------------- QuadraticMap -----------------------------


def test_quadratic_map_basic_operations() -> None:
    f = QuadraticMap(g=G, h=H)
    assert QuadraticMap.from_coeff_lists(G.as_tuple(), H.as_tuple()) == f
    assert f.coeff_lists() == (G.as_tuple(), H.as_tuple())
    assert f.split_quadratic_linear() == ((1, 2, 3), (5, 7), (13, 17, 19), (23, 29))
    for x, y in POINTS:
        assert f(x, y) == f.evaluate(x, y) == (G.evaluate(x, y), H.evaluate(x, y))
    with pytest.raises(ValueError):
        QuadraticMap.from_coeff_lists([1, 2, 3], H.as_tuple())
    assert str(orbit_representative("f1")) == "(x^2 + y, y^2 + x)"


def test_jacobian_is_the_determinant_of_the_derivative() -> None:
    f = QuadraticMap(g=G, h=H)
    J = jacobian_coeffs(G, H)
    assert f.jacobian_coeffs() == J
    for x, y in POINTS:
        gx, gy = G.gradient(x, y)
        hx, hy = H.gradient(x, y)
        assert J.evaluate(x, y) == gx * hy - gy * hx == f.J(x, y)


def test_invariant_matrices() -> None:
    f = QuadraticMap(g=G, h=H)
    J = jacobian_coeffs(G, H)
    A, B, C, D, E, F = J.as_tuple()
    assert phi1_matrix(A, B, C) == ((2 * A, B), (B, 2 * C)) == phi1_from_jacobian(J) == f.phi1()
    assert (
        phi2_matrix(A, B, C, D, E, F)
        == ((2 * A, B, D), (B, 2 * C, E), (D, E, 2 * F))
        == phi2_from_jacobian(J)
        == f.phi2()
    )
    assert phi1_det(A, B, C) == det2(f.phi1()) == 4 * A * C - B * B
    assert phi2_det(A, B, C, D, E, F) == det3(f.phi2())
    assert phi3_matrix(G, H) == ((1, 2, 3), (13, 17, 19))
    assert phi4_matrix(G, H) == ((1, 2, 3, 5, 7), (13, 17, 19, 23, 29))
    assert psi1_matrix(G, H) == ((2, 2, 26, 17), (2, 6, 17, 38), (5, 7, 23, 29))


def test_determinants() -> None:
    assert det2(((1, 2), (3, 4))) == -2
    assert det3(((2, 0, 1), (1, 3, 2), (1, 1, 1))) == 2 * (3 - 2) - 0 + 1 * (1 - 3)


def test_invariants_transform_as_expected_under_the_action() -> None:
    """J(L o f o R) = det(L) det(R) (J(f) o R), hence
    det Phi1 -> det(L)^2 det(R)^4 det Phi1 and det Phi2 -> det(L)^3 det(R)^5 det Phi2."""
    rng = random.Random(21)
    f = QuadraticMap(g=G, h=H)
    for _ in range(20):
        L = [[Fraction(rng.randint(-5, 5), rng.randint(1, 4)) for _ in range(2)] for _ in range(2)]
        R = [[Fraction(rng.randint(-5, 5), rng.randint(1, 4)) for _ in range(2)] for _ in range(2)]
        dL = L[0][0] * L[1][1] - L[0][1] * L[1][0]
        dR = R[0][0] * R[1][1] - R[0][1] * R[1][0]
        F2 = conj(f, L, [Fraction(3), Fraction(-1)], R, [Fraction(2), Fraction(5)])
        J = jacobian_coeffs(f.g, f.h)
        J2 = jacobian_coeffs(F2.g, F2.h)
        assert phi1_det(J2.a, J2.b, J2.c) == dL**2 * dR**4 * phi1_det(J.a, J.b, J.c)
        assert phi2_det(*J2.as_tuple()) == dL**3 * dR**5 * phi2_det(*J.as_tuple())


# ----------------------------- Affine2 -----------------------------


def test_affine_constructors_and_validation() -> None:
    assert Affine2.identity() == Affine2(((1, 0), (0, 1)), (0, 0))
    assert Affine2.linear([[1, 2], [3, 4]]) == Affine2(((1, 2), (3, 4)), (0, 0))
    assert Affine2.translation(5, -6) == Affine2(((1, 0), (0, 1)), (5, -6))
    assert Affine2.from_parts([[1, 2], [3, 4]], [5, 6]) == Affine2(((1, 2), (3, 4)), (5, 6))
    with pytest.raises(ValueError):
        Affine2.from_parts(((1, 2, 3), (4, 5, 6)), (0, 0))
    with pytest.raises(ValueError):
        Affine2.from_parts(((1, 0), (0, 1)), (0,))


def test_affine_composition_and_inverse() -> None:
    A = Affine2.from_parts(((2, 1), (-1, 3)), (5, -2))
    B = Affine2.from_parts(((1, 4), (0, -1)), (-3, 7))
    for x, y in POINTS:
        assert A.compose(B).apply(x, y) == A.apply(*B.apply(x, y))
        assert A.apply_point((x, y)) == A.apply(x, y)
    assert A.det() == 7 and A.is_invertible()

    R = Affine2.from_parts(((Fraction(1), Fraction(2)), (Fraction(3), Fraction(5))), (7, -11))
    assert R.inverse().compose(R) == Affine2.identity()
    assert R.compose(R.inverse()) == Affine2.identity()

    singular = Affine2.linear(((1, 2), (2, 4)))
    assert not singular.is_invertible()
    with pytest.raises(ValueError):
        singular.inverse()


def test_composition_of_maps_agrees_with_evaluation() -> None:
    f = QuadraticMap(g=G, h=H)
    R = Affine2.from_parts(((2, 0), (1, 1)), (3, -2))
    L = Affine2.from_parts(((1, 4), (-1, 2)), (5, 7))
    for x, y in POINTS:
        assert precompose_coeffs(G, R).evaluate(x, y) == G.evaluate(*R.apply(x, y))
        assert precompose_map(f, R)(x, y) == f(*R.apply(x, y))
        assert postcompose_map(f, L)(x, y) == L.apply(*f(x, y))
        assert conjugate_map(f, L, R)(x, y) == L.apply(*f(*R.apply(x, y)))
        assert conjugate_map(f, L=L, R=R)(x, y) == L.apply(*f(*R.apply(x, y)))


def test_package_composition_agrees_with_the_independent_one() -> None:
    rng = random.Random(22)
    f = QuadraticMap(g=G, h=H)
    for _ in range(25):
        L = [[Fraction(rng.randint(-6, 6), rng.randint(1, 5)) for _ in range(2)] for _ in range(2)]
        R = [[Fraction(rng.randint(-6, 6), rng.randint(1, 5)) for _ in range(2)] for _ in range(2)]
        tL = [Fraction(rng.randint(-6, 6)), Fraction(rng.randint(-6, 6), 7)]
        sR = [Fraction(rng.randint(-6, 6), 3), Fraction(rng.randint(-6, 6))]
        expected = conj(f, L, tL, R, sR)
        got = conjugate_map(f, Affine2.from_parts(L, tL), Affine2.from_parts(R, sR))
        assert got == expected


def test_the_action_is_a_group_action() -> None:
    """(L2, R2).((L1, R1).f) = (L2 L1, R1 R2).f"""
    f = QuadraticMap(g=G, h=H)
    L1 = Affine2.from_parts(((1, 2), (0, 1)), (1, -1))
    R1 = Affine2.from_parts(((2, 1), (1, 1)), (0, 3))
    L2 = Affine2.from_parts(((0, 1), (-1, 2)), (4, 0))
    R2 = Affine2.from_parts(((1, 0), (3, 1)), (-2, 5))
    twice = conjugate_map(conjugate_map(f, L1, R1), L2, R2)
    once = conjugate_map(f, L2.compose(L1), R1.compose(R2))
    assert twice == once


def test_random_conjugate_helper_is_exact() -> None:
    rng = random.Random(23)
    F = random_conjugate(QuadraticMap(g=G, h=H), rng, num=4, den=3)
    assert all(isinstance(c, Fraction) for c in F.g.as_tuple() + F.h.as_tuple())
