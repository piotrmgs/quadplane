"""
Invariants of a quadratic map ``f = (g, h)`` used by the classification.

With

    g(x, y) = a1 x^2 + b1 x y + c1 y^2 + d1 x + e1 y + k1,
    h(x, y) = a2 x^2 + b2 x y + c2 y^2 + d2 x + e2 y + k2,

the Jacobian determinant is ``J(f) = A x^2 + B x y + C y^2 + D x + E y + F`` with

    A = 2 a1 b2 - 2 a2 b1
    B = 4 a1 c2 - 4 a2 c1
    C = 2 b1 c2 - 2 b2 c1
    D = 2 a1 e2 + d1 b2 - 2 a2 e1 - d2 b1
    E = 2 d1 c2 + b1 e2 - 2 d2 c1 - b2 e1
    F = d1 e2 - d2 e1.

The matrices of Farnik and Jelonek (2017, pp. 446, 450, 451) are

    Phi1 = [[2A, B],          Phi2 = [[2A, B, D],
            [B, 2C]]                  [B, 2C, E],
                                      [D, E, 2F]]

    Phi3 = [[a1, b1, c1],     Phi4 = [[a1, b1, c1, d1, e1],
            [a2, b2, c2]]             [a2, b2, c2, d2, e2]]

    Psi1 = [[2a1, b1, 2a2, b2],
            [b1, 2c1, b2, 2c2],
            [d1, e1, d2, e2]].

All functions are generic in the coefficient type: they use only ``+``, ``-``
and ``*``, so the coefficients can be ``int``, ``float``, ``Fraction``, SymPy
numbers or SymPy expressions (a family of maps with parameters).  Matrices are
returned as nested tuples.
"""

from __future__ import annotations

from typing import TypeVar, cast

from .coef import Coeffs
from .types import Matrix2, Matrix2x3, Matrix2x5, Matrix3, Matrix3x4

T = TypeVar("T")


def _mul_int(x: T, k: int) -> T:
    """``x * k`` for an integer ``k``, typed as the coefficient type."""
    return cast(T, x * k)


# ------------------------------- Determinants -------------------------------


def det2(m: Matrix2[T]) -> T:
    """Determinant of a 2x2 matrix: ((a,b),(c,d)) -> a*d - b*c."""
    (a, b), (c, d) = m
    return a * d - b * c


def det3(m: Matrix3[T]) -> T:
    """Determinant of a 3x3 matrix."""
    (a11, a12, a13), (a21, a22, a23), (a31, a32, a33) = m
    return (
        a11 * (a22 * a33 - a23 * a32)
        - a12 * (a21 * a33 - a23 * a31)
        + a13 * (a21 * a32 - a22 * a31)
    )


# ------------------------- Jacobian and Phi1/Phi2 matrices ----------------------


def jacobian_coeffs(g: Coeffs[T], h: Coeffs[T]) -> Coeffs[T]:
    """
    Return the Jacobian coefficients (A,B,C,D,E,F) of J(g,h) as a Coeffs object.

    Interpretation: the returned object j satisfies
        J(x,y) = j.a*x^2 + j.b*x*y + j.c*y^2 + j.d*x + j.e*y + j.f.
    """
    A = _mul_int(g.a, 2) * h.b - _mul_int(h.a, 2) * g.b
    B = _mul_int(g.a, 4) * h.c - _mul_int(h.a, 4) * g.c
    C = _mul_int(g.b, 2) * h.c - _mul_int(h.b, 2) * g.c
    D = _mul_int(g.a, 2) * h.e + g.d * h.b - _mul_int(h.a, 2) * g.e - h.d * g.b
    E = _mul_int(g.d, 2) * h.c + g.b * h.e - _mul_int(h.d, 2) * g.c - h.b * g.e
    F = g.d * h.e - h.d * g.e
    return Coeffs(A, B, C, D, E, F)


def phi1_matrix(A: T, B: T, C: T) -> Matrix2[T]:
    """Phi1 matrix built from (A,B,C)."""
    return ((_mul_int(A, 2), B), (B, _mul_int(C, 2)))


def phi2_matrix(A: T, B: T, C: T, D: T, E: T, F: T) -> Matrix3[T]:
    """Phi2 matrix built from (A,B,C,D,E,F)."""
    return ((_mul_int(A, 2), B, D), (B, _mul_int(C, 2), E), (D, E, _mul_int(F, 2)))


def phi1_from_jacobian(j: Coeffs[T]) -> Matrix2[T]:
    """Convenience: Phi1 from a Jacobian object j=(A,B,C,D,E,F)."""
    return phi1_matrix(j.a, j.b, j.c)


def phi2_from_jacobian(j: Coeffs[T]) -> Matrix3[T]:
    """Convenience: Phi2 from a Jacobian object j=(A,B,C,D,E,F)."""
    return phi2_matrix(j.a, j.b, j.c, j.d, j.e, j.f)


def phi1_det(A: T, B: T, C: T) -> T:
    """det(Phi1)."""
    return det2(phi1_matrix(A, B, C))


def phi2_det(A: T, B: T, C: T, D: T, E: T, F: T) -> T:
    """det(Phi2)."""
    return det3(phi2_matrix(A, B, C, D, E, F))


# ----------------------------- Auxiliary matrices --------------------------


def phi3_matrix(g: Coeffs[T], h: Coeffs[T]) -> Matrix2x3[T]:
    """Phi3 = [[a1,b1,c1],[a2,b2,c2]]."""
    return ((g.a, g.b, g.c), (h.a, h.b, h.c))


def phi4_matrix(g: Coeffs[T], h: Coeffs[T]) -> Matrix2x5[T]:
    """Phi4 = [[a1,b1,c1,d1,e1],[a2,b2,c2,d2,e2]]."""
    return ((g.a, g.b, g.c, g.d, g.e), (h.a, h.b, h.c, h.d, h.e))


def psi1_matrix(g: Coeffs[T], h: Coeffs[T]) -> Matrix3x4[T]:
    """Psi1; ``rank Psi1 <= 2`` characterises the closure of the orbit of f4."""
    return (
        (_mul_int(g.a, 2), g.b, _mul_int(h.a, 2), h.b),
        (g.b, _mul_int(g.c, 2), h.b, _mul_int(h.c, 2)),
        (g.d, g.e, h.d, h.e),
    )
