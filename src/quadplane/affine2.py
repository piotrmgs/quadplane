"""
Affine transformations of the plane and their action on quadratic maps.

:class:`Affine2` represents ``x -> A x + t``.  The functions
:func:`precompose_map` (``f o R``), :func:`postcompose_map` (``L o f``) and
:func:`conjugate_map` (``L o f o R``) implement the group action under which
quadratic maps are classified.

The arithmetic is generic: it works with ``int``, ``float``,
``fractions.Fraction`` and SymPy numbers.  With exact number types the results
are exact; with floats each operation is rounded as usual.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .coef import Coeffs
from .quadratic_map import QuadraticMap

Number = Any
Mat2 = tuple[tuple[Number, Number], tuple[Number, Number]]
Vec2 = tuple[Number, Number]

DIM: int = 2


def _as_mat2(A: Iterable[Iterable[Number]]) -> Mat2:
    rows = [tuple(row) for row in A]
    if len(rows) != DIM or any(len(r) != DIM for r in rows):
        raise ValueError("Expected 2x2 matrix.")
    return (rows[0], rows[1])


def _as_vec2(t: Iterable[Number]) -> Vec2:
    v = tuple(t)
    if len(v) != DIM:
        raise ValueError("Expected length-2 vector.")
    return (v[0], v[1])


@dataclass(frozen=True)
class Affine2:
    """Affine transformation of the plane: ``x -> A x + t``.

    ``A`` is a 2x2 matrix given as nested tuples, ``t`` a pair.
    """

    A: Mat2
    t: Vec2 = (0, 0)

    @staticmethod
    def identity() -> Affine2:
        return Affine2(((1, 0), (0, 1)), (0, 0))

    @staticmethod
    def linear(A: Iterable[Iterable[Number]]) -> Affine2:
        return Affine2(_as_mat2(A), (0, 0))

    @staticmethod
    def translation(tx: Number, ty: Number) -> Affine2:
        return Affine2(((1, 0), (0, 1)), (tx, ty))

    @staticmethod
    def from_parts(A: Iterable[Iterable[Number]], t: Iterable[Number]) -> Affine2:
        return Affine2(_as_mat2(A), _as_vec2(t))

    def det(self) -> Number:
        a11, a12 = self.A[0]
        a21, a22 = self.A[1]
        return a11 * a22 - a12 * a21

    def is_invertible(self) -> bool:
        return bool(self.det() != 0)

    def inverse(self) -> Affine2:
        a11, a12 = self.A[0]
        a21, a22 = self.A[1]
        tx, ty = self.t
        det = a11 * a22 - a12 * a21
        if det == 0:
            raise ValueError("Affine2 is singular; cannot invert.")
        invA = ((a22 / det, -a12 / det), (-a21 / det, a11 / det))
        # x = A^{-1}(y - t) => x = A^{-1} y + (-A^{-1} t)
        invt0 = -(invA[0][0] * tx + invA[0][1] * ty)
        invt1 = -(invA[1][0] * tx + invA[1][1] * ty)
        return Affine2(invA, (invt0, invt1))

    def compose(self, other: Affine2) -> Affine2:
        """Return ``self o other`` (apply ``other`` first, then ``self``)."""
        A1 = self.A
        t1 = self.t
        A2 = other.A
        t2 = other.t
        # A = A1 A2
        A = (
            (A1[0][0] * A2[0][0] + A1[0][1] * A2[1][0], A1[0][0] * A2[0][1] + A1[0][1] * A2[1][1]),
            (A1[1][0] * A2[0][0] + A1[1][1] * A2[1][0], A1[1][0] * A2[0][1] + A1[1][1] * A2[1][1]),
        )
        # t = A1 t2 + t1
        t = (
            A1[0][0] * t2[0] + A1[0][1] * t2[1] + t1[0],
            A1[1][0] * t2[0] + A1[1][1] * t2[1] + t1[1],
        )
        return Affine2(A, t)

    def apply(self, x: Number, y: Number) -> tuple[Number, Number]:
        a11, a12 = self.A[0]
        a21, a22 = self.A[1]
        tx, ty = self.t
        return (a11 * x + a12 * y + tx, a21 * x + a22 * y + ty)

    def apply_point(self, p: tuple[Number, Number]) -> tuple[Number, Number]:
        return self.apply(p[0], p[1])


# ----------------------------
# Polynomial / map transforms
# ----------------------------


def precompose_coeffs(c: Coeffs[Number], R: Affine2) -> Coeffs[Number]:
    """
    Precompose a quadratic polynomial with an affine change of variables:
      c_new(x,y) = c( R(x,y) ).

    If c(x,y) = a x^2 + b x y + c y^2 + d x + e y + f,
    and R(u,v) = (alpha*u + beta*v + p, gamma*u + delta*v + q),
    then c_new(u,v) has coefficients given by the standard expansion formulas.
    """
    a, b, c2, d, e, f0 = c.a, c.b, c.c, c.d, c.e, c.f
    (r11, r12) = R.A[0]
    (r21, r22) = R.A[1]
    p, q = R.t

    # Quadratic part
    a2 = a * (r11 * r11) + b * (r11 * r21) + c2 * (r21 * r21)
    b2 = 2 * a * (r11 * r12) + b * (r11 * r22 + r12 * r21) + 2 * c2 * (r21 * r22)
    c3 = a * (r12 * r12) + b * (r12 * r22) + c2 * (r22 * r22)

    # Linear part
    d2 = 2 * a * (r11 * p) + b * (r11 * q + r21 * p) + 2 * c2 * (r21 * q) + d * r11 + e * r21
    e2 = 2 * a * (r12 * p) + b * (r12 * q + r22 * p) + 2 * c2 * (r22 * q) + d * r12 + e * r22

    # Constant
    f2 = a * (p * p) + b * (p * q) + c2 * (q * q) + d * p + e * q + f0

    return Coeffs(a2, b2, c3, d2, e2, f2)


def precompose_map(f: QuadraticMap, R: Affine2) -> QuadraticMap:
    """Return ``f o R`` (change of coordinates in the source)."""
    return QuadraticMap(precompose_coeffs(f.g, R), precompose_coeffs(f.h, R))


def postcompose_map(f: QuadraticMap, L: Affine2) -> QuadraticMap:
    """
    Return ``L o f`` (change of coordinates in the target).

    With ``L(u, v) = A (u, v)^T + t`` the new components are
    ``A11*g + A12*h + t1`` and ``A21*g + A22*h + t2``.
    """
    (a11, a12) = L.A[0]
    (a21, a22) = L.A[1]
    t1, t2 = L.t

    g = f.g
    h = f.h

    g2 = Coeffs(
        a11 * g.a + a12 * h.a,
        a11 * g.b + a12 * h.b,
        a11 * g.c + a12 * h.c,
        a11 * g.d + a12 * h.d,
        a11 * g.e + a12 * h.e,
        a11 * g.f + a12 * h.f + t1,
    )
    h2 = Coeffs(
        a21 * g.a + a22 * h.a,
        a21 * g.b + a22 * h.b,
        a21 * g.c + a22 * h.c,
        a21 * g.d + a22 * h.d,
        a21 * g.e + a22 * h.e,
        a21 * g.f + a22 * h.f + t2,
    )
    return QuadraticMap(g2, h2)


def conjugate_map(f: QuadraticMap, L: Affine2, R: Affine2) -> QuadraticMap:
    """
    Return ``L o f o R``.

    The result is affinely equivalent to ``f`` when ``L`` and ``R`` are
    invertible (see :meth:`Affine2.is_invertible`).  This is not checked: the
    composition with singular affine maps is computed as well.
    """
    return postcompose_map(precompose_map(f, R), L)


__all__ = [
    "Affine2",
    "conjugate_map",
    "postcompose_map",
    "precompose_coeffs",
    "precompose_map",
]
