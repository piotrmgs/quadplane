"""Helpers shared by the test modules.

The composition ``L o f o R`` is implemented here from the definition (through
the symmetric matrix of each quadratic polynomial), independently of
``quadplane.affine2``, so that a mistake common to the package's own
composition code and to the classifier cannot go unnoticed.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from quadplane import Coeffs, QuadraticMap

Matrix = list[list[Any]]
Vector = list[Any]


def precompose(c: Coeffs[Any], M: Matrix, s: Vector) -> Coeffs[Any]:
    """Coefficients of ``q(M z + s)`` for ``q = a x^2 + b xy + c y^2 + d x + e y + f``."""
    half = Fraction(1, 2)
    Q = [[c.a, c.b * half], [c.b * half, c.c]]
    p = [c.d, c.e]
    MtQM = [
        [sum(M[k][i] * Q[k][m] * M[m][j] for k in range(2) for m in range(2)) for j in range(2)]
        for i in range(2)
    ]
    Qs = [Q[0][0] * s[0] + Q[0][1] * s[1], Q[1][0] * s[0] + Q[1][1] * s[1]]
    lin = [2 * Qs[0] + p[0], 2 * Qs[1] + p[1]]
    pn = [lin[0] * M[0][0] + lin[1] * M[1][0], lin[0] * M[0][1] + lin[1] * M[1][1]]
    c0 = s[0] * Qs[0] + s[1] * Qs[1] + p[0] * s[0] + p[1] * s[1] + c.f
    return Coeffs(MtQM[0][0], MtQM[0][1] + MtQM[1][0], MtQM[1][1], pn[0], pn[1], c0)


def conj(f: QuadraticMap[Any], L: Matrix, tL: Vector, R: Matrix, sR: Vector) -> QuadraticMap[Any]:
    """The map ``L o f o R`` with ``L(w) = L w + tL`` and ``R(z) = R z + sR``."""
    g = precompose(f.g, R, sR)
    h = precompose(f.h, R, sR)

    def comb(alpha: Any, beta: Any, t: Any) -> Coeffs[Any]:
        return Coeffs(
            alpha * g.a + beta * h.a,
            alpha * g.b + beta * h.b,
            alpha * g.c + beta * h.c,
            alpha * g.d + beta * h.d,
            alpha * g.e + beta * h.e,
            alpha * g.f + beta * h.f + t,
        )

    return QuadraticMap(g=comb(L[0][0], L[0][1], tL[0]), h=comb(L[1][0], L[1][1], tL[1]))


def cast(f: QuadraticMap[Any], conv: Callable[[Any], Any]) -> QuadraticMap[Any]:
    """Apply ``conv`` to every coefficient."""
    return QuadraticMap(
        g=Coeffs(*(conv(x) for x in f.g.as_tuple())),
        h=Coeffs(*(conv(x) for x in f.h.as_tuple())),
    )


def det(M: Matrix) -> Any:
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def random_invertible(rng: random.Random, gen: Callable[[], Any]) -> Matrix:
    while True:
        M = [[gen(), gen()], [gen(), gen()]]
        if det(M) != 0:
            return M


def random_conjugate(
    f: QuadraticMap[Any],
    rng: random.Random,
    *,
    num: int = 4,
    den: int = 1,
) -> QuadraticMap[Fraction]:
    """``L o f o R`` for random invertible rational ``L``, ``R`` (entries ``p/q``,
    ``|p| <= num``, ``1 <= q <= den``) and random translations."""

    def gen() -> Fraction:
        return Fraction(rng.randint(-num, num), rng.randint(1, den))

    L = random_invertible(rng, gen)
    R = random_invertible(rng, gen)
    return conj(cast(f, Fraction), L, [gen(), gen()], R, [gen(), gen()])


def strip_real_suffix(orbit_id: str) -> str:
    """Complex orbit containing a real orbit (``f7_0`` -> ``f7``)."""
    return orbit_id[:-2] if orbit_id.endswith("_0") else orbit_id
