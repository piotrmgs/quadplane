"""
Quadratic maps of the plane.

A map ``f = (g, h)`` is a pair of quadratic polynomials
(:class:`~quadplane.coef.Coeffs`).  :class:`QuadraticMap` offers evaluation, the
Jacobian determinant and the matrices Phi1 and Phi2 of
:mod:`quadplane.invariants`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .coef import N_COEFFS, Coeffs
from .exceptions import InvalidMapError
from .invariants import jacobian_coeffs, phi1_from_jacobian, phi2_from_jacobian
from .types import Matrix2, Matrix3

T = TypeVar("T")

_MAP_HINT = (
    "Build a map with QuadraticMap(g=Coeffs(a, b, c, d, e, f), h=Coeffs(...)), where"
    " a, ..., f are the coefficients of x^2, x*y, y^2, x, y and 1."
)


def _as_coeffs(value: Any, name: str) -> Coeffs[Any]:
    """``value`` as :class:`Coeffs`; a sequence of six numbers is converted."""
    if isinstance(value, Coeffs):
        return value
    if not isinstance(value, (str, bytes, dict, set, frozenset)):  # unordered or not numbers
        try:
            entries = tuple(value)
        except TypeError:
            entries = ()
        if len(entries) == N_COEFFS:
            return Coeffs(*entries)
    raise InvalidMapError(
        f"The component {name} must be a Coeffs object or a sequence of six numbers,"
        f" not {type(value).__name__}.",
        hint=_MAP_HINT,
    )


def require_map(f: object, *, operation: str) -> QuadraticMap[Any]:
    """Return ``f`` if it is a :class:`QuadraticMap`; raise ``InvalidMapError`` otherwise."""
    if isinstance(f, QuadraticMap):
        return f
    raise InvalidMapError(
        f"{operation} expects a QuadraticMap, not {type(f).__name__}.",
        hint=_MAP_HINT,
        context={"operation": operation},
    )


@dataclass(frozen=True, slots=True)
class QuadraticMap(Generic[T]):
    """
    Quadratic polynomial map ``f = (g, h)`` of the plane.

    Parameters
    ----------
    g, h:
        The two components, as :class:`~quadplane.coef.Coeffs`:
        ``g = a1 x^2 + b1 x y + c1 y^2 + d1 x + e1 y + k1`` and similarly ``h``.

    A sequence of six numbers ``(a, b, c, d, e, f)`` given in place of a
    ``Coeffs`` object is converted.  ``str(f)`` gives a readable form such as
    ``(x^2 + y, y^2 + x)``.
    """

    g: Coeffs[T]
    h: Coeffs[T]

    def __post_init__(self) -> None:
        object.__setattr__(self, "g", _as_coeffs(self.g, "g"))
        object.__setattr__(self, "h", _as_coeffs(self.h, "h"))

    def __str__(self) -> str:
        return f"({self.g.to_string()}, {self.h.to_string()})"

    # ------------------------------- evaluation -------------------------------

    def evaluate(self, x: T, y: T) -> tuple[T, T]:
        """Return f(x,y) = (g(x,y), h(x,y))."""
        return (self.g.evaluate(x, y), self.h.evaluate(x, y))

    def __call__(self, x: T, y: T) -> tuple[T, T]:
        """Alias for :meth:`evaluate`."""
        return self.evaluate(x, y)

    # ------------------------------- Jacobian ---------------------------------

    def jacobian_coeffs(self) -> Coeffs[T]:
        """Return coefficients (A,B,C,D,E,F) of the Jacobian polynomial J(f)."""
        return jacobian_coeffs(self.g, self.h)

    def J(self, x: T, y: T) -> T:
        """Evaluate the Jacobian determinant polynomial J(f)(x,y)."""
        j = self.jacobian_coeffs()
        return j.evaluate(x, y)

    # ----------------------------- Phi matrices ------------------------------

    def phi1(self) -> Matrix2[T]:
        """Return Phi1(f) as a 2x2 nested tuple."""
        j = self.jacobian_coeffs()
        return phi1_from_jacobian(j)

    def phi2(self) -> Matrix3[T]:
        """Return Phi2(f) as a 3x3 nested tuple."""
        j = self.jacobian_coeffs()
        return phi2_from_jacobian(j)

    # ---------------------------- convenience I/O -----------------------------

    def coeff_lists(self) -> tuple[tuple[T, T, T, T, T, T], tuple[T, T, T, T, T, T]]:
        """
        Return the coefficients of g and h as plain tuples (a, b, c, d, e, f).
        """
        return (self.g.as_tuple(), self.h.as_tuple())

    @classmethod
    def from_coeff_lists(
        cls,
        g_coeffs: Iterable[T],
        h_coeffs: Iterable[T],
    ) -> QuadraticMap[T]:
        """
        Construct from two sequences ``[a, b, c, d, e, f]`` (one for g, one for h).
        """
        g = Coeffs.from_iterable(g_coeffs)
        h = Coeffs.from_iterable(h_coeffs)
        return cls(g=g, h=h)

    # ----------------------------- structural split ----------------------------

    def split_quadratic_linear(
        self,
    ) -> tuple[tuple[T, T, T], tuple[T, T], tuple[T, T, T], tuple[T, T]]:
        """
        Return (g2, g1, h2, h1), where:
            g2 = (a1,b1,c1), g1 = (d1,e1),
            h2 = (a2,b2,c2), h1 = (d2,e2).

        These are the quadratic and linear parts used when rank Phi1 = 0.
        """
        g, h = self.g, self.h
        g2 = (g.a, g.b, g.c)
        g1 = (g.d, g.e)
        h2 = (h.a, h.b, h.c)
        h1 = (h.d, h.e)
        return g2, g1, h2, h1
