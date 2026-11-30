"""
Quadratic polynomials in two variables.

A polynomial

    p(x, y) = a x^2 + b x y + c y^2 + d x + e y + f

is stored as the immutable record :class:`Coeffs` ``(a, b, c, d, e, f)``.  The
coefficient type is arbitrary (``int``, ``float``, ``Fraction``, SymPy numbers).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from .types import Matrix2

T = TypeVar("T")
N_COEFFS = 6


@dataclass(frozen=True, slots=True)
class Coeffs(Generic[T]):
    """Coefficients of a x^2 + b x y + c y^2 + d x + e y + f."""

    a: T
    b: T
    c: T
    d: T
    e: T
    f: T

    # ---- construction / conversions ----

    @classmethod
    def from_iterable(cls, coeffs: Iterable[T]) -> Coeffs[T]:
        """Construct from an iterable of length 6 in the order (a, b, c, d, e, f)."""
        vals = tuple(coeffs)
        if len(vals) != N_COEFFS:
            raise ValueError(
                f"Expected {N_COEFFS} coefficients (a, b, c, d, e, f), got {len(vals)}"
            )
        return cls(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])

    def as_tuple(self) -> tuple[T, T, T, T, T, T]:
        """Return (a, b, c, d, e, f) as a plain Python tuple."""
        return (self.a, self.b, self.c, self.d, self.e, self.f)

    def __iter__(self) -> Iterator[T]:
        # Enables unpacking: a, b, c, d, e, f = coeffs
        return iter(self.as_tuple())

    # ---- coefficient arithmetic ----

    def add(self, other: Coeffs[T]) -> Coeffs[T]:
        """Coefficient-wise sum p + q."""
        return Coeffs(
            self.a + other.a,
            self.b + other.b,
            self.c + other.c,
            self.d + other.d,
            self.e + other.e,
            self.f + other.f,
        )

    def sub(self, other: Coeffs[T]) -> Coeffs[T]:
        """Coefficient-wise difference p - q."""
        return Coeffs(
            self.a - other.a,
            self.b - other.b,
            self.c - other.c,
            self.d - other.d,
            self.e - other.e,
            self.f - other.f,
        )

    def scaled(self, s: T) -> Coeffs[T]:
        return Coeffs(self.a * s, self.b * s, self.c * s, self.d * s, self.e * s, self.f * s)

    def evaluate(self, x: T, y: T) -> T:
        return (self.a * x + self.b * y + self.d) * x + (self.c * y + self.e) * y + self.f

    def gradient(self, x: T, y: T) -> tuple[T, T]:
        dpdx = (self.a * 2) * x + self.b * y + self.d
        dpdy = self.b * x + (self.c * 2) * y + self.e
        return dpdx, dpdy

    def hessian(self) -> Matrix2[T]:
        return ((cast(T, self.a * 2), self.b), (self.b, cast(T, self.c * 2)))

    def quadratic_form_matrix(self) -> Matrix2[T]:
        return self.hessian()

    def to_string(self, x: str = "x", y: str = "y") -> str:
        """Readable form such as ``x^2 - 3*x*y + (1/2)*y`` (``0`` for the zero polynomial)."""
        monomials = (f"{x}^2", f"{x}*{y}", f"{y}^2", x, y, "")
        terms: list[str] = []
        for coeff, mono in zip(self.as_tuple(), monomials, strict=True):
            if coeff == 0:
                continue
            text = str(coeff)
            if not mono:
                term = text
            elif coeff == 1:
                term = mono
            elif coeff == -1:
                term = "-" + mono
            else:
                bare = text[1:] if text.startswith("-") else text
                if any(ch in bare for ch in "/+- "):
                    bare = f"({bare})"
                term = ("-" if text.startswith("-") else "") + f"{bare}*{mono}"
            terms.append(term)
        if not terms:
            return "0"
        out = terms[0]
        for term in terms[1:]:
            out += f" - {term[1:]}" if term.startswith("-") else f" + {term}"
        return out

    def __str__(self) -> str:
        return self.to_string()

    def linear_part(self) -> tuple[T, T]:
        return (self.d, self.e)

    def constant_term(self) -> T:
        return self.f


def eval_quadratic(coeffs: Coeffs[T], x: T, y: T) -> T:
    return coeffs.evaluate(x, y)
