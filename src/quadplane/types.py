"""
Shared types: the enumerations :class:`Field`, :class:`Mode` and
:class:`Confidence`, and aliases for small matrices.

Matrices are plain nested tuples of scalars, so that the same code works for
``float``, ``Fraction`` and SymPy numbers.
"""

from __future__ import annotations

from enum import Enum
from typing import TypeAlias, TypeVar

from .exceptions import NotSupportedError

T = TypeVar("T")

# Fixed-size matrices as nested tuples.
Matrix2: TypeAlias = tuple[tuple[T, T], tuple[T, T]]
Matrix3: TypeAlias = tuple[tuple[T, T, T], tuple[T, T, T], tuple[T, T, T]]

Matrix2x3: TypeAlias = tuple[tuple[T, T, T], tuple[T, T, T]]
Matrix2x5: TypeAlias = tuple[tuple[T, T, T, T, T], tuple[T, T, T, T, T]]
Matrix3x4: TypeAlias = tuple[tuple[T, T, T, T], tuple[T, T, T, T], tuple[T, T, T, T]]


class Field(str, Enum):
    """Field over which affine equivalence is considered.

    The input coefficients are always real.  ``Field.REAL`` classifies up to real
    affine transformations (21 orbits); ``Field.COMPLEX`` up to complex affine
    transformations (17 orbits).  A real map can be equivalent over C to a normal
    form to which it is not equivalent over R; all normal forms have rational
    coefficients.
    """

    REAL = "R"
    COMPLEX = "C"


class Mode(str, Enum):
    """Arithmetic used for the decisions.

    ``FLOAT``: floating-point or rational input, exact integer arithmetic on
    the stored numbers plus a perturbation analysis; no dependencies.
    ``EXACT``: rational input and rational arithmetic; requires SymPy.
    """

    FLOAT = "float"
    EXACT = "exact"


class Confidence(str, Enum):
    """
    How a reported orbit, or type of a conic, was obtained.

    EXACT
        ``Mode.EXACT``: rational arithmetic on rational input.  The reported
        orbit is the orbit of the input.
    CERTIFIED
        ``Mode.FLOAT``: the reported orbit is the orbit of the map whose
        coefficients are exactly the stored numbers (rational input as given,
        floats as binary64 numbers)
        (computed in exact integer arithmetic), and every invariant that is
        nonzero on the way keeps its sign for all coefficient perturbations up
        to the tolerance.  For the open orbits ``f1`` and ``f1_0`` this means
        that every map within the tolerance has the same orbit.
    NUMERICAL
        ``Mode.FLOAT``: the stored input lies in ``exact_orbit_id_*``, but some
        invariant separating it from the reported orbit is smaller than the
        bound on its change under perturbations within the tolerance.  The
        reported orbit is the one obtained when such invariants are set to zero:
        in most cases a more degenerate orbit, in some cases one of the same
        dimension (``f9`` for a stored input in ``f8``).
    UNCERTAIN
        ``Mode.FLOAT``: at least one invariant used by the decision lies in the
        uncertainty band around its threshold; or a sign needed to choose
        between two real orbits is not decided; or the tests lead to an orbit
        that does not fit them, and the orbit of the stored input is reported
        instead: the signs certified on the perturbation box exclude the orbit
        reached, or it is ``f2`` although ``det Phi2``, which is nonzero on
        ``f2``, is zero at the tolerance.  ``candidates`` lists the orbits
        compatible with the tests; it can be the orbit of the stored input alone.
    """

    EXACT = "exact"
    CERTIFIED = "certified"
    NUMERICAL = "numerical"
    UNCERTAIN = "uncertain"


_FIELD_NAMES = {"r": Field.REAL, "real": Field.REAL, "c": Field.COMPLEX, "complex": Field.COMPLEX}
_MODE_NAMES = {"float": Mode.FLOAT, "exact": Mode.EXACT}


def as_field(value: object) -> Field:
    """
    Return ``value`` as a :class:`Field`.

    Accepts a member of the enumeration or one of the strings ``"R"``,
    ``"real"``, ``"C"``, ``"complex"`` (in any letter case).  Anything else
    raises :class:`~quadplane.exceptions.NotSupportedError`.
    """
    if isinstance(value, Field):
        return value
    if isinstance(value, str):
        member = _FIELD_NAMES.get(value.strip().lower())
        if member is not None:
            return member
    raise NotSupportedError.unknown_value(
        "field", value, allowed='Field.REAL or Field.COMPLEX (or the strings "R", "C")'
    )


def as_mode(value: object) -> Mode:
    """
    Return ``value`` as a :class:`Mode`.

    Accepts a member of the enumeration or one of the strings ``"float"``,
    ``"exact"`` (in any letter case).  Anything else raises
    :class:`~quadplane.exceptions.NotSupportedError`.
    """
    if isinstance(value, Mode):
        return value
    if isinstance(value, str):
        member = _MODE_NAMES.get(value.strip().lower())
        if member is not None:
            return member
    raise NotSupportedError.unknown_value(
        "mode", value, allowed='Mode.FLOAT or Mode.EXACT (or the strings "float", "exact")'
    )
