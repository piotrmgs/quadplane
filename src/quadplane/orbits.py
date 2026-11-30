"""
Catalog of the orbits: identifiers, normal forms and basic properties.

The identifiers ``f1`` ... ``f17`` are those of Farnik and Jelonek (2017).  Over
the reals four complex orbits split in two; the second real orbit carries the
suffix ``_0``: ``f1_0``, ``f4_0``, ``f7_0``, ``f13_0``.

Conventions
-----------
A quadratic polynomial is stored by its six coefficients::

    p(x, y) = a*x^2 + b*x*y + c*y^2 + d*x + e*y + f

and a map ``f = (g, h)`` by the coefficients of ``g`` and ``h``.  Source
coordinates are ``(x, y)``, target coordinates ``(u, v) = (g, h)``.

All normal forms have small integer coefficients, so they can be used in both
modes.  The tables are read-only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, TypeAlias

from .exceptions import NotSupportedError
from .quadratic_map import QuadraticMap
from .types import Field, as_field

# ---------------------------------------------------------------------------
# Orbit identifiers
# ---------------------------------------------------------------------------

ORBIT_IDS_COMPLEX: Final[tuple[str, ...]] = (
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "f13",
    "f14",
    "f15",
    "f16",
    "f17",
)

# The 17 complex orbits and the four additional real ones.
ORBIT_IDS_REAL: Final[tuple[str, ...]] = (
    "f1",
    "f1_0",
    "f2",
    "f3",
    "f4",
    "f4_0",
    "f5",
    "f6",
    "f7",
    "f7_0",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "f13",
    "f13_0",
    "f14",
    "f15",
    "f16",
    "f17",
)

# ---------------------------------------------------------------------------
# Canonical representatives
# ---------------------------------------------------------------------------

Coeffs6: TypeAlias = tuple[int, int, int, int, int, int]


def _qm(g: Coeffs6, h: Coeffs6) -> QuadraticMap[int]:
    """Map with the coefficient tuples (a, b, c, d, e, f) of g and h."""
    return QuadraticMap.from_coeff_lists(g, h)


ZERO6: Final[Coeffs6] = (0, 0, 0, 0, 0, 0)

_REPS: Final[dict[str, QuadraticMap[int]]] = {
    # f1..f6: maps with rank Phi1 > 0
    "f1": _qm((1, 0, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0)),
    "f1_0": _qm((1, 0, -1, 1, 0, 0), (0, 2, 0, 0, -1, 0)),
    "f2": _qm((1, 0, 0, 0, 1, 0), (0, 1, 0, 0, 0, 0)),
    "f3": _qm((1, 0, 0, 0, 1, 0), (0, 0, 1, 0, 0, 0)),
    "f4": _qm((1, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0)),
    "f4_0": _qm((1, 0, -1, 0, 0, 0), (0, 1, 0, 0, 0, 0)),
    "f5": _qm((1, 0, 0, -1, 0, 0), (0, 1, 0, 0, 0, 0)),
    "f6": _qm((1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0)),
    # f7..f17: maps with rank Phi1 = 0
    "f7": _qm((0, 1, 0, 0, 0, 0), (0, 0, 0, 1, 1, 0)),
    "f7_0": _qm((1, 0, 1, 0, 0, 0), (0, 0, 0, 1, 0, 0)),
    "f8": _qm((0, 0, 0, 1, 0, 0), (0, 1, 0, 0, 0, 0)),
    "f9": _qm((1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0)),
    "f10": _qm((1, 0, 0, 0, 1, 0), (0, 0, 0, 1, 0, 0)),
    "f11": _qm((1, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0)),
    "f12": _qm((0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 1, 0)),
    "f13": _qm((0, 1, 0, 0, 0, 0), ZERO6),
    "f13_0": _qm((1, 0, 1, 0, 0, 0), ZERO6),
    "f14": _qm((1, 0, 0, 0, 1, 0), ZERO6),
    "f15": _qm((1, 0, 0, 0, 0, 0), ZERO6),
    "f16": _qm((0, 0, 0, 1, 0, 0), ZERO6),
    "f17": _qm(ZERO6, ZERO6),
}

ORBIT_REPRESENTATIVES: Final[Mapping[str, QuadraticMap[int]]] = MappingProxyType(_REPS)

# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OrbitInfo:
    """
    Properties of an orbit, as stated by Farnik and Jelonek (2017).

    orbit_id:
        Identifier of the orbit.
    field:
        Field over which the orbit is considered.
    complex_orbit_id:
        The complex orbit containing it (differs from ``orbit_id`` only for the
        real orbits with suffix ``_0``).
    dimension:
        Dimension of the orbit in the 12-dimensional space of quadratic maps.
    mu:
        Number of points of a generic fibre over C; ``None`` if the map is not
        generically finite.
    generically_finite:
        Whether a generic fibre is finite.
    proper:
        Whether the map is proper (the preimage of every bounded set is
        bounded); ``None`` if it is not generically finite.
    is_automorphism:
        Whether the maps of the orbit are polynomial automorphisms of the plane.
    critical_set, discriminant:
        Short descriptions for the normal form, in source coordinates ``(x, y)``
        and target coordinates ``(u, v)``.
    notes:
        Further remarks.
    """

    orbit_id: str
    field: Field
    complex_orbit_id: str
    dimension: int
    mu: int | None
    generically_finite: bool
    proper: bool | None
    is_automorphism: bool
    critical_set: str
    discriminant: str
    notes: str = ""


_PLANE = "plane (J = 0)"
_NOT_FINITE = "not defined (the map is not generically finite); "


def _finite(
    orbit_id: str,
    dimension: int,
    mu: int,
    critical_set: str,
    discriminant: str,
    *,
    proper: bool = True,
    automorphism: bool = False,
    notes: str = "",
) -> OrbitInfo:
    return OrbitInfo(
        orbit_id=orbit_id,
        field=Field.COMPLEX,
        complex_orbit_id=orbit_id,
        dimension=dimension,
        mu=mu,
        generically_finite=True,
        proper=proper,
        is_automorphism=automorphism,
        critical_set=critical_set,
        discriminant=discriminant,
        notes=notes,
    )


def _not_finite(orbit_id: str, dimension: int, image: str) -> OrbitInfo:
    return OrbitInfo(
        orbit_id=orbit_id,
        field=Field.COMPLEX,
        complex_orbit_id=orbit_id,
        dimension=dimension,
        mu=None,
        generically_finite=False,
        proper=None,
        is_automorphism=False,
        critical_set=_PLANE,
        discriminant=_NOT_FINITE + image,
    )


# Orbits over C (Farnik-Jelonek, Section 1, cases (1)-(13)).
_INFO_COMPLEX: Final[dict[str, OrbitInfo]] = {
    "f1": _finite(
        "f1",
        12,
        4,
        "hyperbola 4xy = 1",
        "irreducible quartic with three cusps",
        notes="The generic orbit: open and dense.",
    ),
    "f2": _finite("f2", 11, 3, "parabola y = 2x^2", "cuspidal cubic 4u^3 = 27v^2"),
    "f3": _finite("f3", 11, 4, "intersecting lines xy = 0", "line v = 0 and parabola v = u^2"),
    "f4": _finite("f4", 10, 4, "intersecting lines xy = 0", "two lines uv = 0"),
    "f5": _finite(
        "f5",
        10,
        2,
        "parallel lines x(2x - 1) = 0",
        "two lines u = 0 and 4u + 1 = 0",
        proper=False,
    ),
    "f6": _finite("f6", 9, 2, "double line x^2 = 0", "line u = 0", proper=False),
    "f7": _finite("f7", 10, 2, "line y = x", "parabola v^2 = 4u"),
    "f8": _finite("f8", 9, 1, "line x = 0", "line u = 0", proper=False),
    "f9": _finite("f9", 9, 2, "line x = 0", "line u = 0"),
    "f10": _finite("f10", 8, 1, "empty", "empty", automorphism=True),
    "f11": _not_finite("f11", 7, "the image is the parabola u = v^2"),
    "f12": _finite("f12", 6, 1, "empty", "empty", automorphism=True),
    "f13": _not_finite("f13", 8, "the image is the line v = 0"),
    "f14": _not_finite("f14", 7, "the image is the line v = 0"),
    "f15": _not_finite("f15", 6, "the image is the line v = 0"),
    "f16": _not_finite("f16", 5, "the image is the line v = 0"),
    "f17": _not_finite("f17", 2, "the image is a point"),
}


def _real(
    base: str,
    orbit_id: str | None = None,
    *,
    critical_set: str | None = None,
    discriminant: str | None = None,
    notes: str = "",
) -> OrbitInfo:
    """Real orbit inside the complex orbit ``base``; unspecified texts are inherited."""
    info = _INFO_COMPLEX[base]
    return replace(
        info,
        orbit_id=orbit_id or base,
        field=Field.REAL,
        critical_set=info.critical_set if critical_set is None else critical_set,
        discriminant=info.discriminant if discriminant is None else discriminant,
        notes=notes or info.notes,
    )


# Orbits over R (Farnik-Jelonek, Sections 1 and 3).  The real discriminant is the
# set of critical values f(C(f)).
_INFO_REAL: Final[dict[str, OrbitInfo]] = {
    "f1": _real(
        "f1",
        discriminant="unbounded quartic curve with one cusp",
        notes="Generic orbit with det Phi1 < 0.",
    ),
    "f1_0": _real(
        "f1",
        "f1_0",
        critical_set="circle 4x^2 + 4y^2 = 1",
        discriminant="closed quartic curve with three cusps",
        notes="Generic orbit with det Phi1 > 0.",
    ),
    "f2": _real("f2"),
    "f3": _real("f3", discriminant="parabola v = u^2 and half-line v = 0, u >= 0"),
    "f4": _real(
        "f4",
        discriminant="two half-lines {u = 0, v >= 0} and {v = 0, u >= 0}",
        notes="det Phi1 < 0.",
    ),
    "f4_0": _real(
        "f4",
        "f4_0",
        critical_set="point (0, 0)",
        discriminant="point (0, 0)",
        notes="det Phi1 > 0.",
    ),
    "f5": _real("f5", discriminant="line 4u + 1 = 0 and the point (0, 0)"),
    "f6": _real("f6", discriminant="point (0, 0)"),
    "f7": _real("f7", notes="The quadratic part is a product of two real linear forms."),
    "f7_0": _real(
        "f7",
        "f7_0",
        critical_set="line y = 0",
        discriminant="parabola u = v^2",
        notes="The quadratic part is a sum of two squares.",
    ),
    "f8": _real("f8", discriminant="point (0, 0)"),
    "f9": _real("f9"),
    "f10": _real("f10"),
    "f11": _real("f11"),
    "f12": _real("f12"),
    "f13": _real("f13", notes="The quadratic part is a product of two real linear forms."),
    "f13_0": _real(
        "f13",
        "f13_0",
        notes="The quadratic part is a sum of two squares.",
    ),
    "f14": _real("f14"),
    "f15": _real("f15"),
    "f16": _real("f16"),
    "f17": _real("f17"),
}

ORBIT_INFO_COMPLEX: Final[Mapping[str, OrbitInfo]] = MappingProxyType(_INFO_COMPLEX)
ORBIT_INFO_REAL: Final[Mapping[str, OrbitInfo]] = MappingProxyType(_INFO_REAL)

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def normalize_orbit_id(orbit_id: object, *, operation: str, field: Field | None = None) -> str:
    """
    Identifier in canonical form (lower case, no surrounding blanks).

    Raises :class:`~quadplane.exceptions.NotSupportedError` if it is not an
    orbit identifier (over ``field``, when a field is given).
    """
    valid = ORBIT_IDS_COMPLEX if field is Field.COMPLEX else ORBIT_IDS_REAL
    if isinstance(orbit_id, str):
        oid = orbit_id.strip().lower()
        if oid in valid:
            return oid
    raise NotSupportedError.unknown_orbit_id(
        orbit_id, operation=operation, field=field, valid=valid
    )


def orbit_representative(orbit_id: str) -> QuadraticMap[int]:
    """
    Normal form of the orbit ``orbit_id`` (integer coefficients).

    Raises :class:`~quadplane.exceptions.NotSupportedError` for an unknown
    identifier.
    """
    return ORBIT_REPRESENTATIVES[normalize_orbit_id(orbit_id, operation="orbit_representative")]


def orbit_info(orbit_id: str, *, field: Field | str = Field.REAL) -> OrbitInfo:
    """
    Properties of the orbit ``orbit_id`` over the given field (default: R).

    Raises :class:`~quadplane.exceptions.NotSupportedError` if the identifier
    does not exist over that field (the identifiers with suffix ``_0`` exist
    only over R).
    """
    field = as_field(field)
    oid = normalize_orbit_id(orbit_id, operation="orbit_info", field=field)
    table = ORBIT_INFO_COMPLEX if field is Field.COMPLEX else ORBIT_INFO_REAL
    return table[oid]


def _validate_tables() -> None:
    """Consistency checks of the tables, run once at import."""
    if len(set(ORBIT_IDS_COMPLEX)) != len(ORBIT_IDS_COMPLEX):
        raise AssertionError("ORBIT_IDS_COMPLEX contains duplicates.")
    if len(set(ORBIT_IDS_REAL)) != len(ORBIT_IDS_REAL):
        raise AssertionError("ORBIT_IDS_REAL contains duplicates.")

    # Representatives
    for oid in ORBIT_IDS_COMPLEX:
        if oid not in ORBIT_REPRESENTATIVES:
            raise AssertionError(f"Missing representative for complex orbit_id={oid!r}.")
    for oid in ORBIT_IDS_REAL:
        if oid not in ORBIT_REPRESENTATIVES:
            raise AssertionError(f"Missing representative for real orbit_id={oid!r}.")

    # Metadata
    for oid in ORBIT_IDS_COMPLEX:
        if oid not in ORBIT_INFO_COMPLEX:
            raise AssertionError(f"Missing metadata for complex orbit_id={oid!r}.")
    for oid in ORBIT_IDS_REAL:
        if oid not in ORBIT_INFO_REAL:
            raise AssertionError(f"Missing metadata for real orbit_id={oid!r}.")

    # complex_orbit_id must be valid
    for info in ORBIT_INFO_REAL.values():
        if info.complex_orbit_id not in ORBIT_IDS_COMPLEX:
            raise AssertionError(
                f"Invalid complex_orbit_id={info.complex_orbit_id!r} in {info.orbit_id!r}."
            )


_validate_tables()

__all__ = [
    "ORBIT_IDS_COMPLEX",
    "ORBIT_IDS_REAL",
    "ORBIT_INFO_COMPLEX",
    "ORBIT_INFO_REAL",
    "ORBIT_REPRESENTATIVES",
    "OrbitInfo",
    "normalize_orbit_id",
    "orbit_info",
    "orbit_representative",
]
