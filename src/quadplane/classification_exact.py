"""
Exact orbit classification over the rational numbers (``Mode.EXACT``).

The decision procedure follows Farnik and Jelonek (2017):

* ``rank Phi1 > 0``: the orbits ``f1`` ... ``f6`` are separated by the ranks of
  Phi1, Phi2 and Psi1 (Theorems 2.4, 2.7, 2.9, 2.11-2.13);
* ``rank Phi1 = 0``: the quadratic parts of ``g`` and ``h`` are proportional.
  After exchanging the components if necessary (so that ``deg g >= deg h``) and
  replacing ``h`` by ``h - lambda*g``, the map has the form
  ``(g2 + g1 + g0, h1 + h0)`` and Theorems 2.14 and 2.15 apply;
* over the reals the orbits ``f1``, ``f4``, ``f7``, ``f13`` split in two
  (Section 3), according to the sign of ``det Phi1`` or of the discriminant of
  ``g2``.

All tests are carried out with SymPy rationals; no tolerance is involved.
The transformations ``L`` and ``R`` realising the equivalence with the normal
form are not computed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .backend_exact import (
    are_parallel_2d,
    is_quadratic_form_square,
    linear_divides_homog_quadratic,
    quadratic_form_discriminant,
    rank_exact,
    require_QQ_map,
    sign_in_QQ,
)
from .cas import require_sympy
from .classification_result import InvariantCertificate
from .exceptions import QuadplaneInternalError
from .invariants import (
    det2,
    det3,
    jacobian_coeffs,
    phi1_matrix,
    phi2_matrix,
    psi1_matrix,
)
from .quadratic_map import QuadraticMap
from .types import Field, Mode

Sym = Any


# Phi1 is 2x2 and Phi2 is 3x3.  When rank Phi1 = 2 and rank Phi2 < 3 the orbit is
# f4 if rank Psi1 <= 2 and f3 otherwise.
PHI1_RANK_FULL = 2
PHI2_RANK_FULL = 3
PHI2_RANK_2 = 2
PSI1_RANK_MAX = 2


@dataclass(frozen=True, slots=True)
class ExactClassificationOutcome:
    """
    Outcome of exact classification.

    orbit_id_complex:
        Complex orbit id in {f1..f17, "unknown"}.
    orbit_id_real:
        Real orbit id (with `_0` splits) if field==REAL; else None.
    certificate:
        Exact invariant certificate (QQ/SymPy).
    diagnostics:
        Structured exact decision trace (exact scalars/booleans).
    """

    orbit_id_complex: str
    orbit_id_real: str | None
    certificate: InvariantCertificate[Sym]
    diagnostics: dict[str, Any]


def _strip_real_suffix(orbit_id: str) -> str:
    return orbit_id[:-2] if orbit_id.endswith("_0") else orbit_id


def _is_zero(x: Sym) -> bool:
    return x == 0


def _vec_is_zero(v: Sequence[Sym]) -> bool:
    return all(_is_zero(x) for x in v)


def _poly_degree(q2: Sequence[Sym], q1: Sequence[Sym]) -> int:
    """Degree (2, 1 or 0) of a polynomial with quadratic part q2 and linear part q1."""
    if not _vec_is_zero(q2):
        return 2
    if not _vec_is_zero(q1):
        return 1
    return 0


def _collinearity_lambda(h2: Sequence[Sym], g2: Sequence[Sym]) -> Sym:
    """
    The rational number lambda with h2 = lambda * g2 (g2 nonzero, h2 proportional to it).

    Raises
    ------
    QuadplaneInternalError
        If an internal invariant is violated (should not happen for valid inputs).
    """
    sp = require_sympy()

    if _vec_is_zero(g2):
        raise QuadplaneInternalError(
            "Cannot compute lambda: g2 is zero.",
            context={"operation": "_collinearity_lambda"},
        )
    if _vec_is_zero(h2):
        return sp.Integer(0)

    # Choose first nonzero component of g2
    idx = None
    for i, gi in enumerate(g2):
        if gi != 0:
            idx = i
            break
    if idx is None:
        raise QuadplaneInternalError(
            "Cannot compute lambda: g2 unexpectedly zero.",
            context={"operation": "_collinearity_lambda"},
        )

    lam = sp.simplify(h2[idx] / g2[idx])
    # Verify exact dependence
    for hi, gi in zip(h2, g2, strict=True):
        if sp.simplify(hi - lam * gi) != 0:
            raise QuadplaneInternalError(
                "rank(Phi1)=0 but quadratic parts are not collinear over QQ.",
                context={"operation": "_collinearity_lambda"},
            )
    return lam


def left_normalize_rank0_exact(
    f: QuadraticMap[Sym],
) -> tuple[tuple[Sym, Sym, Sym], tuple[Sym, Sym], tuple[Sym, Sym], bool, Sym, int, int]:
    """
    Reduction of a map with ``rank Phi1 = 0`` to the form ``(g2 + g1 + g0, h1 + h0)``.

    The components are exchanged if ``deg g < deg h``; then ``h`` is replaced by
    ``h - lambda*g`` with ``h2 = lambda*g2``.

    Returns ``(g2, g1, h1, swapped, lambda, deg_g, deg_h)`` where ``h1`` is the
    linear part of the reduced second component.
    """
    sp = require_sympy()

    g = f.g
    h = f.h

    g2 = (g.a, g.b, g.c)
    g1 = (g.d, g.e)
    h2 = (h.a, h.b, h.c)
    h1 = (h.d, h.e)

    deg_g = _poly_degree(g2, g1)
    deg_h = _poly_degree(h2, h1)

    swapped = False
    if deg_g < deg_h:
        # swap components (left action)
        g2, h2 = h2, g2
        g1, h1 = h1, g1
        deg_g, deg_h = deg_h, deg_g
        swapped = True

    if _vec_is_zero(g2):
        # already no quadratic part in first component
        lam = sp.Integer(0)
        return g2, g1, h1, swapped, lam, deg_g, deg_h

    # eliminate quadratic part of second component:
    # replace h by h - lambda*g, which removes its quadratic part
    lam = _collinearity_lambda(h2, g2)
    h1n = (sp.simplify(h1[0] - lam * g1[0]), sp.simplify(h1[1] - lam * g1[1]))
    return g2, g1, h1n, swapped, lam, deg_g, deg_h


def _real_split_by_detPhi1(det_phi1: Sym, *, base: str) -> str:
    """
    Real split for orbits f1/f1_0 and f4/f4_0:
      detPhi1 < 0 -> base
      detPhi1 > 0 -> base+'_0'
    """
    s = sign_in_QQ(det_phi1)
    if s is None:
        raise QuadplaneInternalError(
            "detPhi1 is not rational; cannot decide real split.",
            context={"operation": "_real_split_by_detPhi1", "base": base},
        )
    if s > 0:
        return f"{base}_0"
    if s < 0:
        return base
    raise QuadplaneInternalError(
        "Unexpected detPhi1=0 in rank(Phi1)=2 case.",
        context={"operation": "_real_split_by_detPhi1", "base": base},
    )


def _real_split_by_disc(g2: Sequence[Sym], *, base: str) -> str:
    """
    Real split for f7/f7_0 and f13/f13_0 when g2 is NOT a square:
      disc > 0 -> base
      disc < 0 -> base+'_0'
    """
    sp = require_sympy()
    disc = sp.simplify(quadratic_form_discriminant(g2))
    s = sign_in_QQ(disc)
    if s is None:
        raise QuadplaneInternalError(
            "Discriminant is not rational; cannot decide real split.",
            context={"operation": "_real_split_by_disc", "base": base},
        )
    if s > 0:
        return base
    if s < 0:
        return f"{base}_0"
    raise QuadplaneInternalError(
        "Unexpected disc=0 in non-square quadratic form branch.",
        context={"operation": "_real_split_by_disc", "base": base},
    )


def classify_exact(
    f: QuadraticMap[Any],
    *,
    field: Field = Field.REAL,
    max_denominator: int = 1 << 20,
) -> ExactClassificationOutcome:
    """
    Exact classification over QQ (SymPy).

    Raises
    ------
    MissingOptionalDependencyError
        If SymPy is unavailable (EXACT mode is SymPy-backed).
    ExactConversionError
        If coefficients cannot be converted to QQ safely.
    QuadplaneInternalError
        If an internal invariant is violated (should not happen for valid inputs).
    """
    sp = require_sympy()

    # Convert to QQ map (raises if not possible)
    fq: QuadraticMap[Sym] = require_QQ_map(f, max_denominator=max_denominator)

    # Compute invariants exactly
    j = jacobian_coeffs(fq.g, fq.h)
    Phi1 = phi1_matrix(j.a, j.b, j.c)
    Phi2 = phi2_matrix(j.a, j.b, j.c, j.d, j.e, j.f)
    Psi1 = psi1_matrix(fq.g, fq.h)

    r1 = rank_exact(Phi1)
    r2 = rank_exact(Phi2)
    rpsi = rank_exact(Psi1)

    det_phi1 = sp.simplify(det2(Phi1))
    det_phi2 = sp.simplify(det3(Phi2))

    extras: dict[str, Any] = {
        "rank_Phi1": r1,
        "rank_Phi2": r2,
        "rank_Psi1": rpsi,
        "det_Phi1": det_phi1,
        "det_Phi2": det_phi2,
        "A": j.a,
        "B": j.b,
        "C": j.c,
        "D": j.d,
        "E": j.e,
        "F": j.f,
    }

    cert = InvariantCertificate(
        mode=Mode.EXACT,
        field=field,
        jacobian=j,
        phi1=Phi1,
        phi2=Phi2,
        psi1=Psi1,
        det_phi1=det_phi1,
        det_phi2=det_phi2,
        rank_phi1=r1,
        rank_phi2=r2,
        rank_psi1=rpsi,
        extras=extras,
    )

    orbit_complex = "unknown"
    orbit_real: str | None = None

    # -------------------- rank Phi1 > 0 (Thm 2.4-2.13) --------------------

    if r1 == PHI1_RANK_FULL and r2 == PHI2_RANK_FULL:
        orbit_complex = "f1"
        if field is Field.REAL:
            orbit_real = _real_split_by_detPhi1(det_phi1, base="f1")

    elif r1 < PHI1_RANK_FULL and r2 == PHI2_RANK_FULL:
        orbit_complex = "f2"
        if field is Field.REAL:
            orbit_real = "f2"

    elif r1 == PHI1_RANK_FULL and r2 < PHI2_RANK_FULL:
        # f3 or f4 according to the rank of Psi1
        if rpsi <= PSI1_RANK_MAX:
            orbit_complex = "f4"
            if field is Field.REAL:
                orbit_real = _real_split_by_detPhi1(det_phi1, base="f4")
        else:
            orbit_complex = "f3"
            if field is Field.REAL:
                orbit_real = "f3"

    elif r1 == 1 and r2 == PHI2_RANK_2:
        orbit_complex = "f5"
        if field is Field.REAL:
            orbit_real = "f5"

    elif r1 == 1 and r2 == 1:
        orbit_complex = "f6"
        if field is Field.REAL:
            orbit_real = "f6"

    # -------------------- rank Phi1 = 0 (Omega(2,1), Thm 2.14-2.15) --------------------

    elif r1 == 0:
        g2, g1, h1n, swapped, lam, deg_g, deg_h = left_normalize_rank0_exact(fq)
        extras.update(
            {
                "rank0_swapped": swapped,
                "rank0_lambda": sp.simplify(lam),
                "deg_g": deg_g,
                "deg_h": deg_h,
                "g2": g2,
                "g1": g1,
                "h1": h1n,
            }
        )

        g2_zero = _vec_is_zero(g2)
        g1_zero = _vec_is_zero(g1)
        h1_zero = _vec_is_zero(h1n)

        if g2_zero:
            # Affine maps: neither component has a quadratic part after the reduction.
            # Orbit is determined by the rank of the linear part:
            #   rank 2 -> f12 (automorphism)
            #   rank 1 -> f16
            #   rank 0 -> f17 (constant map)
            if g1_zero and h1_zero:
                orbit_complex = "f17"
            else:
                par = are_parallel_2d(h1n, g1)
                extras["rank0_h1_parallel_g1"] = bool(par)
                # rank 2 only when both rows are nonzero and not parallel
                orbit_complex = "f12" if not g1_zero and not h1_zero and not par else "f16"

            if field is Field.REAL:
                orbit_real = orbit_complex

        elif h1_zero:
            # Thm 2.15: (g,0)
            square = is_quadratic_form_square(g2)
            extras["rank0_g2_square"] = bool(square)

            if not square:
                orbit_complex = "f13"
                if field is Field.REAL:
                    orbit_real = _real_split_by_disc(g2, base="f13")
            else:
                # g2 is a square: distinguish f14 vs f15
                divides = linear_divides_homog_quadratic(g2, g1)
                extras["rank0_g1_divides_g2"] = bool(divides)

                orbit_complex = "f14" if (not g1_zero and not divides) else "f15"

                if field is Field.REAL:
                    orbit_real = orbit_complex

        else:
            # Thm 2.14: g2*h1 != 0
            square = is_quadratic_form_square(g2)
            divides = linear_divides_homog_quadratic(g2, h1n)
            extras["rank0_g2_square"] = bool(square)
            extras["rank0_h1_divides_g2"] = bool(divides)

            if (not square) and (not divides):
                orbit_complex = "f7"
                if field is Field.REAL:
                    orbit_real = _real_split_by_disc(g2, base="f7")

            elif (not square) and divides:
                orbit_complex = "f8"
                if field is Field.REAL:
                    orbit_real = "f8"

            elif square and (not divides):
                orbit_complex = "f9"
                if field is Field.REAL:
                    orbit_real = "f9"

            else:
                # square and divides -> f10 vs f11 by h1|g1 (parallel)
                par = are_parallel_2d(h1n, g1)
                extras["rank0_h1_parallel_g1"] = bool(par)
                orbit_complex = "f11" if par else "f10"
                if field is Field.REAL:
                    orbit_real = orbit_complex

    # Not reachable: Phi1 is a submatrix of Phi2, hence rank Phi2 >= rank Phi1.
    else:
        orbit_complex = "unknown"
        if field is Field.REAL:
            orbit_real = "unknown"

    # For real inputs, if orbit_real not set (non-splitting), use complex id
    if field is Field.REAL and orbit_real is None:
        orbit_real = orbit_complex

    diagnostics: dict[str, Any] = {
        "mode": "exact",
        "field": field.value,
        "orbit_id_complex": orbit_complex,
        "orbit_id_real": orbit_real,
    }
    diagnostics.update(extras)

    # Return certificate with updated extras (rebuilt for immutability semantics)
    cert2 = InvariantCertificate(
        mode=cert.mode,
        field=cert.field,
        jacobian=cert.jacobian,
        phi1=cert.phi1,
        phi2=cert.phi2,
        psi1=cert.psi1,
        det_phi1=cert.det_phi1,
        det_phi2=cert.det_phi2,
        rank_phi1=cert.rank_phi1,
        rank_phi2=cert.rank_phi2,
        rank_psi1=cert.rank_psi1,
        extras=extras,
    )

    return ExactClassificationOutcome(
        orbit_id_complex=orbit_complex,
        orbit_id_real=orbit_real if field is Field.REAL else None,
        certificate=cert2,
        diagnostics=diagnostics,
    )


__all__ = [
    "ExactClassificationOutcome",
    "classify_exact",
    "left_normalize_rank0_exact",
]
