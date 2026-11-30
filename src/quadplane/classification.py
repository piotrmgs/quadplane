"""
Orbit classification of quadratic maps of the plane.

:func:`classify` dispatches on the mode:

* ``Mode.EXACT`` - rational arithmetic with SymPy on rational input
  (:mod:`quadplane.classification_exact`).
* ``Mode.FLOAT`` - floating-point or rational input.  Exact numbers are not
  rounded and a float is the binary64 number it holds; the orbit of this stored
  input is computed exactly with integer arithmetic, and each test of the decision
  tree is checked for stability under coefficient perturbations of relative
  size ``tol`` (:mod:`quadplane.backend_float`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .backend_float import (
    InvariantEvaluator,
    Ratio,
    Status,
    evaluate_tree,
    exact_ratios,
    orbit_tree,
    ratio_to_float,
    to_fraction,
)
from .classification_exact import classify_exact
from .classification_result import (
    ClassificationCertificate,
    ClassificationResult,
    Confidence,
    InvariantCertificate,
)
from .coef import Coeffs
from .invariants import phi1_matrix, phi2_matrix, psi1_matrix
from .orbits import ORBIT_IDS_COMPLEX, ORBIT_IDS_REAL
from .quadratic_map import QuadraticMap, require_map
from .types import Field, Mode, as_field, as_mode


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    """
    Configuration of :func:`classify`.

    Parameters
    ----------
    tol:
        ``Mode.FLOAT``: relative size of the coefficient perturbations against
        which every decision is checked.  A coefficient of ``g`` may change by
        at most ``tol`` times the largest absolute non-constant coefficient of
        ``g`` (likewise for ``h``).  ``tol = 0`` switches the tolerance layer
        off: the result is then the exact orbit of the stored input.
    uncertainty_band:
        ``Mode.FLOAT``: factor ``>= 1`` separating the three outcomes of a zero
        test (see :mod:`quadplane.backend_float`).
    exact_max_denominator:
        ``Mode.EXACT``: a float coefficient is accepted only if it is a binary
        rational with denominator at most this bound (no rounding is applied).
    """

    tol: float = 1e-10
    uncertainty_band: float = 5.0
    exact_max_denominator: int = 1 << 20


def _exact_coefficients(f: QuadraticMap[Any]) -> tuple[list[Ratio], list[Ratio]]:
    """Coefficients of ``g`` and ``h`` as exact ratios (raises InvalidMapError otherwise)."""
    g_vals = exact_ratios(f.g.as_tuple(), operation="classify")
    h_vals = exact_ratios(f.h.as_tuple(), operation="classify")
    return g_vals, h_vals


def _as_float(x: Any) -> float:
    """Nearest float; values outside the float range become +-inf."""
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def _float_certificate(
    *,
    mode_field: Field,
    jac: tuple[float, float, float, float, float, float],
    g: Coeffs[float],
    h: Coeffs[float],
    det_phi1: float,
    det_phi2: float,
    ranks: tuple[int, int, int],
    extras: dict[str, Any],
) -> InvariantCertificate[float]:
    a, b, c, d, e, f0 = jac
    return InvariantCertificate(
        mode=Mode.FLOAT,
        field=mode_field,
        jacobian=Coeffs(a, b, c, d, e, f0),
        phi1=phi1_matrix(a, b, c),
        phi2=phi2_matrix(a, b, c, d, e, f0),
        psi1=psi1_matrix(g, h),
        det_phi1=det_phi1,
        det_phi2=det_phi2,
        rank_phi1=ranks[0],
        rank_phi2=ranks[1],
        rank_psi1=ranks[2],
        extras=extras,
    )


def _sorted_ids(ids: set[str], *, field: Field) -> tuple[str, ...]:
    order = ORBIT_IDS_REAL if field is Field.REAL else ORBIT_IDS_COMPLEX
    return tuple(sorted(ids, key=order.index))


def _classify_float(
    f: QuadraticMap[Any], cfg: ClassifierConfig, *, field: Field
) -> ClassificationResult:
    g_vals, h_vals = _exact_coefficients(f)
    tol = to_fraction(cfg.tol, name="ClassifierConfig.tol")
    band = to_fraction(cfg.uncertainty_band, name="ClassifierConfig.uncertainty_band")
    if tol < 0 or tol >= 1:
        raise ValueError("ClassifierConfig.tol must satisfy 0 <= tol < 1.")
    if band < 1:
        raise ValueError("ClassifierConfig.uncertainty_band must be >= 1.")

    ev = InvariantEvaluator(g_vals[:5], h_vals[:5], tol=tol, band=band)
    te = evaluate_tree(ev, orbit_tree)

    idx = 1 if field is Field.REAL else 0
    reported = te.at_tolerance
    # Signs only separate real orbits; over C an undecided sign does not matter.
    undecided_signs = te.undecided_signs if field is Field.REAL else ()
    uncertain = te.borderline or bool(undecided_signs)
    if uncertain:
        confidence = Confidence.UNCERTAIN
    elif reported[idx] == te.exact[idx]:
        confidence = Confidence.CERTIFIED
    else:
        confidence = Confidence.NUMERICAL

    candidates = _sorted_ids({leaf[idx] for leaf in te.candidates}, field=field)

    ranks = ev.exact_ranks()
    jac = tuple(ev.float_value(name) for name in "ABCDEF")
    det_phi1 = ev.float_value("det_phi1")
    det_phi2 = ev.float_value("det_phi2")

    cert = _float_certificate(
        mode_field=field,
        jac=(jac[0], jac[1], jac[2], jac[3], jac[4], jac[5]),
        g=Coeffs(*(ratio_to_float(r) for r in g_vals)),
        h=Coeffs(*(ratio_to_float(r) for r in h_vals)),
        det_phi1=det_phi1,
        det_phi2=det_phi2,
        ranks=ranks,
        extras={},
    )

    borderline = tuple(t.name for t in te.tests if t.status is Status.BORDERLINE)
    diagnostics: dict[str, Any] = {
        "mode": "float",
        "field": field.value,
        "tol": float(tol),
        "uncertainty_band": float(band),
        "tests": tuple(t.as_dict() for t in te.tests),
        "uncertain": uncertain,
        "uncertain_reasons": tuple(
            f"{name}: margin inside the uncertainty band" for name in borderline
        )
        + tuple(f"{name}: sign not decided" for name in undecided_signs),
        "rank_Phi1": ranks[0],
        "rank_Phi2": ranks[1],
        "rank_Psi1": ranks[2],
        "det_Phi1": det_phi1,
        "det_Phi2": det_phi2,
    }

    return ClassificationResult(
        input_field=field,
        orbit_id_complex=reported[0],
        orbit_id_real=reported[1] if field is Field.REAL else None,
        mode=Mode.FLOAT,
        confidence=confidence,
        certificate=ClassificationCertificate(float=cert, exact=None),
        exact_orbit_id_complex=te.exact[0],
        exact_orbit_id_real=te.exact[1] if field is Field.REAL else None,
        candidates=candidates,
        diagnostics=diagnostics,
    )


def _classify_exact(
    f: QuadraticMap[Any], cfg: ClassifierConfig, *, field: Field
) -> ClassificationResult:
    outcome = classify_exact(f, field=field, max_denominator=cfg.exact_max_denominator)
    ce = outcome.certificate

    def fl(x: Any) -> float:
        return _as_float(x)

    j = ce.jacobian
    cert_float: InvariantCertificate[float] = InvariantCertificate(
        mode=Mode.FLOAT,
        field=field,
        jacobian=Coeffs(fl(j.a), fl(j.b), fl(j.c), fl(j.d), fl(j.e), fl(j.f)),
        phi1=tuple(tuple(fl(x) for x in row) for row in ce.phi1),  # type: ignore[arg-type]
        phi2=tuple(tuple(fl(x) for x in row) for row in ce.phi2),  # type: ignore[arg-type]
        psi1=tuple(tuple(fl(x) for x in row) for row in ce.psi1),  # type: ignore[arg-type]
        det_phi1=fl(ce.det_phi1),
        det_phi2=fl(ce.det_phi2),
        rank_phi1=ce.rank_phi1,
        rank_phi2=ce.rank_phi2,
        rank_psi1=ce.rank_psi1,
        extras={},
    )

    best = outcome.orbit_id_real if field is Field.REAL else outcome.orbit_id_complex
    return ClassificationResult(
        input_field=field,
        orbit_id_complex=outcome.orbit_id_complex,
        orbit_id_real=outcome.orbit_id_real if field is Field.REAL else None,
        mode=Mode.EXACT,
        confidence=Confidence.EXACT,
        certificate=ClassificationCertificate(float=cert_float, exact=ce),
        exact_orbit_id_complex=outcome.orbit_id_complex,
        exact_orbit_id_real=outcome.orbit_id_real if field is Field.REAL else None,
        candidates=(str(best),),
        diagnostics={
            "mode": "exact",
            "field": field.value,
            "exact_diagnostics": outcome.diagnostics,
        },
    )


def classify(
    f: QuadraticMap[Any],
    cfg: ClassifierConfig | None = None,
    *,
    field: Field | str = Field.REAL,
    mode: Mode | str = Mode.FLOAT,
) -> ClassificationResult:
    """
    Classify a quadratic map ``f = (g, h)`` up to affine equivalence
    ``f ~ L o f o R`` (``L``, ``R`` affine automorphisms of the plane).

    Parameters
    ----------
    f:
        The map.  Coefficients must be real.
    cfg:
        Optional :class:`ClassifierConfig`.
    field:
        ``Field.REAL``: equivalence over R (21 orbits, identifiers may end in
        ``_0``).  ``Field.COMPLEX``: equivalence over C (17 orbits).  The
        strings ``"R"`` and ``"C"`` are accepted as well.
    mode:
        ``Mode.FLOAT`` (default) or ``Mode.EXACT``; also ``"float"``,
        ``"exact"``.

    Returns
    -------
    ClassificationResult

    Raises
    ------
    InvalidMapError
        ``f`` is not a :class:`QuadraticMap`; ``Mode.FLOAT``: a coefficient is
        not a finite real number.
    NotSupportedError
        Unknown ``field`` or ``mode``.
    MissingOptionalDependencyError
        ``Mode.EXACT``: SymPy is not installed.
    ExactConversionError
        ``Mode.EXACT``: a coefficient cannot be converted to a rational number
        without rounding.

    Notes
    -----
    ``Mode.FLOAT`` uses ``int``, ``Fraction``, ``Decimal`` and SymPy rationals
    exactly, a ``float`` as the binary64 number it holds, and rounds any other
    real number to binary64 (see :func:`quadplane.backend_float.exact_ratios`);
    it then works with these numbers exactly.  See :class:`quadplane.Confidence` for the meaning of
    the result and :mod:`quadplane.backend_float` for the method.
    """
    f = require_map(f, operation="classify")
    field = as_field(field)
    mode = as_mode(mode)
    if cfg is None:
        cfg = ClassifierConfig()
    if mode is Mode.EXACT:
        return _classify_exact(f, cfg, field=field)
    return _classify_float(f, cfg, field=field)


__all__ = [
    "ClassifierConfig",
    "classify",
]
