"""
Critical set ``C(f) = {J(f) = 0}`` of a quadratic map ``f``.

The Jacobian ``J(f)`` of a quadratic map is a polynomial of degree at most two,
so the critical set is an affine conic, possibly degenerate.  The functions in
this module build that conic and classify it; the classification itself is
implemented in :mod:`quadplane.conic`.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from fractions import Fraction
from math import frexp, inf
from typing import Any

from .backend_exact import require_QQ_map
from .backend_float import InvariantEvaluator, exact_ratios, to_fraction
from .coef import Coeffs
from .conic import Conic, ConicAnalysis, ConicFloatConfig, float_conic_analysis
from .exceptions import InvalidMapError
from .invariants import jacobian_coeffs
from .quadratic_map import QuadraticMap, require_map
from .types import Field, Mode, as_field, as_mode


@dataclass(frozen=True, slots=True)
class CriticalConfig:
    """
    Configuration for critical-set computations.

    float_cfg:
        Tolerances of the FLOAT analysis.
    exact_max_denominator:
        EXACT mode: a float coefficient is accepted only if it is a binary
        rational with denominator at most this bound (no rounding is applied).
    """

    float_cfg: ConicFloatConfig = dc_field(default_factory=ConicFloatConfig)
    exact_max_denominator: int = 1 << 20


def _float_evaluator(f: QuadraticMap[Any], cfg: ConicFloatConfig) -> InvariantEvaluator:
    g = exact_ratios(f.g.as_tuple(), operation="critical_set")
    h = exact_ratios(f.h.as_tuple(), operation="critical_set")
    return InvariantEvaluator(
        g[:5],
        h[:5],
        tol=to_fraction(cfg.tol, name="tol"),
        band=to_fraction(cfg.uncertainty_band, name="uncertainty_band"),
    )


def _float_conic(ev: InvariantEvaluator) -> Conic[float] | None:
    """
    The Jacobian conic with coefficients rounded to floats.

    If a coefficient is outside the range of normal binary64 numbers, all six
    are first multiplied by the power of two that brings the largest one into
    ``[1/2, 2)``; the conic ``J = 0`` is the same.  Returns ``None`` if a
    nonzero coefficient is then still too small to be represented.
    """
    exact = [ev.exact_value(name) for name in "ABCDEF"]
    for attempt in range(2):
        floats = [_round(v) for v in exact]
        if all(_faithful(x, v) for x, v in zip(floats, exact, strict=True)):
            return Conic(Coeffs(*floats))
        if attempt == 0:
            largest = max(abs(v) for v in exact)
            # largest = m * 2^e with 1/2 <= m < 2
            e = largest.numerator.bit_length() - largest.denominator.bit_length()
            factor = Fraction(1, 2**e) if e >= 0 else Fraction(2**-e)
            exact = [v * factor for v in exact]
    return None


def _round(v: Fraction) -> float:
    try:
        return v.numerator / v.denominator
    except OverflowError:
        return inf if v > 0 else -inf


def _faithful(x: float, v: Fraction) -> bool:
    """``x`` is a finite float that represents ``v`` with full precision (or both are 0)."""
    if v == 0:
        return x == 0.0
    return x != 0.0 and x not in (inf, -inf) and frexp(x)[1] > -1021


def critical_set(
    f: QuadraticMap[Any],
    *,
    mode: Mode | str = Mode.FLOAT,
    cfg: CriticalConfig | None = None,
) -> Conic[Any]:
    """
    Return the critical set ``C(f)`` as a :class:`~quadplane.conic.Conic`.

    ``Mode.EXACT``: the Jacobian over Q (SymPy rationals); raises if a
    coefficient cannot be converted to a rational number without rounding.

    ``Mode.FLOAT`` (default): the Jacobian of the given coefficients, computed
    exactly and then rounded, each coefficient to the nearest float.  If a
    coefficient of the Jacobian is outside the range of normal binary64 numbers
    (inputs of size about ``1e-160`` or ``1e160``), the six coefficients are
    first multiplied by a common power of two; the set ``J = 0`` is the same.

    The returned conic has rounded coefficients.  To determine the type of the
    critical set use :func:`critical_analyze` or :func:`critical_type`, which
    work with the exact Jacobian.
    """
    f = require_map(f, operation="critical_set")
    mode = as_mode(mode)
    if cfg is None:
        cfg = CriticalConfig()

    if mode is Mode.EXACT:
        fq = require_QQ_map(f, max_denominator=cfg.exact_max_denominator)
        return Conic(jacobian_coeffs(fq.g, fq.h))

    ev = _float_evaluator(f, ConicFloatConfig(tol=0.0))
    conic = _float_conic(ev)
    if conic is None:
        raise InvalidMapError(
            "The coefficients of the Jacobian differ by more than the range of binary64"
            " numbers, so the critical set cannot be returned with float coefficients.",
            hint="Use critical_analyze or critical_type, or mode=Mode.EXACT with rational input.",
            context={"operation": "critical_set"},
        )
    return conic


def critical_analyze(
    f: QuadraticMap[Any],
    *,
    field: Field | str = Field.REAL,
    mode: Mode | str = Mode.EXACT,
    cfg: CriticalConfig | None = None,
    with_factors: bool = True,
    with_parametrization: bool = False,
) -> ConicAnalysis[Any]:
    """
    Classify the critical conic ``C(f)``.

    The default mode is EXACT (requires SymPy and rational input), because the
    lines of a degenerate conic and a parametrization are only available
    there.  In FLOAT mode the type of the critical set of the stored input is
    computed exactly and checked for stability under perturbations of the
    coefficients *of the map* of relative size ``cfg.float_cfg.tol``.

    Returns a :class:`~quadplane.conic.ConicAnalysis`.
    """
    f = require_map(f, operation="critical_analyze")
    field = as_field(field)
    mode = as_mode(mode)
    if cfg is None:
        cfg = CriticalConfig()

    if mode is Mode.FLOAT:
        ev = _float_evaluator(f, cfg.float_cfg)
        conic: Conic[Any] | None = _float_conic(ev)
        if conic is None:  # report the exact rational coefficients instead
            conic = Conic(Coeffs(*(ev.exact_value(name) for name in "ABCDEF")))
        return float_conic_analysis(conic, ev, field=field, cfg=cfg.float_cfg)

    con = critical_set(f, mode=Mode.EXACT, cfg=cfg)
    return con.analyze(
        mode=Mode.EXACT,
        field=field,
        with_factors=with_factors,
        with_parametrization=with_parametrization,
    )


def critical_type(
    f: QuadraticMap[Any],
    *,
    field: Field | str = Field.REAL,
    mode: Mode | str = Mode.FLOAT,
    cfg: CriticalConfig | None = None,
) -> str:
    """
    Type of the critical set as a string.

    One of ``"ellipse"``, ``"hyperbola"``, ``"parabola"``,
    ``"intersecting_lines"``, ``"parallel_lines"``, ``"double_line"``,
    ``"line"``, ``"point"``, ``"empty"``, ``"plane"``.
    """
    analysis = critical_analyze(f, field=field, mode=mode, cfg=cfg)
    return analysis.kind.value


__all__ = [
    "CriticalConfig",
    "critical_analyze",
    "critical_set",
    "critical_type",
]
