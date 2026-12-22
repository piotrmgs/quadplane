"""
Conics ``A x^2 + B x y + C y^2 + D x + E y + F = 0`` in the affine plane.

The critical set of a quadratic map is the zero set of its Jacobian, which is
such a conic (possibly degenerate).  This module provides

* :class:`Conic` - coefficients, evaluation and the matrices Phi1, Phi2;
* classification of the conic (:meth:`Conic.analyze`) into ellipse, hyperbola,
  parabola, pairs of lines, double line, line, point, empty set or whole plane;
* in ``Mode.EXACT``: line factors and, when a rational point is known, a
  rational parametrization.

``field`` selects what is described: with ``Field.REAL`` the set of real points
(so ``x^2 + y^2 = 0`` is a point and ``x^2 + y^2 + 1 = 0`` is empty), with
``Field.COMPLEX`` the complex conic (two intersecting lines, respectively a
smooth conic reported as ``ELLIPSE``).

With ``Field.COMPLEX`` the names ``HYPERBOLA`` and ``ELLIPSE`` denote the same
affine type and record only the sign of ``B^2 - 4AC``.

``Mode.EXACT`` requires rational coefficients and SymPy.  ``Mode.FLOAT`` treats
the stored coefficients (rational numbers as given, floats as binary64 numbers)
as exact numbers and reports, as in
:func:`quadplane.classify`, whether the type is stable under perturbations of
relative size ``tol`` (see :mod:`quadplane.backend_float`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from enum import Enum
from typing import Any, Generic, TypeVar, cast

from .backend_exact import QQPolyContext, poly_QQ, rank_exact, sign_in_QQ
from .backend_float import (
    ConicEvaluator,
    JacobianEvaluator,
    Status,
    conic_tree,
    evaluate_tree,
    exact_ratios,
    to_fraction,
)
from .cas import require_sympy
from .coef import Coeffs
from .invariants import det2, det3, phi1_matrix, phi2_matrix
from .types import Confidence, Field, Matrix2, Matrix3, Mode, as_field, as_mode

T = TypeVar("T")
Sym = Any

# Ranks of the 2x2 quadratic-part matrix and of the 3x3 augmented matrix that
# characterise a non-degenerate quadratic part and a parabola, respectively.
RANK_Q2_FULL = 2
RANK_M3_PARABOLA = 3


def _to_float(x: T) -> float:
    """Convert a coefficient to ``float`` (used in FLOAT mode)."""
    return float(cast(Any, x))


class ConicKind(str, Enum):
    """
    Type of a conic.

    With ``Field.REAL`` the kind describes the set of real points; with
    ``Field.COMPLEX`` it describes the complex conic (``POINT`` is not used, and
    ``EMPTY`` occurs only for a nonzero constant polynomial).
    """

    PLANE = "plane"  # zero polynomial
    EMPTY = "empty"  # no points
    LINE = "line"
    DOUBLE_LINE = "double_line"
    PARALLEL_LINES = "parallel_lines"
    INTERSECTING_LINES = "intersecting_lines"
    PARABOLA = "parabola"
    HYPERBOLA = "hyperbola"
    ELLIPSE = "ellipse"
    POINT = "point"  # real field only, e.g. x^2 + y^2 = 0
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ConicFloatConfig:
    """
    Configuration of the FLOAT analysis.

    tol:
        Relative size of the coefficient perturbations against which each
        decision is checked (``0`` switches the tolerance layer off).
    uncertainty_band:
        Factor ``>= 1`` separating "nonzero", "borderline" and "zero".
    """

    tol: float = 1e-10
    uncertainty_band: float = 5.0


@dataclass(frozen=True, slots=True)
class Line(Generic[T]):
    """
    Affine line: a x + b y + c = 0.

    We keep it minimal and backend-agnostic.
    """

    a: T
    b: T
    c: T

    def as_tuple(self) -> tuple[T, T, T]:
        return (self.a, self.b, self.c)

    def evaluate(self, x: T, y: T) -> T:
        return self.a * x + self.b * y + self.c


@dataclass(frozen=True, slots=True)
class RationalParametrization:
    """
    Rational parametrization of a curve in exact mode.

    x(t), y(t) are SymPy expressions in parameter `t`.
    """

    t: Sym
    x: Sym
    y: Sym
    base_point: tuple[Sym, Sym] | None = None

    def as_tuple(self) -> tuple[Sym, Sym]:
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class ConicAnalysis(Generic[T]):
    """
    Result of :meth:`Conic.analyze`.

    kind:
        Reported type of the conic.
    confidence:
        A :class:`quadplane.Confidence`: ``EXACT`` in EXACT mode; ``CERTIFIED``,
        ``NUMERICAL`` or ``UNCERTAIN`` in FLOAT mode, with the same meaning as
        for :func:`quadplane.classify`.  The members compare equal to the
        strings ``"exact"``, ``"certified"``, ``"numerical"``, ``"uncertain"``.
    exact_kind:
        Type of the conic with exactly the stored coefficients.  Equal to
        ``kind`` unless ``confidence`` is ``NUMERICAL`` or ``UNCERTAIN``.
    invariants:
        Quantities used by the decision (discriminant, determinants, ranks, ...).
    factors:
        Line factors when available (EXACT mode; a single line in FLOAT mode).
    parametrization:
        Rational parametrization when requested and available (EXACT mode).
    """

    conic: Conic[T]
    mode: Mode
    field: Field
    kind: ConicKind
    confidence: Confidence
    invariants: dict[str, Any] = dc_field(default_factory=dict)
    factors: tuple[Line[Any], ...] | None = None
    parametrization: RationalParametrization | None = None
    notes: str = ""
    exact_kind: ConicKind | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "confidence", Confidence(self.confidence))
        if self.exact_kind is None:
            object.__setattr__(self, "exact_kind", self.kind)

    def __str__(self) -> str:
        text = (
            f"{self.kind.value.replace('_', ' ')} over {self.field.value} ({self.confidence.value})"
        )
        if self.exact_kind is not None and self.exact_kind is not self.kind:
            text += f"; stored input: {self.exact_kind.value.replace('_', ' ')}"
        return text


@dataclass(frozen=True, slots=True)
class Conic(Generic[T]):
    """
    Conic Q(x,y) = A x^2 + B x y + C y^2 + D x + E y + F = 0.

    Stored as Coeffs(A,B,C,D,E,F).
    """

    coeffs: Coeffs[T]

    # --- coefficient accessors ---
    @property
    def A(self) -> T:
        return self.coeffs.a

    @property
    def B(self) -> T:
        return self.coeffs.b

    @property
    def C(self) -> T:
        return self.coeffs.c

    @property
    def D(self) -> T:
        return self.coeffs.d

    @property
    def E(self) -> T:
        return self.coeffs.e

    @property
    def F(self) -> T:
        return self.coeffs.f

    def as_coeffs(self) -> Coeffs[T]:
        return self.coeffs

    def evaluate(self, x: T, y: T) -> T:
        A, B, C, D, E, F = self.A, self.B, self.C, self.D, self.E, self.F
        return A * (x * x) + B * (x * y) + C * (y * y) + D * x + E * y + F

    # --- invariants ---
    def discriminant(self) -> T:
        """Return the discriminant ``B^2 - 4AC`` of the quadratic part."""
        # Keep it generic over coefficient rings; the cast is only for static typing.
        return cast(T, self.B * self.B - (self.A * self.C) * 4)

    def phi1(self) -> Matrix2[T]:
        return phi1_matrix(self.A, self.B, self.C)

    def phi2(self) -> Matrix3[T]:
        return phi2_matrix(self.A, self.B, self.C, self.D, self.E, self.F)

    # --- matrix forms ---
    def quad_matrix2(self, *, mode: Mode | str) -> Any:
        """
        Symmetric matrix of the quadratic part, ``[[A, B/2], [B/2, C]]``.

        A SymPy ``Matrix`` in EXACT mode, a nested tuple of floats in FLOAT mode.
        """
        if as_mode(mode) is Mode.EXACT:
            sp = require_sympy()
            half = sp.Rational(1, 2)
            return sp.Matrix([[self.A, half * self.B], [half * self.B, self.C]])
        A = _to_float(self.A)
        B = _to_float(self.B)
        C = _to_float(self.C)
        return ((A, 0.5 * B), (0.5 * B, C))

    def augmented_matrix3(self, *, mode: Mode | str) -> Any:
        """
        Symmetric 3x3 matrix ``[[A, B/2, D/2], [B/2, C, E/2], [D/2, E/2, F]]``.

        Its determinant vanishes iff the conic is degenerate.  A SymPy ``Matrix``
        in EXACT mode, a nested tuple of floats in FLOAT mode.
        """
        if as_mode(mode) is Mode.EXACT:
            sp = require_sympy()
            half = sp.Rational(1, 2)
            return sp.Matrix(
                [
                    [self.A, half * self.B, half * self.D],
                    [half * self.B, self.C, half * self.E],
                    [half * self.D, half * self.E, self.F],
                ]
            )
        A, B, C, D, E, F = (_to_float(v) for v in self.coeffs.as_tuple())
        return (
            (A, 0.5 * B, 0.5 * D),
            (0.5 * B, C, 0.5 * E),
            (0.5 * D, 0.5 * E, F),
        )

    # -------------------------------------------------------------------------
    # EXACT tools
    # -------------------------------------------------------------------------

    def _require_QQ_poly(self, *, ctx: QQPolyContext | None = None) -> Any:
        """
        Convert the conic polynomial to Poly over QQ[x,y]. Raises on failure.
        """
        # Ensure SymPy is available (poly_QQ ultimately relies on it).
        require_sympy()
        if ctx is None:
            ctx = QQPolyContext.default()
        x, y = ctx.gens()
        expr = self.A * x * x + self.B * x * y + self.C * y * y + self.D * x + self.E * y + self.F
        return poly_QQ(expr, ctx=ctx)

    def factor_lines_exact(
        self,
        *,
        field: Field | str = Field.REAL,
        ctx: QQPolyContext | None = None,
    ) -> tuple[Line[Sym], ...] | None:
        """
        Factor the conic into affine lines (if possible in the requested field).

        - field=REAL: factor over QQ (subset of R). This finds real/rational lines only.
        - field=COMPLEX: factor over QQ with extension [I] when needed.

        Returns
        -------
        None if it does not factor into lines in the requested field.
        Otherwise returns a tuple of Line objects (length 1 for double line, 2 for pair).
        """
        sp = require_sympy()
        field = as_field(field)
        if ctx is None:
            ctx = QQPolyContext.default()

        x, y = ctx.gens()
        expr = self.A * x * x + self.B * x * y + self.C * y * y + self.D * x + self.E * y + self.F

        # Build Poly in QQ first (or raise)
        P = poly_QQ(expr, ctx=ctx)

        if field is Field.COMPLEX:
            # allow I in factorization when needed
            _coeff, factors = sp.factor_list(P.as_expr(), modulus=None, extension=[sp.I])
            # factors is list[(factor_expr, exp)]
            # Convert to Poly to read coefficients reliably
            fac_list = []
            for fac_expr, exp in factors:
                fac_list.append((sp.Poly(fac_expr, x, y, domain=sp.QQ_I), exp))
        else:
            _coeff, factors = P.factor_list()  # (coeff, [(Poly, exp), ...])
            fac_list = [(fac, exp) for fac, exp in factors]

        # Collect the linear factors (a double line appears once, with exponent 2).
        lines: list[Line[Sym]] = []
        for fac, _exp in fac_list:
            poly_fac = fac if hasattr(fac, "as_dict") else sp.Poly(fac, x, y)
            if poly_fac.total_degree() != 1:
                continue

            d = poly_fac.as_dict()
            a = d.get((1, 0), sp.Integer(0))
            b = d.get((0, 1), sp.Integer(0))
            c = d.get((0, 0), sp.Integer(0))
            if a == 0 and b == 0:
                continue
            lines.append(Line(a, b, c))

        if not lines:
            return None
        lines.sort(key=lambda line: sp.default_sort_key(line.as_tuple()))
        return tuple(lines[:2])

    def parametrize_exact(
        self,
        *,
        point: tuple[Sym, Sym] | None = None,
        search_bound: int = 5,
        parameter: Sym | None = None,
    ) -> RationalParametrization:
        """
        Rational parametrization in EXACT mode (QQ) when a rational point exists.

        Method:
          - choose a rational point P on the conic,
          - intersect the conic with the pencil of lines through P with slope t.

        Limitations:
          - If no rational point is found/provided, raises ValueError.
          - For degenerate conics (pair of lines), prefer factor_lines_exact and parametrize lines.

        Parameters
        ----------
        point:
            Optional rational point (x0,y0). If None, we search small integer points.
        search_bound:
            Search range for integer points: [-bound, bound]^2.
        parameter:
            SymPy symbol to use as parameter (default: t).

        Returns
        -------
        RationalParametrization(t, x(t), y(t)).
        """
        sp = require_sympy()
        ctx = QQPolyContext.default()
        t = sp.Symbol("t") if parameter is None else parameter

        # Choose point
        if point is None:
            P = self._find_integer_point_exact(bound=search_bound, ctx=ctx)
            if P is None:
                raise ValueError(
                    "No rational point found for parametrization (increase search_bound or "
                    "provide point)."
                )
            x0, y0 = P
        else:
            x0, y0 = point
            # verify
            val = sp.simplify(self.evaluate(x0, y0))
            if val != 0:
                raise ValueError("Provided point is not on the conic.")

        # Line through P with direction (1, t): (x,y) = (x0+u, y0+t u)
        u = sp.Symbol("u")
        expr_u = sp.expand(self.evaluate(x0 + u, y0 + t * u))
        expr_u = sp.factor(expr_u)

        # u=0 is a root; divide by u to get linear factor in u (for non-degenerate conic)
        q = sp.simplify(expr_u / u)
        # q should be linear in u: q = alpha*u + beta
        alpha = sp.simplify(sp.diff(q, u))
        beta = sp.simplify(q.subs(u, 0))
        if alpha == 0:
            raise ValueError(
                "Degenerate parametrization direction (tangent/degenerate case). "
                "Try a different point."
            )

        u2 = sp.simplify(-beta / alpha)
        xt = sp.simplify(x0 + u2)
        yt = sp.simplify(y0 + t * u2)

        return RationalParametrization(t=t, x=xt, y=yt, base_point=(x0, y0))

    def _find_integer_point_exact(
        self,
        *,
        bound: int,
        ctx: QQPolyContext | None = None,
    ) -> tuple[Sym, Sym] | None:
        sp = require_sympy()
        if ctx is None:
            ctx = QQPolyContext.default()

        # Quick checks
        candidates = [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)]
        for xi, yi in candidates:
            if sp.simplify(self.evaluate(sp.Integer(xi), sp.Integer(yi))) == 0:
                return (sp.Integer(xi), sp.Integer(yi))

        for xi in range(-bound, bound + 1):
            for yi in range(-bound, bound + 1):
                if sp.simplify(self.evaluate(sp.Integer(xi), sp.Integer(yi))) == 0:
                    return (sp.Integer(xi), sp.Integer(yi))
        return None

    # -------------------------------------------------------------------------
    # Analysis (EXACT / FLOAT)
    # -------------------------------------------------------------------------

    def analyze(
        self,
        *,
        mode: Mode | str,
        field: Field | str = Field.REAL,
        float_cfg: ConicFloatConfig | None = None,
        with_factors: bool = True,
        with_parametrization: bool = False,
    ) -> ConicAnalysis[Any]:
        """
        Classify the conic.

        Parameters
        ----------
        mode:
            ``Mode.EXACT`` (rational coefficients, SymPy) or ``Mode.FLOAT``.
        field:
            ``Field.REAL``: type of the set of real points.
            ``Field.COMPLEX``: type of the complex conic.
        float_cfg:
            Tolerances for FLOAT mode.
        with_factors:
            EXACT mode only: also return the lines of a degenerate conic when
            their equations have coefficients in Q (in Q(i) for
            ``Field.COMPLEX``).
        with_parametrization:
            EXACT mode only: also return a rational parametrization of a
            parabola, hyperbola or ellipse if :meth:`parametrize_exact` finds a
            point with small integer coordinates on it.  For another rational
            point call :meth:`parametrize_exact` directly.

        Returns
        -------
        ConicAnalysis
        """
        field = as_field(field)
        if as_mode(mode) is Mode.EXACT:
            return self._analyze_exact(
                field=field, with_factors=with_factors, with_parametrization=with_parametrization
            )
        return self._analyze_float(field=field, cfg=float_cfg or ConicFloatConfig())

    def _analyze_exact(
        self,
        *,
        field: Field,
        with_factors: bool,
        with_parametrization: bool,
    ) -> ConicAnalysis[Any]:
        analysis = self._classify_exact(field=field, with_factors=with_factors)
        lines = (ConicKind.INTERSECTING_LINES, ConicKind.PARALLEL_LINES, ConicKind.DOUBLE_LINE)
        if with_factors and analysis.kind in lines and analysis.factors is None:
            # The equations of the lines need a square root.
            where = "Q" if field is Field.REAL else "Q(i)"
            note = f"the equations of the lines do not have coefficients in {where}"
            return replace(analysis, notes=note)
        nondegenerate = (ConicKind.PARABOLA, ConicKind.HYPERBOLA, ConicKind.ELLIPSE)
        if with_parametrization and analysis.kind in nondegenerate:
            try:
                param = self.parametrize_exact()
            except ValueError:  # no point with small integer coordinates
                return analysis
            return replace(analysis, parametrization=param)
        return analysis

    def _classify_exact(self, *, field: Field, with_factors: bool) -> ConicAnalysis[Any]:
        sp = require_sympy()

        Phi1 = self.phi1()
        Phi2 = self.phi2()
        r1 = rank_exact(Phi1)
        r2 = rank_exact(Phi2)

        disc = sp.simplify(self.discriminant())

        inv: dict[str, Any] = {
            "disc": disc,
            "rank_Phi1": r1,
            "rank_Phi2": r2,
            "det_Phi1": sp.simplify(det2(Phi1)),
            "det_Phi2": sp.simplify(det3(Phi2)),
        }

        # Zero / constant / linear checks in exact arithmetic
        A, B, C, D, E, F = self.A, self.B, self.C, self.D, self.E, self.F

        if A == 0 and B == 0 and C == 0 and D == 0 and E == 0 and F == 0:
            return ConicAnalysis(
                self,
                Mode.EXACT,
                field,
                ConicKind.PLANE,
                Confidence.EXACT,
                inv,
                notes="zero polynomial",
            )

        if A == 0 and B == 0 and C == 0 and D == 0 and E == 0:
            # constant
            if F == 0:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.PLANE,
                    Confidence.EXACT,
                    inv,
                    notes="zero polynomial",
                )
            return ConicAnalysis(
                self,
                Mode.EXACT,
                field,
                ConicKind.EMPTY,
                Confidence.EXACT,
                inv,
                notes="nonzero constant",
            )

        if A == 0 and B == 0 and C == 0:
            # affine line
            return ConicAnalysis(
                self,
                Mode.EXACT,
                field,
                ConicKind.LINE,
                Confidence.EXACT,
                inv,
                factors=(Line(D, E, F),),
            )

        # Quadratic case: classify via quadratic-part rank + completion of squares
        Q2 = self.quad_matrix2(mode=Mode.EXACT)
        rQ2 = int(Q2.rank())
        inv["rank_Q2"] = rQ2

        M3 = self.augmented_matrix3(mode=Mode.EXACT)
        rM3 = int(M3.rank())
        inv["rank_M3"] = rM3
        inv["det_M3"] = sp.simplify(M3.det())

        # Helper for line factors (if requested)
        line_factors: tuple[Line[Any], ...] | None = None
        if with_factors:
            try:
                line_factors = self.factor_lines_exact(field=field)
            except Exception:
                line_factors = None

        # rank(Q2)=2: center exists
        if rQ2 == RANK_Q2_FULL:
            # center: x0 = -1/2 Q2^{-1} q
            q = sp.Matrix([D, E])
            x0 = sp.simplify(-sp.Rational(1, 2) * (Q2.inv() * q))
            x_c, y_c = x0[0], x0[1]
            inv["center"] = (x_c, y_c)

            # evaluate at center (linear terms vanish)
            F0 = sp.simplify(self.evaluate(x_c, y_c))
            inv["value_at_center"] = F0

            s_disc = sign_in_QQ(disc)
            inv["disc_sign_QQ"] = s_disc

            if s_disc is None:
                # Should not happen for QQ inputs; keep as unknown
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.UNKNOWN,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                    notes="the sign of the discriminant could not be determined",
                )

            if s_disc > 0:
                # indefinite: hyperbola or intersecting lines (when F0==0)
                kind = ConicKind.INTERSECTING_LINES if sp.simplify(F0) == 0 else ConicKind.HYPERBOLA
                return ConicAnalysis(
                    self, Mode.EXACT, field, kind, Confidence.EXACT, inv, factors=line_factors
                )

            if s_disc < 0:
                # definite: ellipse / point / empty in REAL; in COMPLEX always has points
                # unless the conic is constant
                # Use sign of A or C to orient to positive definite
                sA = sign_in_QQ(A) if A != 0 else None
                sC = sign_in_QQ(C) if C != 0 else None
                sQ = sA if sA not in (None, 0) else sC
                if sQ is None or sQ == 0:
                    # Should not happen with rank2
                    return ConicAnalysis(
                        self,
                        Mode.EXACT,
                        field,
                        ConicKind.UNKNOWN,
                        Confidence.EXACT,
                        inv,
                        factors=line_factors,
                    )

                rhs = sp.simplify(-sQ * F0)  # u^T Qpos u = rhs
                inv["rhs_after_center"] = rhs
                s_rhs = sign_in_QQ(rhs)
                inv["rhs_sign_QQ"] = s_rhs

                if field is Field.COMPLEX:
                    # no "empty" over C; if rhs==0 -> pair of complex lines (degenerate)
                    if sp.simplify(rhs) == 0:
                        return ConicAnalysis(
                            self,
                            Mode.EXACT,
                            field,
                            ConicKind.INTERSECTING_LINES,
                            Confidence.EXACT,
                            inv,
                            factors=line_factors,
                        )
                    return ConicAnalysis(
                        self,
                        Mode.EXACT,
                        field,
                        ConicKind.ELLIPSE,
                        Confidence.EXACT,
                        inv,
                        factors=line_factors,
                    )

                # REAL field
                if s_rhs is None:
                    return ConicAnalysis(
                        self,
                        Mode.EXACT,
                        field,
                        ConicKind.UNKNOWN,
                        Confidence.EXACT,
                        inv,
                        factors=line_factors,
                    )
                if s_rhs > 0:
                    return ConicAnalysis(
                        self,
                        Mode.EXACT,
                        field,
                        ConicKind.ELLIPSE,
                        Confidence.EXACT,
                        inv,
                        factors=line_factors,
                    )
                if s_rhs == 0:
                    return ConicAnalysis(
                        self,
                        Mode.EXACT,
                        field,
                        ConicKind.POINT,
                        Confidence.EXACT,
                        inv,
                        factors=line_factors,
                    )
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.EMPTY,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                )

            # s_disc == 0 should not occur for rank2 quadratic part
            return ConicAnalysis(
                self,
                Mode.EXACT,
                field,
                ConicKind.UNKNOWN,
                Confidence.EXACT,
                inv,
                factors=line_factors,
            )

        # rank(Q2)=1: parabola or parallel/double/empty
        if rQ2 == 1:
            # Use augmented rank to separate parabola (rank 3) from degenerate (rank 2).
            if rM3 == RANK_M3_PARABOLA:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.PARABOLA,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                )

            # Degenerate rank 2 (or less): try factorization over requested field
            if line_factors is not None:
                if len(line_factors) == 1:
                    return ConicAnalysis(
                        self,
                        Mode.EXACT,
                        field,
                        ConicKind.DOUBLE_LINE,
                        Confidence.EXACT,
                        inv,
                        factors=line_factors,
                    )
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.PARALLEL_LINES,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                )

            # No factorization in requested field (e.g. x^2 - 2).
            #
            # IMPORTANT: "irreducible over QQ" does *not* imply "no real points".
            # In the rank(Q2)=1 and rM3!=3 branch the conic depends only on a single
            # linear form t = w1*x + w2*y and reduces to a univariate quadratic:
            #
            #     kappa*t^2 + mu*t + F = 0
            #
            # The REAL locus is controlled by its discriminant disc_t:
            #   - disc_t < 0  -> EMPTY,
            #   - disc_t = 0  -> DOUBLE_LINE,
            #   - disc_t > 0  -> PARALLEL_LINES (typically with irrational offsets).
            #
            # Over COMPLEX, disc_t only distinguishes double vs distinct lines.
            if A != 0:
                w1, w2 = sp.simplify(2 * A), sp.simplify(B)
                kappa = sp.simplify(sp.Rational(1, 4) / A)  # 1/(4A)
            else:
                # If rank(Q2)=1 and A==0 then necessarily B==0 and C!=0.
                w1, w2 = sp.simplify(B), sp.simplify(2 * C)
                kappa = sp.simplify(sp.Rational(1, 4) / C)  # 1/(4C)

            # In this branch (rM3!=3), the linear part (D,E) must be aligned with (w1,w2).
            cross = sp.simplify(D * w2 - E * w1)
            if cross != 0:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.UNKNOWN,
                    Confidence.EXACT,
                    inv,
                    notes=(
                        "unexpected case: the linear part is not parallel to the "
                        "direction of the quadratic part"
                    ),
                )

            # w2 must be nonzero when w1==0 (rank(Q2)=1).
            mu = sp.simplify(D / w1) if w1 != 0 else sp.simplify(E / w2)

            disc_t = sp.simplify(mu * mu - 4 * kappa * F)
            inv["rank1_univariate_disc"] = disc_t
            s_disc_t = sign_in_QQ(disc_t)
            inv["rank1_univariate_disc_sign_QQ"] = s_disc_t

            if s_disc_t == 0:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.DOUBLE_LINE,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                    notes="double line",
                )

            if field is Field.COMPLEX:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.PARALLEL_LINES,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                )

            # REAL field
            if s_disc_t is None:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.UNKNOWN,
                    Confidence.EXACT,
                    inv,
                    notes="the sign of the discriminant could not be determined",
                )

            if s_disc_t > 0:
                return ConicAnalysis(
                    self,
                    Mode.EXACT,
                    field,
                    ConicKind.PARALLEL_LINES,
                    Confidence.EXACT,
                    inv,
                    factors=line_factors,
                )

            return ConicAnalysis(
                self,
                Mode.EXACT,
                field,
                ConicKind.EMPTY,
                Confidence.EXACT,
                inv,
                notes="two parallel lines without real points",
            )

        # rank(Q2)=0 should have been caught by linear/constant logic, but keep safe:
        return ConicAnalysis(
            self, Mode.EXACT, field, ConicKind.UNKNOWN, Confidence.EXACT, inv, factors=line_factors
        )

    def _analyze_float(
        self,
        *,
        field: Field,
        cfg: ConicFloatConfig,
    ) -> ConicAnalysis[Any]:
        coeffs = exact_ratios(self.coeffs.as_tuple(), operation="Conic.analyze")
        ev = ConicEvaluator(
            coeffs,
            tol=to_fraction(cfg.tol, name="tol"),
            band=to_fraction(cfg.uncertainty_band, name="uncertainty_band"),
        )
        return float_conic_analysis(self, ev, field=field, cfg=cfg)


def float_conic_analysis(
    conic: Conic[Any],
    ev: JacobianEvaluator,
    *,
    field: Field,
    cfg: ConicFloatConfig,
) -> ConicAnalysis[Any]:
    """
    FLOAT analysis of ``conic`` from an evaluator of its coefficients.

    ``ev`` supplies the exact values of ``A`` ... ``F`` and their perturbation
    bounds, normally a :class:`~quadplane.backend_float.ConicEvaluator` (a
    conic given by its coefficients).  The critical set of a map is analysed by
    :func:`quadplane.critical_analyze`, which reports the type for the orbit
    that :func:`quadplane.classify` reports.
    """
    field = as_field(field)
    te = evaluate_tree(ev, conic_tree)
    idx = 1 if field is Field.REAL else 0
    kind = ConicKind(te.at_tolerance[idx])
    exact_kind = ConicKind(te.exact[idx])
    if te.uncertain:
        confidence = Confidence.UNCERTAIN
    elif kind is exact_kind:
        confidence = Confidence.CERTIFIED
    else:
        confidence = Confidence.NUMERICAL

    r1, r2 = ev.exact_phi_ranks()
    det_phi1 = ev.float_value("det_phi1")
    inv: dict[str, Any] = {
        "disc": -det_phi1,
        "det_Phi1": det_phi1,
        "det_Phi2": ev.float_value("det_phi2"),
        "rank_Phi1": r1,
        "rank_Phi2": r2,
        "tol": float(cfg.tol),
        "uncertainty_band": float(cfg.uncertainty_band),
        "tests": tuple(t.as_dict() for t in te.tests),
        "candidates": tuple(sorted({leaf[idx] for leaf in te.candidates})),
        "uncertain": te.uncertain,
        "borderline_tests": tuple(t.name for t in te.tests if t.status is Status.BORDERLINE),
        "undecided_signs": te.undecided_signs,
        "excluded": (),
    }

    factors: tuple[Line[Any], ...] | None = None
    if kind is ConicKind.LINE:
        factors = (Line(conic.D, conic.E, conic.F),)

    return ConicAnalysis(
        conic,
        Mode.FLOAT,
        field,
        kind,
        confidence,
        inv,
        factors=factors,
        exact_kind=exact_kind,
    )


__all__ = [
    "Conic",
    "ConicAnalysis",
    "ConicFloatConfig",
    "ConicKind",
    "Line",
    "RationalParametrization",
    "float_conic_analysis",
]
