"""
Critical values and discriminant of a quadratic map, as ideals in Q[u, v].

Two algebraic sets in the target plane with coordinates ``(u, v) = (g, h)`` are
computed, both in ``Mode.EXACT`` only:

Critical values
    ``CV(f)``: the Zariski closure of ``f(C(f))``, where ``C(f) = {J(f) = 0}`` is
    the critical set.  Function :func:`critical_values`.

Discriminant
    Over C and for a generically finite map, ``Delta(f)`` is the set of points
    whose fibre does not have the generic number ``mu(f)`` of points.  It equals
    ``CV(f)`` together with the set ``N(f)`` of points at which ``f`` is not
    proper.  Over R the convention of Farnik and Jelonek is used:
    ``Delta_R(f) = CV(f)``.  Function :func:`discriminant`.

What is returned
    Generators of an ideal of Q[u, v] (a reduced lexicographic Groebner basis,
    ``u > v``, normalised and sorted).  For the critical values this is the
    elimination ideal ``<u - g, v - h, J> intersected with Q[u, v]``, i.e. the set
    of polynomials ``p`` such that ``J`` divides ``p(g, h)``.  The zero set of
    the ideal is a Zariski closure: the real image ``f(C(f))`` can be a proper
    subset of its real points (for ``f4 = (x^2, y^2)`` the image consists of two
    half-lines, the zero set ``uv = 0`` of two lines).

Method
    Groebner elimination with SymPy.  The set ``N(f)`` is obtained from the
    projective closure of the graph of ``f`` (saturation with respect to the
    hyperplane at infinity).  Singular points and isolated points are computed
    from zero-dimensional Groebner bases.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from enum import Enum
from functools import cache
from typing import TYPE_CHECKING, Any, TypeAlias

from .backend_exact import require_QQ_map
from .cas import require_sympy
from .exceptions import (
    DiscriminantComputationError,
    ExactConversionError,
    MissingOptionalDependencyError,
    NotSupportedError,
)
from .orbits import ORBIT_REPRESENTATIVES, normalize_orbit_id
from .quadratic_map import QuadraticMap, require_map
from .types import Field, Mode, as_field, as_mode

if TYPE_CHECKING:
    import sympy as _sp
    from sympy.polys.polytools import Poly as SymPoly

    SymExpr: TypeAlias = _sp.Expr
else:
    SymPoly: TypeAlias = Any
    SymExpr: TypeAlias = Any


class DiscriminantKind(str, Enum):
    """
    Coarse description of the zero set of the returned ideal.

    - EMPTY: the ideal contains 1 (for the critical values: ``C(f)`` is empty).
    - PLANE: the zero ideal (no polynomial condition).
    - CURVE: the zero set contains a curve.
    - FINITE: the zero set is a finite set of points.
    """

    EMPTY = "empty"
    PLANE = "plane"
    CURVE = "curve"
    FINITE = "finite"


@dataclass(frozen=True, slots=True)
class DiscriminantConfig:
    """
    Configuration of :func:`critical_values` and :func:`discriminant`.

    method:
        - ``"groebner"`` (default): Groebner elimination for the given map.
        - ``"fastpath"``: use the stored table of the normal forms.  Requires
          ``orbit_id`` and applies only when the map *is* the normal form with
          that identifier.
        - ``"auto"`` (alias ``"hybrid"``): the table when ``orbit_id`` is given
          and the map is that normal form, Groebner elimination otherwise.
    compute_singularities:
        Also compute the singular points of the curve and the isolated points
        of the zero set.
    max_degree_singularities:
        Singular points are computed only for curves of at most this degree.
    factor_over_complex:
        Also factor the curve over Q(i).
    exact_max_denominator:
        A float coefficient is accepted only if it is a binary rational with
        denominator at most this bound (no rounding is applied).
    """

    method: str = "groebner"
    compute_singularities: bool = True
    max_degree_singularities: int = 6
    factor_over_complex: bool = False
    exact_max_denominator: int = 1 << 20


@dataclass(frozen=True, slots=True)
class DiscriminantResult:
    """
    An algebraic set in the target plane, with coordinates ``(u, v)``.

    generators:
        Groebner basis of the ideal.  ``(1,)`` means the empty set, ``()`` the
        whole plane.
    principal_curve:
        The polynomial of the one-dimensional part: the generator itself when
        there is exactly one, the greatest common divisor of the generators when
        there are several and it is not constant; otherwise ``None``.
    degree:
        Degree of ``principal_curve`` (0 for a finite set, ``None`` if unknown).
    factorization_QQ, factorization_QQi:
        Factorization of ``principal_curve`` over Q and, on request, over Q(i),
        as ``(constant, ((factor, multiplicity), ...))``.
    singularities:
        Points (possibly complex, in closed form) where ``principal_curve`` and
        both its partial derivatives vanish.
    isolated_points:
        Points of the zero set that do not lie on its one-dimensional part.
    method, fastpath_used, orbit_id:
        How the generators were obtained.
    """

    mode: Mode
    field: Field
    kind: DiscriminantKind
    generators: tuple[SymPoly, ...]
    principal_curve: SymPoly | None
    degree: int | None
    factorization_QQ: tuple[SymExpr, tuple[tuple[SymExpr, int], ...]] | None
    factorization_QQi: tuple[SymExpr, tuple[tuple[SymExpr, int], ...]] | None
    singularities: tuple[tuple[SymExpr, SymExpr], ...]
    isolated_points: tuple[tuple[SymExpr, SymExpr], ...]
    method: str
    fastpath_used: bool
    orbit_id: str | None
    invariants: dict[str, Any] = dc_field(default_factory=dict)
    notes: str = ""

    def __str__(self) -> str:
        """Short summary: kind of the set, numbers of special points, generators."""
        if self.kind is DiscriminantKind.EMPTY:
            return "empty set"
        if self.kind is DiscriminantKind.PLANE:
            return "the whole plane (no equation)"
        generators = ", ".join(str(p.as_expr()) for p in self.generators)
        if self.kind is DiscriminantKind.FINITE:
            listed = ", ".join(str(pt) for pt in self.isolated_points)
            head = f"finite set {{{listed}}}" if listed else "finite set"
            return f"{head}; ideal generated by {generators}"
        parts = ["curve" if self.degree is None else f"curve of degree {self.degree}"]
        for points, name in ((self.singularities, "singular"), (self.isolated_points, "isolated")):
            if points:
                parts.append(f"{len(points)} {name} point{'s' if len(points) > 1 else ''}")
        return f"{', '.join(parts)}; ideal generated by {generators}"


# ----------------------------- validation helpers -----------------------------

_ALLOWED_METHODS: set[str] = {"groebner", "fastpath", "auto", "hybrid"}


def _normalize_method(method: str) -> str:
    m = method.strip().lower()
    if m in _ALLOWED_METHODS:
        return m
    supported = ", ".join(sorted(_ALLOWED_METHODS))
    raise NotSupportedError(
        f"Unknown discriminant method: {method!r}.",
        hint=f"Supported methods: {supported}.",
        context={"operation": "discriminant/critical_values", "method": method},
    )


def _require_exact_mode(*, mode: Mode, operation: str) -> None:
    if mode is Mode.EXACT:
        return
    raise NotSupportedError.requires_mode(required_mode=Mode.EXACT, operation=operation)


def _is_normal_form(f: QuadraticMap[Any], orbit_id: str, *, cfg: DiscriminantConfig) -> bool:
    """True iff ``f`` has exactly the coefficients of the normal form ``orbit_id``."""
    rep = ORBIT_REPRESENTATIVES.get(orbit_id.strip().lower())
    if rep is None:
        return False
    fq = require_QQ_map(f, max_denominator=cfg.exact_max_denominator)
    return all(
        a == b
        for a, b in zip(
            fq.g.as_tuple() + fq.h.as_tuple(),
            rep.g.as_tuple() + rep.h.as_tuple(),
            strict=True,
        )
    )


def _table_generators_for_map(
    f: QuadraticMap[Any],
    *,
    orbit_id: str | None,
    method: str,
    field: Field,
    cfg: DiscriminantConfig,
    discriminant_table: bool,
    operation: str,
) -> tuple[SymPoly, ...] | None:
    """
    Generators from the table of normal forms, when the request allows it.

    Returns ``None`` when Groebner elimination has to be used.  Raises
    NotSupportedError when ``method="fastpath"`` cannot be honoured.
    """
    if method == "groebner":
        return None

    if orbit_id is None:
        if method == "fastpath":
            raise NotSupportedError(
                "fastpath requires orbit_id.",
                hint="Pass orbit_id='f1'..'f17' (with _0 for the real orbits when applicable).",
                context={"operation": operation, "method": "fastpath"},
            )
        return None

    if discriminant_table:
        generators = _fastpath_discriminant_generators_QQ(orbit_id, field=field)
    else:
        generators = _fastpath_generators_QQ(orbit_id)
    if generators is None:
        if method == "fastpath":
            raise NotSupportedError.unknown_orbit_id(
                orbit_id, operation=operation, field=field.value
            )
        return None

    if _is_normal_form(f, orbit_id, cfg=cfg):
        return generators
    if method == "fastpath":
        raise NotSupportedError(
            "fastpath applies only to the normal form of the orbit; the given map is "
            "a different representative.",
            hint='Use method="groebner" (or "auto") for arbitrary maps.',
            context={"operation": operation, "method": "fastpath", "orbit_id": orbit_id},
        )
    return None


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def critical_values_for_orbit(
    orbit_id: str,
    *,
    mode: Mode | str = Mode.EXACT,
    field: Field | str = Field.REAL,
    cfg: DiscriminantConfig | None = None,
) -> DiscriminantResult:
    """Critical values ``CV(f)`` of the normal form with identifier ``orbit_id``.

    The generators come from a stored table (checked against Groebner
    elimination in the test suite).  Only ``Mode.EXACT`` is supported.
    """
    mode, field = as_mode(mode), as_field(field)
    _require_exact_mode(mode=mode, operation="critical_values_for_orbit")
    orbit_id = normalize_orbit_id(orbit_id, operation="critical_values_for_orbit")

    cfg = cfg or DiscriminantConfig()
    require_sympy()

    generators = _fastpath_generators_QQ(orbit_id)
    if generators is None:  # pragma: no cover - every identifier has an entry
        raise NotSupportedError.unknown_orbit_id(
            orbit_id,
            operation="critical_values_for_orbit",
            field=field.value,
        )

    return _build_result_from_generators(
        generators=generators,
        mode=mode,
        field=field,
        method="fastpath",
        fastpath_used=True,
        orbit_id=orbit_id,
        cfg=cfg,
    )


def critical_values(
    f: QuadraticMap[Any],
    *,
    mode: Mode | str = Mode.EXACT,
    field: Field | str = Field.REAL,
    orbit_id: str | None = None,
    cfg: DiscriminantConfig | None = None,
) -> DiscriminantResult:
    """
    Critical values ``CV(f)``: the Zariski closure of ``f(C(f))``.

    Parameters
    ----------
    f:
        The map (rational coefficients; see ``cfg.exact_max_denominator``).
    mode:
        Must be ``Mode.EXACT``.
    field:
        Recorded in the result; the generators do not depend on it.
    orbit_id:
        Optional orbit identifier of ``f``; recorded in the result and used by
        the methods ``"fastpath"`` and ``"auto"`` (see
        :class:`DiscriminantConfig`).
    cfg:
        Optional :class:`DiscriminantConfig`.
    """
    f = require_map(f, operation="critical_values")
    mode, field = as_mode(mode), as_field(field)
    _require_exact_mode(mode=mode, operation="critical_values")
    if orbit_id is not None:
        orbit_id = normalize_orbit_id(orbit_id, operation="critical_values")

    cfg = cfg or DiscriminantConfig()
    method = _normalize_method(cfg.method)
    require_sympy()

    generators = _table_generators_for_map(
        f,
        orbit_id=orbit_id,
        method=method,
        field=field,
        cfg=cfg,
        discriminant_table=False,
        operation="critical_values",
    )
    if generators is not None:
        return _build_result_from_generators(
            generators=generators,
            mode=mode,
            field=field,
            method="fastpath",
            fastpath_used=True,
            orbit_id=orbit_id,
            cfg=cfg,
        )

    try:
        generators = _eliminate_uv_groebner(f, cfg=cfg)
    except (
        DiscriminantComputationError,
        ExactConversionError,
        MissingOptionalDependencyError,
        NotSupportedError,
    ):
        raise
    except Exception as ex:
        raise DiscriminantComputationError(
            "Groebner elimination failed while computing critical values.",
            hint="If this happens for small rational inputs, please report a bug.",
            context={"operation": "critical_values", "method": method, "orbit_id": orbit_id},
        ) from ex
    return _build_result_from_generators(
        generators=generators,
        mode=mode,
        field=field,
        method="groebner",
        fastpath_used=False,
        orbit_id=orbit_id,
        cfg=cfg,
    )


def discriminant_for_orbit(
    orbit_id: str,
    *,
    mode: Mode | str = Mode.EXACT,
    field: Field | str = Field.REAL,
    cfg: DiscriminantConfig | None = None,
) -> DiscriminantResult:
    """Discriminant of the normal form with identifier ``orbit_id``.

    ``field=Field.REAL``: the real convention ``Delta_R(f) = CV(f)``.
    ``field=Field.COMPLEX``: ``Delta(f) = CV(f) union N(f)``; it differs from
    ``CV(f)`` for the orbits ``f5``, ``f6`` and ``f8``, which are not proper.

    The generators come from a stored table.  Only ``Mode.EXACT`` is supported.
    """
    mode, field = as_mode(mode), as_field(field)
    _require_exact_mode(mode=mode, operation="discriminant_for_orbit")
    orbit_id = normalize_orbit_id(orbit_id, operation="discriminant_for_orbit")

    cfg = cfg or DiscriminantConfig()
    require_sympy()

    generators = _fastpath_discriminant_generators_QQ(orbit_id, field=field)
    if generators is None:  # pragma: no cover - every identifier has an entry
        raise NotSupportedError.unknown_orbit_id(
            orbit_id,
            operation="discriminant_for_orbit",
            field=field.value,
        )

    return _build_result_from_generators(
        generators=generators,
        mode=mode,
        field=field,
        method="fastpath",
        fastpath_used=True,
        orbit_id=orbit_id,
        cfg=cfg,
    )


def discriminant(
    f: QuadraticMap[Any],
    *,
    mode: Mode | str = Mode.EXACT,
    field: Field | str = Field.REAL,
    orbit_id: str | None = None,
    cfg: DiscriminantConfig | None = None,
) -> DiscriminantResult:
    """
    Discriminant of ``f`` in the target plane.

    ``field=Field.REAL``: by convention ``Delta_R(f) = CV(f)``, so the result
    equals :func:`critical_values`.

    ``field=Field.COMPLEX``: ``Delta(f) = CV(f) union N(f)``, where ``N(f)`` is
    the set of points at which ``f`` is not proper.

    Parameters are as for :func:`critical_values`.
    """
    f = require_map(f, operation="discriminant")
    mode, field = as_mode(mode), as_field(field)
    _require_exact_mode(mode=mode, operation="discriminant")
    if orbit_id is not None:
        orbit_id = normalize_orbit_id(orbit_id, operation="discriminant")

    cfg = cfg or DiscriminantConfig()

    if field is Field.REAL:
        return critical_values(
            f,
            mode=mode,
            field=field,
            orbit_id=orbit_id,
            cfg=cfg,
        )

    method = _normalize_method(cfg.method)
    require_sympy()

    generators = _table_generators_for_map(
        f,
        orbit_id=orbit_id,
        method=method,
        field=field,
        cfg=cfg,
        discriminant_table=True,
        operation="discriminant",
    )
    if generators is not None:
        return _build_result_from_generators(
            generators=generators,
            mode=mode,
            field=field,
            method="fastpath",
            fastpath_used=True,
            orbit_id=orbit_id,
            cfg=cfg,
        )

    try:
        gens_cv = _eliminate_uv_groebner(f, cfg=cfg)
        gens_np = _nonproper_values_uv_groebner(f, cfg=cfg)
        generators = _ideal_intersection_uv_groebner(gens_cv, gens_np)
    except (
        DiscriminantComputationError,
        ExactConversionError,
        MissingOptionalDependencyError,
        NotSupportedError,
    ):
        raise
    except Exception as ex:
        raise DiscriminantComputationError(
            "Groebner elimination failed while computing the discriminant.",
            hint="If this happens for small rational inputs, please report a bug.",
            context={"operation": "discriminant", "method": method, "orbit_id": orbit_id},
        ) from ex

    return _build_result_from_generators(
        generators=generators,
        mode=mode,
        field=field,
        method="groebner",
        fastpath_used=False,
        orbit_id=orbit_id,
        cfg=cfg,
    )


# -----------------------------------------------------------------------------
# Groebner elimination
# -----------------------------------------------------------------------------


def _eliminate_uv_groebner(
    f: QuadraticMap[Any],
    *,
    cfg: DiscriminantConfig,
) -> tuple[SymPoly, ...]:
    """
    Eliminate x, y from ``{u - g, v - h, J}`` in Q[x, y, u, v].

    Returns a Groebner basis of the elimination ideal in Q[u, v].
    """
    sp = require_sympy()
    fq = require_QQ_map(f, max_denominator=cfg.exact_max_denominator)

    x, y, u, v = sp.symbols("x y u v")

    g = _poly_xy_from_coeffs(sp, fq.g, x, y)
    h = _poly_xy_from_coeffs(sp, fq.h, x, y)

    J = sp.diff(g, x) * sp.diff(h, y) - sp.diff(g, y) * sp.diff(h, x)
    J = sp.expand(J)

    if J.free_symbols.isdisjoint({x, y}):
        if sp.simplify(J) != 0:
            # No critical points.
            return (sp.Poly(1, u, v, domain=sp.QQ),)
        # J = 0: every point is critical; the result is the closure of the image of f.
        polys = [u - g, v - h]
    else:
        polys = [u - g, v - h, J]

    # Lexicographic order with x > y > u > v: the basis elements free of x, y
    # generate the elimination ideal.
    G = sp.groebner(polys, x, y, u, v, order="lex", domain=sp.QQ)

    cand_uv: list[SymPoly] = []
    for p in G.polys:
        expr = p.as_expr()
        if expr.free_symbols.isdisjoint({x, y}):
            cand_uv.append(sp.Poly(expr, u, v, domain=sp.QQ))

    if not cand_uv:
        return ()

    Guv = sp.groebner([p.as_expr() for p in cand_uv], u, v, order="lex", domain=sp.QQ)
    return _sorted_groebner_generators_QQ_uv(sp, tuple(Guv.polys))


def _nonproper_values_uv_groebner(
    f: QuadraticMap[Any],
    *,
    cfg: DiscriminantConfig,
) -> tuple[SymPoly, ...]:
    """Ideal in Q[u, v] of the set ``N(f)`` of points at which ``f`` is not proper.

    ``N(f)`` consists of the limits of ``f(x_k, y_k)`` along sequences with
    ``|(x_k, y_k)|`` tending to infinity.  The projective closure of the graph of
    ``f`` is obtained by saturating the homogenised equations with respect to
    ``Z``; its intersection with ``Z = 0`` (with ``(X, Y) != (0, 0)``) is projected
    to the ``(u, v)``-plane.
    """
    sp = require_sympy()
    fq = require_QQ_map(f, max_denominator=cfg.exact_max_denominator)

    X, Y, Z = sp.symbols("X Y Z")
    u, v = sp.symbols("u v")

    # t: saturation by Z through 1 - t*Z;  s, r: (X, Y) != (0, 0) through 1 - s*X - r*Y.
    t, s, r = sp.symbols("t s r")

    def _homogenize_deg2(coeffs: Any, target: Any) -> Any:
        return (
            coeffs.a * X**2
            + coeffs.b * X * Y
            + coeffs.c * Y**2
            + coeffs.d * X * Z
            + coeffs.e * Y * Z
            + (coeffs.f - target) * Z**2
        )

    G = _homogenize_deg2(fq.g, u)
    H = _homogenize_deg2(fq.h, v)

    Gsat = sp.groebner([G, H, 1 - t * Z], t, X, Y, Z, u, v, order="lex", domain=sp.QQ)
    sat_polys = [p.as_expr() for p in Gsat.polys if p.as_expr().free_symbols.isdisjoint({t})]

    Ginf = sp.groebner(
        [*sat_polys, Z, 1 - s * X - r * Y],
        s,
        r,
        X,
        Y,
        Z,
        u,
        v,
        order="lex",
        domain=sp.QQ,
    )
    uv_exprs = [
        p.as_expr() for p in Ginf.polys if p.as_expr().free_symbols.isdisjoint({s, r, X, Y, Z})
    ]

    if not uv_exprs:
        return ()

    Guv = sp.groebner(uv_exprs, u, v, order="lex", domain=sp.QQ)
    return _sorted_groebner_generators_QQ_uv(sp, tuple(Guv.polys))


def _poly_xy_from_coeffs(sp: Any, coeffs: Any, x: Any, y: Any) -> Any:
    """The polynomial ``a x^2 + b x y + c y^2 + d x + e y + f``."""
    a, b, c, d, e, f0 = (coeffs.a, coeffs.b, coeffs.c, coeffs.d, coeffs.e, coeffs.f)
    return sp.expand(a * x * x + b * x * y + c * y * y + d * x + e * y + f0)


def _normalize_poly_QQ(sp: Any, p: SymPoly) -> SymPoly:
    """Primitive integer polynomial with positive leading coefficient."""
    if sp.simplify(p.as_expr()) == 0:
        return p
    _, prim = p.primitive()
    if prim.LC() < 0:
        prim = -prim
    return prim


def _poly_uv_canonical(sp: Any, poly_like: Any) -> SymPoly:
    """``Poly`` over Q in the symbols ``u``, ``v`` (symbols are matched by name)."""
    u, v = sp.symbols("u v")

    expr = poly_like.as_expr() if hasattr(poly_like, "as_expr") else sp.sympify(poly_like)

    repl: dict[Any, Any] = {}
    for sym in getattr(expr, "free_symbols", ()):
        name = getattr(sym, "name", None)
        if name == "u":
            repl[sym] = u
        elif name == "v":
            repl[sym] = v
    if repl:
        expr = expr.subs(repl)

    return sp.Poly(sp.expand(expr), u, v, domain=sp.QQ)


def _poly_terms_signature_QQ_uv(p: SymPoly) -> tuple[tuple[tuple[int, int], int, int], ...]:
    """Terms ``((deg_u, deg_v), numerator, denominator)`` in decreasing lex order."""
    items = sorted(p.as_dict().items(), key=lambda item: (-int(item[0][0]), -int(item[0][1])))
    out: list[tuple[tuple[int, int], int, int]] = []
    for (eu, ev), coeff in items:
        num = int(coeff.p) if hasattr(coeff, "p") else int(coeff)
        den = int(coeff.q) if hasattr(coeff, "q") else 1
        out.append(((int(eu), int(ev)), num, den))
    return tuple(out)


def _sorted_groebner_generators_QQ_uv(
    sp: Any,
    generators: tuple[SymPoly, ...],
) -> tuple[SymPoly, ...]:
    """
    Normalise and sort a Groebner basis in Q[u, v].

    The reduced Groebner basis of an ideal is unique as a set, but SymPy does not
    promise an order of its elements.  Each generator is made primitive with
    positive leading coefficient, and the list is sorted by decreasing leading
    monomial (lex, u > v) and then by its terms, so that the output is the same
    for every SymPy version.
    """
    if not generators:
        return ()

    u, v = sp.symbols("u v")

    canon: list[SymPoly] = []
    for p in generators:
        puv = _normalize_poly_QQ(sp, _poly_uv_canonical(sp, p))
        if sp.simplify(puv.as_expr()) != 0:
            canon.append(puv)

    if not canon:
        return ()

    # A nonzero constant generates the unit ideal (empty set).
    for p in canon:
        if p.total_degree() == 0:
            return (sp.Poly(1, u, v, domain=sp.QQ),)

    def _key(p: SymPoly) -> tuple[tuple[int, int], tuple[tuple[tuple[int, int], int, int], ...]]:
        lm = p.LM(order="lex").exponents
        return ((-int(lm[0]), -int(lm[1])), _poly_terms_signature_QQ_uv(p))

    canon.sort(key=_key)
    return tuple(canon)


def _ideal_intersection_uv_groebner(
    gens_a: tuple[SymPoly, ...],
    gens_b: tuple[SymPoly, ...],
) -> tuple[SymPoly, ...]:
    """Intersection of two ideals of Q[u, v] (the union of their zero sets).

    Uses the standard construction ``(t*I + (1 - t)*J) intersected with Q[u, v]``.
    """
    sp = require_sympy()
    u, v, t = sp.symbols("u v t")

    # The zero ideal (no generators) is the whole plane.
    if len(gens_a) == 0 or len(gens_b) == 0:
        return ()

    if any(p.total_degree() == 0 and p.LC() != 0 for p in gens_a):
        return gens_b
    if any(p.total_degree() == 0 and p.LC() != 0 for p in gens_b):
        return gens_a

    polys = [t * p.as_expr() for p in gens_a] + [(1 - t) * p.as_expr() for p in gens_b]
    G = sp.groebner(polys, t, u, v, order="lex", domain=sp.QQ)

    uv_exprs = [p.as_expr() for p in G.polys if p.as_expr().free_symbols.isdisjoint({t})]
    if not uv_exprs:
        return ()

    Guv = sp.groebner(uv_exprs, u, v, order="lex", domain=sp.QQ)
    return _sorted_groebner_generators_QQ_uv(sp, tuple(Guv.polys))


# -----------------------------------------------------------------------------
# Table for the normal forms
# -----------------------------------------------------------------------------


@cache
def _fastpath_generators_QQ(orbit_id: str) -> tuple[SymPoly, ...] | None:
    """
    Critical values of the normal forms, in the coordinates ``u = g``, ``v = h``.

    ``(1,)`` is the empty set; several generators describe a set that is not a
    single curve (for example a line together with a point, or a point with its
    scheme structure).  For the orbits with ``J = 0`` the entry is the closure
    of the image of the map.  The table is compared with Groebner elimination
    for every normal form in the test suite.
    """
    sp = require_sympy()
    orbit_id = orbit_id.strip().lower()
    u, v = sp.symbols("u v")

    def P(expr: Any) -> SymPoly:
        return _normalize_poly_QQ(sp, sp.Poly(sp.expand(expr), u, v, domain=sp.QQ))

    table: dict[str, tuple[SymPoly, ...]] = {
        # Quartic with three cusps.
        "f1": (P(256 * u**3 - 256 * u**2 * v**2 - 288 * u * v + 256 * v**3 + 27),),
        "f1_0": (
            P(256 * (u**2 + v**2) ** 2 + 512 * (3 * u * v**2 - u**3) + 288 * (u**2 + v**2) - 27),
        ),
        # Cuspidal cubic.
        "f2": (P(4 * u**3 - 27 * v**2),),
        # Line and parabola.
        "f3": (P(v * (v - u**2)),),
        # Two lines; over R the conjugate pair of lines u = +-2iv through the origin.
        "f4": (P(u * v),),
        "f4_0": (P(u**2 + 4 * v**2),),
        # The line 4u + 1 = 0 together with the origin.
        "f5": (P(u * (4 * u + 1)), P(v * (4 * u + 1))),
        # The origin (image of the double critical line).
        "f6": (P(u), P(v**2)),
        # Parabolas.
        "f7": (P(v**2 - 4 * u),),
        "f7_0": (P(v**2 - u),),
        # The origin.
        "f8": (P(u), P(v)),
        # The line u = 0.
        "f9": (P(u),),
        # No critical points.
        "f10": (P(1),),
        "f12": (P(1),),
        # J = 0: closure of the image.
        "f11": (P(v**2 - u),),
        "f13": (P(v),),
        "f13_0": (P(v),),
        "f14": (P(v),),
        "f15": (P(v),),
        "f16": (P(v),),
        "f17": (P(u), P(v)),
    }

    raw = table.get(orbit_id)
    if raw is None:
        return None

    Guv = sp.groebner([p.as_expr() for p in raw], u, v, order="lex", domain=sp.QQ)
    return _sorted_groebner_generators_QQ_uv(sp, tuple(Guv.polys))


@cache
def _fastpath_discriminant_generators_QQ(
    orbit_id: str,
    *,
    field: Field,
) -> tuple[SymPoly, ...] | None:
    """Discriminant of the normal forms.

    Over R this is the table of critical values.  Over C it differs from it only
    for the orbits ``f5``, ``f6``, ``f8`` (maps that are not proper).
    """
    sp = require_sympy()
    u, v = sp.symbols("u v")
    orbit_id = orbit_id.strip().lower()

    if field is Field.REAL:
        return _fastpath_generators_QQ(orbit_id)

    # The identifiers with suffix _0 exist only over R.
    if orbit_id.endswith("_0"):
        return None

    if orbit_id == "f5":
        # The lines u = 0 and 4u + 1 = 0.
        return (_normalize_poly_QQ(sp, sp.Poly(u * (4 * u + 1), u, v, domain=sp.QQ)),)

    if orbit_id in {"f6", "f8"}:
        # The line u = 0.
        return (_normalize_poly_QQ(sp, sp.Poly(u, u, v, domain=sp.QQ)),)

    return _fastpath_generators_QQ(orbit_id)


# -----------------------------------------------------------------------------
# Result construction: kind, curve, factorization, singular and isolated points
# -----------------------------------------------------------------------------


def _build_result_from_generators(
    *,
    generators: tuple[SymPoly, ...],
    mode: Mode,
    field: Field,
    method: str,
    fastpath_used: bool,
    orbit_id: str | None,
    cfg: DiscriminantConfig,
) -> DiscriminantResult:
    sp = require_sympy()
    u, v = sp.symbols("u v")

    generators = _sorted_groebner_generators_QQ_uv(sp, generators)

    if len(generators) == 0:
        return DiscriminantResult(
            mode=mode,
            field=field,
            kind=DiscriminantKind.PLANE,
            generators=(),
            principal_curve=None,
            degree=None,
            factorization_QQ=None,
            factorization_QQi=None,
            singularities=(),
            isolated_points=(),
            method=method,
            fastpath_used=fastpath_used,
            orbit_id=orbit_id,
            notes="Zero ideal: no polynomial condition in (u, v).",
        )

    if len(generators) == 1 and generators[0].total_degree() == 0:
        return DiscriminantResult(
            mode=mode,
            field=field,
            kind=DiscriminantKind.EMPTY,
            generators=generators,
            principal_curve=None,
            degree=None,
            factorization_QQ=None,
            factorization_QQi=None,
            singularities=(),
            isolated_points=(),
            method=method,
            fastpath_used=fastpath_used,
            orbit_id=orbit_id,
            notes="Unit ideal: the set is empty.",
        )

    Guv = sp.groebner([p.as_expr() for p in generators], u, v, order="lex", domain=sp.QQ)
    zero_dim = bool(Guv.is_zero_dimensional)
    kind = DiscriminantKind.FINITE if zero_dim else DiscriminantKind.CURVE

    # One-dimensional part: the single generator, or the gcd of several generators.
    principal: SymPoly | None = None
    if not zero_dim:
        if len(generators) == 1:
            principal = generators[0]
        else:
            g = generators[0]
            for p in generators[1:]:
                g = g.gcd(p)
            if g.total_degree() > 0:
                principal = _normalize_poly_QQ(sp, sp.Poly(g.as_expr(), u, v, domain=sp.QQ))

    degree: int | None = (
        int(principal.total_degree()) if principal is not None else (0 if zero_dim else None)
    )

    fac_QQ: tuple[SymExpr, tuple[tuple[SymExpr, int], ...]] | None = None
    fac_QQi: tuple[SymExpr, tuple[tuple[SymExpr, int], ...]] | None = None
    if principal is not None:
        expr = principal.as_expr()
        coeff, facs = sp.factor_list(expr, gens=(u, v), domain=sp.QQ)
        fac_QQ = (coeff, tuple((fac, int(e)) for (fac, e) in facs))
        if cfg.factor_over_complex:
            coeff2, facs2 = sp.factor_list(expr, u, v, extension=[sp.I])
            fac_QQi = (coeff2, tuple((fac, int(e)) for (fac, e) in facs2))

    singularities: tuple[tuple[SymExpr, SymExpr], ...] = ()
    isolated_points: tuple[tuple[SymExpr, SymExpr], ...] = ()
    if cfg.compute_singularities:
        if principal is not None and degree is not None and degree <= cfg.max_degree_singularities:
            singularities = _singularities_of_curve(principal)
        isolated_points = _isolated_points(generators, principal, zero_dim=zero_dim)

    return DiscriminantResult(
        mode=mode,
        field=field,
        kind=kind,
        generators=generators,
        principal_curve=principal,
        degree=degree,
        factorization_QQ=fac_QQ,
        factorization_QQi=fac_QQi,
        singularities=singularities,
        isolated_points=isolated_points,
        method=method,
        fastpath_used=fastpath_used,
        orbit_id=orbit_id,
        invariants={"is_zero_dimensional": zero_dim},
    )


def _solve_zero_dimensional(exprs: list[SymExpr]) -> tuple[tuple[SymExpr, SymExpr], ...]:
    """
    All complex solutions of a polynomial system in ``(u, v)`` with finitely
    many solutions, in closed form and in a deterministic order.

    Returns ``()`` when the system has no solution or infinitely many.
    """
    sp = require_sympy()
    u, v = sp.symbols("u v")

    G = sp.groebner(exprs, u, v, order="lex", domain=sp.QQ)
    if any(p.total_degree() == 0 for p in G.polys):
        return ()
    if not G.is_zero_dimensional:
        return ()

    try:
        sols = sp.solve_poly_system(list(G.exprs), u, v)
    except NotImplementedError as ex:
        raise DiscriminantComputationError(
            "The points could not be expressed in closed form.",
            hint="Pass DiscriminantConfig(compute_singularities=False) to skip this step.",
            context={"operation": "singular/isolated points"},
        ) from ex

    points: list[tuple[SymExpr, SymExpr]] = []
    for sol in sols or []:
        pt = (sp.radsimp(sp.expand(sol[0])), sp.radsimp(sp.expand(sol[1])))
        if pt not in points:
            points.append(pt)
    points.sort(key=lambda pt: (sp.default_sort_key(pt[0]), sp.default_sort_key(pt[1])))
    return tuple(points)


def _singularities_of_curve(p: SymPoly) -> tuple[tuple[SymExpr, SymExpr], ...]:
    """Points where ``p`` and both partial derivatives vanish (finitely many)."""
    sp = require_sympy()
    u, v = sp.symbols("u v")
    expr = sp.expand(_poly_uv_canonical(sp, p).as_expr())
    return _solve_zero_dimensional([expr, sp.diff(expr, u), sp.diff(expr, v)])


def _isolated_points(
    generators: tuple[SymPoly, ...],
    principal: SymPoly | None,
    *,
    zero_dim: bool,
) -> tuple[tuple[SymExpr, SymExpr], ...]:
    """
    Points of the zero set that do not lie on its one-dimensional part.

    For a finite set these are all its points.  For an ideal ``c * K`` with a
    common factor ``c`` (the curve) they are the points of ``V(K)`` off the curve.
    A single generator defines a curve and has no isolated points.
    """
    sp = require_sympy()
    u, v = sp.symbols("u v")

    if zero_dim:
        return _solve_zero_dimensional([p.as_expr() for p in generators])
    if principal is None or len(generators) < 2:
        return ()

    quotients = [sp.quo(p, principal).as_expr() for p in generators]
    curve = principal.as_expr()
    return tuple(
        pt
        for pt in _solve_zero_dimensional(quotients)
        if sp.simplify(curve.subs({u: pt[0], v: pt[1]})) != 0
    )


__all__ = [
    "DiscriminantConfig",
    "DiscriminantKind",
    "DiscriminantResult",
    "critical_values",
    "critical_values_for_orbit",
    "discriminant",
    "discriminant_for_orbit",
]
