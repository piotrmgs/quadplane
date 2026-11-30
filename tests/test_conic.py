"""Classification of conics in EXACT and FLOAT mode."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from quadplane import (
    Coeffs,
    Conic,
    ConicAnalysis,
    ConicFloatConfig,
    ConicKind,
    Field,
    InvalidMapError,
    Mode,
)

K = ConicKind

# (A, B, C, D, E, F) -> (kind over R, kind over C)
EXAMPLES: dict[tuple[int, ...], tuple[ConicKind, ConicKind]] = {
    (0, 0, 0, 0, 0, 0): (K.PLANE, K.PLANE),
    (0, 0, 0, 0, 0, 5): (K.EMPTY, K.EMPTY),
    (0, 0, 0, 1, 2, -3): (K.LINE, K.LINE),
    (1, 0, 1, 0, 0, -1): (K.ELLIPSE, K.ELLIPSE),  # x^2 + y^2 = 1
    (1, 0, 1, 0, 0, 1): (K.EMPTY, K.ELLIPSE),  # x^2 + y^2 = -1
    (-1, 0, -4, 2, 0, 3): (K.ELLIPSE, K.ELLIPSE),  # negative definite quadratic part
    (1, 0, 1, 0, 0, 0): (K.POINT, K.INTERSECTING_LINES),  # x^2 + y^2 = 0
    (1, 0, -1, 0, 0, -1): (K.HYPERBOLA, K.HYPERBOLA),
    (0, 4, 0, 0, 0, -1): (K.HYPERBOLA, K.HYPERBOLA),  # 4xy = 1
    (0, 1, 0, 0, 0, 0): (K.INTERSECTING_LINES, K.INTERSECTING_LINES),  # xy = 0
    (1, 0, 0, 0, -1, 0): (K.PARABOLA, K.PARABOLA),  # y = x^2
    (0, 0, 1, 0, 0, -1): (K.PARALLEL_LINES, K.PARALLEL_LINES),  # y = +-1
    (1, 0, 0, 0, 0, -2): (K.PARALLEL_LINES, K.PARALLEL_LINES),  # x = +-sqrt(2)
    (1, 0, 0, 0, 0, 2): (K.EMPTY, K.PARALLEL_LINES),  # x^2 = -2
    (0, 0, 1, 0, -2, 1): (K.DOUBLE_LINE, K.DOUBLE_LINE),  # (y - 1)^2 = 0
    (1, 2, 1, 2, 2, 1): (K.DOUBLE_LINE, K.DOUBLE_LINE),  # (x + y + 1)^2 = 0
}


def _conic(*coeffs: object) -> Conic[object]:
    return Conic(Coeffs(*coeffs))


# ----------------------------- basic object -----------------------------


def test_conic_accessors() -> None:
    c = _conic(1, 2, 3, 4, 5, 6)
    assert (c.A, c.B, c.C, c.D, c.E, c.F) == (1, 2, 3, 4, 5, 6)
    assert c.as_coeffs() == Coeffs(1, 2, 3, 4, 5, 6)
    assert c.evaluate(2, -1) == 4 - 4 + 3 + 8 - 5 + 6
    assert c.discriminant() == 4 - 12
    assert c.phi1() == ((2, 2), (2, 6))
    assert c.phi2() == ((2, 2, 4), (2, 6, 5), (4, 5, 12))
    assert c.quad_matrix2(mode=Mode.FLOAT) == ((1.0, 1.0), (1.0, 3.0))
    assert c.augmented_matrix3(mode=Mode.FLOAT) == (
        (1.0, 1.0, 2.0),
        (1.0, 3.0, 2.5),
        (2.0, 2.5, 6.0),
    )


# ----------------------------- FLOAT mode -----------------------------


@pytest.mark.parametrize("coeffs", list(EXAMPLES))
def test_float_kinds(coeffs: tuple[int, ...]) -> None:
    real, cplx = EXAMPLES[coeffs]
    conic = _conic(*(float(c) for c in coeffs))
    a = conic.analyze(mode=Mode.FLOAT, field=Field.REAL)
    assert isinstance(a, ConicAnalysis)
    assert (a.kind, a.exact_kind, a.confidence) == (real, real, "certified")
    assert a.mode is Mode.FLOAT and a.field is Field.REAL
    assert a.invariants["candidates"] == (real.value,)
    b = conic.analyze(mode=Mode.FLOAT, field=Field.COMPLEX)
    assert (b.kind, b.exact_kind, b.confidence) == (cplx, cplx, "certified")


def test_float_invariants_and_line_factor() -> None:
    a = _conic(1.0, 0.0, 1.0, 0.0, 0.0, -1.0).analyze(mode=Mode.FLOAT)
    inv = a.invariants
    assert inv["disc"] == -4.0 and inv["det_Phi1"] == 4.0 and inv["det_Phi2"] == -8.0
    assert (inv["rank_Phi1"], inv["rank_Phi2"]) == (2, 3)
    assert inv["tol"] == 1e-10 and inv["uncertainty_band"] == 5.0
    assert [t["name"] for t in inv["tests"]] == [
        "jac_quadratic",
        "det_phi1",
        "det_phi2",
        "jac_trace",
    ]
    assert a.factors is None

    line = _conic(0.0, 0.0, 0.0, 1.0, 2.0, -3.0).analyze(mode=Mode.FLOAT)
    assert line.factors is not None and line.factors[0].as_tuple() == (1.0, 2.0, -3.0)
    assert line.factors[0].evaluate(1.0, 1.0) == 0.0


def test_float_result_does_not_depend_on_the_scale() -> None:
    rng = random.Random(31)
    for _ in range(100):
        coeffs = [rng.randint(-8, 8) / 4.0 for _ in range(6)]
        if rng.random() < 0.3:
            coeffs[rng.randrange(6)] += 10.0 ** -rng.randint(8, 13)
        ref = _conic(*coeffs).analyze(mode=Mode.FLOAT)
        for k in (-900, -40, 33, 700):
            scaled = _conic(*(c * 2.0**k for c in coeffs)).analyze(mode=Mode.FLOAT)
            assert (scaled.kind, scaled.exact_kind, scaled.confidence) == (
                ref.kind,
                ref.exact_kind,
                ref.confidence,
            )
            assert scaled.invariants["tests"] == ref.invariants["tests"]


def test_float_near_degenerate_conics() -> None:
    # xy = eps: a hyperbola for eps != 0, two lines for eps = 0.
    levels = []
    for j in range(2, 17):
        a = _conic(0.0, 1.0, 0.0, 0.0, 0.0, -(10.0**-j)).analyze(mode=Mode.FLOAT)
        assert a.exact_kind is K.HYPERBOLA
        if a.confidence == "certified":
            assert a.kind is K.HYPERBOLA
        elif a.confidence == "numerical":
            assert a.kind is K.INTERSECTING_LINES
        else:
            assert set(a.invariants["candidates"]) == {"hyperbola", "intersecting_lines"}
            assert a.invariants["borderline_tests"] == ("det_phi2",)
        levels.append(a.confidence)
    assert levels[0] == "certified" and levels[-1] == "numerical" and "uncertain" in levels
    order = {"certified": 0, "uncertain": 1, "numerical": 2}
    assert [order[c] for c in levels] == sorted(order[c] for c in levels)

    # x^2 + eps*y^2 = y: ellipse (eps > 0), parabola (eps = 0), hyperbola (eps < 0).
    cfg = ConicFloatConfig(tol=1e-6)
    tiny = _conic(1.0, 0.0, 1e-12, 0.0, -1.0, 0.0).analyze(mode=Mode.FLOAT, float_cfg=cfg)
    assert (tiny.kind, tiny.exact_kind, tiny.confidence) == (K.PARABOLA, K.ELLIPSE, "numerical")
    border = _conic(1.0, 0.0, 1e-6, 0.0, -1.0, 0.0).analyze(mode=Mode.FLOAT, float_cfg=cfg)
    assert border.confidence == "uncertain"
    assert {"ellipse", "parabola", "hyperbola"} <= set(border.invariants["candidates"])


def test_float_zero_tolerance_is_exact() -> None:
    cfg = ConicFloatConfig(tol=0.0)
    a = _conic(0.0, 1.0, 0.0, 0.0, 0.0, -1e-300).analyze(mode=Mode.FLOAT, float_cfg=cfg)
    assert (a.kind, a.confidence) == (K.HYPERBOLA, "certified")


def test_float_rejects_non_finite_coefficients() -> None:
    with pytest.raises(InvalidMapError):
        _conic(float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0).analyze(mode=Mode.FLOAT)
    with pytest.raises(InvalidMapError):
        _conic("x", 0.0, 0.0, 0.0, 0.0, 0.0).analyze(mode=Mode.FLOAT)


# ----------------------------- EXACT mode -----------------------------


@pytest.mark.parametrize("coeffs", list(EXAMPLES))
def test_exact_kinds(coeffs: tuple[int, ...]) -> None:
    pytest.importorskip("sympy")
    real, cplx = EXAMPLES[coeffs]
    a = _conic(*coeffs).analyze(mode=Mode.EXACT, field=Field.REAL)
    assert (a.kind, a.exact_kind, a.confidence, a.mode) == (real, real, "exact", Mode.EXACT)
    for key in ("disc", "rank_Phi1", "rank_Phi2", "det_Phi1", "det_Phi2"):
        assert key in a.invariants
    b = _conic(*coeffs).analyze(mode=Mode.EXACT, field=Field.COMPLEX)
    assert b.kind is cplx


def test_exact_and_float_agree_on_random_rational_conics() -> None:
    pytest.importorskip("sympy")
    rng = random.Random(32)
    zero = ConicFloatConfig(tol=0.0)
    kinds = set()
    for _ in range(250):
        if rng.random() < 0.5:
            # degenerate conic: product of two affine forms (possibly equal or parallel)
            l1 = [rng.randint(-3, 3) for _ in range(3)]
            l2 = l1 if rng.random() < 0.2 else [rng.randint(-3, 3) for _ in range(3)]
            if rng.random() < 0.2:
                l2 = [l1[0], l1[1], rng.randint(-3, 3)]
            coeffs = [
                l1[0] * l2[0],
                l1[0] * l2[1] + l1[1] * l2[0],
                l1[1] * l2[1],
                l1[0] * l2[2] + l1[2] * l2[0],
                l1[1] * l2[2] + l1[2] * l2[1],
                l1[2] * l2[2],
            ]
        else:
            coeffs = [rng.randint(-4, 4) for _ in range(6)]
        for field in (Field.REAL, Field.COMPLEX):
            exact = _conic(*coeffs).analyze(mode=Mode.EXACT, field=field, with_factors=False)
            flt = _conic(*(float(c) for c in coeffs)).analyze(
                mode=Mode.FLOAT, field=field, float_cfg=zero
            )
            assert flt.kind is exact.kind, (coeffs, field)
            assert flt.invariants["rank_Phi1"] == exact.invariants["rank_Phi1"]
            assert flt.invariants["rank_Phi2"] == exact.invariants["rank_Phi2"]
            kinds.add(exact.kind)
    assert kinds >= {
        K.ELLIPSE,
        K.HYPERBOLA,
        K.PARABOLA,
        K.INTERSECTING_LINES,
        K.PARALLEL_LINES,
        K.DOUBLE_LINE,
        K.LINE,
        K.EMPTY,
    }


def test_exact_line_factors() -> None:
    sp = pytest.importorskip("sympy")
    x, y = sp.symbols("x y")

    def check(coeffs: tuple[int, ...], kind: ConicKind, n_factors: int) -> None:
        a = _conic(*coeffs).analyze(mode=Mode.EXACT, field=Field.REAL, with_factors=True)
        assert a.kind is kind
        assert a.factors is not None and len(a.factors) == n_factors
        A, B, C, D, E, F = coeffs
        Q = sp.Poly(A * x**2 + B * x * y + C * y**2 + D * x + E * y + F, x, y, domain=sp.QQ)
        for line in a.factors:
            L = sp.Poly(line.a * x + line.b * y + line.c, x, y, domain=sp.QQ)
            assert Q.rem(L).is_zero

    check((0, 1, 0, 0, 0, 0), K.INTERSECTING_LINES, 2)
    check((0, 0, 1, 0, 0, -1), K.PARALLEL_LINES, 2)
    check((0, 0, 1, 0, -2, 1), K.DOUBLE_LINE, 1)
    check((0, 0, 0, 1, 2, -3), K.LINE, 1)

    # Lines that are not defined over Q are not returned as factors.
    a = _conic(1, 0, 0, 0, 0, -2).analyze(mode=Mode.EXACT, field=Field.REAL, with_factors=True)
    assert a.kind is K.PARALLEL_LINES and a.factors is None
    # A smooth conic has no line factors.
    a = _conic(1, 0, 1, 0, 0, -1).analyze(mode=Mode.EXACT, field=Field.REAL, with_factors=True)
    assert not a.factors
    # x^2 + y^2 = (x + iy)(x - iy) over Q(i).
    a = _conic(1, 0, 1, 0, 0, 0).analyze(mode=Mode.EXACT, field=Field.COMPLEX, with_factors=True)
    assert a.kind is K.INTERSECTING_LINES and a.factors is not None and len(a.factors) == 2


def test_exact_rational_parametrization() -> None:
    sp = pytest.importorskip("sympy")
    x, y, t = sp.symbols("x y t")

    parabola = _conic(1, 0, 0, 0, -1, 0)
    a = parabola.analyze(mode=Mode.EXACT, with_factors=False, with_parametrization=True)
    assert a.kind is K.PARABOLA and a.parametrization is not None
    px, py = a.parametrization.as_tuple()
    assert sp.simplify(px**2 - py) == 0

    # The option applies to every nondegenerate conic with a small integer point.
    for coeffs, kind, expr in (
        ((0, 1, 0, 0, 0, -1), K.HYPERBOLA, x * y - 1),
        ((1, 0, 1, 0, 0, -25), K.ELLIPSE, x**2 + y**2 - 25),
        ((1, 0, 2, -3, 1, 0), K.ELLIPSE, x**2 + 2 * y**2 - 3 * x + y),
    ):
        a = _conic(*coeffs).analyze(mode=Mode.EXACT, with_parametrization=True)
        assert a.kind is kind and a.parametrization is not None
        px, py = a.parametrization.as_tuple()
        assert sp.simplify(expr.subs({x: px, y: py})) == 0
        assert _conic(*coeffs).analyze(mode=Mode.EXACT).parametrization is None
    # No rational point (4xy = 1 has one, but none with integer coordinates), no real point,
    # or a degenerate conic: no parametrization is returned.
    for coeffs in (
        (1, 0, 1, 0, 0, -3),
        (0, 4, 0, 0, 0, -1),
        (1, 0, 1, 0, 0, 1),
        (1, 0, -1, 0, 0, 0),
    ):
        for field in (Field.REAL, Field.COMPLEX):
            a = _conic(*coeffs).analyze(mode=Mode.EXACT, field=field, with_parametrization=True)
            assert a.parametrization is None

    for coeffs, expr in (
        ((1, 0, 1, 0, 0, -1), x**2 + y**2 - 1),
        ((1, 0, -1, 0, 0, -1), x**2 - y**2 - 1),
    ):
        rp = _conic(*coeffs).parametrize_exact(point=(sp.Integer(1), sp.Integer(0)), parameter=t)
        assert rp.t == t and rp.base_point == (1, 0)
        assert sp.simplify(expr.subs({x: rp.x, y: rp.y})) == 0

    with pytest.raises(ValueError):
        _conic(1, 0, 1, 0, 0, -1).parametrize_exact(point=(sp.Integer(0), sp.Integer(0)))
    # x^2 + y^2 = 3 has no rational point.
    with pytest.raises(ValueError):
        _conic(1, 0, 1, 0, 0, -3).parametrize_exact(search_bound=3)


def test_exact_accepts_fractions() -> None:
    pytest.importorskip("sympy")
    a = _conic(Fraction(1, 2), 0, Fraction(1, 3), 0, 0, -1).analyze(mode=Mode.EXACT)
    assert a.kind is K.ELLIPSE
