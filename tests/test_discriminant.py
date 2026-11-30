"""Critical values and discriminant (Mode.EXACT)."""

from __future__ import annotations

import random
import sys
import time
from fractions import Fraction
from typing import Any

import pytest

from helpers import random_conjugate, random_invertible
from quadplane import (
    ORBIT_IDS_COMPLEX,
    ORBIT_IDS_REAL,
    Affine2,
    Coeffs,
    DiscriminantComputationError,
    DiscriminantConfig,
    DiscriminantKind,
    DiscriminantResult,
    ExactConversionError,
    Field,
    Mode,
    NotSupportedError,
    QuadraticMap,
    conjugate_map,
    critical_values,
    critical_values_for_orbit,
    discriminant,
    discriminant_for_orbit,
    orbit_representative,
)
from quadplane.cas import expr_from_map, jacobian_expr

sp = pytest.importorskip("sympy")
x, y, u, v = sp.symbols("x y u v")

NO_POINTS = DiscriminantConfig(compute_singularities=False)


def _same_ideal(gens_a: tuple[Any, ...], gens_b: tuple[Any, ...]) -> bool:
    """Equality of two ideals of Q[u, v] (mutual reduction to zero)."""
    a = [p.as_expr() for p in gens_a]
    b = [p.as_expr() for p in gens_b]
    if not a or not b:
        return not a and not b
    GA = sp.groebner(a, u, v, order="lex", domain=sp.QQ)
    GB = sp.groebner(b, u, v, order="lex", domain=sp.QQ)
    return all(GB.reduce(p)[1] == 0 for p in a) and all(GA.reduce(p)[1] == 0 for p in b)


def _push_forward(
    gens: tuple[Any, ...], L: list[list[Fraction]], t: list[Fraction]
) -> tuple[Any, ...]:
    """Generators of the image of V(gens) under w -> L w + t."""
    d = L[0][0] * L[1][1] - L[0][1] * L[1][0]
    inv = [[L[1][1] / d, -L[0][1] / d], [-L[1][0] / d, L[0][0] / d]]
    du, dv = u - sp.Rational(t[0]), v - sp.Rational(t[1])
    back = {
        u: sp.Rational(inv[0][0]) * du + sp.Rational(inv[0][1]) * dv,
        v: sp.Rational(inv[1][0]) * du + sp.Rational(inv[1][1]) * dv,
    }
    return tuple(
        sp.Poly(sp.expand(p.as_expr().subs(back, simultaneous=True)), u, v, domain=sp.QQ)
        for p in gens
    )


def _points(points: tuple[tuple[Any, Any], ...]) -> set[tuple[Any, Any]]:
    return {(sp.nsimplify(a), sp.nsimplify(b)) for a, b in points}


# ----------------------------------------------------------------------------
# Normal forms: table against Groebner elimination, and against the paper
# ----------------------------------------------------------------------------


def test_table_of_critical_values_agrees_with_elimination(
    orbit_id: str, normal_form: QuadraticMap[int]
) -> None:
    table = critical_values_for_orbit(orbit_id, cfg=NO_POINTS)
    computed = critical_values(normal_form, cfg=NO_POINTS)
    assert (table.method, table.fastpath_used) == ("fastpath", True)
    assert (computed.method, computed.fastpath_used) == ("groebner", False)
    assert table.generators == computed.generators
    assert table.kind is computed.kind
    # Over R the discriminant is, by convention, the set of critical values.
    assert discriminant(normal_form, field=Field.REAL, cfg=NO_POINTS).generators == table.generators
    assert (
        discriminant_for_orbit(orbit_id, field=Field.REAL, cfg=NO_POINTS).generators
        == table.generators
    )


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_COMPLEX)
def test_table_of_complex_discriminants_agrees_with_elimination(orbit_id: str) -> None:
    f = orbit_representative(orbit_id)
    table = discriminant_for_orbit(orbit_id, field=Field.COMPLEX, cfg=NO_POINTS)
    computed = discriminant(f, field=Field.COMPLEX, cfg=NO_POINTS)
    assert table.generators == computed.generators


def test_equations_of_the_paper() -> None:
    """Equations stated by Farnik and Jelonek for the normal forms (u = g, v = h)."""
    expected = {
        "f1": 256 * u**2 * v**2 - 256 * u**3 - 256 * v**3 + 288 * u * v - 27,
        "f2": 4 * u**3 - 27 * v**2,
        "f3": v * (v - u**2),
        "f4": u * v,
        "f7": 4 * u - v**2,
        "f7_0": u - v**2,
        "f9": u,
    }
    for oid, expr in expected.items():
        res = critical_values_for_orbit(oid, cfg=NO_POINTS)
        (p,) = res.generators
        ratio = sp.cancel(p.as_expr() / expr)
        assert ratio.is_number and ratio != 0, oid


def test_complex_discriminant_of_the_maps_that_are_not_proper() -> None:
    # f5: CV is the line 4u + 1 = 0 and the origin; the discriminant adds the line u = 0.
    cv = critical_values_for_orbit("f5", cfg=NO_POINTS)
    assert [p.as_expr() for p in cv.generators] == [4 * u**2 + u, 4 * u * v + v]
    assert cv.principal_curve is not None and cv.principal_curve.as_expr() == 4 * u + 1
    disc = discriminant_for_orbit("f5", field=Field.COMPLEX, cfg=NO_POINTS)
    assert [p.as_expr() for p in disc.generators] == [4 * u**2 + u]
    # f6 and f8: CV is the origin, the discriminant is the line u = 0.
    for oid in ("f6", "f8"):
        cv = critical_values_for_orbit(oid, cfg=NO_POINTS)
        assert cv.kind is DiscriminantKind.FINITE
        disc = discriminant_for_orbit(oid, field=Field.COMPLEX, cfg=NO_POINTS)
        assert [p.as_expr() for p in disc.generators] == [u]
    # For proper maps nothing is added.
    for oid in ("f1", "f2", "f3", "f4", "f7", "f9"):
        assert (
            discriminant_for_orbit(oid, field=Field.COMPLEX, cfg=NO_POINTS).generators
            == critical_values_for_orbit(oid, cfg=NO_POINTS).generators
        )


def test_kinds_and_metadata() -> None:
    kinds = {
        "f1": DiscriminantKind.CURVE,
        "f5": DiscriminantKind.CURVE,
        "f6": DiscriminantKind.FINITE,
        "f8": DiscriminantKind.FINITE,
        "f10": DiscriminantKind.EMPTY,
        "f12": DiscriminantKind.EMPTY,
        "f13": DiscriminantKind.CURVE,
        "f17": DiscriminantKind.FINITE,
    }
    for oid, kind in kinds.items():
        res = critical_values_for_orbit(oid)
        assert isinstance(res, DiscriminantResult)
        assert (res.kind, res.mode, res.field, res.orbit_id) == (kind, Mode.EXACT, Field.REAL, oid)
        assert res.invariants.get("is_zero_dimensional", False) is (kind is DiscriminantKind.FINITE)

    empty = critical_values_for_orbit("f10")
    assert [p.as_expr() for p in empty.generators] == [1]
    assert empty.principal_curve is None and empty.degree is None

    quartic = critical_values_for_orbit("f1", cfg=NO_POINTS)
    assert quartic.degree == 4
    assert quartic.factorization_QQ is not None and len(quartic.factorization_QQ[1]) == 1
    assert quartic.factorization_QQi is None

    two_lines = critical_values_for_orbit("f4", cfg=NO_POINTS)
    assert two_lines.factorization_QQ is not None
    assert {f for f, _ in two_lines.factorization_QQ[1]} == {u, v}


def test_factorization_over_the_gaussian_rationals() -> None:
    cfg = DiscriminantConfig(factor_over_complex=True, compute_singularities=False)
    res = critical_values_for_orbit("f4_0", cfg=cfg)
    (p,) = res.generators
    assert p.as_expr() == u**2 + 4 * v**2
    assert res.factorization_QQ is not None and len(res.factorization_QQ[1]) == 1
    assert res.factorization_QQi is not None and len(res.factorization_QQi[1]) == 2


def test_generators_are_normalised_and_sorted() -> None:
    for oid in ORBIT_IDS_REAL:
        gens = critical_values_for_orbit(oid, cfg=NO_POINTS).generators
        for p in gens:
            assert p.gens == (u, v)
            assert p.LC() > 0
            assert all(c.q == 1 for c in p.coeffs())  # integer coefficients
            assert sp.gcd_list([int(c) for c in p.coeffs()]) == 1
        leading = [p.LM(order="lex").exponents for p in gens]
        assert leading == sorted(leading, reverse=True)


# ----------------------------------------------------------------------------
# Singular points and isolated points
# ----------------------------------------------------------------------------


def test_cusps_of_the_generic_discriminants() -> None:
    # f1: cusps at f1(e/2, e^2/2) = (3e^2/4, 3e/4) for the three cube roots e of 1.
    w = sp.Rational(-1, 2) + sp.sqrt(3) * sp.I / 2
    expected = {
        (sp.nsimplify(sp.expand(3 * e**2 / 4)), sp.nsimplify(sp.expand(3 * e / 4)))
        for e in (sp.Integer(1), w, sp.conjugate(w))
    }
    res = critical_values_for_orbit("f1")
    assert _points(res.singularities) == expected
    assert res.isolated_points == ()

    # f1_0 = (x^2 - y^2 + x, 2xy - y): three real cusps, the images of the points
    # (1/2, 0) and (-1/4, +-sqrt(3)/4) of the critical circle, where the tangent of
    # the circle lies in the kernel of the derivative.
    res = critical_values(orbit_representative("f1_0"))
    assert _points(res.singularities) == {
        (sp.Rational(3, 4), sp.Integer(0)),
        (sp.Rational(-3, 8), 3 * sp.sqrt(3) / 8),
        (sp.Rational(-3, 8), -3 * sp.sqrt(3) / 8),
    }
    f = orbit_representative("f1_0")
    for px, py in ((sp.Rational(1, 2), 0), (sp.Rational(-1, 4), sp.sqrt(3) / 4)):
        assert sp.simplify(f.J(px, py)) == 0
        tangent = (-py, px)  # tangent of the circle 4x^2 + 4y^2 = 1
        gx, gy = f.g.gradient(px, py)
        hx, hy = f.h.gradient(px, py)
        assert sp.simplify(gx * tangent[0] + gy * tangent[1]) == 0
        assert sp.simplify(hx * tangent[0] + hy * tangent[1]) == 0
        image = (
            sp.nsimplify(sp.simplify(f.g.evaluate(px, py))),
            sp.nsimplify(sp.simplify(f.h.evaluate(px, py))),
        )
        assert image in _points(res.singularities)


@pytest.mark.parametrize(
    ("orbit_id", "singular", "isolated"),
    [
        ("f2", {(0, 0)}, set()),  # cusp of 4u^3 = 27v^2
        ("f3", {(0, 0)}, set()),  # the line is tangent to the parabola
        ("f4", {(0, 0)}, set()),
        ("f4_0", {(0, 0)}, set()),
        ("f5", set(), {(0, 0)}),  # a line and a point off the line
        ("f6", set(), {(0, 0)}),
        ("f7", set(), set()),
        ("f8", set(), {(0, 0)}),
        ("f9", set(), set()),
        ("f10", set(), set()),
        ("f17", set(), {(0, 0)}),
    ],
)
def test_singular_and_isolated_points_of_normal_forms(
    orbit_id: str, singular: set[tuple[int, int]], isolated: set[tuple[int, int]]
) -> None:
    for res in (
        critical_values_for_orbit(orbit_id),
        critical_values(orbit_representative(orbit_id)),
    ):
        assert _points(res.singularities) == singular
        assert _points(res.isolated_points) == isolated


def test_points_are_computed_only_on_request() -> None:
    off = critical_values_for_orbit("f17", cfg=NO_POINTS)
    assert off.isolated_points == () and off.singularities == ()
    low = critical_values_for_orbit("f1", cfg=DiscriminantConfig(max_degree_singularities=3))
    assert low.singularities == ()


# ----------------------------------------------------------------------------
# Arbitrary representatives
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_REAL)
def test_critical_values_of_conjugates(orbit_id: str) -> None:
    """For F = L o f o R:  CV(F) = L(CV(f)), and every generator vanishes on F(C(F))."""
    rng = random.Random(f"cv-{orbit_id}")

    def gen() -> Fraction:
        return Fraction(rng.randint(-3, 3), rng.randint(1, 3))

    f = orbit_representative(orbit_id)
    L = random_invertible(rng, gen)
    R = random_invertible(rng, gen)
    tL, sR = [gen(), gen()], [gen(), gen()]
    F = conjugate_map(f, Affine2.from_parts(L, tL), Affine2.from_parts(R, sR))

    res = critical_values(F)
    table = critical_values_for_orbit(orbit_id, cfg=NO_POINTS)
    assert res.kind is table.kind
    assert _same_ideal(res.generators, _push_forward(table.generators, L, tL))

    # Membership in the elimination ideal: J divides p(g, h).
    g, h = expr_from_map(F, x, y)
    J = jacobian_expr(F, x, y)
    for p in res.generators:
        value = sp.expand(p.as_expr().subs({u: g, v: h}, simultaneous=True))
        if J == 0:
            assert value == 0
        elif not J.free_symbols:
            assert p.as_expr() == 1  # no critical points
        else:
            assert sp.rem(value, J, x, y) == 0

    # Singular and isolated points are the images of those of the normal form.
    def image(points: tuple[tuple[Any, Any], ...]) -> set[tuple[Any, Any]]:
        return {
            (
                sp.nsimplify(
                    sp.expand(
                        sp.Rational(L[0][0]) * a + sp.Rational(L[0][1]) * b + sp.Rational(tL[0])
                    )
                ),
                sp.nsimplify(
                    sp.expand(
                        sp.Rational(L[1][0]) * a + sp.Rational(L[1][1]) * b + sp.Rational(tL[1])
                    )
                ),
            )
            for a, b in points
        }

    reference = critical_values_for_orbit(orbit_id)
    assert _points(res.singularities) == image(reference.singularities)
    assert _points(res.isolated_points) == image(reference.isolated_points)


@pytest.mark.parametrize("orbit_id", ORBIT_IDS_COMPLEX)
def test_complex_discriminant_of_conjugates(orbit_id: str) -> None:
    rng = random.Random(f"disc-{orbit_id}")
    f = orbit_representative(orbit_id)

    def gen() -> Fraction:
        return Fraction(rng.randint(-3, 3), rng.randint(1, 2))

    L = random_invertible(rng, gen)
    R = random_invertible(rng, gen)
    tL, sR = [gen(), gen()], [gen(), gen()]
    F = conjugate_map(f, Affine2.from_parts(L, tL), Affine2.from_parts(R, sR))
    res = discriminant(F, field=Field.COMPLEX, cfg=NO_POINTS)
    table = discriminant_for_orbit(orbit_id, field=Field.COMPLEX, cfg=NO_POINTS)
    assert _same_ideal(res.generators, _push_forward(table.generators, L, tL))


def test_generic_inputs_finish_quickly() -> None:
    """Default settings (with singular points) on conjugates of the generic normal forms.

    In version 1.0.0 the call for the first map did not finish within two
    minutes, and calls of this kind for random rational conjugates of f1 and
    f1_0 did not finish within 90 seconds.
    """
    f = QuadraticMap(g=Coeffs(6, 8, 3, 5, 5, 3), h=Coeffs(-3, -2, 0, 7, 4, -4))
    start = time.perf_counter()
    res = critical_values(f)
    assert res.degree == 4 and len(res.singularities) == 3
    assert sum(1 for a, b in res.singularities if a.is_real and b.is_real) == 1

    rng = random.Random(51)
    for oid in ("f1", "f1_0"):
        F = random_conjugate(orbit_representative(oid), rng, num=9, den=9)
        res = critical_values(F)
        assert res.degree == 4 and len(res.singularities) == 3
        assert discriminant(F, field=Field.COMPLEX).generators == res.generators
    assert time.perf_counter() - start < 60.0


# ----------------------------------------------------------------------------
# Methods, arguments and errors
# ----------------------------------------------------------------------------


def test_methods() -> None:
    f4 = orbit_representative("f4")
    by_table = critical_values(f4, orbit_id="f4", cfg=DiscriminantConfig(method="fastpath"))
    assert by_table.fastpath_used and by_table.method == "fastpath"
    for method in ("auto", "hybrid", " AUTO "):
        assert critical_values(
            f4, orbit_id="f4", cfg=DiscriminantConfig(method=method)
        ).fastpath_used
    assert not critical_values(f4, orbit_id="f4").fastpath_used  # default: groebner
    assert not critical_values(f4, cfg=DiscriminantConfig(method="auto")).fastpath_used
    assert discriminant(
        orbit_representative("f5"),
        field=Field.COMPLEX,
        orbit_id="f5",
        cfg=DiscriminantConfig(method="fastpath"),
    ).fastpath_used

    # The table describes the normal form only: another representative of the
    # orbit is never answered from it.
    moved = conjugate_map(f4, Affine2.from_parts(((1, 1), (0, 1)), (2, 3)), Affine2.identity())
    auto = critical_values(moved, orbit_id="f4", cfg=DiscriminantConfig(method="auto"))
    assert not auto.fastpath_used
    assert auto.generators != by_table.generators
    with pytest.raises(NotSupportedError):
        critical_values(moved, orbit_id="f4", cfg=DiscriminantConfig(method="fastpath"))
    with pytest.raises(NotSupportedError):
        discriminant(
            moved, field=Field.COMPLEX, orbit_id="f4", cfg=DiscriminantConfig(method="fastpath")
        )


def test_invalid_requests() -> None:
    f = orbit_representative("f1")
    with pytest.raises(NotSupportedError):
        critical_values(f, mode=Mode.FLOAT)
    with pytest.raises(NotSupportedError):
        discriminant(f, mode=Mode.FLOAT)
    with pytest.raises(NotSupportedError):
        critical_values_for_orbit("f1", mode=Mode.FLOAT)
    with pytest.raises(NotSupportedError):
        discriminant_for_orbit("f1", mode=Mode.FLOAT)
    with pytest.raises(NotSupportedError):
        critical_values(f, cfg=DiscriminantConfig(method="resultant"))
    with pytest.raises(NotSupportedError):
        critical_values(f, cfg=DiscriminantConfig(method="fastpath"))  # no orbit_id
    with pytest.raises(NotSupportedError):
        critical_values(f, orbit_id="f99", cfg=DiscriminantConfig(method="fastpath"))
    with pytest.raises(NotSupportedError):
        critical_values_for_orbit("f99")
    with pytest.raises(NotSupportedError):
        discriminant_for_orbit("f7_0", field=Field.COMPLEX)  # real identifier over C
    tenth = QuadraticMap(g=Coeffs(0.1, 0, 0, 0, 1, 0), h=Coeffs(0, 0, 1, 1, 0, 0))
    with pytest.raises(ExactConversionError):
        critical_values(tenth)


def test_unexpected_failures_are_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated")

    # quadplane.discriminant is the function; the module of the same name is
    # taken from sys.modules.
    module = sys.modules["quadplane.discriminant"]
    monkeypatch.setattr(module, "_eliminate_uv_groebner", boom)
    f = orbit_representative("f1")
    with pytest.raises(DiscriminantComputationError):
        critical_values(f)
    with pytest.raises(DiscriminantComputationError):
        discriminant(f, field=Field.COMPLEX)
