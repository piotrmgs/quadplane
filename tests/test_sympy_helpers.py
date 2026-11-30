"""Conversion between maps and SymPy expressions."""

from __future__ import annotations

from fractions import Fraction

import pytest

from quadplane import (
    Coeffs,
    ExactConversionError,
    Field,
    InvalidMapError,
    MissingOptionalDependencyError,
    Mode,
    QuadraticMap,
    cas,
    classify,
    jacobian_coeffs,
    map_from_expr,
    orbit_representative,
    phi1_det,
    phi2_det,
    psi1_matrix,
)
from quadplane.cas import expr_from_coeffs, expr_from_map, jacobian_expr, sympy_available

sp = pytest.importorskip("sympy")
x, y = sp.symbols("x y")


def test_expressions_of_a_map() -> None:
    f = QuadraticMap(g=Coeffs(1, 2, 3, 5, 7, 11), h=Coeffs(13, 17, 19, 23, 29, 31))
    assert expr_from_coeffs(f.g, x, y) == x**2 + 2 * x * y + 3 * y**2 + 5 * x + 7 * y + 11
    g, h = expr_from_map(f, x, y)
    assert h == expr_from_coeffs(f.h, x, y)
    jac = sp.expand(sp.diff(g, x) * sp.diff(h, y) - sp.diff(g, y) * sp.diff(h, x))
    assert sp.expand(jacobian_expr(f, x, y) - jac) == 0


def test_invariant_functions_accept_symbolic_coefficients() -> None:
    """The invariant functions use only +, - and *: coefficients may be SymPy expressions."""
    a1, b1, c1, d1, e1, a2, b2, c2, d2, e2 = sp.symbols("a1 b1 c1 d1 e1 a2 b2 c2 d2 e2")
    g, h = Coeffs(a1, b1, c1, d1, e1, 0), Coeffs(a2, b2, c2, d2, e2, 0)
    j = jacobian_coeffs(g, h)
    ge, he = expr_from_coeffs(g, x, y), expr_from_coeffs(h, x, y)
    jac = sp.diff(ge, x) * sp.diff(he, y) - sp.diff(ge, y) * sp.diff(he, x)
    assert sp.expand(expr_from_coeffs(j, x, y) - jac) == 0
    assert sp.expand(QuadraticMap(g=g, h=h).J(x, y) - jac) == 0
    A, B, C, D, E, F = j.as_tuple()
    assert sp.expand(phi1_det(A, B, C) - (4 * A * C - B**2)) == 0
    det2 = 2 * (A * (4 * C * F - E**2) + B * (D * E - B * F) - C * D**2)
    assert sp.expand(phi2_det(A, B, C, D, E, F) - det2) == 0
    assert psi1_matrix(g, h) == (
        (2 * a1, b1, 2 * a2, b2),
        (b1, 2 * c1, b2, 2 * c2),
        (d1, e1, d2, e2),
    )

    # A family with parameters (Kopel's duopoly map):
    # ((1 - r1) x + r1 m1 y (1 - y), (1 - r2) y + r2 m2 x (1 - x)).
    r1, r2, m1, m2 = sp.symbols("rho1 rho2 mu1 mu2")
    f = QuadraticMap(
        g=Coeffs(0, 0, -r1 * m1, 1 - r1, r1 * m1, 0),
        h=Coeffs(-r2 * m2, 0, 0, r2 * m2, 1 - r2, 0),
    )
    j = f.jacobian_coeffs()
    k = r1 * r2 * m1 * m2
    assert sp.expand(phi1_det(j.a, j.b, j.c) + 16 * k**2) == 0
    assert sp.expand(phi2_det(*j.as_tuple()) + 32 * k**2 * (r1 - 1) * (r2 - 1)) == 0

    # The classifier itself needs numbers.
    with pytest.raises(InvalidMapError):
        classify(f)
    with pytest.raises(ExactConversionError):
        classify(f, mode=Mode.EXACT)


def test_map_from_expressions_and_strings(orbit_id: str) -> None:
    f = orbit_representative(orbit_id)
    g, h = expr_from_map(f, x, y)
    assert map_from_expr(g, h) == f
    text = str(f)[1:-1].split(", ")
    assert map_from_expr(*text) == f  # "x^2 + y" with ^ for powers
    assert map_from_expr(str(g), str(h)) == f  # "x**2 + y"


def test_map_from_expr_keeps_exact_numbers_and_converts_decimals() -> None:
    f = map_from_expr(x * y / 2 - 3, 0.1 * x + y)
    assert f.g.as_tuple() == (0, sp.Rational(1, 2), 0, 0, 0, -3)
    assert f.h.d == 0.1 and isinstance(f.h.d, float)
    assert classify(f).best_orbit_id() == "f7"

    f = map_from_expr("x^2 + 3/4*y", "y^2 + x")
    assert f.g.e == Fraction(3, 4)
    assert classify(f, mode=Mode.EXACT, field=Field.REAL).best_orbit_id() == "f1"


def test_map_from_expr_with_other_variables() -> None:
    s, t = sp.symbols("s t")
    f = map_from_expr(s**2 + t, s * t, s, t)
    assert f == orbit_representative("f2")
    # Names of the variables as strings, also names that mean something else to SymPy.
    assert map_from_expr("s^2 + t", "s*t", x="s", y="t") == f
    assert map_from_expr("e^2 + f", "e*f", x="e", y="f") == f
    assert map_from_expr("E^2 + I", "E*I", x="E", y="I") == f
    assert map_from_expr(s**2 + t, s * t, "s", "t") == f
    # With the default variables, s and t are foreign symbols.
    with pytest.raises(InvalidMapError):
        map_from_expr(s**2 + t, s * t)


@pytest.mark.parametrize(
    "g",
    ["x^3", "sin(x)", "a*x", "1/x", "x +* y", "x^2*y"],
)
def test_map_from_expr_rejects_invalid_components(g: str) -> None:
    with pytest.raises(InvalidMapError):
        map_from_expr(g, "y")
    with pytest.raises(InvalidMapError):
        map_from_expr("y", g)


def test_unparsable_formula_gives_a_hint() -> None:
    with pytest.raises(InvalidMapError, match="could not be parsed") as info:
        map_from_expr("2x^2 + y", "x*y")
    assert info.value.hint is not None and "2*x^2" in info.value.hint
    with pytest.raises(InvalidMapError, match="symbols other than the two variables") as info:
        map_from_expr("a*x^2 + y", "x*y")
    assert info.value.hint is not None and "invariant functions" in info.value.hint


def test_missing_sympy_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sympy_available()

    def no_sympy(name: str) -> object:
        raise ImportError("simulated")

    monkeypatch.setattr(cas, "import_module", no_sympy)
    with pytest.raises(MissingOptionalDependencyError) as excinfo:
        classify(orbit_representative("f1"), mode=Mode.EXACT)
    assert isinstance(excinfo.value, ImportError)
    assert "pip install sympy" in str(excinfo.value)
