"""
Helpers around the optional dependency SymPy.

SymPy is imported only when a function that needs it is called, so that the
package can be used in ``Mode.FLOAT`` without it.
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

from .coef import Coeffs
from .exceptions import InvalidMapError, MissingOptionalDependencyError
from .invariants import jacobian_coeffs
from .quadratic_map import QuadraticMap

# SymPy objects are typed as Any because SymPy is optional.
Sym = Any


def sympy_available() -> bool:
    """Return True iff SymPy can be imported."""
    return find_spec("sympy") is not None


def require_sympy() -> Sym:
    """Return the ``sympy`` module.

    Raises :class:`~quadplane.exceptions.MissingOptionalDependencyError` (a
    subclass of ``ImportError``) if SymPy is not installed.
    """
    try:
        return import_module("sympy")
    except ImportError as ex:
        raise MissingOptionalDependencyError.sympy_required() from ex


def expr_from_coeffs(p: Coeffs[Any], x: Sym, y: Sym) -> Sym:
    """The SymPy expression ``a*x**2 + b*x*y + c*y**2 + d*x + e*y + f``."""
    sp = require_sympy()
    a, b, c, d, e, f0 = p.as_tuple()
    return sp.expand(a * x * x + b * x * y + c * y * y + d * x + e * y + f0)


def expr_from_map(f: QuadraticMap[Any], x: Sym, y: Sym) -> tuple[Sym, Sym]:
    """The components ``(g(x, y), h(x, y))`` as SymPy expressions."""
    return expr_from_coeffs(f.g, x, y), expr_from_coeffs(f.h, x, y)


def jacobian_expr(f: QuadraticMap[Any], x: Sym, y: Sym) -> Sym:
    """The Jacobian determinant ``J(f)(x, y)`` as a SymPy expression."""
    sp = require_sympy()
    j = jacobian_coeffs(f.g, f.h)
    return sp.expand(expr_from_coeffs(j, x, y))


def _coeffs_from_expr(expr: Sym, x: Sym, y: Sym, *, name: str) -> Coeffs[Any]:
    sp = require_sympy()
    try:
        # The expression domain keeps every coefficient as it was written.
        poly = sp.Poly(expr, x, y, domain="EX")
    except sp.PolynomialError as ex:
        raise InvalidMapError(
            f"The component {name} is not a polynomial in the two variables.",
            context={"operation": "map_from_expr", "component": name},
        ) from ex
    if poly.total_degree() > 2:
        raise InvalidMapError(
            f"The component {name} has degree {poly.total_degree()}; at most 2 is allowed.",
            context={"operation": "map_from_expr", "component": name},
        )
    coeffs = [poly.coeff_monomial(m) for m in (x**2, x * y, y**2, x, y, sp.Integer(1))]
    if any(c.free_symbols for c in coeffs):
        raise InvalidMapError(
            f"The component {name} contains symbols other than the two variables.",
            hint=(
                "The coefficients must be numbers. For a family with parameters build"
                " Coeffs from SymPy expressions and use the invariant functions."
            ),
            context={"operation": "map_from_expr", "component": name},
        )
    return Coeffs.from_iterable(float(c) if c.is_Float else c for c in coeffs)


def map_from_expr(
    g: Sym | str,
    h: Sym | str,
    x: Sym | str | None = None,
    y: Sym | str | None = None,
) -> QuadraticMap[Any]:
    """
    Build a :class:`~quadplane.quadratic_map.QuadraticMap` from two expressions.

    Parameters
    ----------
    g, h:
        SymPy expressions, or strings such as ``"x^2 + y"`` or ``"x**2 + y"``
        (``*`` is required for products; strings are parsed with SymPy, so only
        pass text you trust).
    x, y:
        The two variables, as SymPy symbols or as names, for example
        ``x="s", y="t"`` (default: the symbols named ``x`` and ``y``).

    Returns
    -------
    QuadraticMap
        Integers and fractions are kept exactly as SymPy numbers (suitable for
        ``Mode.EXACT``); decimal literals such as ``0.1`` become Python floats
        (suitable for ``Mode.FLOAT``).

    Raises
    ------
    InvalidMapError
        If a component is not a polynomial of degree at most 2 in ``x``, ``y``
        with numerical coefficients.
    MissingOptionalDependencyError
        If SymPy is not installed.
    """
    sp = require_sympy()
    x = sp.Symbol("x") if x is None else sp.Symbol(x) if isinstance(x, str) else x
    y = sp.Symbol("y") if y is None else sp.Symbol(y) if isinstance(y, str) else y

    def parse(expr: Sym | str, name: str) -> Sym:
        if not isinstance(expr, str):
            return sp.sympify(expr)
        from sympy.parsing.sympy_parser import (
            convert_xor,
            parse_expr,
            standard_transformations,
        )

        try:
            return parse_expr(
                expr,
                local_dict={str(x): x, str(y): y},
                transformations=(*standard_transformations, convert_xor),
            )
        except Exception as ex:
            raise InvalidMapError(
                f"The component {name} could not be parsed: {expr!r}.",
                hint=(
                    f"Write products with *, for example 2*{x}^2 + {x}*{y}. The variables are"
                    f" {x} and {y}; other names can be given with the arguments x and y."
                ),
                context={"operation": "map_from_expr", "component": name},
            ) from ex

    return QuadraticMap(
        g=_coeffs_from_expr(parse(g, "g"), x, y, name="g"),
        h=_coeffs_from_expr(parse(h, "h"), x, y, name="h"),
    )


__all__ = [
    "expr_from_coeffs",
    "expr_from_map",
    "jacobian_expr",
    "map_from_expr",
    "require_sympy",
    "sympy_available",
]
