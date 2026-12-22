"""
Backend of ``Mode.FLOAT``: exact evaluation of the invariants of a map with
floating-point or rational coefficients, together with rigorous perturbation
bounds.

Every finite binary64 number is a rational number, so the polynomial invariants
used by the classification can be evaluated *exactly* with Python integers
after clearing denominators.  This module does that (see :func:`exact_ratios`
for the numbers that are taken exactly) and, for each invariant ``p``, also
bounds how much ``p`` can change when the coefficients are perturbed.

Perturbation model
------------------
Let ``z`` be the ten non-constant coefficients of ``f = (g, h)`` (the constant
terms never enter the invariants).  For a tolerance ``tol >= 0`` the *box*
``Box(z, tol)`` consists of all real coefficient vectors ``z + xi`` with
``|xi_i| <= theta_i``, where

    theta_i = tol * s_g   for the coefficients of g,
    theta_i = tol * s_h   for the coefficients of h,

and ``s_g`` (``s_h``) is the largest absolute value among the non-constant
coefficients of ``g`` (``h``).

Bound
-----
Write a perturbation as ``xi_i = theta_i u_i`` with ``|u_i| <= 1``.  Every quantity
``q`` that occurs while an invariant is evaluated is a polynomial in ``z`` and
is carried as ``(v, w, omega, rho)``:

    v     = q(z)                                 (exact value),
    w_i   = theta_i * dq/dz_i (z)                (exact gradient, forward differentiation),
    omega = sum_i |w_i|                          (bound of the first-order change),
    rho  >= |q(z + xi) - q(z) - sum_i w_i u_i|   for every ``z + xi`` in the box.

A coefficient has ``rho = 0``.  With ``Delta(q) = omega(q) + rho(q)`` the rules

    rho(a + b) = rho(a - b) = rho(a) + rho(b),        rho(k a) = |k| rho(a),
    rho(a b)   = |a(z)| rho(b) + |b(z)| rho(a) + Delta(a) Delta(b)

preserve the inequality in the last line: write ``a(z + xi) = a(z) + w_a.u + e_a``
with ``|w_a.u| <= omega(a)`` and ``|e_a| <= rho(a)``, likewise for ``b``, and
multiply out.  Consequently, for every ``z + xi`` in the box,

    |p(z + xi) - p(z)|  <=  Delta(p)  =  omega(p) + rho(p).

The first-order term ``omega(p) = sum_i theta_i |dp/dz_i (z)|`` is exact and
``rho(p)`` bounds all higher-order terms.  As functions of ``tol``, ``omega`` is
proportional to ``tol`` and ``rho`` is a polynomial with non-negative
coefficients and without terms of degree 0 and 1; hence
``Delta(tol / b) <= Delta(tol) / b`` for every ``b >= 1``.  All of these numbers
are integers.

Decision
--------
With ``margin = |p(z)| / Delta`` and an uncertainty band ``band >= 1``:

* ``margin > band``      -> NONZERO: ``p`` has constant sign on the whole box;
* ``margin <= 1/band``   -> ZERO: ``p`` vanishes or is indistinguishable from
  zero at this tolerance (``p(z) = 0`` always falls here);
* otherwise              -> BORDERLINE.

For small ``tol`` the term ``rho`` is negligible and ``1/(tol * margin)`` is the
condition number ``sum_i s_i |dp/dz_i| / |p|`` of the zero test: ``tol * margin``
is, to first order, the relative distance from ``z`` to the set ``{p = 0}``.

Compatibility with the orbits
-----------------------------
A component whose absolute value exceeds its bound (margin > 1; in particular
every component with status NONZERO) has the same sign at every point of the
box.  :data:`ORBIT_SIGNS` records, for each real orbit, the tests that vanish or have
a fixed sign at all its maps, and :data:`ORBIT_PAIR_SIGNS` and
:data:`ORBIT_TRIPLE_SIGNS` the pairs and triples of components whose product
has a fixed sign there.  :func:`excluded_orbits`
returns the orbits that contradict one of these tabulated relations and
therefore contain no map of the box (an orbit that is not returned need not
contain one).  :func:`quadplane.classify` and :func:`quadplane.critical_analyze`
never report an excluded orbit (or its critical set) and remove it from the
candidates.

All comparisons are exact integer comparisons, so the outcome does not depend
on the platform, on rounding modes or on any linear-algebra library.  Because
the invariants are homogeneous in the coefficients of ``g`` and in those of
``h`` separately, the outcome is unchanged when ``g`` and ``h`` are multiplied
by (possibly different) nonzero numbers, as long as the products are again
taken exactly (for floats: powers of two).
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from math import inf, lcm
from typing import Any, cast

from .exceptions import InvalidMapError
from .orbits import ORBIT_IDS_REAL

# A quantity: (v, w, omega, rho) as described in the module docstring.
Num = tuple[int, list[int], int, int]


class Status(str, Enum):
    """Outcome of a zero test at the given tolerance."""

    NONZERO = "nonzero"
    ZERO = "zero"
    BORDERLINE = "borderline"


@dataclass(frozen=True, slots=True)
class TestOutcome:
    """
    Result of one test "does this invariant (or vector of invariants) vanish?".

    Attributes
    ----------
    name:
        Identifier of the test (see :data:`TEST_DESCRIPTIONS`).
    status:
        Decision at the configured tolerance.
    exact_nonzero:
        ``True`` iff the invariant is nonzero for the stored input (exact).
    sign:
        Sign (-1, 0, +1) of the exact value.  For a vector of invariants this is
        the sign of the component with the largest margin.
    margin:
        ``|v| / Delta`` (largest value over the components of a vector test);
        ``inf`` when no perturbation in the box can change a nonzero value.
    sign_conflict:
        ``True`` iff two components that are not ZERO have opposite signs
        (meaningful only for vector tests whose sign is used).
    certified_signs:
        For each component (in the order of :data:`COMPONENTS`), its sign if
        its absolute value exceeds its bound (margin > 1, which holds for every
        component of status NONZERO), else 0.  A component with a nonzero entry
        has this sign at every point of the perturbation box.
    bound:
        ``"taylor"`` if the status of a component was decided with the bound of
        its exact Taylor expansion, ``"propagated"`` otherwise (see the module
        docstring).

    The sign of a test is *decided* if its status is NONZERO and
    ``sign_conflict`` is false; the component with the largest margin then
    has this sign at every point of the perturbation box, and no component
    that is not ZERO has the opposite sign at the stored input.
    """

    __test__ = False  # not a pytest test class

    name: str
    status: Status
    exact_nonzero: bool
    sign: int
    margin: float
    sign_conflict: bool = False
    certified_signs: tuple[int, ...] = ()
    bound: str = "propagated"

    def as_dict(self) -> dict[str, object]:
        """Plain-dict form used in ``ClassificationResult.diagnostics``."""
        return {
            "name": self.name,
            "status": self.status.value,
            "exact_nonzero": self.exact_nonzero,
            "margin": self.margin,
            "bound": self.bound,
        }


#: Mathematical meaning of the test names.
TEST_DESCRIPTIONS: dict[str, str] = {
    "det_phi1": "det Phi1 = 4AC - B^2",
    "jac_quadratic": "(A, B, C): quadratic coefficients of the Jacobian J",
    "det_phi2": "det Phi2",
    "degenerate_parabola": "(BD - 2AE, 2CD - BE): zero iff (D, E) lies in the range of Phi1",
    "psi1_minors": "the 3x3 minors of Psi1 with the columns 123, 124, 134, 234",
    "jac_linear": "(D, E): linear coefficients of J",
    "jac_constant": "F: constant coefficient of J",
    "jac_trace": "A + C",
    "parallel_lines": "D^2 + E^2 - 4F(A + C)",
    "quadratic_parts": "(a1, b1, c1, a2, b2, c2): the quadratic coefficients of g and h",
    "linear_parts": "(d1, e1, d2, e2): the linear coefficients of g and h",
    "disc_quadratic": "(b1^2 - 4a1c1, b2^2 - 4a2c2): discriminants of the quadratic parts",
    "null_direction": "(g2(E, -D), h2(E, -D)): quadratic parts of g and h at the direction (E, -D)",
    "mixed_minors": "(a1d2 - a2d1, a1e2 - a2e1, b1d2 - b2d1, b1e2 - b2e1, c1d2 - c2d1, "
    "c1e2 - c2e1): 2x2 minors of Phi4 pairing a quadratic column with a linear column",
    "hess_on_linear": "(2a1e1 - b1d1, b1e1 - 2c1d1, 2a2e2 - b2d2, b2e2 - 2c2d2): Hessian of "
    "the quadratic part applied to the direction (e, -d) of the linear part, for g and for h",
}

#: Name of each component of each test, in the order in which it is evaluated.
COMPONENTS: dict[str, tuple[str, ...]] = {
    "det_phi1": ("det Phi1",),
    "det_phi2": ("det Phi2",),
    "jac_quadratic": ("A", "B", "C"),
    "degenerate_parabola": ("BD - 2AE", "2CD - BE"),
    "psi1_minors": ("Psi1 minor 123", "Psi1 minor 124", "Psi1 minor 134", "Psi1 minor 234"),
    "jac_linear": ("D", "E"),
    "jac_constant": ("F",),
    "jac_trace": ("A + C",),
    "parallel_lines": ("D^2 + E^2 - 4F(A + C)",),
    "quadratic_parts": ("a1", "b1", "c1", "a2", "b2", "c2"),
    "linear_parts": ("d1", "e1", "d2", "e2"),
    "disc_quadratic": ("b1^2 - 4a1c1", "b2^2 - 4a2c2"),
    "null_direction": ("g2(E, -D)", "h2(E, -D)"),
    "mixed_minors": (
        "a1d2 - a2d1",
        "a1e2 - a2e1",
        "b1d2 - b2d1",
        "b1e2 - b2e1",
        "c1d2 - c2d1",
        "c1e2 - c2e1",
    ),
    "hess_on_linear": ("2a1e1 - b1d1", "b1e1 - 2c1d1", "2a2e2 - b2d2", "b2e2 - 2c2d2"),
}


# ---------------------------------- arithmetic ----------------------------------


class _Taylor:
    """
    Exact Taylor expansion of a quantity at the stored input.

    A polynomial with integer coefficients in the variables ``u_i`` of a
    perturbation ``xi_i = theta_i u_i``, ``|u_i| <= 1``; a monomial is stored as its
    exponent vector, 8 bits per variable, packed into an int.  The test formulas
    below accept these objects in place of quantities ``(v, w, omega, rho)``.
    """

    __slots__ = ("terms",)

    def __init__(self, terms: dict[int, int]) -> None:
        self.terms = terms

    @classmethod
    def coefficient(cls, value: int, index: int, radius: int) -> _Taylor:
        """The coefficient ``value + radius * u_index``."""
        terms = {0: value} if value else {}
        if radius:
            terms[1 << (8 * index)] = radius
        return cls(terms)

    def add(self, other: _Taylor, sign: int = 1) -> _Taylor:
        terms = dict(self.terms)
        for m, c in other.terms.items():
            total = terms.get(m, 0) + sign * c
            if total:
                terms[m] = total
            else:
                del terms[m]
        return _Taylor(terms)

    def mul(self, other: _Taylor) -> _Taylor:
        terms: dict[int, int] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                terms[m1 + m2] = terms.get(m1 + m2, 0) + c1 * c2
        return _Taylor({m: c for m, c in terms.items() if c})

    def scale(self, k: int) -> _Taylor:
        return _Taylor({m: k * c for m, c in self.terms.items()} if k else {})

    def bound(self) -> int:
        """``sum |c_alpha|`` over the non-constant monomials: ``|q(z + xi) - q(z)|`` at most."""
        return sum(abs(c) for m, c in self.terms.items() if m)


def _is_taylor(x: object) -> bool:
    return type(x) is _Taylor


def _add(x: Num, y: Num) -> Num:
    if _is_taylor(x):
        return cast(Any, x).add(y)
    w = [a + b for a, b in zip(x[1], y[1])]
    return (x[0] + y[0], w, sum(map(abs, w)), x[3] + y[3])


def _sub(x: Num, y: Num) -> Num:
    if _is_taylor(x):
        return cast(Any, x).add(y, -1)
    w = [a - b for a, b in zip(x[1], y[1])]
    return (x[0] - y[0], w, sum(map(abs, w)), x[3] + y[3])


def _mul(x: Num, y: Num) -> Num:
    if _is_taylor(x):
        return cast(Any, x).mul(y)
    xv, yv = x[0], y[0]
    w = [xv * b + yv * a for a, b in zip(x[1], y[1])]
    rho = abs(xv) * y[3] + abs(yv) * x[3] + (x[2] + x[3]) * (y[2] + y[3])
    return (xv * yv, w, sum(map(abs, w)), rho)


def _scale(k: int, x: Num) -> Num:
    if _is_taylor(x):
        return cast(Any, x).scale(k)
    ka = abs(k)
    return (k * x[0], [k * a for a in x[1]], ka * x[2], ka * x[3])


def _det2(a: Num, b: Num, c: Num, d: Num) -> Num:
    """a*d - b*c."""
    return _sub(_mul(a, d), _mul(b, c))


def _quad_form(q: Sequence[Num], x: Num, y: Num) -> Num:
    """q[0]*x^2 + q[1]*x*y + q[2]*y^2."""
    return _add(
        _add(_mul(q[0], _mul(x, x)), _mul(q[1], _mul(x, y))),
        _mul(q[2], _mul(y, y)),
    )


# ------------------------------- input conversion -------------------------------


def to_fraction(x: float | int | Fraction | str, *, name: str = "value") -> Fraction:
    """Exact rational value of a tolerance parameter.

    Floats are interpreted through their shortest decimal representation, so
    that ``1e-10`` means exactly ``1/10**10``.  Raises ``ValueError`` if ``x``
    is not a finite number.
    """
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    try:
        return Fraction(str(x))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{name} must be a finite number, not {x!r}.") from None


def _input_numbers(
    values: Sequence[object], tol: Fraction, *, offset: int, n_inputs: int
) -> tuple[list[Num], int]:
    """
    Input quantities for one group of coefficients sharing a scale.

    ``values`` are exact ratios ``(numerator, denominator)`` or numbers accepted
    by :func:`exact_ratios`.  Returns the quantities and the positive integer
    ``k`` such that ``v = k * coefficient``.
    """
    ratios = [
        v if isinstance(v, tuple) else exact_ratios([v], operation="evaluator")[0] for v in values
    ]
    den = lcm(*(d for _, d in ratios))
    ints = [n * (den // d) for n, d in ratios]
    scale = max(abs(n) for n in ints)
    tn, td = tol.numerator, tol.denominator
    radius = tn * scale
    out: list[Num] = []
    for k, n in enumerate(ints):
        gradient = [radius if j == offset + k else 0 for j in range(n_inputs)]
        out.append((td * n, gradient, radius, 0))
    return out, den * td


def _int_rank(rows: Sequence[Sequence[int]]) -> int:
    """Rank of a small integer matrix (fraction-free Gaussian elimination)."""
    m = [list(r) for r in rows]
    rank = 0
    for col in range(len(m[0])):
        pivot = next((i for i in range(rank, len(m)) if m[i][col] != 0), None)
        if pivot is None:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        prow = m[rank]
        pval = prow[col]
        for i in range(rank + 1, len(m)):
            row = m[i]
            fac = row[col]
            if fac:
                m[i] = [pval * a - fac * b for a, b in zip(row, prow, strict=True)]
        rank += 1
        if rank == len(m):
            break
    return rank


# ---------------------------------- evaluators ----------------------------------


class _Evaluator:
    """Caching and decision logic shared by the evaluators below."""

    def __init__(self, band: Fraction) -> None:
        if band < 1:
            raise ValueError("band must be >= 1.")
        self._band = band
        self._cache: dict[str, Num] = {}
        self._outcomes: dict[str, TestOutcome] = {}
        self._twin: _Evaluator | None = None

    def _taylor_twin(self) -> _Evaluator:
        """The same evaluator with every input coefficient replaced by a :class:`_Taylor`."""
        raise NotImplementedError

    def _taylor_components(self, name: str) -> list[_Taylor]:
        """Exact Taylor expansions of the components of the test ``name``."""
        if self._twin is None:
            self._twin = self._taylor_twin()
        return cast(list[_Taylor], self._twin._components(name))

    def _get(self, name: str, build: Callable[[], Num]) -> Num:
        try:
            return self._cache[name]
        except KeyError:
            val = build()
            self._cache[name] = val
            return val

    def _components(self, name: str) -> list[Num]:
        raise KeyError(name)

    @staticmethod
    def _delta(t: Num) -> int:
        """Bound ``Delta = omega + rho`` on the change of the quantity over the box."""
        return t[2] + t[3]

    def _decide(self, v: int, delta: int) -> tuple[Status, float]:
        """Status and margin of a value ``v`` that changes by at most ``delta`` on the box."""
        if v == 0:
            return Status.ZERO, 0.0
        av = abs(v)
        if delta == 0:
            return Status.NONZERO, inf
        try:
            margin = av / delta
        except OverflowError:
            margin = inf
        bn, bd = self._band.numerator, self._band.denominator
        if av * bd > bn * delta:
            return Status.NONZERO, margin
        if av * bn <= bd * delta:
            return Status.ZERO, margin
        return Status.BORDERLINE, margin

    def outcome(self, name: str) -> TestOutcome:
        """Evaluate (once) the test called ``name``."""
        cached = self._outcomes.get(name)
        if cached is not None:
            return cached

        best_status = Status.ZERO
        best_margin = -1.0
        sign = 0
        exact_nonzero = False
        signs_seen: set[int] = set()
        certified: list[int] = []
        taylor: list[_Taylor] | None = None
        bound = "propagated"
        for k, t in enumerate(self._components(name)):
            used = self._delta(t)
            status, margin = self._decide(t[0], used)
            if status is not Status.NONZERO and self._decide(t[0], t[2])[0] is not status:
                # The first-order term alone would decide otherwise, so the higher-order part
                # of Delta matters: use the bound of the exact Taylor expansion (never larger).
                if taylor is None:
                    taylor = self._taylor_components(name)
                used = min(taylor[k].bound(), used)
                status, margin = self._decide(t[0], used)
                bound = "taylor"
            if t[0] != 0:
                exact_nonzero = True
                if margin > best_margin:
                    best_margin = margin
                    sign = 1 if t[0] > 0 else -1
                if status is not Status.ZERO:
                    signs_seen.add(1 if t[0] > 0 else -1)
            # |v| > bound: the component has the sign of v at every point of the box.
            certified.append((1 if t[0] > 0 else -1) if abs(t[0]) > used else 0)
            if status is Status.NONZERO:
                best_status = Status.NONZERO
            elif status is Status.BORDERLINE and best_status is Status.ZERO:
                best_status = Status.BORDERLINE

        out = TestOutcome(
            name=name,
            status=best_status,
            exact_nonzero=exact_nonzero,
            sign=sign,
            margin=max(best_margin, 0.0),
            sign_conflict=len(signs_seen) > 1,
            certified_signs=tuple(certified),
            bound=bound,
        )
        self._outcomes[name] = out
        return out


class JacobianEvaluator(_Evaluator):
    """
    Tests that only involve the conic ``Ax^2 + Bxy + Cy^2 + Dx + Ey + F``.

    Subclasses provide the quantities ``A`` ... ``F`` and ``_jac_factor``, the
    positive integer by which their stored values exceed the true ones.
    """

    A: Num
    B: Num
    C: Num
    D: Num
    E: Num
    F: Num
    _jac_factor: int

    @property
    def det_phi1(self) -> Num:
        return self._get(
            "det_phi1",
            lambda: _sub(_scale(4, _mul(self.A, self.C)), _mul(self.B, self.B)),
        )

    @property
    def det_phi2(self) -> Num:
        # det Phi2 = 2 [ A (4CF - E^2) + B (DE - BF) - C D^2 ]
        def build() -> Num:
            A, B, C, D, E, F = self.A, self.B, self.C, self.D, self.E, self.F
            t1 = _mul(A, _sub(_scale(4, _mul(C, F)), _mul(E, E)))
            t2 = _mul(B, _sub(_mul(D, E), _mul(B, F)))
            t3 = _mul(C, _mul(D, D))
            return _scale(2, _sub(_add(t1, t2), t3))

        return self._get("det_phi2", build)

    def _components(self, name: str) -> list[Num]:
        if name == "det_phi1":
            return [self.det_phi1]
        if name == "det_phi2":
            return [self.det_phi2]
        if name == "jac_quadratic":
            return [self.A, self.B, self.C]
        if name == "jac_linear":
            return [self.D, self.E]
        if name == "jac_constant":
            return [self.F]
        if name == "jac_trace":
            return [_add(self.A, self.C)]
        if name == "degenerate_parabola":
            A, B, C, D, E = self.A, self.B, self.C, self.D, self.E
            return [
                _sub(_mul(B, D), _scale(2, _mul(A, E))),
                _sub(_scale(2, _mul(C, D)), _mul(B, E)),
            ]
        if name == "parallel_lines":
            # D^2 + E^2 - 4F(A + C)
            D, E = self.D, self.E
            return [
                _sub(
                    _add(_mul(D, D), _mul(E, E)),
                    _scale(4, _mul(self.F, _add(self.A, self.C))),
                )
            ]
        return super()._components(name)

    def exact_value(self, name: str) -> Fraction:
        """Exact value of ``A`` ... ``F``, ``det_phi1`` or ``det_phi2`` for the stored input."""
        num, den = self._ratio(name)
        return Fraction(num, den)

    def float_value(self, name: str) -> float:
        """Like :meth:`exact_value`, rounded to the nearest float (``+-inf`` on overflow)."""
        num, den = self._ratio(name)
        try:
            return num / den
        except OverflowError:
            return inf if num > 0 else -inf

    def _ratio(self, name: str) -> tuple[int, int]:
        degree = {"det_phi1": 2, "det_phi2": 3}.get(name, 1)
        t: Num = getattr(self, name)
        return t[0], self._jac_factor**degree

    def exact_phi_ranks(self) -> tuple[int, int]:
        """Exact ranks of ``(Phi1, Phi2)`` for the stored input."""
        a, b, c, d, e, f0 = (self.A[0], self.B[0], self.C[0], self.D[0], self.E[0], self.F[0])
        r1 = _int_rank([[2 * a, b], [b, 2 * c]])
        r2 = _int_rank([[2 * a, b, d], [b, 2 * c, e], [d, e, 2 * f0]])
        return r1, r2


class ConicEvaluator(JacobianEvaluator):
    """
    Tests for a conic given by six float coefficients ``(A, B, C, D, E, F)``.

    The perturbation box allows each coefficient to change by at most ``tol``
    times the largest absolute coefficient.
    """

    def __init__(self, coeffs: Sequence[object], *, tol: Fraction, band: Fraction) -> None:
        super().__init__(band)
        if tol < 0:
            raise ValueError("tol must be non-negative.")
        nums, factor = _input_numbers(coeffs, tol, offset=0, n_inputs=6)
        self.A, self.B, self.C, self.D, self.E, self.F = nums
        self._jac_factor = factor

    def _taylor_twin(self) -> ConicEvaluator:
        twin = ConicEvaluator.__new__(ConicEvaluator)
        _Evaluator.__init__(twin, self._band)
        twin._jac_factor = self._jac_factor
        for index, name in enumerate("ABCDEF"):
            t: Num = getattr(self, name)
            setattr(twin, name, _Taylor.coefficient(t[0], index, t[2]))
        return twin


class InvariantEvaluator(JacobianEvaluator):
    """
    Lazy, cached evaluation of the invariants of one map.

    Parameters
    ----------
    g, h:
        The five non-constant coefficients ``(a, b, c, d, e)`` of each component:
        exact ratios ``(numerator, denominator)`` or numbers accepted by
        :func:`exact_ratios`.
    tol:
        Relative size of the perturbation box (``0`` gives purely exact tests).
    band:
        Uncertainty band factor (``>= 1``).
    """

    def __init__(
        self,
        g: Sequence[object],
        h: Sequence[object],
        *,
        tol: Fraction,
        band: Fraction,
    ) -> None:
        super().__init__(band)
        if tol < 0:
            raise ValueError("tol must be non-negative.")
        gt, g_factor = _input_numbers(g, tol, offset=0, n_inputs=10)
        ht, h_factor = _input_numbers(h, tol, offset=5, n_inputs=10)
        # Stored values are these positive integers times the coefficients of g and of h.
        self._factors = (g_factor, h_factor)
        # The Jacobian coefficients are bilinear in (g, h).
        self._jac_factor = g_factor * h_factor
        self.a1, self.b1, self.c1, self.d1, self.e1 = gt
        self.a2, self.b2, self.c2, self.d2, self.e2 = ht

    def _taylor_twin(self) -> InvariantEvaluator:
        twin = InvariantEvaluator.__new__(InvariantEvaluator)
        _Evaluator.__init__(twin, self._band)
        twin._factors = self._factors
        twin._jac_factor = self._jac_factor
        for index, name in enumerate(("a1", "b1", "c1", "d1", "e1", "a2", "b2", "c2", "d2", "e2")):
            t: Num = getattr(self, name)
            setattr(twin, name, _Taylor.coefficient(t[0], index, t[2]))
        return twin

    # ----- Jacobian coefficients -----

    @property
    def A(self) -> Num:  # type: ignore[override]
        return self._get("A", lambda: _scale(2, _det2(self.a1, self.b1, self.a2, self.b2)))

    @property
    def B(self) -> Num:  # type: ignore[override]
        return self._get("B", lambda: _scale(4, _det2(self.a1, self.c1, self.a2, self.c2)))

    @property
    def C(self) -> Num:  # type: ignore[override]
        return self._get("C", lambda: _scale(2, _det2(self.b1, self.c1, self.b2, self.c2)))

    @property
    def D(self) -> Num:  # type: ignore[override]
        # 2 a1 e2 + d1 b2 - 2 a2 e1 - d2 b1
        return self._get(
            "D",
            lambda: _sub(
                _add(_scale(2, _mul(self.a1, self.e2)), _mul(self.d1, self.b2)),
                _add(_scale(2, _mul(self.a2, self.e1)), _mul(self.d2, self.b1)),
            ),
        )

    @property
    def E(self) -> Num:  # type: ignore[override]
        # 2 d1 c2 + b1 e2 - 2 d2 c1 - b2 e1
        return self._get(
            "E",
            lambda: _sub(
                _add(_scale(2, _mul(self.d1, self.c2)), _mul(self.b1, self.e2)),
                _add(_scale(2, _mul(self.d2, self.c1)), _mul(self.b2, self.e1)),
            ),
        )

    @property
    def F(self) -> Num:  # type: ignore[override]
        return self._get("F", lambda: _det2(self.d1, self.e1, self.d2, self.e2))

    # ----- vectors of invariants -----

    def _psi1_rows(self) -> tuple[list[Num], list[Num], list[Num]]:
        r1 = [_scale(2, self.a1), self.b1, _scale(2, self.a2), self.b2]
        r2 = [self.b1, _scale(2, self.c1), self.b2, _scale(2, self.c2)]
        r3 = [self.d1, self.e1, self.d2, self.e2]
        return r1, r2, r3

    def _psi1_minors(self) -> list[Num]:
        r1, r2, r3 = self._psi1_rows()
        out: list[Num] = []
        for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            m_jk = _det2(r1[j], r1[k], r2[j], r2[k])
            m_ik = _det2(r1[i], r1[k], r2[i], r2[k])
            m_ij = _det2(r1[i], r1[j], r2[i], r2[j])
            # Expansion along the third row.
            out.append(_add(_sub(_mul(r3[i], m_jk), _mul(r3[j], m_ik)), _mul(r3[k], m_ij)))
        return out

    def exact_ranks(self) -> tuple[int, int, int]:
        """Exact ranks of ``(Phi1, Phi2, Psi1)`` for the stored input."""
        r1, r2 = self.exact_phi_ranks()
        # The two components carry different integer scale factors; scaling
        # columns of Psi1 by nonzero numbers does not change its rank.
        rows = [[t[0] for t in row] for row in self._psi1_rows()]
        return r1, r2, _int_rank(rows)

    def _mixed_minors(self) -> list[Num]:
        out: list[Num] = []
        for gk, hk in ((self.a1, self.a2), (self.b1, self.b2), (self.c1, self.c2)):
            for gj, hj in ((self.d1, self.d2), (self.e1, self.e2)):
                out.append(_det2(gk, gj, hk, hj))
        return out

    def _components(self, name: str) -> list[Num]:
        if name == "psi1_minors":
            return self._psi1_minors()
        if name == "quadratic_parts":
            return [self.a1, self.b1, self.c1, self.a2, self.b2, self.c2]
        if name == "linear_parts":
            return [self.d1, self.e1, self.d2, self.e2]
        if name == "disc_quadratic":
            return [
                _sub(_mul(self.b1, self.b1), _scale(4, _mul(self.a1, self.c1))),
                _sub(_mul(self.b2, self.b2), _scale(4, _mul(self.a2, self.c2))),
            ]
        if name == "null_direction":
            x, y = self.E, _scale(-1, self.D)
            return [
                _quad_form((self.a1, self.b1, self.c1), x, y),
                _quad_form((self.a2, self.b2, self.c2), x, y),
            ]
        if name == "mixed_minors":
            return self._mixed_minors()
        if name == "hess_on_linear":
            return [
                _sub(_scale(2, _mul(self.a1, self.e1)), _mul(self.b1, self.d1)),
                _sub(_mul(self.b1, self.e1), _scale(2, _mul(self.c1, self.d1))),
                _sub(_scale(2, _mul(self.a2, self.e2)), _mul(self.b2, self.d2)),
                _sub(_mul(self.b2, self.e2), _scale(2, _mul(self.c2, self.d2))),
            ]
        return super()._components(name)


# ------------------------------- decision tree -------------------------------

# A decision tree is evaluated through two callbacks:
#   nonzero(name) -> bool   "is the invariant (vector) called `name` nonzero?"
#   sign(name)    -> int    sign of a scalar invariant already known to be nonzero
Nonzero = Callable[[str], bool]
Sign = Callable[[str], int]


def orbit_tree(nonzero: Nonzero, sign: Sign) -> tuple[str, str]:
    """
    The Farnik-Jelonek decision tree in terms of polynomial zero tests.

    Returns ``(complex_orbit_id, real_orbit_id)``.

    With ``J = Ax^2 + Bxy + Cy^2 + Dx + Ey + F`` the Jacobian of ``f``:

    * ``det Phi1 != 0``: ``f1`` if ``det Phi2 != 0``; otherwise ``f3`` if
      ``rank Psi1 = 3`` and ``f4`` if not.  Over R the sign of ``det Phi1``
      separates ``f1``/``f1_0`` and ``f4``/``f4_0``.
    * ``det Phi1 = 0``, ``(A, B, C) != 0`` (rank Phi1 = 1; the quadratic part of
      ``J`` is a square): ``f2`` if the critical set is a parabola; otherwise
      ``f5`` if ``rank Psi1 = 3`` (two parallel lines) and ``f6`` if not (a
      double line).
    * ``A = B = C = 0`` (the quadratic parts of ``g`` and ``h`` are proportional;
      ``q`` denotes a nonzero one, if any):

      - ``(D, E) != 0`` (the critical set is a line): ``f9`` if ``q`` is a square,
        ``f8`` if the direction of the critical line is a null direction of ``q``,
        ``f7`` otherwise (``f7_0`` over R when ``q`` is definite);
      - ``D = E = 0``, ``F != 0`` (no critical points): ``f10`` if ``q != 0``,
        else ``f12``;
      - ``J = 0``: without quadratic part ``f16`` (non-constant) or ``f17``;
        with ``q != 0``: ``f11`` if the two components are not proportional up
        to constants (rank Phi4 = 2); otherwise ``f13`` (``f13_0``) if ``q`` is
        not a square, ``f14`` if the linear part of the nonzero component does
        not divide ``q``, and ``f15`` in the remaining case.

    Choice of the tests.  Each test is used only on the branch where the earlier
    ones vanish, and is chosen to vanish to first order there:

    * When ``det Phi1 = 0`` and ``A != 0``, ``det Phi2 = -(BD - 2AE)^2 / (2A)``.
      The parabola test therefore uses ``(BD - 2AE, 2CD - BE)``, which vanishes
      iff ``(D, E)`` is in the range of Phi1, i.e. iff ``det Phi2 = 0``.
    * ``rank Phi2`` (2 for ``f5``, 1 for ``f6``) is replaced by ``rank Psi1`` (3 for
      ``f5``, 2 for ``f6``); both ranks are constant on orbits.
    * For a square ``q = k*m^2`` a linear form ``l = d x + e y`` divides ``q`` iff
      the Hessian of ``q`` annihilates ``(e, -d)``; ``q(e, -d) = k*m(e, -d)^2``
      would vanish to second order.
    * The sign of the discriminant of ``q`` is read from the discriminants of the
      quadratic parts of ``g`` and ``h``; they have the same sign whenever both
      are nonzero and the parts are proportional.
    """
    if nonzero("det_phi1"):
        elliptic = sign("det_phi1") > 0
        if nonzero("det_phi2"):
            return "f1", ("f1_0" if elliptic else "f1")
        if nonzero("psi1_minors"):
            return "f3", "f3"
        return "f4", ("f4_0" if elliptic else "f4")

    if nonzero("jac_quadratic"):
        if nonzero("degenerate_parabola"):
            return "f2", "f2"
        if nonzero("psi1_minors"):
            return "f5", "f5"
        return "f6", "f6"

    if nonzero("jac_linear"):
        if not nonzero("disc_quadratic"):
            return "f9", "f9"
        if nonzero("null_direction"):
            return "f7", ("f7" if sign("disc_quadratic") > 0 else "f7_0")
        return "f8", "f8"

    if nonzero("jac_constant"):
        if nonzero("quadratic_parts"):
            return "f10", "f10"
        return "f12", "f12"

    if not nonzero("quadratic_parts"):
        if nonzero("linear_parts"):
            return "f16", "f16"
        return "f17", "f17"
    if nonzero("mixed_minors"):
        return "f11", "f11"
    if nonzero("disc_quadratic"):
        return "f13", ("f13" if sign("disc_quadratic") > 0 else "f13_0")
    if nonzero("hess_on_linear"):
        return "f14", "f14"
    return "f15", "f15"


def conic_tree(nonzero: Nonzero, sign: Sign) -> tuple[str, str]:
    """
    Type of the conic ``Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0``.

    Returns ``(kind over C, kind over R)`` as values of
    :class:`quadplane.conic.ConicKind`.  The tests are the classical ones:
    ``det Phi1 = 4AC - B^2`` (type of the quadratic part), ``det Phi2`` (zero iff
    the conic is degenerate), the sign of ``(A + C) det Phi2`` (real or imaginary
    ellipse) and the sign of ``D^2 + E^2 - 4F(A + C)`` (real, coincident or
    imaginary parallel lines).  When the quadratic part is a square, degeneracy
    is tested with ``(BD - 2AE, 2CD - BE)`` instead of ``det Phi2`` (see
    :func:`orbit_tree`).
    """
    if not nonzero("jac_quadratic"):
        if nonzero("jac_linear"):
            return "line", "line"
        if nonzero("jac_constant"):
            return "empty", "empty"
        return "plane", "plane"

    if nonzero("det_phi1"):
        if sign("det_phi1") < 0:  # B^2 - 4AC > 0
            if nonzero("det_phi2"):
                return "hyperbola", "hyperbola"
            return "intersecting_lines", "intersecting_lines"
        if not nonzero("det_phi2"):
            return "intersecting_lines", "point"
        if sign("jac_trace") * sign("det_phi2") < 0:
            return "ellipse", "ellipse"
        return "ellipse", "empty"

    if nonzero("degenerate_parabola"):
        return "parabola", "parabola"
    if not nonzero("parallel_lines"):
        return "double_line", "double_line"
    if sign("parallel_lines") > 0:
        return "parallel_lines", "parallel_lines"
    return "parallel_lines", "empty"


# --------------------------- signs of the tests on the orbits ---------------------------

#: The tests of :func:`orbit_tree` and :func:`conic_tree`, in the order in which
#: :func:`excluded_orbits` compares them with the orbits.
SIGN_TESTS: tuple[str, ...] = (
    "det_phi1",
    "det_phi2",
    "jac_quadratic",
    "degenerate_parabola",
    "psi1_minors",
    "jac_linear",
    "jac_constant",
    "jac_trace",
    "parallel_lines",
    "quadratic_parts",
    "linear_parts",
    "disc_quadratic",
    "null_direction",
    "mixed_minors",
    "hess_on_linear",
)

# The real orbits on which every component of a test vanishes at every map ("0"), is >= 0 at every
# map ("+") or is <= 0 at every map ("-").  On the orbits not listed for a test, each component of
# the test takes both signs.  Proofs: docs/method.md, "Signs of the tests on the orbits"; the
# table is checked in tests/test_consistency.py.
_VANISHES = {
    "det_phi1": "f2 f5 f6 f7 f7_0 f8 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "det_phi2": "f3 f4 f4_0 f5 f6 f7 f7_0 f8 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "jac_quadratic": "f7 f7_0 f8 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "degenerate_parabola": "f5 f6 f7 f7_0 f8 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "psi1_minors": "f4 f4_0 f6 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "jac_linear": "f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "jac_constant": "f11 f13 f13_0 f14 f15 f16 f17",
    "jac_trace": "f7 f7_0 f8 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "parallel_lines": "f6 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "quadratic_parts": "f12 f16 f17",
    "linear_parts": "f17",
    "disc_quadratic": "f9 f10 f11 f12 f14 f15 f16 f17",
    "null_direction": "f5 f6 f8 f9 f10 f11 f12 f13 f13_0 f14 f15 f16 f17",
    "mixed_minors": "f12 f13 f13_0 f14 f15 f16 f17",
    "hess_on_linear": "f11 f12 f15 f16 f17",
}
_NONNEGATIVE = {
    "det_phi1": "f1_0 f4_0",
    "parallel_lines": "f3 f4 f5 f7 f7_0 f8 f9",
    "disc_quadratic": "f1_0 f2 f4_0 f5 f6 f7 f8 f13",
}
_NONPOSITIVE = {
    "det_phi1": "f1 f3 f4",
    "parallel_lines": "f4_0",
    "disc_quadratic": "f7_0 f13_0",
}


def _sign_table() -> dict[str, dict[str, str]]:
    table: dict[str, dict[str, str]] = {oid: {} for oid in ORBIT_IDS_REAL}
    for mark, entries in (("0", _VANISHES), ("+", _NONNEGATIVE), ("-", _NONPOSITIVE)):
        for test, orbits in entries.items():
            for oid in orbits.split():
                table[oid][test] = mark
    return table


#: ``ORBIT_SIGNS[orbit][test]`` is ``"0"`` if every component of the test vanishes at
#: every real map of the orbit, ``"+"`` (``"-"``) if every component is ``>= 0``
#: (``<= 0``) there.  A test that is missing takes both signs on the orbit.
ORBIT_SIGNS: dict[str, dict[str, str]] = _sign_table()

#: Type of the critical set of the maps of each real orbit, as the pair
#: ``(type over C, type over R)`` returned by :func:`conic_tree`.
CRITICAL_SET_TYPES: dict[str, tuple[str, str]] = {
    "f1": ("hyperbola", "hyperbola"),
    "f1_0": ("ellipse", "ellipse"),
    "f2": ("parabola", "parabola"),
    "f3": ("intersecting_lines", "intersecting_lines"),
    "f4": ("intersecting_lines", "intersecting_lines"),
    "f4_0": ("intersecting_lines", "point"),
    "f5": ("parallel_lines", "parallel_lines"),
    "f6": ("double_line", "double_line"),
    **dict.fromkeys(("f7", "f7_0", "f8", "f9"), ("line", "line")),
    **dict.fromkeys(("f10", "f12"), ("empty", "empty")),
    **dict.fromkeys(("f11", "f13", "f13_0", "f14", "f15", "f16", "f17"), ("plane", "plane")),
}


# Pairs of components whose product is >= 0 or <= 0 at every map of the orbit, for the
# pairs of components that take both signs on the orbit.  Proofs: docs/method.md, "Signs of
# the tests on the orbits"; the relations are checked in tests/test_consistency.py.
_SEMIDEFINITE_QUADRATIC_PART = (  # the quadratic part of J is semidefinite
    "jac_quadratic[0]*jac_quadratic[2] >= 0",
    "jac_quadratic[0]*jac_trace[0] >= 0",
    "jac_quadratic[2]*jac_trace[0] >= 0",
)
# f1_0: (A + C) det Phi2 < 0, the critical set is a real ellipse; f2: 2A det Phi2 = -(BD - 2AE)^2.
_SIGN_OF_DET_PHI2 = (
    "det_phi2[0]*jac_quadratic[0] <= 0",
    "det_phi2[0]*jac_quadratic[2] <= 0",
    "det_phi2[0]*jac_trace[0] <= 0",
)
_SEMIDEFINITE_JACOBIAN = (  # J is a constant times a sum of squares of affine functions
    "jac_quadratic[0]*jac_constant[0] >= 0",
    "jac_quadratic[2]*jac_constant[0] >= 0",
    "jac_constant[0]*jac_trace[0] >= 0",
)
_HESSIANS = ("hess_on_linear[0]*hess_on_linear[2] >= 0", "hess_on_linear[1]*hess_on_linear[3] >= 0")
_SEMIDEFINITE_FORMS = (  # the quadratic parts of g and h are semidefinite
    "quadratic_parts[0]*quadratic_parts[2] >= 0",
    "quadratic_parts[3]*quadratic_parts[5] >= 0",
)
_MIXED_AC = ("mixed_minors[0]*mixed_minors[4] >= 0", "mixed_minors[1]*mixed_minors[5] >= 0")
_MIXED_AB_BC = ("mixed_minors[0]*mixed_minors[3] >= 0", "mixed_minors[2]*mixed_minors[5] >= 0")
_MIXED_SQUARE = (
    *_MIXED_AC,
    *_MIXED_AB_BC,
    "mixed_minors[1]*mixed_minors[2] >= 0",
    "mixed_minors[3]*mixed_minors[4] >= 0",
)
_PAIRS = {
    "f1_0": (*_SEMIDEFINITE_QUADRATIC_PART, *_SIGN_OF_DET_PHI2),
    "f2": (*_SEMIDEFINITE_QUADRATIC_PART, *_SIGN_OF_DET_PHI2),
    "f4_0": (
        *_SEMIDEFINITE_QUADRATIC_PART,
        *_SEMIDEFINITE_JACOBIAN,
        *_HESSIANS,
        *_MIXED_AB_BC,
        "degenerate_parabola[0]*hess_on_linear[0] >= 0",
        "degenerate_parabola[0]*hess_on_linear[2] >= 0",
        "degenerate_parabola[1]*hess_on_linear[1] >= 0",
        "degenerate_parabola[1]*hess_on_linear[3] >= 0",
    ),
    "f5": _SEMIDEFINITE_QUADRATIC_PART,
    "f6": (*_SEMIDEFINITE_QUADRATIC_PART, *_SEMIDEFINITE_JACOBIAN, *_HESSIANS, *_MIXED_AB_BC),
    "f7_0": (
        *_SEMIDEFINITE_FORMS,
        *_MIXED_AC,
        "quadratic_parts[0]*null_direction[0] >= 0",
        "quadratic_parts[2]*null_direction[0] >= 0",
        "quadratic_parts[3]*null_direction[1] >= 0",
        "quadratic_parts[5]*null_direction[1] >= 0",
    ),
    "f9": (*_SEMIDEFINITE_FORMS, *_MIXED_AC),
    "f10": (*_SEMIDEFINITE_FORMS, *_HESSIANS, *_MIXED_SQUARE),
    "f11": (*_SEMIDEFINITE_FORMS, *_MIXED_SQUARE),
    "f13": _HESSIANS,
    "f13_0": (*_SEMIDEFINITE_FORMS, *_HESSIANS),
    "f14": (*_SEMIDEFINITE_FORMS, *_HESSIANS),
    "f15": _SEMIDEFINITE_FORMS,
}

Component = tuple[str, int]


def _component(text: str) -> Component:
    """``"test[i]"`` as the pair ``("test", i)``."""
    name, index = text.rstrip("]").split("[")
    return name, int(index)


def _pair_table() -> dict[str, tuple[tuple[Component, Component, str], ...]]:
    table: dict[str, tuple[tuple[Component, Component, str], ...]] = {}
    for oid in ORBIT_IDS_REAL:
        rows = []
        for relation in _PAIRS.get(oid, ()):
            product, sign = relation.split(" ")[0], relation.split(" ")[1]
            first, second = product.split("*")
            rows.append((_component(first), _component(second), "+" if sign == ">=" else "-"))
        table[oid] = tuple(rows)
    return table


#: ``ORBIT_PAIR_SIGNS[orbit]`` lists triples ``((test, i), (test2, j), mark)``: the product of
#: component ``i`` of ``test`` and component ``j`` of ``test2`` is ``>= 0`` (mark ``"+"``) or
#: ``<= 0`` (mark ``"-"``) at every real map of the orbit, although each of the two components
#: takes both signs there.
ORBIT_PAIR_SIGNS: dict[str, tuple[tuple[Component, Component, str], ...]] = _pair_table()


# Products of three components with a fixed sign at every map of the orbit, for components that
# take both signs on the orbit and of which no two form a pair of ORBIT_PAIR_SIGNS.  Proofs:
# polynomial identities checked in tests/test_consistency.py.
_TRIPLES = {
    "f4": """
        degenerate_parabola[0]*disc_quadratic[0]*hess_on_linear[0] <= 0
        degenerate_parabola[0]*disc_quadratic[1]*hess_on_linear[2] <= 0
        degenerate_parabola[1]*disc_quadratic[0]*hess_on_linear[1] <= 0
        degenerate_parabola[1]*disc_quadratic[1]*hess_on_linear[3] <= 0
        jac_quadratic[0]*degenerate_parabola[0]*mixed_minors[0] >= 0
        jac_quadratic[0]*degenerate_parabola[1]*mixed_minors[2] >= 0
        jac_quadratic[2]*degenerate_parabola[0]*mixed_minors[3] >= 0
        jac_quadratic[2]*degenerate_parabola[1]*mixed_minors[5] >= 0
    """,
    "f4_0": """
        degenerate_parabola[0]*jac_constant[0]*mixed_minors[0] <= 0
        degenerate_parabola[0]*jac_constant[0]*mixed_minors[3] <= 0
        degenerate_parabola[0]*jac_trace[0]*mixed_minors[0] <= 0
        degenerate_parabola[0]*jac_trace[0]*mixed_minors[3] <= 0
        degenerate_parabola[1]*jac_constant[0]*mixed_minors[2] <= 0
        degenerate_parabola[1]*jac_constant[0]*mixed_minors[5] <= 0
        degenerate_parabola[1]*jac_trace[0]*mixed_minors[2] <= 0
        degenerate_parabola[1]*jac_trace[0]*mixed_minors[5] <= 0
        jac_constant[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_constant[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[5]*hess_on_linear[3] <= 0
        jac_quadratic[0]*degenerate_parabola[0]*mixed_minors[0] <= 0
        jac_quadratic[0]*degenerate_parabola[0]*mixed_minors[3] <= 0
        jac_quadratic[0]*degenerate_parabola[1]*mixed_minors[2] <= 0
        jac_quadratic[0]*degenerate_parabola[1]*mixed_minors[5] <= 0
        jac_quadratic[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_quadratic[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_quadratic[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_quadratic[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_quadratic[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_quadratic[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_quadratic[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_quadratic[0]*mixed_minors[5]*hess_on_linear[3] <= 0
        jac_quadratic[2]*degenerate_parabola[0]*mixed_minors[0] <= 0
        jac_quadratic[2]*degenerate_parabola[0]*mixed_minors[3] <= 0
        jac_quadratic[2]*degenerate_parabola[1]*mixed_minors[2] <= 0
        jac_quadratic[2]*degenerate_parabola[1]*mixed_minors[5] <= 0
        jac_quadratic[2]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_quadratic[2]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_quadratic[2]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_quadratic[2]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_quadratic[2]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_quadratic[2]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_quadratic[2]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_quadratic[2]*mixed_minors[5]*hess_on_linear[3] <= 0
        jac_trace[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_trace[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_trace[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_trace[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_trace[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_trace[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_trace[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_trace[0]*mixed_minors[5]*hess_on_linear[3] <= 0
    """,
    "f6": """
        jac_constant[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_constant[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[5]*hess_on_linear[3] <= 0
        jac_quadratic[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_quadratic[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_quadratic[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_quadratic[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_quadratic[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_quadratic[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_quadratic[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_quadratic[0]*mixed_minors[5]*hess_on_linear[3] <= 0
        jac_quadratic[2]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_quadratic[2]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_quadratic[2]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_quadratic[2]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_quadratic[2]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_quadratic[2]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_quadratic[2]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_quadratic[2]*mixed_minors[5]*hess_on_linear[3] <= 0
        jac_trace[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_trace[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_trace[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_trace[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_trace[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_trace[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_trace[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_trace[0]*mixed_minors[5]*hess_on_linear[3] <= 0
    """,
    "f7": """
        psi1_minors[0]*quadratic_parts[0]*mixed_minors[0] <= 0
        psi1_minors[0]*quadratic_parts[1]*mixed_minors[2] <= 0
        psi1_minors[0]*quadratic_parts[2]*mixed_minors[4] <= 0
        psi1_minors[1]*quadratic_parts[0]*mixed_minors[1] <= 0
        psi1_minors[1]*quadratic_parts[1]*mixed_minors[3] <= 0
        psi1_minors[1]*quadratic_parts[2]*mixed_minors[5] <= 0
        psi1_minors[2]*quadratic_parts[3]*mixed_minors[0] >= 0
        psi1_minors[2]*quadratic_parts[4]*mixed_minors[2] >= 0
        psi1_minors[2]*quadratic_parts[5]*mixed_minors[4] >= 0
        psi1_minors[3]*quadratic_parts[3]*mixed_minors[1] >= 0
        psi1_minors[3]*quadratic_parts[4]*mixed_minors[3] >= 0
        psi1_minors[3]*quadratic_parts[5]*mixed_minors[5] >= 0
    """,
    "f7_0": """
        psi1_minors[0]*null_direction[0]*mixed_minors[0] >= 0
        psi1_minors[0]*null_direction[0]*mixed_minors[4] >= 0
        psi1_minors[0]*quadratic_parts[0]*mixed_minors[0] >= 0
        psi1_minors[0]*quadratic_parts[0]*mixed_minors[4] >= 0
        psi1_minors[0]*quadratic_parts[1]*mixed_minors[2] >= 0
        psi1_minors[0]*quadratic_parts[2]*mixed_minors[0] >= 0
        psi1_minors[0]*quadratic_parts[2]*mixed_minors[4] >= 0
        psi1_minors[1]*null_direction[0]*mixed_minors[1] >= 0
        psi1_minors[1]*null_direction[0]*mixed_minors[5] >= 0
        psi1_minors[1]*quadratic_parts[0]*mixed_minors[1] >= 0
        psi1_minors[1]*quadratic_parts[0]*mixed_minors[5] >= 0
        psi1_minors[1]*quadratic_parts[1]*mixed_minors[3] >= 0
        psi1_minors[1]*quadratic_parts[2]*mixed_minors[1] >= 0
        psi1_minors[1]*quadratic_parts[2]*mixed_minors[5] >= 0
        psi1_minors[2]*null_direction[1]*mixed_minors[0] <= 0
        psi1_minors[2]*null_direction[1]*mixed_minors[4] <= 0
        psi1_minors[2]*quadratic_parts[3]*mixed_minors[0] <= 0
        psi1_minors[2]*quadratic_parts[3]*mixed_minors[4] <= 0
        psi1_minors[2]*quadratic_parts[4]*mixed_minors[2] <= 0
        psi1_minors[2]*quadratic_parts[5]*mixed_minors[0] <= 0
        psi1_minors[2]*quadratic_parts[5]*mixed_minors[4] <= 0
        psi1_minors[3]*null_direction[1]*mixed_minors[1] <= 0
        psi1_minors[3]*null_direction[1]*mixed_minors[5] <= 0
        psi1_minors[3]*quadratic_parts[3]*mixed_minors[1] <= 0
        psi1_minors[3]*quadratic_parts[3]*mixed_minors[5] <= 0
        psi1_minors[3]*quadratic_parts[4]*mixed_minors[3] <= 0
        psi1_minors[3]*quadratic_parts[5]*mixed_minors[1] <= 0
        psi1_minors[3]*quadratic_parts[5]*mixed_minors[5] <= 0
    """,
    "f8": """
        psi1_minors[0]*quadratic_parts[0]*mixed_minors[0] <= 0
        psi1_minors[0]*quadratic_parts[1]*mixed_minors[2] <= 0
        psi1_minors[0]*quadratic_parts[2]*mixed_minors[4] <= 0
        psi1_minors[1]*quadratic_parts[0]*mixed_minors[1] <= 0
        psi1_minors[1]*quadratic_parts[1]*mixed_minors[3] <= 0
        psi1_minors[1]*quadratic_parts[2]*mixed_minors[5] <= 0
        psi1_minors[2]*quadratic_parts[3]*mixed_minors[0] >= 0
        psi1_minors[2]*quadratic_parts[4]*mixed_minors[2] >= 0
        psi1_minors[2]*quadratic_parts[5]*mixed_minors[4] >= 0
        psi1_minors[3]*quadratic_parts[3]*mixed_minors[1] >= 0
        psi1_minors[3]*quadratic_parts[4]*mixed_minors[3] >= 0
        psi1_minors[3]*quadratic_parts[5]*mixed_minors[5] >= 0
    """,
    "f10": """
        jac_constant[0]*mixed_minors[0]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[0]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[1]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[1]*hess_on_linear[3] <= 0
        jac_constant[0]*mixed_minors[2]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[2]*hess_on_linear[3] <= 0
        jac_constant[0]*mixed_minors[3]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[3]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[4]*hess_on_linear[0] <= 0
        jac_constant[0]*mixed_minors[4]*hess_on_linear[2] <= 0
        jac_constant[0]*mixed_minors[5]*hess_on_linear[1] <= 0
        jac_constant[0]*mixed_minors[5]*hess_on_linear[3] <= 0
    """,
}


def _triple_table() -> dict[str, tuple[tuple[tuple[Component, Component, Component], str], ...]]:
    table: dict[str, tuple[tuple[tuple[Component, Component, Component], str], ...]] = {}
    for oid in ORBIT_IDS_REAL:
        rows = []
        for line in _TRIPLES.get(oid, "").split("\n"):
            if line.strip():
                product, relation = line.split()[0], line.split()[1]
                first, second, third = (_component(c) for c in product.split("*"))
                rows.append(((first, second, third), "+" if relation == ">=" else "-"))
        table[oid] = tuple(rows)
    return table


#: ``ORBIT_TRIPLE_SIGNS[orbit]`` lists pairs ``((c1, c2, c3), mark)``: the product of the three
#: components ``ci = (test, index)`` is ``>= 0`` (mark ``"+"``) or ``<= 0`` (mark ``"-"``) at every
#: real map of the orbit, although each component takes both signs there and no two of them form
#: a pair of :data:`ORBIT_PAIR_SIGNS`.
ORBIT_TRIPLE_SIGNS: dict[str, tuple[tuple[tuple[Component, Component, Component], str], ...]] = (
    _triple_table()
)


def excluded_orbits(
    ev: InvariantEvaluator, orbits: Iterable[str] = ORBIT_IDS_REAL
) -> dict[str, str]:
    """
    Those of the real ``orbits`` that contain no map of the perturbation box, with the reason.

    A component of a test whose absolute value exceeds its bound (margin > 1)
    has the same sign at every point of the box.  An orbit is excluded if such
    a component vanishes on the orbit or has the opposite sign there
    (:data:`ORBIT_SIGNS`), or if two or three such components have signs whose
    product has the opposite sign of the product on the orbit
    (:data:`ORBIT_PAIR_SIGNS`, :data:`ORBIT_TRIPLE_SIGNS`).  Only the tests that occur in
    these tables for the given orbits are evaluated.  The orbit of the stored
    input is never excluded, because the stored input lies in the box.
    """
    wanted = set(orbits)
    out: dict[str, str] = {}
    for oid in ORBIT_IDS_REAL:
        if oid in wanted:
            reason = _single_reason(ev, oid) or _pair_reason(ev, oid) or _triple_reason(ev, oid)
            if reason:
                out[oid] = reason
    return out


def _label(name: str, j: int) -> str:
    label = COMPONENTS[name][j]
    return f"({label})" if " " in label and not label.startswith(("det", "Psi1")) else label


def _single_reason(ev: InvariantEvaluator, oid: str) -> str | None:
    rules = ORBIT_SIGNS[oid]
    for name in SIGN_TESTS:
        rule = rules.get(name)
        if rule is None:
            continue
        for j, s in enumerate(ev.outcome(name).certified_signs):
            if s and (rule == "0" or (rule == "+" and s < 0) or (rule == "-" and s > 0)):
                label = COMPONENTS[name][j]
                if rule == "0":
                    return f"{label} != 0 on the box, but {label} = 0 on {oid}"
                box, orbit = ("> 0", "<= 0") if s > 0 else ("< 0", ">= 0")
                return f"{label} {box} on the box, but {label} {orbit} on {oid}"
    return None


def _triple_reason(ev: InvariantEvaluator, oid: str) -> str | None:
    for components, mark in ORBIT_TRIPLE_SIGNS[oid]:
        signs = [ev.outcome(name).certified_signs[j] for name, j in components]
        if signs[0] * signs[1] * signs[2] == (-1 if mark == "+" else 1):
            on_box = ", ".join(
                f"{COMPONENTS[name][j]} {'>' if s > 0 else '<'} 0"
                for (name, j), s in zip(components, signs, strict=True)
            )
            product = "*".join(_label(name, j) for name, j in components)
            return f"{on_box} on the box, but {product} {'>=' if mark == '+' else '<='} 0 on {oid}"
    return None


def _pair_reason(ev: InvariantEvaluator, oid: str) -> str | None:
    for (n1, j1), (n2, j2), mark in ORBIT_PAIR_SIGNS[oid]:
        s1 = ev.outcome(n1).certified_signs[j1]
        s2 = ev.outcome(n2).certified_signs[j2]
        if s1 * s2 == (-1 if mark == "+" else 1):
            first, second = COMPONENTS[n1][j1], COMPONENTS[n2][j2]
            product = f"{_label(n1, j1)}*{_label(n2, j2)} {'>=' if mark == '+' else '<='} 0"
            return (
                f"{first} {'>' if s1 > 0 else '<'} 0 and {second} {'>' if s2 > 0 else '<'} 0 "
                f"on the box, but {product} on {oid}"
            )
    return None


# ------------------------------ tree evaluations ------------------------------


@dataclass(frozen=True, slots=True)
class TreeEvaluation:
    """Outcome of evaluating a decision tree at a tolerance.

    Attributes
    ----------
    exact:
        Leaf reached with exact tests (the stored input itself).
    at_tolerance:
        Leaf reached when tests with status ZERO are taken as zero and all
        others as nonzero.
    borderline:
        ``True`` iff the way to ``at_tolerance`` used a BORDERLINE test.
    undecided_signs:
        Names of the tests whose sign was used on the way to ``at_tolerance``
        although it is not decided (see :class:`TestOutcome`).
    candidates:
        All leaves that can be reached when each BORDERLINE test is resolved
        either way and each undecided sign takes both values, together with
        ``exact`` and ``at_tolerance``.
    tests:
        The tests used on the way to ``at_tolerance``, in order.
    """

    exact: tuple[str, str]
    at_tolerance: tuple[str, str]
    borderline: bool
    undecided_signs: tuple[str, ...]
    candidates: frozenset[tuple[str, str]]
    tests: tuple[TestOutcome, ...]

    @property
    def uncertain(self) -> bool:
        """``True`` iff a BORDERLINE test or an undecided sign was used."""
        return self.borderline or bool(self.undecided_signs)


class _Branch(Exception):
    """Raised by the exploration callbacks when an undecided test is met."""

    def __init__(self, key: tuple[str, str]) -> None:
        super().__init__(key)
        self.key = key


def evaluate_tree(
    ev: _Evaluator,
    tree: Callable[[Nonzero, Sign], tuple[str, str]],
) -> TreeEvaluation:
    """Evaluate ``tree`` exactly, at tolerance, and enumerate the candidates."""
    exact = tree(lambda n: ev.outcome(n).exact_nonzero, lambda n: ev.outcome(n).sign)

    used: list[TestOutcome] = []
    undecided_signs: list[str] = []

    def record(name: str) -> TestOutcome:
        out = ev.outcome(name)
        if out not in used:
            used.append(out)
        return out

    def nonzero_tol(name: str) -> bool:
        return record(name).status is not Status.ZERO

    def sign_tol(name: str) -> int:
        out = record(name)
        decided = out.status is Status.NONZERO and not out.sign_conflict
        if not decided and name not in undecided_signs:
            undecided_signs.append(name)
        return out.sign

    at_tol = tree(nonzero_tol, sign_tol)
    borderline = any(t.status is Status.BORDERLINE for t in used)

    candidates: set[tuple[str, str]] = {exact, at_tol}
    if borderline or undecided_signs:
        candidates |= explore_tree(ev, tree)

    return TreeEvaluation(
        exact=exact,
        at_tolerance=at_tol,
        borderline=borderline,
        undecided_signs=tuple(undecided_signs),
        candidates=frozenset(candidates),
        tests=tuple(used),
    )


def explore_tree(
    ev: _Evaluator,
    tree: Callable[[Nonzero, Sign], tuple[str, str]],
    undecided: tuple[str, ...] = (),
) -> set[tuple[str, str]]:
    """
    All leaves reachable by resolving every undecided test both ways.

    The tests named in ``undecided`` are resolved both ways whatever their status.
    """
    leaves: set[tuple[str, str]] = set()
    stack: list[dict[tuple[str, str], int]] = [{}]
    while stack:
        choice = stack.pop()

        def nonzero(name: str, choice: dict[tuple[str, str], int] = choice) -> bool:
            out = ev.outcome(name)
            if out.status is not Status.BORDERLINE and name not in undecided:
                return out.status is Status.NONZERO
            key = (name, "zero?")
            if key not in choice:
                raise _Branch(key)
            return bool(choice[key])

        def sign(name: str, choice: dict[tuple[str, str], int] = choice) -> int:
            out = ev.outcome(name)
            if out.status is Status.NONZERO and not out.sign_conflict:
                return out.sign
            key = (name, "sign")
            if key not in choice:
                raise _Branch(key)
            return choice[key]

        try:
            leaves.add(tree(nonzero, sign))
        except _Branch as br:
            options = (1, 0) if br.key[1] == "zero?" else (1, -1)
            for opt in options:
                stack.append({**choice, br.key: opt})
    return leaves


# An exact rational number as (numerator, denominator), denominator > 0.
Ratio = tuple[int, int]


def exact_ratios(values: Iterable[object], *, operation: str) -> list[Ratio]:
    """
    The coefficients as exact rational numbers ``(numerator, denominator)``.

    * ``int``, ``Fraction``, ``Decimal`` and SymPy rationals are taken exactly;
    * a ``float`` (also a NumPy float) is taken as the binary64 number it is;
    * any other real number (for example ``sympy.sqrt(2)`` or a SymPy ``Float``)
      is first rounded to binary64 with ``float()``.

    Raises :class:`~quadplane.exceptions.InvalidMapError` naming the first
    coefficient that is not a finite real number.  Strings are not accepted.
    """
    out: list[Ratio] = []
    for v in values:
        if isinstance(v, numbers.Integral):
            out.append((int(v), 1))
        elif isinstance(v, float):
            if v != v or v in (inf, -inf):
                raise _not_finite(v, operation)
            out.append(v.as_integer_ratio())
        elif isinstance(v, Fraction):
            out.append((v.numerator, v.denominator))
        elif isinstance(v, Decimal):
            if not v.is_finite():
                raise _not_finite(v, operation)
            out.append(v.as_integer_ratio())
        elif getattr(v, "is_Rational", None) is True:  # SymPy Integer or Rational
            out.append((int(v.p), int(v.q)))  # type: ignore[attr-defined]
        elif isinstance(v, (str, bytes)):
            raise _not_real(v, operation)
        elif getattr(v, "is_infinite", None) is True:  # sympy.oo, -sympy.oo, sympy.zoo
            raise _not_finite(v, operation)
        else:
            try:
                x = float(v)  # type: ignore[arg-type]
            except OverflowError:
                x = inf
            except (TypeError, ValueError):
                raise _not_real(v, operation) from None
            if x != x:
                raise _not_finite(v, operation)
            if x in (inf, -inf):
                raise InvalidMapError(
                    f"The coefficient {_short(v)} is too large for floating-point arithmetic.",
                    hint="Give it as an int or a Fraction, which are used exactly.",
                    context={"operation": operation},
                )
            out.append(x.as_integer_ratio())
    return out


def _not_real(value: object, operation: str) -> InvalidMapError:
    return InvalidMapError(
        f"The coefficient {_short(value)} is not a real number.",
        hint=(
            "The coefficients must be real numbers: int, float, Fraction, Decimal or"
            " SymPy numbers (not strings)."
        ),
        context={"operation": operation},
    )


def _not_finite(value: object, operation: str) -> InvalidMapError:
    return InvalidMapError(
        f"The coefficient {_short(value)} is not a finite number.",
        hint="All coefficients must be finite real numbers.",
        context={"operation": operation},
    )


def ratio_to_float(ratio: Ratio) -> float:
    """Nearest float of ``numerator/denominator`` (``+-inf`` outside the float range)."""
    num, den = ratio
    try:
        return num / den
    except OverflowError:
        return inf if num > 0 else -inf


def finite_floats(values: Iterable[object]) -> list[float] | None:
    """Convert to finite floats; return ``None`` if that is impossible."""
    try:
        floats = [ratio_to_float(r) for r in exact_ratios(values, operation="finite_floats")]
    except InvalidMapError:
        return None
    return None if any(x in (inf, -inf) for x in floats) else floats


def _short(value: object, limit: int = 40) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


__all__ = [
    "COMPONENTS",
    "CRITICAL_SET_TYPES",
    "ORBIT_PAIR_SIGNS",
    "ORBIT_SIGNS",
    "ORBIT_TRIPLE_SIGNS",
    "SIGN_TESTS",
    "TEST_DESCRIPTIONS",
    "ConicEvaluator",
    "InvariantEvaluator",
    "JacobianEvaluator",
    "Status",
    "TestOutcome",
    "TreeEvaluation",
    "conic_tree",
    "evaluate_tree",
    "exact_ratios",
    "excluded_orbits",
    "finite_floats",
    "orbit_tree",
    "ratio_to_float",
    "to_fraction",
]
