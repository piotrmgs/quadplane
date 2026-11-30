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
``Box(z, tol)`` consists of all real coefficient vectors ``z + d`` with
``|d_i| <= r_i``, where

    r_i = tol * s_g   for the coefficients of g,
    r_i = tol * s_h   for the coefficients of h,

and ``s_g`` (``s_h``) is the largest absolute value among the non-constant
coefficients of ``g`` (``h``).

Bound
-----
Write a perturbation as ``d_i = r_i u_i`` with ``|u_i| <= 1``.  Every quantity
``q`` that occurs while an invariant is evaluated is a polynomial in ``z`` and
is carried as ``(v, w, sigma, rho)``:

    v     = q(z)                                (exact value),
    w_i   = r_i * dq/dz_i (z)                   (exact gradient, forward differentiation),
    sigma = sum_i |w_i|                         (bound of the first-order change),
    rho  >= |q(z + d) - q(z) - sum_i w_i u_i|   for every ``z + d`` in the box.

A coefficient has ``rho = 0``.  With ``Delta(q) = sigma(q) + rho(q)`` the rules

    rho(a + b) = rho(a - b) = rho(a) + rho(b),        rho(k a) = |k| rho(a),
    rho(a b)   = |a(z)| rho(b) + |b(z)| rho(a) + Delta(a) Delta(b)

preserve the inequality in the last line: write ``a(z + d) = a(z) + w_a.u + e_a``
with ``|w_a.u| <= sigma(a)`` and ``|e_a| <= rho(a)``, likewise for ``b``, and
multiply out.  Consequently, for every ``z + d`` in the box,

    |p(z + d) - p(z)|  <=  Delta(p)  =  sigma(p) + rho(p).

The first-order term ``sigma(p) = sum_i r_i |dp/dz_i (z)|`` is exact and
``rho(p)`` bounds all higher-order terms.  As functions of ``tol``, ``sigma`` is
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

from .exceptions import InvalidMapError

# A quantity: (v, w, sigma, rho) as described in the module docstring.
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

    The sign of a test is *decided* if its status is NONZERO and
    ``sign_conflict`` is false; it is then the sign of every component that is
    not ZERO, at every point of the perturbation box.
    """

    __test__ = False  # not a pytest test class

    name: str
    status: Status
    exact_nonzero: bool
    sign: int
    margin: float
    sign_conflict: bool = False

    def as_dict(self) -> dict[str, object]:
        """Plain-dict form used in ``ClassificationResult.diagnostics``."""
        return {
            "name": self.name,
            "status": self.status.value,
            "exact_nonzero": self.exact_nonzero,
            "margin": self.margin,
        }


#: Mathematical meaning of the test names.
TEST_DESCRIPTIONS: dict[str, str] = {
    "det_phi1": "det Phi1 = 4AC - B^2",
    "jac_quadratic": "(A, B, C): quadratic coefficients of the Jacobian J",
    "det_phi2": "det Phi2",
    "degenerate_parabola": "(BD - 2AE, 2CD - BE): zero iff (D, E) lies in the range of Phi1",
    "psi1_minors": "the four 3x3 minors of Psi1",
    "jac_linear": "(D, E): linear coefficients of J",
    "jac_constant": "F: constant coefficient of J",
    "jac_trace": "A + C",
    "parallel_lines": "D^2 + E^2 - 4F(A + C)",
    "quadratic_parts": "the six quadratic coefficients of g and h",
    "linear_parts": "the four linear coefficients of g and h",
    "disc_quadratic": "discriminants b^2 - 4ac of the quadratic parts of g and h",
    "null_direction": "quadratic parts of g and h evaluated at the direction (E, -D)",
    "mixed_minors": "2x2 minors of Phi4 pairing a quadratic column with a linear column",
    "hess_on_linear": "(2ae - bd, be - 2cd) for g and for h: Hessian of the quadratic part "
    "applied to the direction (e, -d) of the linear part",
}


# ---------------------------------- arithmetic ----------------------------------


def _add(x: Num, y: Num) -> Num:
    w = [a + b for a, b in zip(x[1], y[1])]
    return (x[0] + y[0], w, sum(map(abs, w)), x[3] + y[3])


def _sub(x: Num, y: Num) -> Num:
    w = [a - b for a, b in zip(x[1], y[1])]
    return (x[0] - y[0], w, sum(map(abs, w)), x[3] + y[3])


def _mul(x: Num, y: Num) -> Num:
    xv, yv = x[0], y[0]
    w = [xv * b + yv * a for a, b in zip(x[1], y[1])]
    rho = abs(xv) * y[3] + abs(yv) * x[3] + (x[2] + x[3]) * (y[2] + y[3])
    return (xv * yv, w, sum(map(abs, w)), rho)


def _scale(k: int, x: Num) -> Num:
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
        """Bound ``Delta = sigma + rho`` on the change of the quantity over the box."""
        return t[2] + t[3]

    def _status(self, t: Num) -> tuple[Status, float]:
        v = t[0]
        if v == 0:
            return Status.ZERO, 0.0
        delta = self._delta(t)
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
        for t in self._components(name):
            status, margin = self._status(t)
            if t[0] != 0:
                exact_nonzero = True
                if margin > best_margin:
                    best_margin = margin
                    sign = 1 if t[0] > 0 else -1
                if status is not Status.ZERO:
                    signs_seen.add(1 if t[0] > 0 else -1)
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
        candidates |= _explore(ev, tree)

    return TreeEvaluation(
        exact=exact,
        at_tolerance=at_tol,
        borderline=borderline,
        undecided_signs=tuple(undecided_signs),
        candidates=frozenset(candidates),
        tests=tuple(used),
    )


def _explore(
    ev: _Evaluator,
    tree: Callable[[Nonzero, Sign], tuple[str, str]],
) -> set[tuple[str, str]]:
    """All leaves reachable by resolving every undecided test both ways."""
    leaves: set[tuple[str, str]] = set()
    stack: list[dict[tuple[str, str], int]] = [{}]
    while stack:
        choice = stack.pop()

        def nonzero(name: str, choice: dict[tuple[str, str], int] = choice) -> bool:
            out = ev.outcome(name)
            if out.status is not Status.BORDERLINE:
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
    "finite_floats",
    "orbit_tree",
    "ratio_to_float",
    "to_fraction",
]
