# User guide

All examples on this page are run by the test suite. Those that use `Mode.EXACT`, `map_from_expr`,
`critical_values` or `discriminant` need SymPy.

## 1. Maps

A polynomial `a x^2 + b xy + c y^2 + d x + e y + f` is stored as `Coeffs(a, b, c, d, e, f)`, a map as
`QuadraticMap(g, h)`. Coefficients can be `int`, `float`, `fractions.Fraction`, `decimal.Decimal` or
SymPy numbers. A list of six numbers given in place of `Coeffs(...)` is converted.

```python
from fractions import Fraction
from quadplane import Coeffs, QuadraticMap

f = QuadraticMap(
    g=Coeffs(1, 0, 0, 0, 1, 0),  # x^2 + y
    h=Coeffs(0, 0, Fraction(1, 2), 1, 0, 0),  # y^2/2 + x
)
print(f)
print(f(2, 3))  # value at the point (2, 3)
print(f.J(2, 3))  # Jacobian determinant at (2, 3)

same = QuadraticMap.from_coeff_lists([1, 0, 0, 0, 1, 0], [0, 0, Fraction(1, 2), 1, 0, 0])
print(same == f)
```

```output
(x^2 + y, (1/2)*y^2 + x)
(7, Fraction(13, 2))
11
True
```

With SymPy a map can be built from formulas (strings or SymPy expressions). Products are written
with `*`, powers with `^` or `**`. Integers and fractions stay exact, decimal literals become
floats. Variables other than `x` and `y` are named with the arguments `x` and `y`.

```python
from quadplane import map_from_expr

print(map_from_expr("x^2 + y", "y^2/2 + x") == f)
print(map_from_expr("0.25*x*y - 1", "x + y"))
print(map_from_expr("s^2 + t", "t^2/2 + s", x="s", y="t") == f)
```

```output
True
(0.25*x*y - 1, x + y)
True
```

Equivalent maps are obtained with `Affine2` and `conjugate_map(f, L, R)`, which returns `L ∘ f ∘ R`.
The result is equivalent to `f` if `L` and `R` are invertible (`L.is_invertible()`); this is not
checked.

```python
from quadplane import Affine2, conjugate_map

L = Affine2.from_parts([[2, 1], [1, 1]], [3, -2])  # w -> A w + t
R = Affine2.from_parts([[1, -2], [3, 5]], [-1, 4])
f2 = conjugate_map(f, L, R)
print(f2)
print(f2(1, 1) == L.apply(*f(*R.apply(1, 1))))
```

```output
((13/2)*x^2 + 7*x*y + (41/2)*y^2 + 15*x + 36*y + 20, (11/2)*x^2 + 11*x*y + (33/2)*y^2 + 14*x + 27*y + 10)
True
```

## 2. Classification

```python
from quadplane import Field, Mode, classify

r = classify(f2)  # FLOAT mode, real equivalence
print(r)  # one-line summary
print(r.best_orbit_id(), r.confidence.value)

r = classify(f2, field=Field.COMPLEX, mode=Mode.EXACT)
print(r)
print(r.orbit_id_complex, r.orbit_id_real, r.confidence.value)
```

```output
orbit f1 over R (certified); stored input: f1
f1 certified
orbit f1 over C (exact)
f1 None exact
```

`field` selects the equivalence relation: `Field.REAL` (21 orbits) or `Field.COMPLEX` (17 orbits).
The coefficients are real in both cases; every normal form has rational coefficients, so a real map
is classified over C without restriction.

```python
g = map_from_expr("x^2 + y^2", "x")
print(
    classify(g, field=Field.REAL).best_orbit_id(), classify(g, field=Field.COMPLEX).best_orbit_id()
)
```

```output
f7_0 f7
```

### Exact mode

`Mode.EXACT` computes with rational numbers and gives no answer at a tolerance. It is needed for
critical values, discriminants and the lines of a degenerate critical set. For rational input the
default mode returns the same orbit as `exact_orbit_id()`, and in addition an answer at the
tolerance, which can be a different orbit. The input must consist of rational numbers; floats are
accepted only when they are binary fractions with a denominator of at most
`ClassifierConfig.exact_max_denominator` (default `2**20`), and are never rounded.

```python
from quadplane import ClassifierConfig, ExactConversionError

h = QuadraticMap(g=Coeffs(0.1, 0, 0, 0, 1, 0), h=Coeffs(0, 0, 1, 1, 0, 0))
try:
    classify(h, mode=Mode.EXACT)
except ExactConversionError as error:
    print(error.message)

# The stored value of 0.1 is the fraction 3602879701896397 / 2**55:
print(classify(h, ClassifierConfig(exact_max_denominator=2**55), mode=Mode.EXACT).best_orbit_id())
# To classify the map with the coefficient 1/10, say so:
h = QuadraticMap(g=Coeffs(Fraction(1, 10), 0, 0, 0, 1, 0), h=Coeffs(0, 0, 1, 1, 0, 0))
print(classify(h, mode=Mode.EXACT).best_orbit_id())
```

```output
Cannot convert the coefficients to rational numbers without rounding.
f1
f1
```

### Floating-point mode

`Mode.FLOAT` is the default. Its result has three parts: the reported orbit, the confidence, and
the orbit of the stored input. Exact numbers (`int`, `Fraction`, `Decimal`, SymPy rationals) are
never rounded; a `float` is the binary number it holds; other real numbers, such as
`sympy.sqrt(2)`, are rounded to the nearest float. See [float_mode.md](float_mode.md) for the
definitions.

```python
eps = 1e-13
k = QuadraticMap(g=Coeffs(1, 0, 0, 0, eps, 0), h=Coeffs(0, 0, 1, 0, 0, 0))  # (x^2 + eps*y, y^2)
r = classify(k)
print(r.orbit_id_real, r.confidence.value, r.exact_orbit_id_real, r.candidates)
print(r.is_certified(), r.is_numerical(), r.is_uncertain())

r = classify(k, ClassifierConfig(tol=1e-15))
print(r.orbit_id_real, r.confidence.value)
```

```output
f4 numerical f3 ('f3', 'f4')
False True False
f3 certified
```

### Certificate and diagnostics

```python
r = classify(f2, mode=Mode.EXACT)
cert = r.certificate.exact
print(cert.jacobian)
print(cert.det_phi1, cert.det_phi2)
print(cert.rank_phi1, cert.rank_phi2, cert.rank_psi1)

r = classify(f2)
print(r.certificate.float.det_phi1, r.certificate.float.det_phi2)
for test in r.diagnostics["tests"]:
    print(test["name"], test["status"], f"{test['margin']:.3g}")
```

```output
66*x^2 - 22*x*y - 220*y^2 + 22*x - 286*y - 99
-58564 1288408
2 3 3
-58564.0 1288408.0
det_phi1 nonzero 2.38e+08
det_phi2 nonzero 7.51e+07
```

### Families with parameters

`classify` needs numbers. The invariant functions use only additions, subtractions and
multiplications, so their arguments can also be SymPy expressions. For a family of maps this gives
the invariants as polynomials in the parameters.

```python
import sympy as sp
from quadplane import jacobian_coeffs, phi1_det, phi2_det

t = sp.symbols("t")
# the family (x^2 + y, y^2 + t*x)
family = QuadraticMap(g=Coeffs(1, 0, 0, 0, 1, 0), h=Coeffs(0, 0, 1, t, 0, 0))
j = jacobian_coeffs(family.g, family.h)
print(j)
print(phi1_det(j.a, j.b, j.c), "|", sp.factor(phi2_det(j.a, j.b, j.c, j.d, j.e, j.f)))
```

```output
4*x*y - t
-16 | 32*t
```

Here `det Φ1 < 0` for every `t`, and `det Φ2 = 0` only for `t = 0`. By the table in
[method.md](method.md) the map lies in the orbit `f1` for every `t ≠ 0`; the remaining member
`t = 0` is classified as usual (it is the normal form `f3`).

### Exact numbers in floating-point mode

```python
from decimal import Decimal

# 0.1*(x + 3y)^2 is a square (orbit f15); the floats 0.1, 0.6, 0.9 are not exactly these numbers.
zero = Coeffs(0, 0, 0, 0, 0, 0)
print(classify(QuadraticMap(g=Coeffs(0.1, 0.6, 0.9, 0, 0, 0), h=zero)))
tenths = Coeffs(Decimal("0.1"), Decimal("0.6"), Decimal("0.9"), 0, 0, 0)
print(classify(QuadraticMap(g=tenths, h=zero)))

# Integers beyond 2^53 are not rounded either: g - 10^17*h = x^2, so the map is in f6.
big = QuadraticMap(g=Coeffs(10**17 + 1, 10**17, 0, 0, 0, 0), h=Coeffs(1, 1, 0, 0, 0, 0))
print(classify(big))
print(classify(big, ClassifierConfig(tol=0)))
```

```output
orbit f15 over R (numerical); stored input: f13_0; candidates: f13_0, f15
orbit f15 over R (certified); stored input: f15
orbit f13 over R (numerical); stored input: f6; candidates: f6, f13
orbit f6 over R (certified); stored input: f6
```

In the third line the orbit of the input is `f6`; the reported orbit is `f13` because the
coefficients `10^17 + 1` and `10^17` differ by less than the tolerance.

## 3. The catalog of orbits

```python
from quadplane import ORBIT_IDS_COMPLEX, ORBIT_IDS_REAL, orbit_info, orbit_representative

print(len(ORBIT_IDS_COMPLEX), len(ORBIT_IDS_REAL))
print(orbit_representative("f7_0"))
info = orbit_info("f7_0", field=Field.REAL)
print(info.complex_orbit_id, info.dimension, info.mu, info.proper)
print(info.critical_set, "|", info.discriminant)
```

```output
17 21
(x^2 + y^2, x)
f7 10 2 True
line y = 0 | parabola u = v^2
```

The full table is in [orbits.md](orbits.md).

## 4. Critical set

The critical set `C(f) = {J(f) = 0}` is a conic. `critical_type` returns its type as a string,
`critical_analyze` a `ConicAnalysis` with more information, `critical_set` the conic itself.

`critical_type` and `critical_set` work in `Mode.FLOAT` unless `mode=Mode.EXACT` is given.
`critical_analyze` works in `Mode.EXACT` by default, because the lines of a degenerate conic are
only computed there; it then needs SymPy and rational coefficients. For a map with floating-point
coefficients call `critical_analyze(f, mode=Mode.FLOAT)`.

In FLOAT mode `critical_set(f)` returns a conic whose coefficients are the Jacobian coefficients
rounded to floats. Its own `analyze(mode=Mode.FLOAT)` therefore describes, and certifies, that
rounded conic. For the type of the critical set of the map `f` use `critical_analyze` or
`critical_type`: in FLOAT mode they report the type for the orbit that `classify` reports, in EXACT
mode they use the exact Jacobian.

```python
from quadplane import critical_analyze, critical_set, critical_type

print(critical_type(f2))  # FLOAT mode by default
a = critical_analyze(f2)  # EXACT mode by default
print(a)  # one-line summary
print(a.kind.value, a.confidence.value)
print(critical_set(f2, mode=Mode.EXACT).as_coeffs())
print(critical_analyze(f2, mode=Mode.FLOAT))

lines = critical_analyze(map_from_expr("x^2", "y^2 - y"))  # J = 2x(2y - 1)
print(lines.kind.value, [line.as_tuple() for line in lines.factors])

# J = 2x^2 - 4y^2: two lines with irrational slopes
irrational = critical_analyze(map_from_expr("x^2 + 2*y^2", "x*y"))
print(irrational.kind.value, irrational.factors, "|", irrational.notes)
```

```output
hyperbola
hyperbola over R (exact)
hyperbola exact
66*x^2 - 22*x*y - 220*y^2 + 22*x - 286*y - 99
hyperbola over R (certified)
intersecting_lines [(0, 2, -1), (1, 0, 0)]
intersecting_lines None | the equations of the lines do not have coefficients in Q
```

Possible types: `ellipse`, `hyperbola`, `parabola`, `intersecting_lines`, `parallel_lines`,
`double_line`, `line`, `point`, `empty`, `plane`. With `field=Field.REAL` the type describes the
set of real points; with `field=Field.COMPLEX` the complex conic. Over C, `hyperbola` and `ellipse`
are the same affine type (a smooth conic with two points at infinity); the two names are kept and
record the sign of `B^2 − 4AC`.

```python
c = map_from_expr("x^2 - y^2", "x*y")  # J = 2x^2 + 2y^2
print(critical_type(c, field=Field.REAL), critical_type(c, field=Field.COMPLEX))
```

```output
point intersecting_lines
```

## 5. Critical values and discriminant

Both functions require `Mode.EXACT` (the default for them) and return a `DiscriminantResult`
describing an algebraic set in the target plane with coordinates `(u, v) = (g, h)`:

- `critical_values(f)`: the Zariski closure of `f(C(f))`;
- `discriminant(f, field=Field.COMPLEX)`: the critical values together with the points at which `f`
  is not proper;
- `discriminant(f, field=Field.REAL)`: the same as `critical_values(f)`.

```python
from quadplane import critical_values, discriminant

m = map_from_expr("x^2 + y", "x*y")  # normal form f2
cv = critical_values(m)
print(cv)  # short summary
print(cv.kind.value, cv.degree)
print([p.as_expr() for p in cv.generators])
print(cv.singularities, cv.isolated_points)
```

```output
curve of degree 3, 1 singular point; ideal generated by 4*u**3 - 27*v**2
curve 3
[4*u**3 - 27*v**2]
((0, 0),) ()
```

`generators` are SymPy polynomials in `u`, `v` generating the ideal of all polynomials `p` such that
`J` divides `p(g, h)`. `(1,)` means the empty set. Several generators occur when the set is not a
single curve:

```python
n = map_from_expr("x^2 - x", "x*y")  # normal form f5, not proper
cv = critical_values(n)
print(cv.kind.value, [p.as_expr() for p in cv.generators])
print(cv.principal_curve.as_expr(), cv.isolated_points)

d = discriminant(n, field=Field.COMPLEX)
print([p.as_expr() for p in d.generators], d.factorization_QQ)
```

```output
curve [4*u**2 + u, 4*u*v + v]
4*u + 1 ((0, 0),)
[4*u**2 + u] (1, ((u, 1), (4*u + 1, 1)))
```

The set of critical values of `n` is the line `4u + 1 = 0` and the point `(0, 0)`; the complex
discriminant also contains the line `u = 0`.

The equations describe Zariski closures. For `(x^2, y^2)` the critical values over the reals are
the two half-lines `{u = 0, v ≥ 0}` and `{v = 0, u ≥ 0}`, while the result is the equation `uv = 0`:

```python
print([p.as_expr() for p in critical_values(map_from_expr("x^2", "y^2")).generators])
```

```output
[u*v]
```

Options are passed with `DiscriminantConfig`:

```python
from quadplane import DiscriminantConfig, critical_values_for_orbit

fast = critical_values(f2, cfg=DiscriminantConfig(compute_singularities=False))
print(fast.degree, fast.singularities)

table = critical_values_for_orbit("f7")  # stored result for a normal form
print(table.generators[0].as_expr(), table.fastpath_used)
```

```output
4 ()
4*u - v**2 True
```

## 6. Errors

The exceptions defined by the package derive from `QuadplaneError` and from a built-in exception:

| exception | also a | raised when |
|---|---|---|
| `InvalidMapError` | `ValueError` | the argument is not a `QuadraticMap`; a coefficient is not a finite real number (FLOAT mode); a formula is not a quadratic polynomial |
| `ExactConversionError` | `ValueError` | a coefficient is not a rational number (EXACT mode) |
| `MissingOptionalDependencyError` | `ImportError` | SymPy is needed but not installed |
| `NotSupportedError` | `ValueError` | unknown orbit identifier, field, mode or method; `Mode.FLOAT` requested for critical values |
| `DiscriminantComputationError` | `RuntimeError` | the elimination failed |

Every exception has a `message` and, where it helps, a `hint`; `str(error)` shows both. A value
outside its range in a configuration or helper object (a negative `tol`, a singular `Affine2` in
`inverse()`) raises a plain `ValueError`.

```python
from quadplane import InvalidMapError, NotSupportedError

try:
    classify(QuadraticMap(g=Coeffs(float("nan"), 0, 0, 0, 0, 0), h=Coeffs(0, 0, 0, 0, 0, 0)))
except InvalidMapError as error:
    print(error.code, "|", error.message)

try:
    critical_values(f2, mode=Mode.FLOAT)
except NotSupportedError as error:
    print(error.message)

try:
    orbit_representative("f18")
except NotSupportedError as error:
    print(error.message)

try:
    classify(f2, mode="exakt")
except NotSupportedError as error:
    print(error)
```

```output
invalid_map | The coefficient nan is not a finite number.
critical_values requires mode=exact.
Unknown orbit identifier: 'f18'.
Unknown mode: 'exakt'. (hint: Use Mode.FLOAT or Mode.EXACT (or the strings "float", "exact").)
```
