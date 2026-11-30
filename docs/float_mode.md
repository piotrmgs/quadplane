# The floating-point mode

This page states precisely what `classify(f, mode=Mode.FLOAT)` computes and what its three confidence
levels mean. The same rules apply to `critical_analyze(f, mode=Mode.FLOAT)` and to
`Conic.analyze(mode=Mode.FLOAT)`.

## Summary

1. Every coefficient is taken as the rational number it is (see "The stored input" below), so the
   invariants of the *stored* map can be computed exactly with integer arithmetic. This gives
   `exact_orbit_id_real` and `exact_orbit_id_complex`: the orbit of the map with exactly the stored
   coefficients. No tolerance is involved.
2. Each decision of the classification asks whether some polynomial `p` in the coefficients vanishes.
   For every such `p` the program computes a bound `Δ` on the change of `p` when the coefficients are
   perturbed by at most `tol`, and compares `|p|` with `Δ`.
3. The reported orbit is obtained by treating as zero every `p` that is small compared with `Δ`. The
   confidence level says how the reported orbit relates to the exact one.

## The stored input

No coefficient that is an exact number is rounded:

| type of the coefficient | value used |
|---|---|
| `int`, `fractions.Fraction`, `decimal.Decimal`, SymPy `Integer` and `Rational` | the number itself |
| `float` (also NumPy floats) | the binary64 number held by the float; `0.1` is `3602879701896397/2^55`, not 1/10 |
| other real numbers, for example `sympy.sqrt(2)` or a SymPy `Float` | the number rounded to binary64 by `float()` |

Strings, complex numbers, `nan` and infinities are rejected with `InvalidMapError`. The map with
these values is called the *stored input*; `exact_orbit_id_*`, `certified` and all statements below
refer to it. For rational input the orbit of the stored input is therefore the orbit that
`Mode.EXACT` returns, and SymPy is not needed for it. A decimal number typed as a float is not the
decimal number: write `Fraction("0.1")` or `Decimal("0.1")` if 1/10 is meant.

## The perturbation box

Let `z` be the ten non-constant coefficients of `f = (g, h)` as stored. The constant terms are
ignored: they only translate the target and never enter the invariants. Let `s_g` (`s_h`) be the
largest absolute value of a non-constant coefficient of `g` (of `h`). For `t ≥ 0`, `Box(z, t)` is the
set of all real coefficient vectors `z + d` with

- `|d_i| ≤ t·s_g` for the coefficients of `g`,
- `|d_i| ≤ t·s_h` for the coefficients of `h`.

The parameter `tol` of `ClassifierConfig` (default `1e-10`) is the value of `t` used by the tests:
it states how accurately the coefficients are assumed to be known, relative to the size of each
component.

## The bound

Let `p` be a polynomial in `z` with integer coefficients, given by a formula built from additions,
subtractions and multiplications. Write a perturbation as `d_i = r_i·u_i` with `|u_i| ≤ 1`, where
`r_i = t·s_g` or `t·s_h`. For `p` and for every intermediate quantity `q` of the formula (each is a
polynomial in `z`) the program computes:

```text
q(z)                                      the exact value
w_i = r_i · ∂q/∂z_i (z)                   the exact gradient (forward differentiation)
σ(q) = Σ_i |w_i|                          a bound of the first-order change
ρ(q) ≥ |q(z + d) − q(z) − Σ_i w_i·u_i|    for every z + d in Box(z, t)
```

A coefficient has `ρ = 0`. With `Δ(q) = σ(q) + ρ(q)`, the rules

```text
ρ(a ± b) = ρ(a) + ρ(b)
ρ(k·a)   = |k|·ρ(a)                                (k an integer constant)
ρ(a·b)   = |a(z)|·ρ(b) + |b(z)|·ρ(a) + Δ(a)·Δ(b)
```

keep the inequality for `ρ` valid: write `a(z + d) = a(z) + w_a·u + e_a` with `|w_a·u| ≤ σ(a)` and
`|e_a| ≤ ρ(a)`, do the same for `b`, and multiply out. Therefore, for every `z + d` in `Box(z, t)`,

```text
|p(z + d) − p(z)|  ≤  Δ(t)  =  σ(p) + ρ(p)
```

The first-order term `σ(p) = Σ_i r_i·|∂p/∂z_i (z)|` is computed exactly and is proportional to `t`.
The term `ρ(p)` bounds everything of higher order; it is a polynomial in `t` with non-negative
coefficients and without terms of degree 0 and 1. Hence `Δ(t)` is increasing, `Δ(0) = 0`, and
`Δ(t/b) ≤ Δ(t)/b` for every `b ≥ 1`. The rule for products uses the exact values `|a(z)|` and
`|b(z)|`, so `ρ` is small whenever the intermediate quantities are small, for example when all
coefficients of the Jacobian are small.

All quantities are integers after multiplying the coefficients of `g` and of `h` by their common
denominators (and `tol` by its denominator; a tolerance given as the float `1e-10` is read as the
decimal number `1/10^10`), so `p(z)`, `Δ` and the comparisons below involve no rounding. The result therefore does
not depend on the platform or on any numerical library.

## Outcome of one test

With `margin = |p(z)| / Δ(tol)` and `band = uncertainty_band` (default 5):

| status | condition | consequence |
|---|---|---|
| `nonzero` | `margin > band` | `p` is nonzero and has the same sign at every point of `Box(z, tol)` |
| `zero` | `margin ≤ 1/band` (in particular if `p(z) = 0`) | `p` cannot be distinguished from zero at this tolerance |
| `borderline` | otherwise | no decision |

A test that involves several polynomials ("some component is nonzero") is `nonzero` if one component
is, `zero` if all are, and `borderline` otherwise.

For small `tol` the term `ρ` is negligible, and `1/(tol·margin)` is the condition number
`Σ_i s_i |∂p/∂z_i| / |p|` of the zero test: `tol·margin` is, to first order, the distance from `z`
to the set `{p = 0}`, measured in the units of the box.

## Reported orbit and confidence

The decision tree ([method.md](method.md)) is evaluated three times.

- With the exact tests `p(z) ≠ 0`: the result is `exact_orbit_id_*`.
- With `zero` tests taken as zero and all other tests as nonzero: the result is the reported orbit
  `orbit_id_*`.
- If the second evaluation used an undecided test (defined below), with both possible outcomes of
  each such test: the results form `candidates` (which always contains the reported and the exact
  orbit).

Over the reals four pairs of orbits are separated by a sign: `f1`/`f1_0` and `f4`/`f4_0` by the sign
of `det Φ1`, `f7`/`f7_0` and `f13`/`f13_0` by the sign of the discriminant of the quadratic part.
The sign of a `nonzero` test is the sign of its exact value, and it is the same at every point of
`Box(z, tol)`. The discriminant test has two components, the discriminants of the quadratic parts
of `g` and of `h` (they have the same sign whenever the two parts are proportional and both
discriminants are nonzero). Its sign is taken from the component with the larger margin and counts
as *decided* only if the test is `nonzero` and the two components do not have opposite signs, a
component that is `zero` being ignored. With `field=Field.COMPLEX` signs play no role.

A test is *undecided* if it is `borderline`, or if its sign is needed and is not decided.

| `confidence` | definition |
|---|---|
| `certified` | no undecided test was used, and the reported orbit equals the exact orbit |
| `numerical` | no undecided test was used, and the reported orbit differs from the exact orbit |
| `uncertain` | an undecided test was used |

`result.diagnostics["tests"]` lists the tests on the decision path with their status and margin.

## What is guaranteed

**(G1) The exact orbit is exact.** `exact_orbit_id_*` is the orbit of the stored input, for every
input and every tolerance. Consequently it is the same for two stored maps that are affinely
equivalent, however badly conditioned the equivalence is, and for rational input it is the orbit
of the given rational map.

**(G2) A certified result is stable.** If the confidence is `certified`, the reported orbit is the
orbit of the stored input, and for every test that is `nonzero` on the decision path at least one
of its component polynomials keeps its sign on the whole `Box(z, tol)`; for the tests with a single
polynomial (`det Φ1`, `det Φ2`, `F`) this is the invariant itself. For the open orbits `f1` and `f1_0`, which are defined by `det Φ1 ≠ 0`,
`det Φ2 ≠ 0` and the sign of `det Φ1`, this means that *every* map in `Box(z, tol)` lies in the same
orbit. For the other orbits a perturbation inside the box may turn a vanishing invariant into a
nonzero one, i.e. move the map to a larger orbit; this is unavoidable, because these orbits have
empty interior.

**(G3) Nearby special maps are detected.** Let `f0` be any real map and `p` an invariant with
`p(f0) = 0`. If `f0` lies in `Box(z, tol/band)`, the test for `p` is `zero`; if `f0` lies in
`Box(z, tol)`, it is `zero` or `borderline`, never `nonzero`. (Proof: `|p(z)| = |p(z) − p(f0)| ≤
Δ(tol/band) ≤ Δ(tol)/band`.) So if the input is the rounded or slightly perturbed version of a map
of a special orbit, with errors below `tol/band`, every invariant vanishing on that orbit is treated
as zero.

**What is not guaranteed.** A `numerical` result says that the invariants separating the stored
input from the reported orbit are below their perturbation bounds. It does not prove that a map of
the reported orbit lies in `Box(z, tol)`: the invariants are tested one at a time, and near a
singular point of a stratum an invariant can be small of second order
([method.md](method.md) lists the tests of the decision tree for which this happens).

**The bound can be pessimistic.** The term `ρ` is accumulated product by product and does not see
cancellations between terms of higher order. This matters only where the first derivatives of an
invariant are themselves very small. The known example: an input at relative distance `δ` from a
map whose two components are multiples of the square of the same polynomial of degree one (orbit
`f15`), with `δ` between about `1e-7` and `1e-5` for the default tolerance. Such an input is generic
(orbit `f1`), but the bound for `det Φ2` exceeds the actual variation of `det Φ2` over the box by
several orders of magnitude, and the result is `numerical f3` or `uncertain` instead of
`certified f1`. The guarantees (G1)–(G3) are not affected.

## Invariance

- The whole result (orbits, confidence, candidates, tests, margins) is unchanged when `g` and `h`
  are multiplied by nonzero numbers, independently, and when constants are added, provided that
  the products are again stored exactly: any rational factors for rational coefficients, powers
  of two for floats. This follows from the homogeneity of the invariants in the coefficients of
  `g` and of `h` and from the exactness of the arithmetic. In particular the result does not
  depend on the absolute size of the coefficients.
- `exact_orbit_id_*` is invariant under every affine equivalence that maps the stored input to
  another stored input.
- The tolerance tests are *not* invariant under a rescaling of the source coordinates `x`, `y`, and
  cannot be: `(x^2 + εy, y^2 + εx)` is equivalent to `(x^2 + y, y^2 + x)` for every `ε ≠ 0` through
  the scaling `x → εx, y → εy` of the source (and division of both components by `ε^2`), and tends
  to `(x^2, y^2)` for `ε → 0`. A notion of "close to `f4`" that is invariant under such scalings
  does not exist. The tolerance is therefore defined in the coordinates in which the map is given.
- For the same reason a component that is small compared with the other one is not treated as zero:
  `(g, 10^-12·h)` is equivalent to `(g, h)`.

## Choosing the tolerance

- Coefficients typed as decimals or computed by a few floating-point operations are accurate to
  about `1e-16` relative to their size; the default `tol = 1e-10` leaves a wide safety margin and
  still separates maps whose invariants differ in the tenth digit.
- For measured, fitted or rounded coefficients with relative error at most `ε` (relative to the
  largest non-constant coefficient of the same component), take `tol ≥ band·ε/(1 − ε)`, i.e.
  slightly more than `band·ε`. Then the true map lies in `Box(z, tol/band)`, so by (G3) every
  invariant that vanishes for the true map is treated as zero, and a special orbit of the true
  map is not missed; and since the true map lies in `Box(z, tol)`, a `certified` generic orbit
  (`f1`, `f1_0`) is also the orbit of the true map. A map of a special orbit entered with
  rounded coefficients is thus normally reported with the label `numerical` (the stored input is
  generic), and with `certified` only if the rounding happens to preserve the special relations.
- `tol = 0` switches the tolerance tests off: the result is the exact orbit of the stored input.
- `uncertainty_band` must be at least 1. A larger value widens the range of `uncertain` answers.

## Example

```python
from quadplane import ClassifierConfig, Coeffs, QuadraticMap, classify


def family(eps):
    # in the orbit f1 for eps != 0, equal to the normal form f4 for eps = 0
    return QuadraticMap(g=Coeffs(1, 0, 0, 0, eps, 0), h=Coeffs(0, 0, 1, eps, 0, 0))


for eps in (1e-6, 1e-10, 1e-12, 0.0):
    r = classify(family(eps))
    print(eps, r.orbit_id_real, r.confidence.value, r.exact_orbit_id_real, r.candidates)
```

```output
1e-06 f1 certified f1 ('f1',)
1e-10 f3 uncertain f1 ('f1', 'f3', 'f4')
1e-12 f4 numerical f1 ('f1', 'f4')
0.0 f4 certified f4 ('f4',)
```

```python
r = classify(family(1e-12))
for test in r.diagnostics["tests"]:
    print(test["name"], test["status"], test["exact_nonzero"], f"{test['margin']:.2g}")

print(classify(family(1e-12), ClassifierConfig(tol=1e-14)).confidence.value)
print(classify(family(1e-12), ClassifierConfig(tol=0)).confidence.value)
```

```output
det_phi1 nonzero True 2.5e+09
det_phi2 zero True 3.3e-05
psi1_minors zero True 0.01
certified
certified
```

## Critical sets

`critical_analyze(f, mode=Mode.FLOAT)` classifies the conic `J(f) = 0` by the same method, with
perturbations of the coefficients of `f`; `Conic(...).analyze(mode=Mode.FLOAT)` does so for a conic
given by its six coefficients, with the box `|d_i| ≤ tol·max_j |c_j|`. The result has the fields
`kind` (reported), `exact_kind` (of the stored input) and `confidence`
(`"certified"`, `"numerical"` or `"uncertain"`), defined as above. With `field=Field.COMPLEX` the
names `hyperbola` and `ellipse` denote the same complex affine type, a smooth conic with two points
at infinity; the name records the sign of `B^2 − 4AC`, as over the reals. The type of a conic depends on
the signs of `det Φ1` (ellipse or hyperbola), of `(A + C)·det Φ2` (real or imaginary ellipse) and
of `D^2 + E^2 − 4F(A + C)` (real or imaginary parallel lines); a sign that is used and not decided
makes the answer `uncertain`.
