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
   perturbed by at most `tol`, and compares `|p|` with `Δ`. Where the terms of higher order decide,
   the bound of the exact Taylor expansion of `p` is used.
3. The reported orbit is obtained by treating as zero every `p` that is small compared with `Δ`. The
   confidence level says how the reported orbit relates to the exact one.
4. A test polynomial whose absolute value exceeds its bound has the same sign on all perturbed
   maps. An orbit that contradicts these signs through one of the tabulated sign relations (for
   example `f3`, whose real maps all have `det Φ1 < 0`, if `det Φ1 > 0` on all perturbed maps)
   contains none of them: it is not reported and is not a candidate.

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
set of all real coefficient vectors `z + ξ` with

- `|ξ_i| ≤ t·s_g` for the coefficients of `g`,
- `|ξ_i| ≤ t·s_h` for the coefficients of `h`.

The parameter `tol` of `ClassifierConfig` (default `1e-10`) is the value of `t` used by the tests:
it states how accurately the coefficients are assumed to be known, relative to the size of each
component.

## The bound

Let `p` be a polynomial in `z` with integer coefficients, given by a formula built from additions,
subtractions and multiplications. Write a perturbation as `ξ_i = θ_i·u_i` with `|u_i| ≤ 1`, where
`θ_i = t·s_g` or `t·s_h`. For `p` and for every intermediate quantity `q` of the formula (each is a
polynomial in `z`) the program computes:

```text
q(z)                                      the exact value
w_i = θ_i · ∂q/∂z_i (z)                   the exact gradient (forward differentiation)
ω(q) = Σ_i |w_i|                          a bound of the first-order change
ρ(q) ≥ |q(z + ξ) − q(z) − Σ_i w_i·u_i|    for every z + ξ in Box(z, t)
```

A coefficient has `ρ = 0`. With `Δ(q) = ω(q) + ρ(q)`, the rules

```text
ρ(a ± b) = ρ(a) + ρ(b)
ρ(k·a)   = |k|·ρ(a)                                (k an integer constant)
ρ(a·b)   = |a(z)|·ρ(b) + |b(z)|·ρ(a) + Δ(a)·Δ(b)
```

keep the inequality for `ρ` valid: write `a(z + ξ) = a(z) + w_a·u + e_a` with `|w_a·u| ≤ ω(a)` and
`|e_a| ≤ ρ(a)`, do the same for `b`, and multiply out. Therefore, for every `z + ξ` in `Box(z, t)`,

```text
|p(z + ξ) − p(z)|  ≤  Δ(t)  =  ω(p) + ρ(p)
```

The first-order term `ω(p) = Σ_i θ_i·|∂p/∂z_i (z)|` is computed exactly and is proportional to `t`.
The term `ρ(p)` bounds everything of higher order; it is a polynomial in `t` with non-negative
coefficients and without terms of degree 0 and 1. Hence `Δ(t)` is increasing, `Δ(0) = 0`, and
`Δ(t/b) ≤ Δ(t)/b` for every `b ≥ 1`. The rule for products uses the exact values `|a(z)|` and
`|b(z)|`, so `ρ` is small whenever the intermediate quantities are small, for example when all
coefficients of the Jacobian are small.

All quantities are integers after multiplying the coefficients of `g` and of `h` by their common
denominators (and `tol` by its denominator; a tolerance given as the float `1e-10` is read as the
decimal number `1/10^10`), so `p(z)`, `Δ` and the comparisons below involve no rounding. The result therefore does
not depend on the platform or on any numerical library.

### The exact Taylor bound

The rule for products adds the higher-order terms of the factors and does not see that some of them
cancel in `p`, so `ρ(p)` can exceed the actual higher-order change of `p` by orders of magnitude
(see "The bound can be pessimistic" below). When this can change a decision, the program expands
`p` at `z` exactly: the same formulas are evaluated on polynomials in `u` with integer
coefficients instead of numbers, which gives `p(z + ξ) = Σ_α c_α u^α` for `ξ_i = θ_i·u_i`, and

```text
Δ_T(t) = Σ_{α ≠ 0} |c_α|  ≥  |p(z + ξ) − p(z)|      for every z + ξ in Box(z, t)
```

by the triangle inequality, since `|u_i| ≤ 1`. The first-order terms of the expansion give exactly
`ω(p)`, and each coefficient of higher order is bounded by the corresponding terms of `ρ(p)` (by
induction over the rules above), so `ω(p) ≤ Δ_T ≤ Δ`. Like `Δ`, `Δ_T` is a polynomial in `t` with
non-negative coefficients and without constant term, so `Δ_T(t/b) ≤ Δ_T(t)/b` for `b ≥ 1`.

`Δ_T` is computed for a component of a test only if `Δ` does not make it `nonzero` and the
first-order term `ω` alone would give another status; the status is then decided with `Δ_T` in
place of `Δ` (the key `"bound"` of each entry of `diagnostics["tests"]` is `"taylor"` or
`"propagated"`). So the status of a test is always the one that `Δ_T` gives. The sign of a component
that is `borderline` with both bounds may be certified by `Δ_T` and not by `Δ`; it is then not used
in "Compatibility with the certified tests" below. The expansion costs about 2 ms for `det Φ2`, which
has up to 841 terms, and less for the other tests. In the rest of this page, `Δ` stands for the
bound that was used.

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
- With `zero` tests taken as zero and all other tests as nonzero: the result is the orbit *reached
  at the tolerance*. It is the reported orbit `orbit_id_*`, except in two cases, in which the exact
  orbit is reported: the tests exclude it (see "Compatibility with the certified tests"), or it is
  `f2` and does not fit the test of `det Φ2` (see "The answer f2").
- If the second evaluation used an undecided test (defined below), with both possible outcomes of
  each such test: the results, together with the exact orbit and the orbit reached at the
  tolerance, and without the excluded orbits, form `candidates` (which always contains the reported
  and the exact orbit).

Over the reals four pairs of orbits are separated by a sign: `f1`/`f1_0` and `f4`/`f4_0` by the sign
of `det Φ1`, `f7`/`f7_0` and `f13`/`f13_0` by the sign of the discriminant of the quadratic part.
The sign of a `nonzero` test is the sign of its exact value, and it is the same at every point of
`Box(z, tol)`. The discriminant test has two components, the discriminants of the quadratic parts
of `g` and of `h` (they have the same sign whenever the two parts are proportional and both
discriminants are nonzero). Its sign is taken from the component with the larger margin and counts
as *decided* only if the test is `nonzero` and the two components do not have opposite signs, a
component that is `zero` being ignored. With `field=Field.COMPLEX` signs play no role.

A test is *undecided* if it is `borderline`, if its sign is needed and is not decided, or in the
case described in "The answer f2".

| `confidence` | definition |
|---|---|
| `certified` | no undecided test was used, and the orbit reached at the tolerance is the exact orbit |
| `numerical` | no undecided test was used, and the orbit reached at the tolerance is another orbit, not excluded by the tests |
| `uncertain` | an undecided test was used, or the orbit reached at the tolerance is excluded |

An answer can be `uncertain` with the exact orbit as its only candidate, if all other orbits that
the tests allow are excluded. It is not `certified`, because the tests on the decision path did not
by themselves lead to the exact orbit with the margin `band`.

`result.diagnostics["tests"]` lists the tests on the decision path with their status and margin, and
`result.diagnostics["uncertain_reasons"]` the reasons for the answer `uncertain`.

## Compatibility with the certified tests

The tests are decided one at a time, each with its own bound, so their outcomes can form a
combination that no map has. For example, a test can be `zero` because its bound is too large
while other tests that are `nonzero` show that the polynomial cannot vanish anywhere in the box.

A component whose margin is above 1 (`|p(z)|` larger than its bound) has the sign of `p(z)` at
every map of `Box(z, tol)`; this holds for every component that is `nonzero`, and can hold for a
component of a `borderline` test. On the other hand, every real orbit forces signs:
[method.md](method.md#signs-of-the-tests-on-the-orbits) lists the components that vanish, or have a
fixed sign, at all maps of an orbit, and the products of two or three components that have a fixed
sign there (for example, `det Φ1 < 0` at every real map of `f3`, and `A·F ≥ 0` at every map of
`f6`, whose Jacobian is a constant times the square of an affine function). An orbit is *excluded*
if the certified signs contradict one of these tabulated relations. An excluded orbit contains no
map of the box; it is never reported and is removed from `candidates`. If the orbit reached at the
tolerance is excluded, the result is `uncertain` and the reported orbit is the exact orbit, which is
never excluded because the stored input lies in the box. `diagnostics["excluded"]` gives the reason
for each removed orbit. Over C an orbit is excluded if all its real orbits are.

```python
from quadplane import Coeffs, QuadraticMap, classify

t = 2.0**-16  # det Φ1 = 16 t^3 > 0 for every map of this family
m = QuadraticMap(g=Coeffs(1, 0, -t, 2, 0, 0), h=Coeffs(1, t, -t, 2, t * (1 - t), 0))
r = classify(m)
print(r)
print([(test["name"], test["status"]) for test in r.diagnostics["tests"]])
print(r.diagnostics["excluded"])
```

```output
orbit f1_0 over R (uncertain); stored input: f1_0; candidates: f1_0, f4_0
[('det_phi1', 'nonzero'), ('det_phi2', 'zero'), ('psi1_minors', 'borderline')]
{'f3': 'det Phi1 > 0 on the box, but det Phi1 <= 0 on f3'}
```

The tests on the path lead to `f3` (`det Φ2` judged zero, a minor of `Ψ1` taken as nonzero), but
`det Φ1 > 0` on the whole box and every real map with `det Φ1 ≠ 0`, `det Φ2 = 0` and
`rank Ψ1 = 3` has `det Φ1 < 0` (proof in [method.md](method.md#signs-of-the-tests-on-the-orbits)).

Only the relations of the tables are used, and an orbit that is not excluded need not contain a map
of the box. Other combinations of signs that no map of an orbit has are not used. For example, on
`f8`, with `(d, e)` the coefficients of the reduced linear part ([method.md](method.md)),

```text
D·e^2 = (b1d2 − b2d1)·e^2 − 2(c1e2 − c2e1)·d^2
```

so that `D < 0`, `b1d2 − b2d1 > 0` and `c1e2 − c2e1 < 0` cannot occur together, although the product
of the three components takes both signs on `f8`. `paper/check_consistency.py` measures what is left
out, without using the tables, in the 45 964 classifications of `paper/robustness_float.py` and in
9 600 further ones (the family above for `t = 2^-k`, its conjugates, and maps of the orbits
`f2`–`f16` moved in random directions):

- *Products.* At 2000 random maps of each orbit, all sets of two, three and four components are
  searched for products with a constant sign. This finds the 81 and 152 relations of two and three
  components of the tables and no others, and 533 relations of four components, which are not
  proved. At the default band no reported orbit contradicts one of these 533 relations; 111 and 28
  candidates, all in `uncertain` answers, do. With `uncertainty_band=1`, 32 and 5 `numerical` answers
  report such an orbit; if the relation holds, the box contains no map of it.
- *The example on `f8`*, with the similar identities for the other mixed minors. At the default band
  no reported orbit contradicts them; 52 and 11 candidates, all in `uncertain` answers, do. With
  `uncertainty_band=1`, 2 and 3 `numerical` answers report `f8` although the box contains no map of it.

## The answer f2

Every map of `f2` has `det Φ2 ≠ 0`, but the decision tree reaches `f2` without this test: it finds
`det Φ1` zero and the pair `(BD − 2AE, 2CD − BE)` nonzero. For exact zeros this is the same, because

```text
2A·det Φ2 = det Φ1·(4AF − D^2) − (BD − 2AE)^2
2C·det Φ2 = det Φ1·(4CF − E^2) − (2CD − BE)^2
```

so that `det Φ1 = det Φ2 = 0` implies `BD − 2AE = 2CD − BE = 0`. At the tolerance the three outcomes
"`det Φ1` zero, `det Φ2` zero, pair nonzero" can occur together, although no map has them. Close to a
map with two parallel critical lines (`f5`), `det Φ1` on `f3` and `det Φ2` on `f2` are of second order
in the distance. For example, for every `ε ≠ 0` the map `(x^2 − x + εy, xy)` lies in `f2` and
`(x^2 + ε^2·y^2 − x + εy, xy)` lies in `f3` (`det Φ1 = −16ε^2`, `det Φ2 = 0`), and they differ by `ε^2`
in one coefficient; for `ε = 0` both are in `f5`. The tests then do not separate the two orbits.

Therefore, if the orbit reached at the tolerance is `f2`, the exact orbit is not `f2`, and the test of
`det Φ2` is `zero`, the tests of `det Φ1` and `det Φ2` count as undecided: the result is `uncertain`,
the exact orbit is reported, and `candidates` contains the orbits obtained with both outcomes of
these two tests, without the excluded ones. If the stored input lies in `f2`, nothing changes. A map
of `f2` close to `f5` whose coefficients were rounded is also answered `uncertain`: in the family
`f2` → `f5` of `paper/robustness_float.py` for `ε` from `5e-8` to `1e-4`; for smaller `ε` the answer is
`f5`, for larger `ε` it is `f2`.

```python
# (x^2 - x, xy + 2^-20 y^2) lies in f3; for 0 in place of 2^-20 it lies in f5
m = QuadraticMap(g=Coeffs(1, 0, 0, -1, 0, 0), h=Coeffs(0, 1, 2.0**-20, 0, 0, 0))
r = classify(m)
print(r)
print([(test["name"], test["status"]) for test in r.diagnostics["tests"]])
```

```output
orbit f3 over R (uncertain); stored input: f3; candidates: f1, f1_0, f2, f3
[('det_phi1', 'zero'), ('jac_quadratic', 'nonzero'), ('degenerate_parabola', 'nonzero'), ('det_phi2', 'zero')]
```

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
Δ(tol/band) ≤ Δ(tol)/band`, for `Δ` and for `Δ_T`.) So if the input is the rounded or slightly
perturbed version of a map of a special orbit, with errors below `tol/band`, no invariant that
vanishes on that orbit is found nonzero on the decision path.

*Consequence for the ranks.* If `Box(z, tol/band)` contains a map with `rank Φ1 < 2` (with
`rank Φ2 < 3`), then the orbit of a `numerical` answer has `rank Φ1 < 2` (has `rank Φ2 < 3`). Proof:
`rank Φ1 < 2` means `det Φ1 = 0`, so the test of `det Φ1` is `zero`, and the tree takes the branch
`det Φ1 = 0`, all orbits of which have `rank Φ1 < 2`. `rank Φ2 < 3` means `det Φ2 = 0`, so the test of
`det Φ2` is `zero`. The only orbits with `rank Φ2 = 3` are `f1`, `f1_0` and `f2`; `f1` and `f1_0` are
reached only if this test is not `zero`, and `f2` is then never a `numerical` answer, by the rule of
the preceding section. (A `certified` answer is the orbit of the stored input.)

**(G4) No answer contradicts the sign tables.** The reported orbit and every candidate are not
excluded: no component with a sign certified on `Box(z, tol)` vanishes on them or has the other
sign there, and no product of two or three such components has the sign that the tables rule out
there.

**What is not guaranteed.** Three questions have to be kept apart:

- the orbit of the stored input: it is `exact_orbit_id_*`, by (G1);
- whether invariants vanish at a nearby map: (G3) detects those of every map in `Box(z, tol/band)`;
- the orbit of an unknown map of which the input is a rounded, measured or perturbed version: it is
  not determined by the result. Even if the unknown map lies in `Box(z, tol/band)`, the reported
  orbit can be another one, smaller or of the same dimension, when maps of that orbit lie within
  the tolerance too, and `candidates` need not contain the orbit of the unknown map.

```python
from quadplane import Coeffs, QuadraticMap, classify

# (x^2 + 2^-40 y, y^2) lies in f3; (x^2, y^2), in f4, differs from it by 2^-40 in one coefficient.
k = QuadraticMap(g=Coeffs(1, 0, 0, 0, 2.0**-40, 0), h=Coeffs(0, 0, 1, 0, 0, 0))
print(classify(k))
# The same map known up to an error of 2^-50 in one coefficient: the stored input is generic.
k2 = QuadraticMap(g=Coeffs(1, 0, 0, 0, 2.0**-40, 0), h=Coeffs(0, 2.0**-50, 1, 0, 0, 0))
print(classify(k2))
# (x, x^2 + 2^-20 xy) lies in f8.  The box contains (x, (x + 2^-21 y)^2), a map of f9; both orbits
# have dimension 9.
k3 = QuadraticMap(g=Coeffs(0, 0, 0, 1, 0, 0), h=Coeffs(1, 2.0**-20, 0, 0, 0, 0))
print(classify(k3))
```

```output
orbit f4 over R (numerical); stored input: f3; candidates: f3, f4
orbit f4 over R (numerical); stored input: f1; candidates: f1, f4
orbit f9 over R (numerical); stored input: f8; candidates: f8, f9
```

A `numerical` result does not prove either that a map of the reported orbit lies in
`Box(z, tol)`: the invariants are tested one at a time, and near a singular point of a stratum an
invariant can be small of second order ([method.md](method.md) lists the tests of the decision
tree for which this happens). By (G4) the reported orbit is at least not excluded by the certified
signs and the tables.

**The bound can be pessimistic.** The term `ρ` is accumulated product by product and does not see
cancellations between terms of higher order. This matters only where the first derivatives of an
invariant are themselves very small. The known example: an input at relative distance `σ` from a
map whose two components are multiples of the square of the same polynomial of degree one (orbit
`f15`), with `σ` between about `1e-8` and `1e-6` for the default tolerance. Such an input is generic
(orbit `f1`). The coefficients of `J` are then of size `σ`, and `ρ(det Φ2)` is dominated by
products of a coefficient of `J` with two first-order bounds, such as `|B|·Δ(D)·Δ(E)`; it exceeds
the actual variation of `det Φ2` over the box by orders of magnitude, so that with `Δ` alone
`det Φ2` is `zero` and the result is `numerical f3`. The exact Taylor bound decides
`det Φ2 ≠ 0` for most of these inputs, which are then `certified f1`; being a bound by the triangle
inequality, it can still leave a test undecided (`paper/robustness_float.py` reports the counts).
The guarantees (G1)–(G4) hold with either bound.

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
  slightly more than `band·ε`. Then the true map lies in `Box(z, tol/band)`, so by (G3) no
  invariant that vanishes for the true map is found nonzero on the decision path. This does not
  determine the orbit of the true map: the result can be another orbit that comes within the
  tolerance as well ("What is not guaranteed" above). Since the true map lies in `Box(z, tol)`, a `certified` generic orbit
  (`f1`, `f1_0`) is the orbit of the true map. A map of a special orbit entered with rounded
  coefficients is thus normally reported with the label `numerical` (the stored input is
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
1e-10 f1 uncertain f1 ('f1', 'f3', 'f4')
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

`critical_analyze(f, mode=Mode.FLOAT)` reports the type of the critical set of the orbit that
`classify(f)` reports with the same `tol` and `uncertainty_band`, with the same confidence:
`kind` is the type for the reported orbit, `exact_kind` the type for the orbit of the stored input,
`invariants["candidates"]` the types for the candidates and `invariants["orbit"]` the reported
orbit. The critical set and the orbit are therefore never in contradiction; for example, the map of
the section "Compatibility with the certified tests" has the critical set `ellipse` (uncertain), with
the candidates `ellipse` and `point`. With `field=Field.COMPLEX` the names `hyperbola` and `ellipse`
denote the same complex affine type, a smooth conic with two points at infinity; the name records the
sign of `B^2 − 4AC` of the stored input.

`Conic(...).analyze(mode=Mode.FLOAT)` classifies a conic given by its six coefficients, with the box
`|ξ_i| ≤ tol·max_j |c_j|`, by the method of this page applied to the tests of the conic. The result
has the fields `kind` (reported), `exact_kind` (of the stored input) and `confidence`
(`"certified"`, `"numerical"` or `"uncertain"`), defined as above. The type of a conic depends on
the signs of `det Φ1` (ellipse or hyperbola), of `(A + C)·det Φ2` (real or imaginary ellipse) and
of `D^2 + E^2 − 4F(A + C)` (real or imaginary parallel lines); a sign that is used and not decided
makes the answer `uncertain`.
