# Invariants and decision procedure

This page defines the quantities used by quadplane and explains how the orbit of a map is decided.
The classification itself is due to Farnik and Jelonek [FJ]; theorem numbers refer to that paper.

## Notation

A quadratic map `f = (g, h)` has the components

```text
g(x, y) = a1 x^2 + b1 x y + c1 y^2 + d1 x + e1 y + k1,
h(x, y) = a2 x^2 + b2 x y + c2 y^2 + d2 x + e2 y + k2.
```

`g2`, `h2` denote the quadratic parts and `g1`, `h1` the linear parts. Two maps are equivalent if
`f' = L ∘ f ∘ R` with affine automorphisms `L`, `R` of the plane; the orbit of `f` is the set of
maps equivalent to it.

## Invariants

The Jacobian determinant of `f` is a polynomial of degree at most 2,

```text
J(f) = A x^2 + B x y + C y^2 + D x + E y + F,

A = 2 a1 b2 − 2 a2 b1        D = 2 a1 e2 + d1 b2 − 2 a2 e1 − d2 b1
B = 4 a1 c2 − 4 a2 c1        E = 2 d1 c2 + b1 e2 − 2 d2 c1 − b2 e1
C = 2 b1 c2 − 2 b2 c1        F = d1 e2 − d2 e1
```

and the critical set is the conic `C(f) = {J(f) = 0}`. The matrices of [FJ, pp. 446, 450, 451] are

```text
Φ1 = | 2A  B |     Φ2 = | 2A  B   D |     Ψ1 = | 2a1  b1  2a2  b2 |
     | B  2C |          | B   2C  E |          | b1  2c1  b2  2c2 |
                        | D   E  2F |          | d1   e1  d2   e2 |

Φ3 = | a1 b1 c1 |     Φ4 = | a1 b1 c1 d1 e1 |
     | a2 b2 c2 |          | a2 b2 c2 d2 e2 |
```

Their meaning: `Φ1` is the matrix of the quadratic part of `2J`, and `Φ2` the matrix of the
projective conic defined by `2J`. Hence `rank Φ1 > 0` iff `C(f)` is a conic; `det Φ1 = 0` iff this
conic has one point at infinity; `det Φ2 = 0` iff it is a pair of lines; `rank Φ2 = 1` iff it is a
double line. The entries `A`, `B`, `C` are, up to the factors 2, 4, 2, the minors of `Φ3`, so
`rank Φ1 = 0` iff the quadratic parts `g2` and `h2` are proportional. The rows of `Ψ1` are the
coefficients of `x`, of `y` and the constant terms in the gradients of `g` and `h`.

Under `f' = L ∘ f ∘ R` one has `J(f') = det L · det R · (J(f) ∘ R)`, and therefore

```text
det Φ1(f') = (det L)^2 (det R)^4 det Φ1(f),      det Φ2(f') = (det L)^3 (det R)^5 det Φ2(f).
```

The ranks of `Φ1`, `Φ2`, `Ψ1`, `Φ3`, `Φ4` are the same for equivalent maps, and so is the sign of
`det Φ1` over the reals. None of the invariants involves the constant terms `k1`, `k2`.

## The decision procedure

Let `r1 = rank Φ1`, `r2 = rank Φ2`. Since `Φ1` is a block of `Φ2`, `r2 ≥ r1`; and `r1 = 0` means
`A = B = C = 0`, which forces `det Φ2 = 0`. The cases below therefore cover all maps.

| condition | orbit | reference |
|---|---|---|
| `r1 = 2`, `r2 = 3` | `f1` | Thm 2.4, Remark 2.5 (b) |
| `r1 = 1`, `r2 = 3` | `f2` | Thm 2.7 |
| `r1 = 2`, `r2 < 3`, `rank Ψ1 = 3` | `f3` | Thm 2.9 and the text after Thm 2.11 |
| `r1 = 2`, `r2 < 3`, `rank Ψ1 ≤ 2` | `f4` | Thm 2.11 and the text after it |
| `r1 = 1`, `r2 = 2` | `f5` | Thm 2.12 |
| `r1 = 1`, `r2 = 1` | `f6` | Thm 2.13 |
| `r1 = 0` | `f7`, ..., `f17` | Thms 2.14, 2.15 (below) |

**The case `r1 = 0`** [FJ, p. 451]. The quadratic parts are proportional. Exchange `g` and `h` if
necessary so that `deg g ≥ deg h`, and replace `h` by `h − λ g` with `h2 = λ g2`. The map now has
the form `(g2 + g1 + g0, h1 + h0)` with a linear form `h1` (the *reduced* linear part).

| condition on the reduced map | orbit | reference |
|---|---|---|
| `g2 ≠ 0`, `h1 ≠ 0`; `g2` not a square, `h1` does not divide `g2` | `f7` | Thm 2.14 (1) |
| `g2 ≠ 0`, `h1 ≠ 0`; `g2` not a square, `h1` divides `g2` | `f8` | Thm 2.14 (2) |
| `g2 ≠ 0`, `h1 ≠ 0`; `g2` a square, `h1` does not divide `g2` | `f9` | Thm 2.14 (3) |
| `g2 ≠ 0`, `h1 ≠ 0`; `g2` a square, `h1` divides `g2` but not `g1` | `f10` | Thm 2.14 (4) |
| `g2 ≠ 0`, `h1 ≠ 0`; `g2` a square, `h1` divides `g2` and `g1` | `f11` | Thm 2.14 (5) |
| `g2 = 0`, linear parts independent | `f12` | [FJ, p. 452] |
| `g2 ≠ 0`, `h1 = 0`; `g2` not a square | `f13` | Thm 2.15 (1) |
| `g2 ≠ 0`, `h1 = 0`; `g2` a square, `g1 ≠ 0` does not divide `g2` | `f14` | Thm 2.15 (2) |
| `g2 ≠ 0`, `h1 = 0`; `g2` a square, `g1 = 0` or `g1` divides `g2` | `f15` | Thm 2.15 (3) |
| `g2 = 0`, linear parts dependent, not both zero | `f16` | Thm 2.15 (4) |
| constant map | `f17` | Thm 2.15 (5) |

A linear form `d x + e y` divides the quadratic form `q` iff `q(e, −d) = 0`; a quadratic form
`a x^2 + b x y + c y^2` is a constant times a square iff `b^2 − 4ac = 0`.

**Real orbits** [FJ, Section 3]. Over the reals four orbits split in two:

| complex orbit | real orbits |
|---|---|
| `f1` | `f1` if `det Φ1 < 0` (critical set a hyperbola), `f1_0` if `det Φ1 > 0` (an ellipse) |
| `f4` | `f4` if `det Φ1 < 0` (two real lines), `f4_0` if `det Φ1 > 0` (a point) |
| `f7` | `f7` if `b^2 − 4ac > 0` for `g2 = a x^2 + b x y + c y^2`, `f7_0` if it is negative |
| `f13` | `f13` if `b^2 − 4ac > 0`, `f13_0` if it is negative |

All other complex orbits contain exactly one real orbit.

`Mode.EXACT` follows these tables literally, with rational arithmetic (module
`quadplane.classification_exact`).

## The same procedure with polynomial tests

`Mode.FLOAT` needs each decision in the form "does this polynomial in the coefficients vanish?"
([float_mode.md](float_mode.md)), without exchanging components or dividing. The tree used by
`quadplane.backend_float.orbit_tree` is the following; it is equivalent to the tables above, and the
test suite compares the two implementations.

```text
det Φ1 ≠ 0
    det Φ2 ≠ 0                         f1    (f1_0 if det Φ1 > 0)
    some 3×3 minor of Ψ1 ≠ 0           f3
    otherwise                          f4    (f4_0 if det Φ1 > 0)
det Φ1 = 0, (A, B, C) ≠ 0
    (BD − 2AE, 2CD − BE) ≠ 0           f2
    some 3×3 minor of Ψ1 ≠ 0           f5
    otherwise                          f6
A = B = C = 0
    (D, E) ≠ 0
        disc(g2) = disc(h2) = 0        f9
        (g2(E, −D), h2(E, −D)) ≠ 0     f7    (f7_0 if the discriminant is negative)
        otherwise                      f8
    D = E = 0, F ≠ 0
        g2 ≠ 0 or h2 ≠ 0               f10
        otherwise                      f12
    D = E = F = 0
        g2 = h2 = 0                    f16 if a linear coefficient is nonzero, else f17
        some mixed minor of Φ4 ≠ 0     f11
        disc(g2) ≠ 0 or disc(h2) ≠ 0   f13   (f13_0 if the discriminant is negative)
        hess(g2)·g1⊥ ≠ 0 or hess(h2)·h1⊥ ≠ 0     f14
        otherwise                      f15
```

Here `disc(a x^2 + b x y + c y^2) = b^2 − 4ac`; a *mixed minor* of `Φ4` is a 2×2 minor formed by one
of the first three columns and one of the last two; and `hess(q)·l⊥ = (2ae − bd, be − 2cd)` for
`q = a x^2 + b x y + c y^2`, `l = d x + e y`.

Why this is the same procedure:

1. *Branch `det Φ1 = 0`, `(A, B, C) ≠ 0`.* The quadratic part of `J` is a square. If `A ≠ 0`, then
   `B^2 = 4AC` gives `det Φ2 = −(BD − 2AE)^2 / (2A)` and `2CD − BE = (B/2A)(BD − 2AE)`; if `A = 0`,
   then `B = 0`, `det Φ2 = −2CD^2` and `2CD − BE = 2CD`. So `det Φ2 = 0` iff both `BD − 2AE` and
   `2CD − BE` vanish. (In `Mode.FLOAT` the test of `det Φ2` is also consulted before `f2` is reported,
   see [float_mode.md](float_mode.md#the-answer-f2).) Among the maps with `r1 = 1`, `r2 < 3`, the orbit
   `f5` has `rank Ψ1 = 3` and `f6` has `rank Ψ1 = 2`.
2. *Branch `A = B = C = 0`.* Write `g2 = λ_g q`, `h2 = λ_h q` with a quadratic form `q` and
   `(λ_g, λ_h) ≠ (0, 0)`. The combination `λ_h g − λ_g h` has no quadratic part; its linear part
   `l = λ_h g1 − λ_g h1` is, up to a nonzero factor, the reduced linear part `h1` of the tables. A direct
   computation gives `J = −{q, l} + F`, where `{q, l} = q_x l_y − q_y l_x`, i.e.
   `(D, E) = −hess(q)·l⊥`.
   - `(D, E) = 0` iff `l = 0`, or `q = 0`, or `q` is a square divisible by `l`. Hence `(D, E) ≠ 0`
     selects the cases (1)–(3) of Thm 2.14. If `q` is not a square, `l` divides `q` iff `q(l⊥) = 0`
     iff `q(E, −D) = 0`.
   - If `D = E = 0`, then `J = F` is constant. `F ≠ 0` occurs exactly for the orbits `f10` and
     `f12` (the maps without critical points), which differ by the presence of a quadratic part.
   - If `J = 0` and `q ≠ 0`: the mixed minors of `Φ4` are the numbers `−q_k l_j`, so they all vanish
     iff `l = 0`. If `l ≠ 0` the map is in `f11`. If `l = 0`, the rows `(g2, g1)` and `(h2, h1)` are
     multiples of one row `(q, m)` and Thm 2.15 applies to `(q + m, 0)`; for a square `q`, the form
     `m` divides `q` (or vanishes) iff `hess(q)·m⊥ = 0`.
3. *Signs.* If `g2 = λ_g q` and `h2 = λ_h q`, then `disc(g2) = λ_g^2 disc(q)` and
   `disc(h2) = λ_h^2 disc(q)`, so the sign of the discriminant of `q` can be read from either.

The tests are chosen so that a test does not vanish to second order merely because the earlier
tests of its branch vanish. This matters for the tolerance tests of `Mode.FLOAT`. On the branch
`det Φ1 = 0` the determinant `det Φ2` is the square of a first-order quantity, and so is `q(e, −d)`
for a square `q`; they are replaced by `(BD − 2AE, 2CD − BE)` and by `hess(q)·l⊥`. For the same
reason the orbits `f5` and `f6` are separated by the rank of `Ψ1` and not by the rank of `Φ2`.

This does not make every test vanish to first order at every point of the set it detects. Apart
from constant maps, four tests have a vanishing gradient on part of that set:

- `det Φ2` on the orbits `f4` and `f4_0` (for `(x^2 + ηy, y^2 + ηx)` it equals `32η^2`);
- `det Φ1` at every map with `A = B = C = 0`;
- `(A, B, C)` at the maps without quadratic part (`f12`, `f16`);
- `F` at the maps without linear part (for example the normal forms of `f13`, `f13_0` and `f15`).

In each case the next test of the tree is of first order, and the bound of
[float_mode.md](float_mode.md) uses the gradient at the input, so the guarantees stated there are
not affected. The visible effect is that near these sets a test is `zero` or `borderline` in a
wider range than `tol`: `(x^2 + ηy, y^2 + ηx)` with `η = 1e-10` is reported as `f1`, `uncertain`,
with `f3` and `f4` among the candidates.

## Signs of the tests on the orbits

Every orbit forces signs on the polynomials of the tests, also on those that its branch of the tree
does not use. `Mode.FLOAT` compares the following tabulated relations with the signs that the tests
certify on the perturbation box
([float_mode.md](float_mode.md#compatibility-with-the-certified-tests)): components that vanish or
have a fixed sign on an orbit, and products of two or three components that have a fixed sign
there. The tables are `quadplane.backend_float.ORBIT_SIGNS`, `ORBIT_PAIR_SIGNS` and
`ORBIT_TRIPLE_SIGNS`; `tests/test_consistency.py` proves
every entry as a polynomial identity in the entries of `L` and `R` for `L ∘ (normal form) ∘ R`, and
checks at explicit maps that every component not listed takes both signs on the orbit.

**Single components.** At every real map of the orbits listed, every component of the test
vanishes, is `≥ 0`, or is `≤ 0`:

| test | vanishes on | `≥ 0` on | `≤ 0` on |
|---|---|---|---|
| `det_phi1` | `f2`, `f5`–`f17` | `f1_0`, `f4_0` | `f1`, `f3`, `f4` |
| `det_phi2` | `f3`–`f17` | | |
| `jac_quadratic`, `jac_trace` | `f7`–`f17` | | |
| `degenerate_parabola` | `f5`–`f17` | | |
| `psi1_minors` | `f4`, `f4_0`, `f6`, `f9`–`f17` | | |
| `jac_linear` | `f10`–`f17` | | |
| `jac_constant` | `f11`, `f13`–`f17` | | |
| `parallel_lines` | `f6`, `f10`–`f17` | `f3`, `f4`, `f5`, `f7`, `f7_0`, `f8`, `f9` | `f4_0` |
| `quadratic_parts` | `f12`, `f16`, `f17` | | |
| `linear_parts` | `f17` | | |
| `disc_quadratic` | `f9`–`f12`, `f14`–`f17` | `f1_0`, `f2`, `f4_0`, `f5`, `f6`, `f7`, `f8`, `f13` | `f7_0`, `f13_0` |
| `null_direction` | `f5`, `f6`, `f8`–`f17` | | |
| `mixed_minors` | `f12`–`f17` | | |
| `hess_on_linear` | `f11`, `f12`, `f15`–`f17` | | |

(A range includes the orbits with the suffix `_0` between its ends, in the order of the catalog.) The vanishing entries
restate the conditions of the decision procedure, the ranks of `Φ1`, `Φ2`, `Ψ1` and the reduction
for `r1 = 0`, on each orbit. The sign of `det Φ1` is invariant (formula above). Two signs of tests on
the decision path are implied by the orbit but not checked there:

- *`f3`: `det Φ1 < 0`* [FJ, p. 455]. Directly: if `det Φ1 ≠ 0` and `det Φ2 = 0`, the centre `p` of
  the conic `J = 0` is a real point with `J(p) = 0` and `∇J(p) = 0`, so `rank Df(p) ≤ 1`. If
  `Df(p) = 0`, the four affine functions `g_x, g_y, h_x, h_y` vanish at `p` and `rank Ψ1 ≤ 2`. If
  `rank Df(p) = 1`, real affine changes give `p = 0`, `g = x + g2`, `h = h2`; then `D = b2`,
  `E = 2c2`, so `∇J(0) = 0` forces `b2 = c2 = 0`, and `det Φ1 = −16 a2^2 c1^2 ≤ 0`. Hence
  `det Φ1 > 0` and `det Φ2 = 0` imply `rank Ψ1 ≤ 2`, i.e. the orbit `f4_0`.
- *`f8`: discriminants `≥ 0`*. The direction `(E, −D)` of the critical line is a real null
  direction of the form `q`, which is not a square, so `q` is a product of two real linear forms.

The other signs of the discriminants: for `r1 = 0`, `g2 = λ_g q` and `h2 = λ_h q` give
`disc(g2) = λ_g^2 disc(q)`; on `f2`, `f5`, `f6` the quadratic parts are multiples of one linear form,
and on `f1_0`, `f4_0` they span a pencil of indefinite forms (`x^2 − y^2`, `xy`); and
`disc(q ∘ M) = det(M)^2 disc(q)`. For `D^2 + E^2 − 4F(A + C)`: if
`J = κ(a x + b y + c)(a' x + b' y + c')`, it equals `κ^2 ((ac' − a'c)^2 + (bc' − b'c)^2) ≥ 0`
(`f3`, `f4`, `f5`; zero for the double line of `f6`); if `J = κ(ℓ1^2 + ℓ2^2)` with affine `ℓ1`,
`ℓ2` (`f4_0`), it is `≤ 0` by the identity of Lagrange; if `J` is of degree one (`f7`–`f9`), it is
`D^2 + E^2`.

**Pairs of components.** `ORBIT_PAIR_SIGNS` lists 81 products of two components, each taking
both signs on the orbit, that have a fixed sign at every map of it. Examples: `A·C`, `A·(A + C)`,
`C·(A + C) ≥ 0` where the quadratic part of `J` is semidefinite (`f1_0`, `f2`, `f4_0`, `f5`,
`f6`); `A·det Φ2 ≤ 0` on `f1_0` (the critical set is a real ellipse) and on `f2` (where
`2A·det Φ2 = −(BD − 2AE)^2`); `A·F ≥ 0` where `J` itself is semidefinite (`f4_0`, `f6`);
`a1·c1 ≥ 0` where the quadratic parts are semidefinite (`f7_0`, `f9`–`f11`, `f13_0`, `f14`,
`f15`).

**Products of three components.** `ORBIT_TRIPLE_SIGNS` lists 152 products of three components,
each taking both signs on the orbit and no two of them a pair of `ORBIT_PAIR_SIGNS`, that have a
fixed sign at every map of the orbit: 8 on `f4`, 48 on `f4_0`, 32 on `f6`, 12 on `f7`, 28 on
`f7_0`, 12 on `f8` and 12 on `f10`. Examples: `F·(a1d2 − a2d1)·(2a1e1 − b1d1) ≤ 0` on `f6`;
`(BD − 2AE)·(b1^2 − 4a1c1)·(2a1e1 − b1d1) ≤ 0` on `f4`.

**Relations that are not used.** `paper/check_consistency.py` looks for relations without the
tables. At 2000 random maps of each real orbit, it records every set of two, three or four
components, each taking both signs on the orbit and containing no smaller such set, for which the
product of the signs is the same at all the maps where none of them vanishes (at least 50). The
sets of two and three components it records are exactly the 81 and 152 entries of the tables. It
also records 533 sets of four components; for example, the product of the four `3×3` minors of `Ψ1`
is never negative at these maps of `f3`. These are not proved and not used. Not used either are
combinations of signs that no map of an orbit has although no product has a fixed sign. Examples
exist on `f8`: with the notation of point 2 of the preceding section, `q` divisible by `l = d x + e y`
gives, for the mixed minors `m1 = a1e2 − a2e1`, `m2 = b1d2 − b2d1` and `m5 = c1e2 − c2e1`,

```text
D·e^2 = m1·e^2 − m5·d^2 = m2·e^2 − 2·m5·d^2
```

so that `m1 > 0 > m5`, or `m2 > 0 > m5`, forces `D > 0`.
[float_mode.md](float_mode.md#compatibility-with-the-certified-tests) counts the answers that
contradict one of these relations.

## Critical values and discriminant

Let `(u, v)` be coordinates in the target. `critical_values(f)` computes the elimination ideal

```text
I = ⟨u − g, v − h, J⟩ ∩ Q[u, v]  =  { p ∈ Q[u, v] : J divides p(g, h) },
```

whose zero set is the Zariski closure of `f(C(f))`. It is obtained from a lexicographic Groebner
basis with `x > y > u > v`. If `J` is a nonzero constant the result is the unit ideal (no critical
points); if `J = 0` it is the ideal of the closure of the image of `f`.

For `field=Field.COMPLEX`, `discriminant(f)` returns the intersection of `I` with the ideal of the
set `N(f)` of points at which `f` is not proper (limits of `f(x_k, y_k)` along sequences tending to
infinity). `N(f)` is computed from the closure of the graph of `f` in `P^2 × C^2`: the homogenised
equations `G − u Z^2`, `H − v Z^2` are saturated with respect to `Z`, intersected with `Z = 0` and
projected to the `(u, v)`-plane. For a generically finite map this union is the discriminant in the
sense of [FJ, Def. 2.1], the set of points whose fibre does not have the generic number of points:
outside `N(f)` the map is a branched covering, and there a fibre has fewer points than the generic
one exactly over the critical values. For `field=Field.REAL` the convention of [FJ] is used: the
discriminant is the set of critical values.

Singular points of a curve `p = 0` are the solutions of `p = p_u = p_v = 0`, a system with finitely
many solutions because the curves that occur are reduced; isolated points are the points of the
zero set outside its one-dimensional part. Both are computed from zero-dimensional Groebner bases.

## Reference

[FJ] M. Farnik, Z. Jelonek, *On quadratic polynomial mappings of the plane*, Linear Algebra and its
Applications 529 (2017) 441–456, <https://doi.org/10.1016/j.laa.2017.05.020>.
