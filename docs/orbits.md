# The catalog of orbits

The orbits and their normal forms are those of Farnik and Jelonek ([method.md](method.md) gives the
reference and the decision procedure). The identifiers `f1`, ..., `f17` denote the 17 orbits over
the complex numbers. Over the real numbers the complex orbits `f1`, `f4`, `f7`, `f13` each contain
two real orbits; the additional ones are called `f1_0`, `f4_0`, `f7_0`, `f13_0`. This gives 21 real
orbits.

```python
from quadplane import ORBIT_IDS_COMPLEX, ORBIT_IDS_REAL, Field, orbit_info, orbit_representative

print(ORBIT_IDS_REAL)
print(orbit_representative("f4_0"))
print(orbit_info("f4_0", field=Field.REAL))
```

```output
('f1', 'f1_0', 'f2', 'f3', 'f4', 'f4_0', 'f5', 'f6', 'f7', 'f7_0', 'f8', 'f9', 'f10', 'f11', 'f12', 'f13', 'f13_0', 'f14', 'f15', 'f16', 'f17')
(x^2 - y^2, x*y)
OrbitInfo(orbit_id='f4_0', field=<Field.REAL: 'R'>, complex_orbit_id='f4', dimension=10, mu=4, generically_finite=True, proper=True, is_automorphism=False, critical_set='point (0, 0)', discriminant='point (0, 0)', notes='det Phi1 > 0.')
```

## Normal forms

| orbit | normal form | critical set over R | dim | μ |
|---|---|---|---:|---:|
| f1 | `(x^2 + y, y^2 + x)` | hyperbola | 12 | 4 |
| f1_0 | `(x^2 - y^2 + x, 2*x*y - y)` | ellipse | 12 | 4 |
| f2 | `(x^2 + y, x*y)` | parabola | 11 | 3 |
| f3 | `(x^2 + y, y^2)` | intersecting lines | 11 | 4 |
| f4 | `(x^2, y^2)` | intersecting lines | 10 | 4 |
| f4_0 | `(x^2 - y^2, x*y)` | point | 10 | 4 |
| f5 | `(x^2 - x, x*y)` | parallel lines | 10 | 2 |
| f6 | `(x^2, x*y)` | double line | 9 | 2 |
| f7 | `(x*y, x + y)` | line | 10 | 2 |
| f7_0 | `(x^2 + y^2, x)` | line | 10 | 2 |
| f8 | `(x, x*y)` | line | 9 | 1 |
| f9 | `(x^2, y)` | line | 9 | 2 |
| f10 | `(x^2 + y, x)` | empty | 8 | 1 |
| f11 | `(x^2, x)` | plane | 7 | - |
| f12 | `(x, y)` | empty | 6 | 1 |
| f13 | `(x*y, 0)` | plane | 8 | - |
| f13_0 | `(x^2 + y^2, 0)` | plane | 8 | - |
| f14 | `(x^2 + y, 0)` | plane | 7 | - |
| f15 | `(x^2, 0)` | plane | 6 | - |
| f16 | `(x, 0)` | plane | 5 | - |
| f17 | `(0, 0)` | plane | 2 | - |

- *critical set over R*: type of the set of real points of `C(f) = {J(f) = 0}`, as returned by
  `critical_type` (which writes `intersecting_lines`, `parallel_lines`, `double_line`).
- *dim*: dimension of the orbit in the 12-dimensional space of quadratic maps.
- *μ*: number of preimages of a generic point over the complex numbers; "-" if the map is not
  generically finite (then the Jacobian vanishes identically and the image is a curve or a point).

## Critical values and discriminant of the normal forms

Source coordinates are `(x, y)`, target coordinates `(u, v) = (g, h)`.

| orbit | critical set of the normal form | critical values over R | discriminant over C | proper |
|---|---|---|---|---|
| f1 | hyperbola 4xy = 1 | unbounded quartic curve with one cusp | irreducible quartic with three cusps | yes |
| f1_0 | circle 4x^2 + 4y^2 = 1 | closed quartic curve with three cusps | as for f1 | yes |
| f2 | parabola y = 2x^2 | cuspidal cubic 4u^3 = 27v^2 | cuspidal cubic 4u^3 = 27v^2 | yes |
| f3 | intersecting lines xy = 0 | parabola v = u^2 and half-line v = 0, u >= 0 | line v = 0 and parabola v = u^2 | yes |
| f4 | intersecting lines xy = 0 | two half-lines {u = 0, v >= 0} and {v = 0, u >= 0} | two lines uv = 0 | yes |
| f4_0 | point (0, 0) | point (0, 0) | as for f4 | yes |
| f5 | parallel lines x(2x - 1) = 0 | line 4u + 1 = 0 and the point (0, 0) | two lines u = 0 and 4u + 1 = 0 | no |
| f6 | double line x^2 = 0 | point (0, 0) | line u = 0 | no |
| f7 | line y = x | parabola v^2 = 4u | parabola v^2 = 4u | yes |
| f7_0 | line y = 0 | parabola u = v^2 | as for f7 | yes |
| f8 | line x = 0 | point (0, 0) | line u = 0 | no |
| f9 | line x = 0 | line u = 0 | line u = 0 | yes |
| f10 | empty | empty | empty | yes |
| f12 | empty | empty | empty | yes |

A map is *proper* if the preimage of every bounded set is bounded.

Over the reals the discriminant is, by convention, the set of critical values `f(C(f))`; the table
gives this set, which can be smaller than the real zero set of the equations returned by
`critical_values` (a half-line instead of a line for `f3`, half-lines for `f4`). Over the complex
numbers the discriminant is the set of points whose fibre does not have μ points; for the maps that
are not proper (`f5`, `f6`, `f8`) it is larger than the set of critical values. The maps of `f10`
and `f12` are polynomial automorphisms of the plane.

For the orbits `f11` and `f13`, ..., `f17` the Jacobian vanishes identically and the discriminant is
not defined. `critical_values` then returns the Zariski closure of the image of the map: the parabola
`u = v^2` for `f11`, the line `v = 0` for `f13`, ..., `f16`, and a point for `f17`.

The equations are available from `critical_values_for_orbit` and `discriminant_for_orbit`:

```python
from quadplane import critical_values_for_orbit, discriminant_for_orbit

for orbit_id in ("f1", "f1_0", "f2", "f3", "f5"):
    print(orbit_id, [p.as_expr() for p in critical_values_for_orbit(orbit_id).generators])
print("f5", [p.as_expr() for p in discriminant_for_orbit("f5", field=Field.COMPLEX).generators])
```

```output
f1 [256*u**3 - 256*u**2*v**2 - 288*u*v + 256*v**3 + 27]
f1_0 [256*u**4 - 512*u**3 + 512*u**2*v**2 + 288*u**2 + 1536*u*v**2 + 256*v**4 + 288*v**2 - 27]
f2 [4*u**3 - 27*v**2]
f3 [u**2*v - v**2]
f5 [4*u**2 + u, 4*u*v + v]
f5 [4*u**2 + u]
```

## Which maps are equivalent over C but not over R

| complex orbit | real orbits | how they are told apart |
|---|---|---|
| f1 | f1, f1_0 | `det Φ1 < 0` (critical set a hyperbola) or `det Φ1 > 0` (an ellipse) |
| f4 | f4, f4_0 | `det Φ1 < 0` (two real lines) or `det Φ1 > 0` (a point) |
| f7 | f7, f7_0 | quadratic part a product of two real linear forms, or a sum of two squares |
| f13 | f13, f13_0 | quadratic part a product of two real linear forms, or a sum of two squares |
