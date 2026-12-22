# Reference of the public interface

Everything listed here can be imported from `quadplane`. Signatures are given with their default
values; parameters after `*` are keyword-only. The docstrings (`help(quadplane.classify)`) contain
the same information in more detail. Wherever a function takes `field` or `mode`, the strings
`"R"`, `"C"` and `"float"`, `"exact"` are accepted in place of `Field.REAL`, `Field.COMPLEX` and
`Mode.FLOAT`, `Mode.EXACT`; any other value raises `NotSupportedError`.

## Maps

- `Coeffs(a, b, c, d, e, f)` – the polynomial `a x^2 + b xy + c y^2 + d x + e y + f`. Methods:
  `evaluate(x, y)`, `gradient(x, y)`, `hessian()`, `linear_part()`, `constant_term()`,
  `add(other)`, `sub(other)`, `scaled(s)`, `as_tuple()`, `to_string(x="x", y="y")`,
  `Coeffs.from_iterable(values)`. `str(p)` is the readable form.
- `eval_quadratic(coeffs, x, y)` – same as `coeffs.evaluate(x, y)`.
- `QuadraticMap(g, h)` – the map `(g, h)`; `g` and `h` are `Coeffs` objects (a sequence of six
  numbers is converted). Methods: `evaluate(x, y)` (also `f(x, y)`), `J(x, y)`,
  `jacobian_coeffs()`, `phi1()`, `phi2()`, `coeff_lists()`, `split_quadratic_linear()`,
  `QuadraticMap.from_coeff_lists(g_coeffs, h_coeffs)`. `str(f)` is the readable form.
- `map_from_expr(g, h, x=None, y=None)` – a map from two SymPy expressions or strings such as
  `"x^2 + y"` (products must be written with `*`). `x` and `y` are the two variables, given as
  SymPy symbols or as names (`x="s", y="t"`); the default is `x` and `y`. Needs SymPy.
- `Affine2(A, t=(0, 0))` – the affine map `w → A w + t`. Constructors `Affine2.identity()`,
  `Affine2.linear(A)`, `Affine2.translation(tx, ty)`, `Affine2.from_parts(A, t)`; methods
  `apply(x, y)`, `apply_point(p)`, `compose(other)`, `inverse()`, `det()`, `is_invertible()`.
- `conjugate_map(f, L, R)` – the map `L ∘ f ∘ R`; it is equivalent to `f` when `L` and `R` are
  invertible, which is not checked.
- `precompose_map(f, R)` – the map `f ∘ R`.
- `postcompose_map(f, L)` – the map `L ∘ f`.

## Classification

- `classify(f, cfg=None, *, field=Field.REAL, mode=Mode.FLOAT)` – returns a `ClassificationResult`.
- `Field` – `Field.REAL`, `Field.COMPLEX`: the field over which equivalence is considered.
- `Mode` – `Mode.FLOAT`, `Mode.EXACT`.
- `ClassifierConfig(tol=1e-10, uncertainty_band=5.0, exact_max_denominator=1048576)` – `tol` and
  `uncertainty_band` are used in FLOAT mode ([float_mode.md](float_mode.md)),
  `exact_max_denominator` in EXACT mode (largest denominator accepted for a float coefficient).
- `ClassificationResult` – fields `input_field`, `orbit_id_complex`, `orbit_id_real`, `mode`,
  `confidence`, `certificate`, `exact_orbit_id_complex`, `exact_orbit_id_real`, `candidates`,
  `diagnostics`; methods `best_orbit_id()`, `exact_orbit_id()`, `is_exact()`, `is_certified()`,
  `is_numerical()`, `is_uncertain()`; property `orbit_id_real_candidates` (kept from version 1.0.0:
  `candidates` if the field is R and there are several candidates, otherwise `None`).
  `str(result)` is a one-line summary.
- `Confidence` – `Confidence.EXACT`, `Confidence.CERTIFIED`, `Confidence.NUMERICAL`,
  `Confidence.UNCERTAIN`.
- `ClassificationCertificate(float, exact=None)` – `float`: an `InvariantCertificate` with float
  entries (always present); `exact`: one with SymPy rationals (EXACT mode only).
- `InvariantCertificate` – fields `mode`, `field`, `jacobian` (the coefficients `A`, ..., `F` as a
  `Coeffs`), `phi1`, `phi2`, `psi1`, `det_phi1`, `det_phi2`, `rank_phi1`, `rank_phi2`, `rank_psi1`,
  `extras`.

In FLOAT mode the coefficients `int`, `Fraction`, `Decimal` and SymPy rationals are used exactly,
a `float` as the binary64 number it holds, any other real number after rounding with `float()`;
strings are rejected ([float_mode.md](float_mode.md), "The stored input"). The float entries of the
certificate are rounded values (`0.0` or `±inf` outside the range of floats); the ranks are exact.

`diagnostics` in FLOAT mode: `"tol"`, `"uncertainty_band"`, `"tests"` (a tuple of dictionaries with
the keys `"name"`, `"status"`, `"exact_nonzero"`, `"margin"` and `"bound"`, in the order of the
decision; `"bound"` is `"taylor"` if the status was decided with the bound of the exact Taylor
expansion, otherwise `"propagated"`), `"uncertain"`, `"uncertain_reasons"`, `"excluded"` (a dictionary
from the orbits removed from the candidates, because signs that the tests certify on the box rule
them out, to the reason), `"rank_Phi1"`, `"rank_Phi2"`, `"rank_Psi1"`, `"det_Phi1"`, `"det_Phi2"`. The names
of the tests are explained in `quadplane.backend_float.TEST_DESCRIPTIONS`
([float_mode.md](float_mode.md)).

## Catalog of orbits

- `ORBIT_IDS_COMPLEX` – the 17 identifiers `"f1"`, ..., `"f17"`.
- `ORBIT_IDS_REAL` – the 21 real identifiers (with `"f1_0"`, `"f4_0"`, `"f7_0"`, `"f13_0"`).
- `orbit_representative(orbit_id)` – the normal form, a `QuadraticMap` with integer coefficients.
- `orbit_info(orbit_id, *, field=Field.REAL)` – an `OrbitInfo`.
- `OrbitInfo` – fields `orbit_id`, `field`, `complex_orbit_id`, `dimension`, `mu` (number of points
  of a generic fibre over C), `generically_finite`, `proper` (the preimage of every bounded set is
  bounded), `is_automorphism`, `critical_set`, `discriminant`, `notes`.

An unknown identifier raises `NotSupportedError`.

## Critical set

- `critical_type(f, *, field=Field.REAL, mode=Mode.FLOAT, cfg=None)` – type of the critical set as a
  string.
- `critical_analyze(f, *, field=Field.REAL, mode=Mode.EXACT, cfg=None, with_factors=True, with_parametrization=False)`
  – returns a `ConicAnalysis`.
- `critical_set(f, *, mode=Mode.FLOAT, cfg=None)` – the conic `J(f) = 0` as a `Conic`. In FLOAT
  mode its coefficients are the exact Jacobian coefficients rounded to floats (multiplied by a
  common power of two if they are outside the range of normal floats); use `critical_analyze` or
  `critical_type` to determine the type.
- `CriticalConfig(float_cfg=ConicFloatConfig(), exact_max_denominator=1048576)`.
- `ConicFloatConfig(tol=1e-10, uncertainty_band=5.0)`.
- `Conic(coeffs)` – the conic with the coefficients `Coeffs(A, B, C, D, E, F)`. Methods:
  `analyze(*, mode, field=Field.REAL, float_cfg=None, with_factors=True, with_parametrization=False)`,
  `evaluate(x, y)`, `discriminant()`, `phi1()`, `phi2()`, `quad_matrix2(mode=...)`,
  `augmented_matrix3(mode=...)`, `factor_lines_exact(field=...)`, `parametrize_exact(point=...)`,
  `as_coeffs()`; properties `A`, ..., `F`.
- `ConicAnalysis` – fields `conic`, `mode`, `field`, `kind`, `confidence` (a `Confidence`),
  `invariants`, `factors`, `parametrization`, `notes`, `exact_kind`. `str(analysis)` is a one-line
  summary. In FLOAT mode, for the critical set of a map, `invariants` contains `"orbit"` (the orbit
  that `classify` reports with the same `tol` and band; `kind` is the type of its critical set),
  the tests of `classify`, `"excluded"` (the orbits that `classify` excludes, as `"orbit: reason"`)
  and `"candidates"` (the types of the critical sets of the candidates of `classify`); for a conic,
  the tests of the conic, `"candidates"` (types) and an empty `"excluded"`.
- `ConicKind` – `PLANE`, `EMPTY`, `LINE`, `DOUBLE_LINE`, `PARALLEL_LINES`, `INTERSECTING_LINES`,
  `PARABOLA`, `HYPERBOLA`, `ELLIPSE`, `POINT`, `UNKNOWN` (values: the lower-case names). With
  `field=Field.COMPLEX`, `HYPERBOLA` and `ELLIPSE` denote the same complex affine type (a smooth
  conic with two points at infinity) and differ only by the sign of `B^2 − 4AC`.
- `Line(a, b, c)` – the line `a x + b y + c = 0`; methods `as_tuple()`, `evaluate(x, y)`.
- `RationalParametrization(t, x, y, base_point=None)` – a parametrization `(x(t), y(t))` of a
  parabola, hyperbola or ellipse with a rational point (EXACT mode). It is returned by
  `Conic.parametrize_exact(point=...)` for a given rational point; without `point`, points with
  integer coordinates of absolute value at most `search_bound` (default 5) are tried. `analyze` and
  `critical_analyze` attach it to the result when `with_parametrization=True` and such a point is
  found.

## Critical values and discriminant

These functions need SymPy and work in `Mode.EXACT` only.

- `critical_values(f, *, mode=Mode.EXACT, field=Field.REAL, orbit_id=None, cfg=None)` – the ideal
  of the Zariski closure of `f(C(f))`, computed exactly (over R the set of critical values can be a
  proper subset of its real zero set; it is not computed).
- `discriminant(f, *, mode=Mode.EXACT, field=Field.REAL, orbit_id=None, cfg=None)` – the
  discriminant; over R it equals the critical values.
- `critical_values_for_orbit(orbit_id, *, mode=Mode.EXACT, field=Field.REAL, cfg=None)`,
  `discriminant_for_orbit(orbit_id, *, mode=Mode.EXACT, field=Field.REAL, cfg=None)` – the stored
  results for the normal forms.
- `DiscriminantConfig(method="groebner", compute_singularities=True, max_degree_singularities=6, factor_over_complex=False, exact_max_denominator=1048576)`
  – `method` is `"groebner"`, `"fastpath"` or `"auto"` (`"hybrid"`); the last two use the stored
  results when `orbit_id` is given and the map is exactly that normal form.
- `DiscriminantResult` – fields `mode`, `field`, `kind`, `generators`, `principal_curve`, `degree`,
  `factorization_QQ`, `factorization_QQi`, `singularities`, `isolated_points`, `method`,
  `fastpath_used`, `orbit_id`, `invariants`, `notes`. `str(result)` is a short summary.
- `DiscriminantKind` – `EMPTY`, `PLANE`, `CURVE`, `FINITE`.

## Invariants

All functions work with any coefficient type and return nested tuples. They use only additions,
subtractions and multiplications, so the coefficients can also be SymPy expressions, for example
for a family of maps with parameters ([user_guide.md](user_guide.md), "Families with parameters").
`classify` and the functions of the two preceding sections need numerical coefficients.

- `jacobian_coeffs(g, h)` – the coefficients `(A, B, C, D, E, F)` of the Jacobian as a `Coeffs`.
- `phi1_matrix(A, B, C)`, `phi1_from_jacobian(j)`, `phi1_det(A, B, C)` – the matrix `Φ1` and its
  determinant.
- `phi2_matrix(A, B, C, D, E, F)`, `phi2_from_jacobian(j)`, `phi2_det(A, B, C, D, E, F)` – the
  matrix `Φ2` and its determinant.
- `phi3_matrix(g, h)`, `phi4_matrix(g, h)`, `psi1_matrix(g, h)` – the matrices `Φ3`, `Φ4`, `Ψ1`.
- `det2(m)`, `det3(m)` – determinants of 2×2 and 3×3 matrices.

## Exceptions

- `QuadplaneError` – base class; attributes `message`, `hint`, `context`, `code`; method
  `as_dict()`.
- `InvalidMapError` (`ValueError`), `ExactConversionError` (`ValueError`), `NotSupportedError`
  (`ValueError`), `MissingOptionalDependencyError` (`ImportError`), `DiscriminantComputationError`
  (`RuntimeError`), `QuadplaneInternalError` (`RuntimeError`).

## Version

- `__version__` – the version string, `"1.1.1"`.

## Other modules

The following modules are used by the functions above and can be imported directly; their contents
are documented in the source files.

| module | contents |
|---|---|
| `quadplane.backend_float` | exact evaluation of the invariants of float input, the perturbation bounds, and the signs of the tests on the orbits (`ORBIT_SIGNS`, `ORBIT_PAIR_SIGNS`, `ORBIT_TRIPLE_SIGNS`, `excluded_orbits`) ([float_mode.md](float_mode.md), [method.md](method.md)) |
| `quadplane.backend_exact` | conversion to rationals and the exact predicates |
| `quadplane.classification_exact` | the exact classifier |
| `quadplane.cas` | SymPy helpers: `expr_from_map(f, x, y)`, `expr_from_coeffs(p, x, y)`, `jacobian_expr(f, x, y)` |
| `quadplane.orbits` | the tables `ORBIT_REPRESENTATIVES`, `ORBIT_INFO_REAL`, `ORBIT_INFO_COMPLEX` |
