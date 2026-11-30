# Changelog

## 1.1.0 – changes since 1.0.0

Floating-point mode

- `Mode.FLOAT` no longer uses singular values and fixed thresholds. Exact coefficients (`int`,
  `Fraction`, `Decimal`, SymPy rationals) are not rounded any more, and a `float` is taken as the
  binary number it holds. The invariants of this stored input are evaluated exactly with integer
  arithmetic, and every test of the
  decision procedure is checked against coefficient perturbations of relative size `tol` by means of
  a rigorous bound (see `docs/float_mode.md`).
- The result reports the orbit of the stored input (`exact_orbit_id_real`,
  `exact_orbit_id_complex`), the reported orbit, the list `candidates` and, in
  `diagnostics["tests"]`, every test with its margin.
- `Confidence` has the values `EXACT`, `CERTIFIED`, `NUMERICAL`, `UNCERTAIN`; `CERTAIN` was removed.
- Strings are no longer accepted as coefficients.
- `critical_set` in FLOAT mode rounds the exactly computed Jacobian and rescales it by a power of
  two when its coefficients are outside the range of floats (no underflow to zero, no overflow).
- The result is unchanged when a component of the map is multiplied by a power of two. In version
  1.0.0 small coefficients were compared with absolute thresholds, so that, for example,
  `(1e-6*x*y, 0)` was reported as `f15` instead of `f13`.
- `ClassifierConfig` and `ConicFloatConfig` have the fields `tol` and `uncertainty_band`; the fields
  `rtol_rank`, `rtol_divides`, `rtol_zero`, `rank0_align_ratio`, `rank0_align_hard_fail`,
  `atol_rank`, `atol_zero`, `band` were removed.
- `critical_analyze` and `Conic.analyze` in FLOAT mode follow the same rules and decide all types
  of degenerate conics; `ConicAnalysis` has the new field `exact_kind`.
- In FLOAT mode the certificate contains the exact invariants of the stored input rounded to
  floats, and exact ranks.

Critical values and discriminant

- Singular points and isolated points are computed from zero-dimensional Groebner bases. In version
  1.0.0 a general equation solver was used, and the default call did not finish within a minute
  for some maps of the orbits `f1` and `f1_0`.
- The stored results for the normal forms (`method="fastpath"` or `"auto"`) are used only if the
  given map is that normal form. Before, they were returned for any map when `orbit_id` was passed.
- `DiscriminantConfig(factor_over_complex=True)` raised an error; fixed.
- Line factors of a conic are returned in a fixed order.

Interface

- New: `map_from_expr`, `Coeffs.to_string`, readable `str()` of polynomials and maps;
  `str()` of a `ClassificationResult`, `ConicAnalysis` or `DiscriminantResult` is a short summary.
- `mode` and `field` may be given as strings (`"exact"`, `"float"`, `"R"`, `"C"`); an unknown value
  raises `NotSupportedError`. In version 1.0.0 a string was not recognised and the computation
  silently used another mode or field.
- `QuadraticMap` converts a sequence of six numbers to `Coeffs` and rejects anything else with
  `InvalidMapError`; the functions raise `InvalidMapError` when their argument is not a
  `QuadraticMap`.
- `orbit_info` and `orbit_representative` raise `NotSupportedError` (a `ValueError`) for an unknown
  identifier; in version 1.0.0 they raised `KeyError`. `orbit_info` has the default
  `field=Field.REAL`. `critical_values` and `discriminant` reject an unknown `orbit_id`.
- `ConicAnalysis.confidence` is a `Confidence` (its members compare equal to the former strings).
- `Affine2`, `conjugate_map`, `precompose_map`, `postcompose_map` and the exception classes can be
  imported from `quadplane`.
- `require_sympy` raises `MissingOptionalDependencyError` (a subclass of `ImportError`).
- Removed: the module `quadplane.formatting`; the unused functions `groebner_eliminate`,
  `homogenized_expr_from_coeffs`, `homogenized_map_expr` (`quadplane.cas`), `rational_sqrt`,
  `is_square_QQ`, `divides_QQ`, `det_exact` and the exception aliases of `quadplane.backend_exact`;
  `ComputationLimitError`; the numerical helpers of the former `quadplane.backend_float`.
- `Conic.quad_matrix2` and `Conic.augmented_matrix3` return nested tuples in FLOAT mode.
- `with_parametrization=True` (`critical_analyze`, `Conic.analyze`) also applies to hyperbolas and
  ellipses; in version 1.0.0 only parabolas were parametrized.

Packaging

- NumPy is no longer required; the package has no dependencies, SymPy is optional (`[exact]`).
- Source layout `src/quadplane`; supported Python versions 3.10 to 3.14.
- The documentation is plain Markdown in `docs/`; all its code blocks are run by the test suite.
- The exact classifier (`Mode.EXACT`) is unchanged.

## 1.0.0

First version: exact and floating-point classification, catalog of orbits, critical set, critical
values and discriminant.
