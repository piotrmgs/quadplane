# Changelog

## 1.1.1 – changes since 1.1.0

The release is backward compatible: no function, class, field or key was removed or renamed. The
interface changes by additions: the diagnostics key `"excluded"`, the key `"bound"` in the entries
of `diagnostics["tests"]`, the keys `"orbit"` (for the critical set of a map) and `"excluded"` in
the `invariants` of a `ConicAnalysis` in FLOAT mode, the fields `certified_signs` and `bound` of
`TestOutcome`, and `COMPONENTS`, `SIGN_TESTS`, `ORBIT_SIGNS`, `ORBIT_PAIR_SIGNS`,
`ORBIT_TRIPLE_SIGNS`, `CRITICAL_SET_TYPES` and `excluded_orbits` in `quadplane.backend_float`. The
floating-point answers change as follows.

- A component of a test whose absolute value exceeds its bound has its sign on the whole
  perturbation box, and every real orbit forces signs on the test polynomials (for example
  `det Φ1 < 0` at every real map of `f3`). An orbit that contradicts the certified signs through one
  of the tabulated sign relations contains no map of the box; it is no longer reported and no longer
  listed in `candidates`. If the orbit reached at the tolerance is such an orbit, the result is
  `uncertain` and the orbit of the stored input is reported. Example: for
  `(x^2 − t y^2 + 2x, x^2 + t xy − t y^2 + 2x + t(1 − t) y)` with `t = 2^-16`, version 1.1.0 reported
  `f3` (uncertain) although `det Φ1 > 0` on the whole box; now `f1_0` (uncertain, candidates
  `f1_0`, `f4_0`). The signs are listed in `quadplane.backend_float.ORBIT_SIGNS` (single
  components), `ORBIT_PAIR_SIGNS` (products of two components) and `ORBIT_TRIPLE_SIGNS` (products
  of three components); the test suite proves every entry.
- If the tests lead to `f2` although `det Φ2`, which is nonzero on `f2`, is judged zero, and the
  stored input is not in `f2`, the result is `uncertain` and the orbit of the stored input is
  reported: no map has `det Φ1 = det Φ2 = 0` and a parabola as critical set, so the tests of `det Φ1`
  and `det Φ2` count as undecided. Example: for `(x^2 − x, xy + 2^-20 y^2)`, a map of `f3`, version
  1.1.0 reported `f2` (numerical); now `f3` (uncertain, candidates `f1`, `f1_0`, `f2`, `f3`).
  Consequently, if a map with `rank Φ1 < 2` (`rank Φ2 < 3`) differs from the input by at most
  `tol/uncertainty_band`, the orbit of a `numerical` answer has the same property
  (`docs/float_mode.md`, (G3)). A map of `f2` close to `f5` whose coefficients were rounded is also
  `uncertain` in a wider range than before.
- `critical_analyze(mode=Mode.FLOAT)` reports the type of the critical set of the orbit that
  `classify` reports, with the same confidence; `invariants["candidates"]` lists the types for the
  candidates of `classify`. `invariants["tests"]`, `invariants["borderline_tests"]` and
  `invariants["undecided_signs"]` are now those of `classify` (in 1.1.0 those of the conic `J = 0`,
  which `Conic.analyze` still reports).
  For the map of the first item (`t = 2^-16`), version 1.1.0 reported the critical set `point`
  (numerical) next to the orbit `f3`; now `ellipse` (uncertain, candidates `ellipse`, `point`) next
  to `f1_0`.
  An imaginary ellipse or two imaginary parallel lines are never reported for a map.
- When the first-order term alone would decide a test differently from the bound `Δ`, the test is
  decided with the bound of the exact Taylor expansion of its polynomial (integer arithmetic, no
  new dependency), which is never larger than `Δ`. With `t = 2^-13`, the map of the first item was
  reported as `f3` (numerical) by version 1.1.0 and is now `f1_0` (certified); maps near the orbit
  `f15` that were reported as `f3` are now mostly certified in the generic orbit. New key `"bound"`
  in the entries of `diagnostics["tests"]`.
- `TestOutcome` has the new fields `certified_signs` and `bound`.
- Cost: on rounded conjugates of the normal forms, `classify` in FLOAT mode takes about twice as
  long as in version 1.1.0 (about the same time for `certified` answers), and about 2 ms more where
  the Taylor bound is used (maps near `f15`); `critical_analyze` in FLOAT mode, which now classifies
  the map, takes two to three times as long. The run times of the paper are measured by
  `paper/timings.py`.
- Documentation: `docs/float_mode.md` describes the Taylor bound, the compatibility check, the new
  guarantee (G4), and what a tolerance-based answer does not determine (the orbit of an unknown map
  that the input approximates); `docs/method.md` lists the signs of the tests on the orbits with
  their proofs; the README gives the commands to reproduce the tests and the paper.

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
