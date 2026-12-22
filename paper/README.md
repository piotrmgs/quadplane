# Scripts behind the paper

This folder regenerates every number, table and figure of

> P. Migus, *quadplane: Classification of quadratic polynomial maps of the plane up to affine
> equivalence* (submitted to SoftwareX),

and of its supplementary material.

The scripts use the public interface of `quadplane` (`from quadplane import ...`), with three exceptions:
`check_consistency.py` and `float_examples.py` also read the signs of the individual tests from
`quadplane.backend_float`, and `timings.py` times the ranks computed by the exact backend.
Compositions `L ∘ f ∘ R`, the decision procedure printed in the paper and the perturbation bound
of its Section 2.2 are implemented here once more, with Python fractions, so that the checks do not
rely on the code they test.

## Requirements

Install the package with the exact backend, and the two libraries used only in this folder:

```bash
python -m pip install -e ".[exact]"          # from the repository root
python -m pip install matplotlib z3-solver   # figures (with NumPy); comparison with a general-purpose solver
```

## How to run

Run the scripts from this folder, in this order (the last ones read the output of the earlier
ones). Each script prints a short summary and writes its results to `paper/output/` (JSON files,
LaTeX tables, PDF figures). All random choices use fixed seeds.

```bash
cd paper
python check_procedure.py
python check_geometry.py
python table_orbits.py
python example_power_flow.py
python example_kopel.py
python example_distance_squared.py
python float_examples.py
python robustness_float.py
python fig_robustness.py           # needs the output of robustness_float.py
python check_consistency.py        # uses the inputs of robustness_float.py
python bound_f15.py
python timings.py
python generic_solver.py           # about 16 minutes with the default limit of 60 s per query
python tables_supplement.py        # needs the output of float_examples, bound_f15, timings, generic_solver
python fig_architecture.py
```

| Script | Used in the paper for | Run time |
|---|---|---|
| `check_procedure.py` | Section 2.2: the decision procedure as printed agrees with the package on 6104 maps over both fields; Section 4: the 18 normal forms of Nien, Peckham and McGehee | 27 s |
| `check_geometry.py` | Section 2.2: critical values and discriminants of 105 random conjugates | 29 s |
| `table_orbits.py` | Table 2 (orbits and defining conditions) | 1 s |
| `example_power_flow.py` | Section 2.3 (sample session) | 1 s |
| `example_kopel.py` | Section 3.1 and Figure 2 | 4 s |
| `example_distance_squared.py` | Section 4 (generalized distance-squared mappings: symbolic invariants and a scan) | 3 s |
| `float_examples.py` | Sections 2.2 and 3.2 (worked example of the bound, first-order tests, two maps, limits of the answer at the tolerance); supplementary Sections S1-S3 | 3 s |
| `robustness_float.py` | Section 3.2 (families approaching a smaller orbit, perturbations, ill-conditioned transformations; also scalings) | 157 s |
| `fig_robustness.py` | Figure 3 | 2 s |
| `check_consistency.py` | supplementary Section S3: relations among two, three or four test components found at random maps of each orbit and compared with the tables of `quadplane.backend_float`; answers at band 5 and band 1 that contradict a relation that the package does not use | 254 s |
| `bound_f15.py` | Section 3.2 and supplementary Section S4 (the bound for det Φ2 near the orbit f15) | 259 s |
| `timings.py` | Section 3.3, Table 3 and supplementary Table S5 (run times, memory, coefficient size) | 160 s |
| `generic_solver.py` | Section 3.3, Table 3 and supplementary Table S6 (the same inputs for quadplane, a baseline and the SMT solver Z3) | 17 min |
| `tables_supplement.py` | Table 3 and supplementary Tables S1-S6 (LaTeX) | 1 s |
| `fig_architecture.py` | Figure 1 | 1 s |
| `common.py` | helpers shared by the scripts (not run directly) | |

`generic_solver.py` accepts the time limit per query in seconds and the number of random integer
maps, for example `python generic_solver.py 5 1` for a quick run. The other scripts accept the
sample sizes described in their first lines.

## Reference results

The folder `results/` contains the output of the run used for the paper: the JSON files and the
LaTeX tables. Each JSON file records the versions of quadplane, Python and SymPy and the platform.
With the same versions and platform, a new run reproduces these files exactly, apart from the measured
times and memory in `timings.json` and `generic_solver.json` and the run time in `check_consistency.json`;
on another machine Z3 may also decide a query that reached the time limit here, or the reverse.

The reference run used Python 3.13.18, SymPy 1.14.0, Z3 5.4.1 (`z3-solver` 5.4.1.0) and
matplotlib 3.11.2 on Linux (x86-64, one core per script); `timings.py` and `generic_solver.py` ran
alone on an Intel Xeon at 2.1 GHz. The run times in the table above are those of this run.

The number of tests quoted in the paper is the number reported by `python -m pytest` in the
repository root with the extras `exact` and `dev` installed.
