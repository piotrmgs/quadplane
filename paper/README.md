# Scripts behind the paper

This folder regenerates every number, table and figure of

> P. Migus, *quadplane: Classification of quadratic polynomial maps of the plane up to affine
> equivalence* (submitted to SoftwareX).

The scripts use only the public interface of `quadplane` (`from quadplane import ...`).
Compositions `L ∘ f ∘ R` and the decision procedure printed in the paper are implemented here once
more, with Python fractions, so that the checks do not rely on the code they test.

## Requirements

Install the package with the exact backend, and the two libraries used only in this folder:

```bash
python -m pip install -e ".[exact]"          # from the repository root
python -m pip install matplotlib z3-solver   # figures; comparison with a general-purpose solver
```

## How to run

Run the scripts from this folder. Each one prints a short summary and writes its results to
`paper/output/` (JSON files, the LaTeX source of Table 2, PDF figures). All random choices use
fixed seeds.

```bash
cd paper
python check_procedure.py
python check_geometry.py
python table_orbits.py
python example_power_flow.py
python example_kopel.py
python example_distance_squared.py
python robustness_float.py
python fig_robustness.py           # needs the output of robustness_float.py
python timings.py
python generic_solver.py           # about 13 minutes with the default limit of 60 s per query
python fig_architecture.py
```

| Script | Used in the paper for | Run time |
|---|---|---|
| `check_procedure.py` | Section 2.2: the decision procedure as printed agrees with the package on 6104 maps over both fields; Section 4: the 18 normal forms of Nien, Peckham and McGehee | 14 s |
| `check_geometry.py` | Section 2.2: critical values and discriminants of 105 random conjugates | 15 s |
| `table_orbits.py` | Table 2 (orbits and defining conditions) | 1 s |
| `example_power_flow.py` | Section 2.3 (sample session) | 1 s |
| `example_kopel.py` | Section 3.1 and Figure 2 | 2 s |
| `example_distance_squared.py` | Section 4 (generalized distance-squared mappings) | 2 s |
| `robustness_float.py` | Section 3.2 (families approaching a smaller orbit, perturbations, ill-conditioned transformations; also scalings) | 95 s |
| `fig_robustness.py` | Figure 3 | 1 s |
| `timings.py` | Section 3.3 (run times) | 35 s |
| `generic_solver.py` | Section 3.3 (comparison with the SMT solver Z3) | 13 min |
| `fig_architecture.py` | Figure 1 | 1 s |
| `common.py` | helpers shared by the scripts (not run directly) | |

`generic_solver.py` accepts the time limit per query in seconds and the number of random integer
maps, for example `python generic_solver.py 5 1` for a quick run. The other scripts accept the
sample sizes described in their first lines.

## Reference results

The folder `results/` contains the output of the run used for the paper: the JSON files and the
LaTeX source of Table 2. Each JSON file records the versions of quadplane, Python and SymPy and the
platform. With the same versions, a new run reproduces these files exactly, apart from the
measured times in `timings.json` and `generic_solver.json`; on another machine Z3 may also decide
a query that reached the time limit here, or the reverse.

The reference run used Python 3.13.18, SymPy 1.14.0, Z3 5.4.1 (`z3-solver` 5.4.1.0) and
matplotlib 3.11.2 on Linux (x86-64, Intel Xeon 2.3 GHz, one core per script). The run times in the
table above are those of this run.

The number of tests quoted in the paper is the number reported by `python -m pytest` in the
repository root with the extras `exact` and `dev` installed.
