# Documentation

| page | contents |
|---|---|
| [user_guide.md](user_guide.md) | how to enter maps, classify them, and compute critical sets, critical values and discriminants; with examples and their output |
| [float_mode.md](float_mode.md) | what the floating-point mode computes and what `certified`, `numerical` and `uncertain` mean |
| [method.md](method.md) | the invariants, the decision procedure and its relation to the theorems of Farnik and Jelonek |
| [orbits.md](orbits.md) | the 21 real and 17 complex orbits with their normal forms |
| [api.md](api.md) | reference of the public interface |

The pages are plain Markdown and are meant to be read on GitHub. Every Python block in them, and in
the main [README](../README.md), is executed by the test suite, and the printed results are compared
with the output shown.

Runnable scripts are in [`../examples`](../examples):

| script | topic |
|---|---|
| `01_classify.py` | classification in both modes, equivalent maps, real and complex equivalence |
| `02_float_confidence.py` | the confidence levels of the floating-point mode on a family of maps |
| `03_critical_values.py` | critical set, critical values and discriminant in exact mode (needs SymPy) |
| `04_orbit_catalog.py` | table of all orbits |
