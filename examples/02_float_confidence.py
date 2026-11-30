"""Meaning of the confidence levels of the floating-point mode.

Run from the repository root, after installing the package (see README.md):

    python examples/02_float_confidence.py

No extra package is needed.
"""

from __future__ import annotations

from quadplane import ClassifierConfig, Coeffs, QuadraticMap, classify


def show(label: str, f: QuadraticMap[float], cfg: ClassifierConfig | None = None) -> None:
    res = classify(f, cfg)
    line = f"{label:<12} reported {res.orbit_id_real:<5} {res.confidence.value:<10}"
    line += f" stored input {res.exact_orbit_id_real:<5}"
    if len(res.candidates) > 1:
        line += f" candidates {', '.join(res.candidates)}"
    print(line)


def main() -> None:
    # f_eps = (x^2 + eps*y, y^2 + eps*x) lies in the generic orbit f1 for eps != 0
    # and equals the normal form f4 = (x^2, y^2) for eps = 0.
    print("f_eps = (x^2 + eps*y, y^2 + eps*x), default tolerance 1e-10")
    for eps in (1e-2, 1e-6, 1e-9, 1e-10, 1e-11, 1e-12, 1e-15, 0.0):
        f = QuadraticMap(g=Coeffs(1, 0, 0, 0, eps, 0), h=Coeffs(0, 0, 1, eps, 0, 0))
        show(f"eps = {eps:g}", f)

    # The tolerance states how accurately the coefficients are known.
    print("\nthe same map with eps = 1e-6 and different tolerances")
    f = QuadraticMap(g=Coeffs(1, 0, 0, 0, 1e-6, 0), h=Coeffs(0, 0, 1, 1e-6, 0, 0))
    for tol in (1e-10, 1e-6, 1e-3, 0.0):
        show(f"tol = {tol:g}", f, ClassifierConfig(tol=tol))

    # Decimal numbers are rounded when they are stored as binary floats.
    # 0.1*(x + 3y)^2 is a square, but the stored numbers 0.1, 0.6, 0.9 are not
    # exactly in the ratio 1 : 6 : 9.
    print("\n(0.1*x^2 + 0.6*x*y + 0.9*y^2, 0)")
    show("", QuadraticMap(g=Coeffs(0.1, 0.6, 0.9, 0, 0, 0), h=Coeffs(0, 0, 0, 0, 0, 0)))

    # The result does not change when a component is multiplied by a power of two.
    print("\n(2^-40 * (x^2 + y), 2^30 * (y^2 + x))")
    f = QuadraticMap(
        g=Coeffs(2.0**-40, 0, 0, 0, 2.0**-40, 0), h=Coeffs(0, 0, 2.0**30, 2.0**30, 0, 0)
    )
    show("", f)

    # Every test on the decision path, with its margin.
    res = classify(QuadraticMap(g=Coeffs(1, 0, 0, 0, 1e-11, 0), h=Coeffs(0, 0, 1, 1e-11, 0, 0)))
    print("\ntests for eps = 1e-11:")
    for test in res.diagnostics["tests"]:
        print(f"  {test['name']:<12} {test['status']:<10} margin {test['margin']:.3g}")


if __name__ == "__main__":
    main()
