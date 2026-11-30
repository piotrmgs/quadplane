"""Classify quadratic maps of the plane.

Run from the repository root, after installing the package (see README.md):

    python examples/01_classify.py

The first part needs no extra package; the exact mode needs SymPy.
"""

from __future__ import annotations

from fractions import Fraction

from quadplane import (
    Affine2,
    Coeffs,
    Field,
    Mode,
    QuadraticMap,
    classify,
    conjugate_map,
    orbit_info,
)


def main() -> None:
    # A polynomial a*x^2 + b*x*y + c*y^2 + d*x + e*y + f is given by Coeffs(a, b, c, d, e, f).
    f = QuadraticMap(
        g=Coeffs(1, 0, 0, 0, 1, 0),  # x^2 + y
        h=Coeffs(0, 0, 1, 1, 0, 0),  # y^2 + x
    )
    print("map:", f)

    res = classify(f)  # floating-point mode, equivalence over the reals
    print("orbit:", res.best_orbit_id(), "| confidence:", res.confidence.value)
    info = orbit_info(res.best_orbit_id(), field=Field.REAL)
    print("critical set of the normal form:", info.critical_set)
    print("generic number of preimages over C:", info.mu)

    # Equivalent maps: L o f o R for invertible affine L and R.
    L = Affine2.from_parts(((2, 1), (1, 1)), (3, -2))
    R = Affine2.from_parts(((1, -2), (3, 5)), (-1, 4))
    f2 = conjugate_map(f, L, R)
    print("\nL o f o R:", f2)
    print("orbit:", classify(f2).best_orbit_id())

    # The Henon map (x, y) -> (1 - a x^2 + y, b x) is a polynomial automorphism
    # of the plane for a*b != 0; its orbit is f10.
    a, b = 1.4, 0.3
    henon = QuadraticMap(g=Coeffs(-a, 0, 0, 0, 1, 1), h=Coeffs(0, 0, 0, b, 0, 0))
    res = classify(henon)
    print("\nHenon map:", henon)
    print("orbit:", res.best_orbit_id(), "| confidence:", res.confidence.value)
    print("automorphism:", orbit_info(res.best_orbit_id(), field=Field.REAL).is_automorphism)

    # Real and complex equivalence differ for four orbits.
    circle = QuadraticMap(g=Coeffs(1, 0, 1, 0, 0, 0), h=Coeffs(0, 0, 0, 1, 0, 0))  # (x^2 + y^2, x)
    print("\nmap:", circle)
    print("over R:", classify(circle, field=Field.REAL).best_orbit_id())
    print("over C:", classify(circle, field=Field.COMPLEX).best_orbit_id())

    # Exact mode: rational coefficients, rational arithmetic (requires SymPy).
    try:
        exact = QuadraticMap(
            g=Coeffs(Fraction(1, 3), 0, 0, 0, Fraction(2, 7), 0),
            h=Coeffs(0, 0, 5, Fraction(-1, 2), 0, 0),
        )
        res = classify(exact, mode=Mode.EXACT)
    except ImportError as exc:
        print("\nexact mode not available:", exc)
    else:
        print("\nmap:", exact)
        print("orbit:", res.best_orbit_id(), "| confidence:", res.confidence.value)
        cert = res.certificate.exact
        assert cert is not None
        print("det Phi1 =", cert.det_phi1, "| det Phi2 =", cert.det_phi2)


if __name__ == "__main__":
    main()
