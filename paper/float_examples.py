"""Examples of the floating-point mode quoted in Sections 2.2 and 3.2 and in the supplement (S1-S3).

(a) Worked example of the bound: for f = (x^2 + y, y^2 + x) the rules of Section 2.2
    (re-implemented in common.py) are applied with the tolerance tau as a symbol; the
    script prints value, sigma (the first-order term, omega in the paper) and rho of
    A, ..., F, det Phi1 and det Phi2 as polynomials in tau, compares the margins
    |v| / Delta at tau = 1e-10 with those reported by quadplane, and evaluates det Phi1
    at one point of the box (a lower bound for the largest change).
(b) First-order tests: on the family (x^2 - x + eps y, xy) (orbit f2 for eps != 0, f5 for
    eps = 0) the margin of det Phi2 is compared with that of the pair (BD - 2AE, 2CD - BE)
    that the package tests on this branch.
(c) Two maps with exactly representable coefficients: a map of the orbit f1_0 whose tests
    at the default tolerance would lead to f3 (an orbit that the sign of det Phi1 excludes),
    and (x^2 + 2^-40 y, y^2), a map of f3 within the tolerance of f4.
(d) Limits of the answer at the tolerance: (x^2 - x, xy + 2^-20 y^2) lies in f3; its tests give
    det Phi1 and det Phi2 zero and the pair (BD - 2AE, 2CD - BE) nonzero, which no map has.
    (x, x^2 + 2^-k xy) lies in f8 and tends to a map of f11; for some k the answer is f9.
    A map of f1_0 that is reported as f8 with the band 1, although three signs that are fixed
    on the box cannot occur together on f8 (the relation is checked symbolically).

Usage:  python float_examples.py
Output: output/float_examples.json and a summary on stdout.
"""

from __future__ import annotations

from fractions import Fraction as Fr

import sympy as sp
from common import (
    box_radii,
    degenerate_parabola_with_bound,
    det_phi1_with_bound,
    det_phi2_with_bound,
    jacobian_with_bounds,
    save_json,
    taylor_change_bound,
    to_map,
)

from quadplane import ClassifierConfig, Field, Mode, classify, critical_analyze
from quadplane.backend_float import InvariantEvaluator, exact_ratios

TOL = Fr(1, 10**10)
BAND = 5


def status(value, delta) -> str:
    if value == 0 or abs(value) <= delta / BAND:
        return "zero"
    return "nonzero" if abs(value) > BAND * delta else "borderline"


def tests_of(result) -> list:
    return [[t["name"], t["status"], t["margin"], t["bound"]] for t in result.diagnostics["tests"]]


def worked_example() -> dict:
    tau = sp.Symbol("tau", positive=True)
    f = ((1, 0, 0, 0, 1, 0), (0, 0, 1, 1, 0, 0))  # (x^2 + y, y^2 + x)
    z = [sp.Integer(v) for v in f[0][:5] + f[1][:5]]
    jac = jacobian_with_bounds(z, [tau] * 10)
    out = {
        name: {"value": str(q[0]), "sigma": str(q[2]), "rho": str(sp.expand(q[3]))}
        for name, q in zip("ABCDEF", jac, strict=True)
    }
    result = classify(to_map(f))
    reported = {t["name"]: t["margin"] for t in result.diagnostics["tests"]}
    for name, q in (("det_phi1", det_phi1_with_bound(jac)), ("det_phi2", det_phi2_with_bound(jac))):
        delta = sp.expand(q[2] + q[3])
        margin = abs(q[0]) / delta.subs(tau, sp.Rational(1, 10**10))
        out[name] = {
            "value": str(q[0]),
            "gradient": [str(w) for w in q[1]],
            "sigma": str(q[2]),
            "rho": str(sp.expand(q[3])),
            "margin_at_1e-10": float(margin),
            "margin_reported_by_quadplane": reported[name],
        }
    # det Phi1 at the point a1 -> 1 + tau, c2 -> 1 + tau of the box: -16 (1 + tau)^4
    t = sp.Symbol("t", positive=True)
    a1, c2 = 1 + t, 1 + t
    change = sp.expand(-4 * (2 * (a1 * c2)) ** 2 + 16)  # det Phi1 = -B^2 with B = 4 a1 c2
    out["det_phi1_change_at_a_point"] = str(sp.expand(change.subs(t, tau)))
    out["answer"] = [result.orbit_id_real, result.confidence.value]
    return out


def first_order() -> list:
    rows = []
    for k in range(3, 13):
        eps = Fr(1, 10**k)
        f = ((Fr(1), Fr(0), Fr(0), Fr(-1), eps, Fr(0)), (Fr(0), Fr(1), Fr(0), Fr(0), Fr(0), Fr(0)))
        z = list(f[0][:5] + f[1][:5])
        jac = jacobian_with_bounds(z, box_radii(z, TOL))
        p2 = det_phi2_with_bound(jac)
        pair = degenerate_parabola_with_bound(jac)
        taylor, _ = taylor_change_bound(z, box_radii(z, TOL))
        result = classify(to_map(f))
        reported = {
            t["name"]: (t["status"], t["margin"], t["bound"]) for t in result.diagnostics["tests"]
        }
        margin2 = abs(p2[0]) / (p2[2] + p2[3])
        rows.append(
            {
                "eps": f"1e-{k}",
                "det_phi2_margin": float(margin2),
                "det_phi2_status": status(p2[0], p2[2] + p2[3]),
                "det_phi2_margin_taylor": float(abs(p2[0]) / taylor),
                "det_phi2_status_taylor": status(p2[0], taylor),
                "pair_margin": max(float(abs(q[0]) / (q[2] + q[3])) for q in pair),
                "pair_status_reported_by_quadplane": reported["degenerate_parabola"][0],
                "pair_margin_reported_by_quadplane": reported["degenerate_parabola"][1],
                "pair_bound_reported_by_quadplane": reported["degenerate_parabola"][2],
                "answer": [result.orbit_id_real, result.confidence.value],
            }
        )
    return rows


def two_maps() -> dict:
    t = 2.0**-13
    maps = {
        "f1_0 map, t = 2^-13": (
            (1.0, 0.0, -t, 2.0, 0.0, 0.0),  # x^2 - t y^2 + 2x
            (1.0, t, -t, 2.0, t * (1 - t), 0.0),  # x^2 + t xy - t y^2 + 2x + t(1-t) y
        ),
        "(x^2 + 2^-40 y, y^2)": (
            (1.0, 0.0, 0.0, 0.0, 2.0**-40, 0.0),
            (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        ),
    }
    out = {}
    for name, f in maps.items():
        assert all(Fr(v) == Fr(v).limit_denominator(2**60) for p in f for v in p)
        entry = {}
        for field in (Field.REAL, Field.COMPLEX):
            r = classify(to_map(f), field=field)
            entry[field.value] = {
                "reported": r.best_orbit_id(),
                "confidence": r.confidence.value,
                "exact": r.exact_orbit_id(),
                "candidates": list(r.candidates),
                "tests": tests_of(r),
                "uncertain_reasons": list(r.diagnostics.get("uncertain_reasons", ())),
            }
        # margin of det Phi2 with the bound Delta alone (rules of Section 2.2, common.py)
        z = [Fr(v) for v in f[0][:5] + f[1][:5]]
        p2 = det_phi2_with_bound(jacobian_with_bounds(z, box_radii(z, TOL)))
        entry["det_phi2_margin_with_delta"] = float(abs(p2[0]) / (p2[2] + p2[3]))
        conic = critical_analyze(to_map(f), mode=Mode.FLOAT)
        entry["critical set (FLOAT)"] = {
            "reported": conic.kind.value,
            "exact": conic.exact_kind.value,
            "confidence": str(getattr(conic.confidence, "value", conic.confidence)),
        }
        for tol in (1e-12, 1e-13):
            r = classify(to_map(f), ClassifierConfig(tol=tol))
            entry[f"R, tol={tol:g}"] = {
                "reported": r.best_orbit_id(),
                "confidence": r.confidence.value,
                "exact": r.exact_orbit_id(),
            }
        out[name] = entry
    return out


def answer(f, config=None, field=Field.REAL) -> dict:
    r = classify(to_map(f), config, field=field)
    return {
        "reported": r.best_orbit_id(),
        "confidence": r.confidence.value,
        "exact": r.exact_orbit_id(),
        "candidates": list(r.candidates),
        "excluded": dict(r.diagnostics["excluded"]),
        "tests": tests_of(r),
        "uncertain_reasons": list(r.diagnostics["uncertain_reasons"]),
    }


def relation_on_f8() -> bool:
    """On f8 (quadratic parts lam_g q, lam_h q; l = lam_h l_g - lam_g l_h = d x + e y divides q):
    D e^2 = (b1 d2 - b2 d1) e^2 - 2 (c1 e2 - c2 e1) d^2.  The difference of the two sides must be
    a multiple of q(e, -d), which vanishes because l divides q."""
    a, b, c, lg, lh, d1, e1, d2, e2 = sp.symbols("a b c lam_g lam_h d1 e1 d2 e2")
    a1, b1, c1, a2, b2, c2 = lg * a, lg * b, lg * c, lh * a, lh * b, lh * c
    d, e = lh * d1 - lg * d2, lh * e1 - lg * e2
    big_d = 2 * (a1 * e2 - a2 * e1) + d1 * b2 - d2 * b1
    difference = big_d * e**2 - (b1 * d2 - b2 * d1) * e**2 + 2 * (c1 * e2 - c2 * e1) * d**2
    q_at = a * e**2 - b * e * d + c * d**2
    return sp.rem(sp.expand(difference), sp.expand(q_at), a) == 0


def limits() -> dict:
    eps = 2.0**-20
    out = {}
    f = ((1.0, 0.0, 0.0, -1.0, 0.0, 0.0), (0.0, 1.0, eps, 0.0, 0.0, 0.0))
    z = [Fr(v) for v in f[0][:5] + f[1][:5]]
    jac = jacobian_with_bounds(z, box_radii(z, TOL))
    p2 = det_phi2_with_bound(jac)
    conic = critical_analyze(to_map(f), mode=Mode.FLOAT)
    out["(x^2 - x, xy + 2^-20 y^2)"] = {
        "R": answer(f),
        "C": answer(f, field=Field.COMPLEX),
        "det_phi1": str(det_phi1_with_bound(jac)[0]),
        "det_phi2": str(p2[0]),
        "pair": [str(q[0]) for q in degenerate_parabola_with_bound(jac)],
        "critical set (FLOAT)": [conic.kind.value, conic.confidence.value, conic.exact_kind.value],
    }
    out["(x, x^2 + 2^-k xy)"] = {
        str(k): [r["reported"], r["confidence"], r["exact"]]
        for k in range(8, 42)
        for r in [answer(((0.0, 0.0, 0.0, 1.0, 0.0, 0.0), (1.0, 2.0**-k, 0.0, 0.0, 0.0, 0.0)))]
    }
    g = (1.1999999986961485, -3.099999999866954, 1.250000001047738)
    g += (1.750000000776102, -2.4583333305393658, -0.7083333326089714)
    h = (2.3999999983701854, -6.200000000724362, 2.500000001117587)
    h += (3.4999999995860787, -4.916666666666667, 0.8500000007982765)
    z_g, z_h = (exact_ratios(p[:5], operation="float_examples") for p in (g, h))
    ev = InvariantEvaluator(z_g, z_h, tol=TOL, band=Fr(1))
    signs = {
        "D": ev.outcome("jac_linear").certified_signs[0],
        "b1 d2 - b2 d1": ev.outcome("mixed_minors").certified_signs[2],
        "c1 e2 - c2 e1": ev.outcome("mixed_minors").certified_signs[5],
    }
    out["map of f1_0 near f8"] = {
        "g": g,
        "h": h,
        "signs_fixed_on_the_box": signs,
        "relation_on_f8_verified": relation_on_f8(),
        "band 1": answer((g, h), ClassifierConfig(uncertainty_band=1.0)),
        "band 5": answer((g, h)),
    }
    return out


def main() -> None:
    data = {
        "tol": str(TOL),
        "band": BAND,
        "worked_example": worked_example(),
        "first_order_tests": first_order(),
        "two_maps": two_maps(),
        "limits": limits(),
    }
    path = save_json("float_examples", data)
    for key in ("worked_example", "first_order_tests", "two_maps", "limits"):
        value = data[key]
        if isinstance(value, dict):
            for name, item in value.items():
                print(f"{key}: {name}: {item}")
        else:
            for item in value:
                print(f"{key}: {item}")
    print(f"written: {path}")


if __name__ == "__main__":
    main()
