"""Why the bound for det Phi2 is pessimistic near the orbit f15 (Section 3.2, supplement S4).

Inputs: random conjugates L o (x^2, 0) o R of the normal form of f15 (both components are
multiples of the square of one polynomial of degree one, up to constants), rounded to
binary64 and perturbed as in robustness_float.py: every coefficient of g (of h) changes by
delta * s * u with s its largest absolute non-constant coefficient and u uniform in [-1, 1].
For every input and the default tolerance tol = 1e-10 the script computes, for
p = det Phi2 = 2 [A (4CF - E^2) + B (DE - BF) - C D^2] at the stored coefficients z:

  v, sigma, rho   the value, the first-order term and the remainder bound of the paper,
                  computed with the rules of Section 2.2 re-implemented here with
                  fractions (and compared with the margin reported by quadplane);
  parts of rho    for every product a*b in the formula: |a(z)| rho(b), |b(z)| rho(a) and
                  Delta(a) Delta(b);
  Taylor bound    sum of |c_alpha| r^alpha over the monomials of degree >= 1 of the exact
                  Taylor expansion of p at z (a centred form; common.taylor_change_bound);
  vertex maximum  max |p(z + d) - p(z)| over the 1024 vertices d of the box: a lower bound
                  for the largest change of p on the box;
  interval bound  the same formula evaluated in interval arithmetic on the box;
  subdivision     the number m of halvings of the box such that the remainder term, which
                  scales with the square of the radius, falls below |v| / beta, i.e.
                  4^m > beta rho / |v|, and the number 2^(10 m) of sub-boxes this needs.

Names: delta is the perturbation size (sigma in the paper) and sigma the first-order term
(omega in the paper); the JSON keys use the names of this script.

Usage:  python bound_f15.py [maps_per_delta]
Output: output/bound_f15.json and a summary on stdout.
"""

from __future__ import annotations

import math
import random
import statistics
import sys
from collections import Counter
from fractions import Fraction as Fr
from itertools import product

from common import (
    box_radii,
    compose,
    det_phi2,
    det_phi2_with_bound,
    jacobian_with_bounds,
    random_affine,
    save_json,
    taylor_change_bound,
    to_map,
)

from quadplane import classify

SEED = 20261218
TOL = Fr(1, 10**10)
BAND = 5
DELTAS = (1e-8, 1e-7, 1e-6, 1e-5)
OUTER = ("A*(4CF-E^2)", "B*(DE-BF)", "C*D^2")
F15 = ((Fr(1), Fr(0), Fr(0), Fr(0), Fr(0), Fr(0)), (Fr(0),) * 6)


def det_phi2_parts(z, radii):
    """(v, sigma, rho, parts of rho, sizes of A..F) with the rules of Section 2.2 (common.py)."""
    jac = jacobian_with_bounds(z, radii)
    parts: dict[str, tuple] = {}
    p = det_phi2_with_bound(jac, parts)
    sizes = {n: (abs(x[0]), x[2], x[3]) for n, x in zip("ABCDEF", jac, strict=True)}
    return p[0], p[2], p[3], parts, sizes


# ----------------------------------------------------------------------------
# Interval arithmetic with exact endpoints
# ----------------------------------------------------------------------------
def i_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def i_sub(x, y):
    return (x[0] - y[1], x[1] - y[0])


def i_mul(x, y):
    p = (x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1])
    return (min(p), max(p))


def i_scale(k, x):
    return (k * x[0], k * x[1]) if k >= 0 else (k * x[1], k * x[0])


def interval_change_bound(z, radii):
    """Bound on |det Phi2(z + d) - det Phi2(z)| from interval arithmetic on the box."""
    a1, b1, c1, d1, e1, a2, b2, c2, d2, e2 = [(v - r, v + r) for v, r in zip(z, radii, strict=True)]

    def det2(a, b, c, d):
        return i_sub(i_mul(a, d), i_mul(b, c))

    A = i_scale(2, det2(a1, b1, a2, b2))
    B = i_scale(4, det2(a1, c1, a2, c2))
    C = i_scale(2, det2(b1, c1, b2, c2))
    D = i_sub(
        i_add(i_scale(2, i_mul(a1, e2)), i_mul(d1, b2)),
        i_add(i_scale(2, i_mul(a2, e1)), i_mul(d2, b1)),
    )
    E = i_sub(
        i_add(i_scale(2, i_mul(d1, c2)), i_mul(b1, e2)),
        i_add(i_scale(2, i_mul(d2, c1)), i_mul(b2, e1)),
    )
    F = det2(d1, e1, d2, e2)
    t1 = i_mul(A, i_sub(i_scale(4, i_mul(C, F)), i_mul(E, E)))
    t2 = i_mul(B, i_sub(i_mul(D, E), i_mul(B, F)))
    t3 = i_mul(C, i_mul(D, D))
    lo, hi = i_scale(2, i_sub(i_add(t1, t2), t3))
    v = det_phi2(z)
    return max(hi - v, v - lo)


def vertex_maximum(z, radii):
    v = det_phi2(z)
    return max(
        abs(det_phi2([zi + s * r for zi, s, r in zip(z, signs, radii, strict=True)]) - v)
        for signs in product((-1, 1), repeat=10)
    )


# ----------------------------------------------------------------------------
def generic_affine(rng):
    while True:
        m, t = random_affine(rng)
        if all(v != 0 for row in m for v in row):
            return (m, t)


def status(value, delta) -> str:
    """Status of a test with the bound delta (Section 2.2)."""
    if value == 0 or abs(value) <= delta / BAND:
        return "zero"
    return "nonzero" if abs(value) > BAND * delta else "borderline"


def analyse(g):
    z = [Fr(v) for v in g[0][:5]] + [Fr(v) for v in g[1][:5]]
    radii = box_radii(z, TOL)
    v, sigma, rho, parts, sizes = det_phi2_parts(z, radii)
    assert v == det_phi2(z)
    result = classify(to_map(g))
    # det Phi2 is not on the decision path if the test of det Phi1 is not nonzero
    test = next((t for t in result.diagnostics["tests"] if t["name"] == "det_phi2"), None)
    margin = abs(v) / (sigma + rho)
    taylor, by_degree = taylor_change_bound(z, radii)
    # quadplane decides with Delta, or with the exact Taylor bound min(T, Delta) when the
    # first-order term alone would decide differently ("bound": "taylor"); both are recomputed
    # here independently of the package.
    if test is not None:
        used = min(taylor, sigma + rho) if test["bound"] == "taylor" else sigma + rho
        agrees = math.isclose(float(abs(v) / used), test["margin"], rel_tol=1e-9)
    vertex = vertex_maximum(z, radii)
    interval = interval_change_bound(z, radii)
    halvings = max(0, math.ceil(math.log(float(BAND * rho / abs(v)), 4))) if v else None
    # rho = 2 (rho(t1) + rho(t2) + rho(t3)) for the three outer products t_k = a_k * b_k
    outer = [parts[name] for name in OUTER]
    shares = [float(sum(t[k] for t in outer) / sum(sum(t) for t in outer)) for k in range(3)]
    return {
        "answer": [result.orbit_id_real, result.confidence.value, result.exact_orbit_id_real],
        "det_phi2": float(v),
        "sigma": float(sigma),
        "rho": float(rho),
        "margin": float(margin),
        "margin_reported_by_quadplane": None if test is None else test["margin"],
        "bound_used_by_quadplane": None if test is None else test["bound"],
        "margin_agrees": None if test is None else agrees,
        "taylor_bound": float(taylor),
        "taylor_bound_by_degree": {k: float(x) for k, x in by_degree.items()},
        "vertex_maximum": float(vertex),
        "interval_bound": float(interval),
        "delta_over_taylor": float((sigma + rho) / taylor),
        "taylor_over_vertex_maximum": float(taylor / vertex),
        "interval_over_delta": float(interval / (sigma + rho)),
        "taylor_bound_proves_det_phi2_nonzero": abs(v) > taylor,
        "taylor_margin_above_band": abs(v) > BAND * taylor,
        "status_with_delta": status(v, sigma + rho),
        "status_with_taylor": status(v, taylor),
        "halvings_needed": halvings,
        "shares_of_rho": dict(
            zip(("|a|rho(b)", "|b|rho(a)", "Delta(a)Delta(b)"), shares, strict=True)
        ),
        "parts_of_rho": {n: [float(t) for t in terms] for n, terms in parts.items()},
        "jacobian_coefficients": {n: [float(x) for x in s] for n, s in sizes.items()},
    }


def scaling(rng):
    """One conjugate of f15 moved by delta along one fixed direction, delta = 1e-3 ... 1e-9."""
    base = compose(generic_affine(rng), F15, generic_affine(rng))
    u = [[Fr(rng.randint(-1000, 1000), 1000) for _ in range(6)] for _ in range(2)]
    rows = []
    for k in range(3, 10):
        delta = Fr(1, 10**k)
        g = [
            [v + delta * max(abs(x) for x in p[:5]) * w for v, w in zip(p, up, strict=True)]
            for p, up in zip(base, u, strict=True)
        ]
        z = g[0][:5] + g[1][:5]
        radii = box_radii(z, TOL)
        v, sigma, rho, _, sizes = det_phi2_parts(z, radii)
        taylor, _ = taylor_change_bound(z, radii)
        rows.append(
            {
                "delta": f"1e-{k}",
                "abs_A": float(sizes["A"][0]),
                "abs_det_phi2": float(abs(v)),
                "sigma": float(sigma),
                "rho": float(rho),
                "taylor_bound": float(taylor),
                "rho_over_sigma": float(rho / sigma),
            }
        )
    return rows


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    rng = random.Random(SEED)
    along_a_line = scaling(rng)
    for row in along_a_line:
        print(f"along a line: {row}", flush=True)
    per_delta = {}
    for delta in DELTAS:
        rows = []
        for _ in range(n):
            base = compose(generic_affine(rng), F15, generic_affine(rng))
            stored = tuple(tuple(float(v) for v in p) for p in base)
            g = tuple(
                tuple(v + delta * max(abs(x) for x in p[:5]) * rng.uniform(-1, 1) for v in p)
                for p in stored
            )
            rows.append(analyse(g))
        answers: dict[str, int] = {}
        for r in rows:
            key = f"{r['answer'][0]} {r['answer'][1]} (stored input {r['answer'][2]})"
            answers[key] = answers.get(key, 0) + 1
        f3 = [r for r in rows if r["answer"][0] == "f3"]
        per_delta[f"{delta:.0e}"] = {
            "maps": n,
            "answers": answers,
            "det_phi2_on_the_decision_path": sum(r["margin_agrees"] is not None for r in rows),
            "margins_agree_with_quadplane": sum(r["margin_agrees"] is True for r in rows),
            "decided_with_taylor_bound": sum(
                r["bound_used_by_quadplane"] == "taylor" for r in rows
            ),
            "median_rho_over_sigma": statistics.median(r["rho"] / r["sigma"] for r in rows),
            "median_delta_over_taylor": statistics.median(r["delta_over_taylor"] for r in rows),
            "max_taylor_over_vertex_maximum": max(r["taylor_over_vertex_maximum"] for r in rows),
            "median_interval_over_delta": statistics.median(r["interval_over_delta"] for r in rows),
            "median_shares_of_rho": {
                key: statistics.median(r["shares_of_rho"][key] for r in rows)
                for key in rows[0]["shares_of_rho"]
            },
            "answers_f3": len(f3),
            "answers_f3_where_taylor_bound_proves_det_phi2_nonzero": sum(
                r["taylor_bound_proves_det_phi2_nonzero"] for r in f3
            ),
            "taylor_margin_above_band": sum(r["taylor_margin_above_band"] for r in rows),
            "det_phi2_status_delta_to_taylor": dict(
                Counter(f"{r['status_with_delta']} -> {r['status_with_taylor']}" for r in rows)
            ),
            "median_halvings_needed": statistics.median(
                r["halvings_needed"] for r in rows if r["halvings_needed"] is not None
            ),
            "example": rows[0],
        }
        print(f"delta = {delta:.0e}: {per_delta[f'{delta:.0e}']}", flush=True)
    path = save_json(
        "bound_f15",
        {
            "seed": SEED,
            "tol": str(TOL),
            "band": BAND,
            "along_a_line": along_a_line,
            "per_delta": per_delta,
        },
    )
    print(f"written: {path}")


if __name__ == "__main__":
    main()
