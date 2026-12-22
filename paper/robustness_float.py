"""Measured behaviour of the floating-point mode (Section 3.2 of the paper).

Four experiments with fixed seeds.  The ground truth is the orbit known by construction
or the orbit returned by the exact (SymPy) backend for the rational numbers that the
binary floating-point coefficients represent.

  boundary      one-parameter families F_eps lying in an orbit A for eps > 0 and in a
                smaller orbit B (in the closure of A) for eps = 0; eps = 10^-1 ... 10^-16;
  perturbation  random rational conjugates of every normal form; every coefficient of g
                (of h) is perturbed by delta * s * u, where s is the largest absolute
                non-constant coefficient of g (of h) and u is uniform in [-1, 1]
                (constant maps, orbit f17, are left out: they have no such scale);
  conditioning  conjugates L o f o R with L, R = Q1 * diag(1, 2^-k) * Q2, Q1 and Q2 rational
                rotations, i.e. affine maps with condition number 2^k;
  scaling       the maps 2^k * f (target scaling) and f(2^k x, 2^k y) (source scaling).

In every case the script also checks the two guarantees of the floating-point mode:
``exact_orbit_id`` equals the orbit computed by the exact backend, and a result with
confidence "certified" reports that orbit.

Usage:  python robustness_float.py [maps_per_orbit]
Output: output/robustness_float.json and a summary on stdout (Figure 3: fig_robustness.py).
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from fractions import Fraction as Fr
from itertools import product

from common import (
    box_radii,
    compose,
    det_phi2,
    exact_orbit,
    exact_value_of_floats,
    float_outcome,
    in_complex_closure,
    random_affine,
    save_json,
    taylor_change_bound,
)

from quadplane import ORBIT_IDS_REAL, Field, orbit_representative

SEED = 20261130
REAL = Field.REAL


def normal_form(oid):
    rep = orbit_representative(oid)
    return (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))


def floats(f):
    return tuple(tuple(float(v) for v in p) for p in f)


def generic_affine(rng):
    """Random rational affine map all of whose matrix entries are nonzero."""
    while True:
        m, t = random_affine(rng)
        if all(v != 0 for row in m for v in row):
            return (m, t)


def generic_conjugate(f, rng):
    return compose(generic_affine(rng), f, generic_affine(rng))


# ----------------------------------------------------------------------------
# 1. Families approaching a smaller orbit
# ----------------------------------------------------------------------------
# Polynomials are (x^2, xy, y^2, x, y, 1).  Each family lies in orbit A for eps > 0
# and in orbit B for eps = 0 (both facts are verified below with the exact backend).
FAMILIES = [
    # (A, B, map as a function of eps, quantity that tends to zero)
    ("f1", "f2", lambda e: ((1, 0, 0, 0, 1, 0), (0, 1, e, 0, 0, 0))),  # (x^2+y, xy+eps*y^2)
    ("f1_0", "f2", lambda e: ((1, 0, -e, 0, 1, 0), (0, 1, 0, 0, 0, 0))),  # (x^2-eps*y^2+y, xy)
    ("f1", "f3", lambda e: ((1, 0, 0, 0, 1, 0), (0, 0, 1, e, 0, 0))),  # (x^2+y, y^2+eps*x)
    ("f3", "f4", lambda e: ((1, 0, 0, 0, e, 0), (0, 0, 1, 0, 0, 0))),  # (x^2+eps*y, y^2)
    ("f2", "f5", lambda e: ((1, 0, 0, -1, e, 0), (0, 1, 0, 0, 0, 0))),  # (x^2-x+eps*y, xy)
    ("f5", "f6", lambda e: ((1, 0, 0, -e, 0, 0), (0, 1, 0, 0, 0, 0))),  # (x^2-eps*x, xy)
    ("f7", "f8", lambda e: ((0, 1, 0, 0, 0, 0), (0, 0, 0, 1, e, 0))),  # (xy, x+eps*y)
    ("f7", "f9", lambda e: ((1, 0, -e, 0, 0, 0), (0, 0, 0, 0, 1, 0))),  # (x^2-eps*y^2, y)
    ("f9", "f10", lambda e: ((1, 0, 0, 0, 1, 0), (0, 0, 0, 1, e, 0))),  # (x^2+y, x+eps*y)
    ("f10", "f11", lambda e: ((1, 0, 0, 0, e, 0), (0, 0, 0, 1, 0, 0))),  # (x^2+eps*y, x)
    ("f13", "f15", lambda e: ((1, 0, -e, 0, 0, 0), (0, 0, 0, 0, 0, 0))),  # (x^2-eps*y^2, 0)
    ("f14", "f15", lambda e: ((1, 0, 0, 0, e, 0), (0, 0, 0, 0, 0, 0))),  # (x^2+eps*y, 0)
    ("f12", "f16", lambda e: ((0, 0, 0, 1, 0, 0), (0, 0, 0, 0, e, 0))),  # (x, eps*y)
]
# eps = m * 10^-k for m in (5, 2, 1), k = 1 ... 16, in decreasing order
EPSILONS = [Fr(m, 10**k) for k in range(1, 17) for m in (5, 2, 1)]


def tangent_family_check():
    """
    The family (x^2 + y, xy + eps*y^2) has det Phi1 = -16 eps^2: it is tangent to the set
    det Phi1 = 0.  Changing one coefficient by eps^2 gives a map of the orbit f2,
    (x^2 - eps^2*y^2 + y, xy + eps*y^2); this is verified here with the exact backend.
    """
    for eps in EPSILONS:
        assert exact_orbit(((1, 0, 0, 0, 1, 0), (0, 1, eps, 0, 0, 0)), REAL) == "f1"
        assert exact_orbit(((1, 0, -eps * eps, 0, 1, 0), (0, 1, eps, 0, 0, 0)), REAL) == "f2"
    return len(EPSILONS)


def experiment_boundary(rng, guard):
    rows = []
    for big, small, family in FAMILIES:
        L, R = generic_affine(rng), generic_affine(rng)

        def member(eps, family=family, L=L, R=R):
            f = tuple(tuple(Fr(v) for v in p) for p in family(eps))
            return compose(L, f, R)

        assert exact_orbit(member(Fr(0)), REAL) == small
        outcomes = []
        for eps in EPSILONS:
            f_eps = member(eps)
            assert exact_orbit(f_eps, REAL) == big
            stored = floats(f_eps)
            orbit, confidence, exact_id = float_outcome(stored, REAL)
            guard(stored, orbit, confidence, exact_id)
            if confidence == "uncertain":
                label = "uncertain"
            elif orbit == big:
                label = "A"
            elif orbit == small:
                label = "B"
            else:
                label = f"other:{orbit}"
            outcomes.append(label)
        eps_with = {
            label: [float(e) for e, o in zip(EPSILONS, outcomes, strict=True) if o == label]
            for label in ("A", "B", "uncertain")
        }
        uncertain = eps_with["uncertain"]
        rows.append(
            {
                "A": big,
                "B": small,
                "eps": [float(e) for e in EPSILONS],
                "outcomes": outcomes,
                "smallest_eps_with_A": min(eps_with["A"], default=None),
                "largest_eps_with_B": max(eps_with["B"], default=None),
                "uncertain_from_to": [min(uncertain), max(uncertain)] if uncertain else None,
                "uncertain_values": len(uncertain),
                "other": sorted({o for o in outcomes if o.startswith("other")}),
            }
        )
    return rows


# ----------------------------------------------------------------------------
# 2. Random perturbations
# ----------------------------------------------------------------------------
def determinants(z):
    """(det Phi1, det Phi2) of the map with non-constant coefficients z = (a1..e1, a2..e2)."""
    a1, b1, c1, d1, e1, a2, b2, c2, d2, e2 = z
    A = 2 * (a1 * b2 - a2 * b1)
    B = 4 * (a1 * c2 - a2 * c1)
    C = 2 * (b1 * c2 - b2 * c1)
    D = 2 * (a1 * e2 - a2 * e1) + d1 * b2 - d2 * b1
    E = 2 * (d1 * c2 - d2 * c1) + b1 * e2 - b2 * e1
    F = d1 * e2 - d2 * e1
    det1 = 4 * A * C - B * B
    det2 = 8 * A * C * F + 2 * B * D * E - 2 * A * E * E - 2 * C * D * D - 2 * B * B * F
    return det1, det2


def box_contains_zero(g, which, tol=Fr(1, 10**10)):
    """
    Exact search for a sign change of det Phi1 (which = 0) or det Phi2 (which = 1) inside
    the box of relative radius tol around the stored map g: the determinant is evaluated
    at the 1024 corners of the box.  A corner where the sign differs from the sign at the
    centre proves, by the intermediate value theorem, that the box contains a zero.
    """
    z = [Fr(v) for v in g[0][:5]] + [Fr(v) for v in g[1][:5]]
    radius = [tol * max(abs(v) for v in z[:5])] * 5 + [tol * max(abs(v) for v in z[5:])] * 5
    value = determinants(z)[which]
    for signs in product((-1, 1), repeat=10):
        corner = [zi + si * ri for zi, si, ri in zip(z, signs, radius, strict=True)]
        if determinants(corner)[which] * value <= 0:
            return True
    return False


DELTAS = [0.0] + [10.0**-k for k in range(16, 0, -1)]


def scale(p):
    """Largest absolute non-constant coefficient of a polynomial."""
    return max(abs(v) for v in p[:5])


def experiment_perturbation(rng, n, guard):
    table = {}
    for oid in ORBIT_IDS_REAL:
        if (
            oid == "f17"
        ):  # constant maps: no non-constant coefficient, hence no scale for the perturbation
            continue
        base_maps = [floats(generic_conjugate(normal_form(oid), rng)) for _ in range(n)]
        for delta in DELTAS:
            counts = Counter()
            for f in base_maps:
                g = tuple(tuple(v + delta * scale(p) * rng.uniform(-1, 1) for v in p) for p in f)
                orbit, confidence, exact_id = float_outcome(g, REAL)
                guard(g, orbit, confidence, exact_id)
                if confidence == "uncertain":
                    counts["uncertain"] += 1
                elif orbit == oid:
                    counts["unperturbed"] += 1  # orbit of the unperturbed map
                elif confidence == "certified":
                    counts["perturbed"] += 1  # proved orbit of the perturbed input
                    counts["perturbed_generic"] += orbit in ("f1", "f1_0")
                else:
                    counts["other"] += 1  # "numerical", but not the unperturbed orbit
                    counts[f"other:{orbit}"] += 1
                    # Does the box contain a map of the reported orbit?  Examined for the answers
                    # f2 (det Phi1 judged zero) and f3 (det Phi2 judged zero) on generic inputs:
                    # a sign change of the determinant between the centre and a corner of the box
                    # proves that it does.
                    if orbit in ("f2", "f3") and exact_id in ("f1", "f1_0"):
                        counts[f"other:{orbit}:corners_examined"] += 1
                        counts[f"other:{orbit}:sign_change_found"] += box_contains_zero(
                            g, 0 if orbit == "f2" else 1
                        )
                    # For f3: a bound from the exact Taylor expansion of det Phi2 (common.py)
                    # that is smaller than |det Phi2| proves that det Phi2 has no zero in the
                    # box, so that the box contains no map of f3.
                    if orbit == "f3" and exact_id in ("f1", "f1_0"):
                        z = [Fr(v) for v in g[0][:5]] + [Fr(v) for v in g[1][:5]]
                        bound, _ = taylor_change_bound(z, box_radii(z, Fr(1, 10**10)))
                        counts["other:f3:taylor_bound_excludes_f3"] += abs(det_phi2(z)) > bound
            table.setdefault(oid, {})[f"{delta:.0e}"] = dict(counts)
    return table


# ----------------------------------------------------------------------------
# 3. Ill-conditioned conjugations
# ----------------------------------------------------------------------------
# Rational rotations (a/c, -b/c; b/c, a/c) from Pythagorean triples.
TRIPLES = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29)]


def rotation(rng):
    a, b, c = rng.choice(TRIPLES)
    if rng.random() < 0.5:
        a, b = b, a
    a, b = rng.choice((a, -a)), rng.choice((b, -b))
    return [[Fr(a, c), Fr(-b, c)], [Fr(b, c), Fr(a, c)]]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


def ill_conditioned(rng, k):
    """Q1 diag(1, 2^-k) Q2 with rational rotations Q1, Q2 (condition number 2^k), translated."""
    d = [[Fr(1), Fr(0)], [Fr(0), Fr(1, 2**k)]]
    m = matmul(matmul(rotation(rng), d), rotation(rng))
    return (tuple(map(tuple, m)), (Fr(rng.randint(-2, 2)), Fr(rng.randint(-2, 2))))


IDENTITY = (((Fr(1), Fr(0)), (Fr(0), Fr(1))), (Fr(0), Fr(0)))
CONDITION_EXPONENTS = [0, 4, 8, 12, 16, 20, 24, 28, 32]


def experiment_conditioning(rng, n, guard):
    table = {}
    for side in ("L", "R", "L and R"):
        for k in CONDITION_EXPONENTS:
            counts = Counter()
            for oid in ORBIT_IDS_REAL:
                for _ in range(n):
                    L = ill_conditioned(rng, k) if "L" in side else IDENTITY
                    R = ill_conditioned(rng, k) if "R" in side else IDENTITY
                    f = compose(L, normal_form(oid), R)
                    stored = floats(f)
                    orbit, confidence, exact_id = float_outcome(stored, REAL)
                    guard(stored, orbit, confidence, exact_id)
                    counts["maps"] += 1
                    if confidence == "uncertain":
                        counts["uncertain"] += 1
                    elif orbit == oid:
                        counts["correct"] += 1
                        counts[f"correct_{confidence}"] += 1
                    elif confidence == "certified":  # rounding moved the input to another orbit
                        counts["certified_orbit_of_rounded_input"] += 1
                    elif in_complex_closure(orbit, oid):
                        counts["numerical_complex_orbit_in_closure"] += 1
                    else:
                        counts["numerical_complex_orbit_not_in_closure"] += 1
                        counts[f"other:{oid}->{orbit}"] += 1
            table.setdefault(side, {})[k] = dict(counts)
    return table


# ----------------------------------------------------------------------------
# 4. Scaling
# ----------------------------------------------------------------------------
SCALE_EXPONENTS = [-300, -200, -100, -60, -30, -10, 10, 30, 60, 100, 200, 300]


def experiment_scaling():
    changed = {"target": [], "source": []}
    for oid in ORBIT_IDS_REAL:
        f = normal_form(oid)
        reference = float_outcome(floats(f), REAL)
        for k in SCALE_EXPONENTS:
            s = Fr(2) ** k
            variants = {
                "target": compose((((s, 0), (0, s)), (0, 0)), f, IDENTITY),
                "source": compose(IDENTITY, f, (((s, 0), (0, s)), (0, 0))),
            }
            for name, g in variants.items():
                try:
                    outcome = float_outcome(floats(g), REAL)
                except Exception as exc:  # coefficients outside the binary64 range
                    outcome = ("error", type(exc).__name__, None)
                if outcome != reference:
                    changed[name].append((oid, k, outcome))
    cases = 21 * len(SCALE_EXPONENTS)
    return {
        "cases_per_kind": cases,
        "target_changed": len(changed["target"]),
        "source_changed": len(changed["source"]),
        "source_exact_id_changed": sum(1 for oid, _, out in changed["source"] if out[2] != oid),
        "examples_source": changed["source"][:6],
        "examples_target": changed["target"][:6],
    }


# ----------------------------------------------------------------------------
# Summaries quoted in the paper
# ----------------------------------------------------------------------------
def summarise_perturbation(table):
    special = [oid for oid in table if oid not in ("f1", "f1_0")]
    per_delta = {}
    for delta in table["f1"]:
        total = Counter()
        for oid in special:
            total.update(table[oid][delta])
        maps = sum(total[key] for key in ("unperturbed", "uncertain", "perturbed", "other"))
        per_delta[delta] = {
            "maps": maps,
            "unperturbed_orbit": total["unperturbed"],
            "uncertain": total["uncertain"],
            "uncertain_percent": round(100 * total["uncertain"] / maps, 1),
            "certified_orbit_of_perturbed_input": total["perturbed"],
            "of_these_generic": total["perturbed_generic"],
            "another_orbit_numerical": total["other"],
            "another_orbit_percent": round(100 * total["other"] / maps, 1),
        }
    window = ("1e-08", "1e-07", "1e-06")
    f15 = Counter()
    for delta in window:
        f15.update(table["f15"][delta])
    return {
        "orbits": special,
        "per_delta": per_delta,
        "another_orbit_for_delta_1e-8_to_1e-6": {
            "maps": sum(per_delta[d]["another_orbit_numerical"] for d in window),
            "perturbations_of_f15": f15["other"],
            "perturbations_of_f15_reported_as_f3": f15["other:f3"],
            "of_these_corners_examined": f15["other:f3:corners_examined"],
            "of_these_sign_change_of_det_phi2_found": f15["other:f3:sign_change_found"],
            "of_these_taylor_bound_excludes_f3": f15["other:f3:taylor_bound_excludes_f3"],
        },
        "maps_with_delta_ge_1e-5": sum(per_delta[d]["maps"] for d in per_delta if float(d) >= 1e-5),
        "not_certified_with_delta_ge_1e-5": sum(
            per_delta[d]["maps"] - per_delta[d]["certified_orbit_of_perturbed_input"]
            for d in per_delta
            if float(d) >= 1e-5
        ),
    }


def summarise_conditioning(table):
    """Counts grouped by log2 of kappa(L) * kappa(R)^2, which is k, 2k or 3k."""
    groups = {"log2_product_le_28": Counter(), "log2_product_ge_32": Counter()}
    weight = {"L": 1, "R": 2, "L and R": 3}
    for side, by_k in table.items():
        for k, counts in by_k.items():
            name = "log2_product_le_28" if weight[side] * int(k) <= 28 else "log2_product_ge_32"
            for key, value in counts.items():
                if not key.startswith(("other:", "correct_")):
                    groups[name][key] += value
    out = {}
    for name, c in groups.items():
        another = (
            c["numerical_complex_orbit_in_closure"] + c["numerical_complex_orbit_not_in_closure"]
        )
        out[name] = {
            "maps": c["maps"],
            "correct": c["correct"],
            "uncertain": c["uncertain"],
            "numerical_another_orbit": another,
            # complex orbits: closure relation of common.py
            "of_these_complex_orbit_not_in_closure_of_correct_complex_orbit": c[
                "numerical_complex_orbit_not_in_closure"
            ],
            "certified_orbit_of_rounded_input": c["certified_orbit_of_rounded_input"],
            "percent_correct_uncertain_another": [
                round(100 * v / c["maps"]) for v in (c["correct"], c["uncertain"], another)
            ],
        }
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    rng = random.Random(SEED)
    checks = Counter()

    def guard(stored, orbit, confidence, exact_id):
        """Guarantees of the floating-point mode, checked against the exact backend."""
        truth = exact_orbit(exact_value_of_floats(stored), REAL)
        checks["cases"] += 1
        checks["exact_id_differs_from_exact_backend"] += exact_id != truth
        checks["certified"] += confidence == "certified"
        checks["certified_but_not_exact_orbit"] += confidence == "certified" and orbit != truth

    results = {
        "seed": SEED,
        "maps_per_orbit": n,
        "boundary": experiment_boundary(rng, guard),
        "tangent_family_values_of_eps_checked": tangent_family_check(),
        "perturbation": experiment_perturbation(rng, n, guard),
        "conditioning": experiment_conditioning(rng, max(1, n // 5), guard),
        "scaling": experiment_scaling(),
        "guarantee_checks": dict(checks),
    }
    results["summary_perturbation"] = summarise_perturbation(results["perturbation"])
    results["summary_conditioning"] = summarise_conditioning(results["conditioning"])
    path = save_json("robustness_float", results)

    print("boundary families: orbit A for eps > 0, orbit B at eps = 0")
    for row in results["boundary"]:
        print(
            f"  {row['A']:5s} -> {row['B']:4s}  A for eps >= {row['smallest_eps_with_A']:.0e}, "
            f"uncertain in {row['uncertain_from_to']} ({row['uncertain_values']} values), "
            f"B for eps <= {row['largest_eps_with_B']:.0e}, "
            f"other: {row['other']}"
        )
    print("perturbation, the 18 orbits other than f1, f1_0, f17 (counts over all maps):")
    for delta, row in results["summary_perturbation"]["per_delta"].items():
        print(f"  delta={delta}: {row}")
    for key, value in results["summary_perturbation"].items():
        if key not in ("orbits", "per_delta"):
            print(f"  {key}: {value}")
    print("perturbation, f1 and f1_0:")
    for delta in results["perturbation"]["f1"]:
        total = Counter()
        for oid in ("f1", "f1_0"):
            total.update(results["perturbation"][oid][delta])
        print(f"  delta={delta}: {dict(sorted(total.items()))}")
    print("conditioning (all 21 orbits):")
    for side, by_k in results["conditioning"].items():
        for k, counts in by_k.items():
            print(f"  {side:8s} k={k:2d}: {dict(sorted(counts.items()))}")
    for name, row in results["summary_conditioning"].items():
        print(f"  {name}: {row}")
    print(f"scaling: {results['scaling']}")
    print(f"guarantee checks: {dict(checks)}")
    print(f"written: {path}")
    if checks["exact_id_differs_from_exact_backend"] or checks["certified_but_not_exact_orbit"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
