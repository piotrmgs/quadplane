"""Floating-point answers and sign relations that the exclusion rule does not use.

A test component whose absolute value exceeds its bound has the same sign on the whole box
B_tau.  The package excludes an orbit (does not report it, removes it from the candidates) if
these signs contradict a relation of its tables: a component that vanishes or has a fixed sign
at every map of the orbit (quadplane.backend_float.ORBIT_SIGNS), or a product of two or three
components with a fixed sign there (ORBIT_PAIR_SIGNS, ORBIT_TRIPLE_SIGNS).  The tables are proved
in tests/test_consistency.py.  Other combinations of signs that no map of an orbit has are not
used.  This script looks for relations independently of the tables and counts the answers that
contradict a relation that is not used.

  relations     for every real orbit, the signs of the 40 test components at maps_per_orbit
                random rational maps of the orbit; a set of 2, 3 or 4 components, each taking
                both signs on the orbit and containing no smaller such relation, is a relation if
                the product of their signs is the same at all maps where none of them vanishes
                (at least 50 maps).  All sets of 2, 3 and 4 components are examined.
  f8            impossible combinations of the signs of three components on f8 that are not a
                fixed sign of a product (see F8_TERMS below, proved there).
  answers       the 45 964 inputs of robustness_float.py (same seeds) and 9 600 further inputs
                (the family (x^2 - t y^2 + 2x, x^2 + t xy - t y^2 + 2x + t(1 - t) y), t = 2^-k,
                and conjugates of it; maps of all orbits but f1, f1_0, f17 moved by s * 2^-k in a
                random direction), classified over R with tol 1e-10 and band 5 (default) and 1.
                For the reported orbit and every other candidate except the orbit of the stored
                input (which satisfies every relation), a relation is contradicted if all its
                components have a certified sign and the product of these signs is not the one
                found on the orbit.  Also counted: answers changed by the exclusion rule, and
                answers that are uncertain because f2 is reached although det Phi2 is zero.

Relations found at random maps are not proved; a relation that does not hold would only make the
counts too high.  Uses numpy (installed with matplotlib) and quadplane.backend_float.
Usage:  python check_consistency.py [maps_per_orbit]
Output: output/check_consistency.json and a summary on stdout.
"""

from __future__ import annotations

import random
import sys
import time
from collections import Counter
from fractions import Fraction as Fr
from itertools import combinations
from math import comb

import numpy as np
import robustness_float
from common import compose, random_affine, save_json, to_map

from quadplane import ORBIT_IDS_REAL, ClassifierConfig, classify, orbit_representative
from quadplane.backend_float import (
    COMPONENTS,
    ORBIT_PAIR_SIGNS,
    ORBIT_TRIPLE_SIGNS,
    SIGN_TESTS,
    InvariantEvaluator,
    exact_ratios,
)

SEED = 20261221
TOL = Fr(1, 10**10)
BANDS = (5, 1)
MIN_MAPS = 50
COMPONENT_LIST = [(name, j) for name in SIGN_TESTS for j in range(len(COMPONENTS[name]))]

# On f8 let g2 = l_g q, h2 = l_h q, let (d, e) be the linear part of l_g h - l_h g and
# m0 = a1d2 - a2d1, m1 = a1e2 - a2e1, m2 = b1d2 - b2d1, m3 = b1e2 - b2e1, m4 = c1d2 - c2d1,
# m5 = c1e2 - c2e1.  Since d x + e y divides q,
#   D e^2 = m1 e^2 - m5 d^2 = m2 e^2 - 2 m5 d^2,    m2 e^2 = m1 e^2 + m5 d^2,
#   E d^2 = m0 e^2 - m4 d^2 = 2 m0 e^2 - m3 d^2,    m3 d^2 = m0 e^2 + m4 d^2,
# where the square on the left is nonzero if the components on the right are.  So two terms of
# the same sign on the right force the sign of the component on the left.
# (left, first term, sign and component of the second term)
D, E = ("jac_linear", 0), ("jac_linear", 1)
M = [("mixed_minors", j) for j in range(6)]
F8_TERMS = [
    (D, M[1], -1, M[5]),
    (D, M[2], -1, M[5]),
    (M[2], M[1], 1, M[5]),
    (E, M[0], -1, M[4]),
    (E, M[0], -1, M[3]),
    (M[3], M[0], 1, M[4]),
]
F8_INDEX = [
    (COMPONENT_LIST.index(a), COMPONENT_LIST.index(b), k, COMPONENT_LIST.index(c))
    for a, b, k, c in F8_TERMS
]


def impossible_on_f8(signs):
    """Do the certified signs contradict one of the relations F8_TERMS?"""
    return any(signs[b] != 0 and signs[b] == k * signs[c] == -signs[a] for a, b, k, c in F8_INDEX)


def evaluator(f, tol, band):
    g = exact_ratios([Fr(v) for v in f[0][:5]], operation="check_consistency")
    h = exact_ratios([Fr(v) for v in f[1][:5]], operation="check_consistency")
    return InvariantEvaluator(g, h, tol=tol, band=Fr(band))


def exact_signs(f):
    ev = evaluator(f, 0, 5)
    return [(t[0] > 0) - (t[0] < 0) for name in SIGN_TESTS for t in ev._components(name)]


def certified_signs(f, band):
    ev = evaluator(f, TOL, band)
    return np.array([s for name in SIGN_TESTS for s in ev.outcome(name).certified_signs])


def normal_form(oid):
    rep = orbit_representative(oid)
    return (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))


def constant_product(S, subsets):
    """Sign of the product over each subset if it is the same at >= MIN_MAPS maps, else 0."""
    out = np.zeros(len(subsets), dtype=np.int8)
    for start in range(0, len(subsets), 2000):
        idx = np.array(subsets[start : start + 2000])
        sub = S[:, idx]  # maps x subsets x k
        alive = np.all(sub != 0, axis=2)
        prod = np.prod(sub, axis=2)
        pos = np.any(alive & (prod > 0), axis=0)
        neg = np.any(alive & (prod < 0), axis=0)
        enough = alive.sum(axis=0) >= MIN_MAPS
        out[start : start + 2000] = np.where(enough & pos & ~neg, 1, 0) + np.where(
            enough & neg & ~pos, -1, 0
        )
    return out


def relations(maps_per_orbit, rng):
    table, summary = {}, {}
    for oid in ORBIT_IDS_REAL:
        nf = normal_form(oid)
        maps = [nf] + [
            compose(random_affine(rng), nf, random_affine(rng)) for _ in range(maps_per_orbit - 1)
        ]
        S = np.array([exact_signs(f) for f in maps], dtype=np.int8)
        free = [c for c in range(S.shape[1]) if (S[:, c] > 0).any() and (S[:, c] < 0).any()]
        found = {}
        for k in (2, 3, 4):
            smaller = set(found)
            subsets = [
                s
                for s in combinations(free, k)
                if not any(sub in smaller for r in (2, 3) if r < k for sub in combinations(s, r))
            ]
            signs = constant_product(S, subsets)
            for s, sign in zip(subsets, signs, strict=True):
                if sign:
                    found[s] = int(sign)
            summary.setdefault(oid, {})[f"sets_of_{k}"] = {"sets": comb(len(free), k)}
        listed = {}
        for c1, c2, mark in ORBIT_PAIR_SIGNS[oid]:
            key = tuple(sorted(COMPONENT_LIST.index(c) for c in (c1, c2)))
            listed[key] = 1 if mark == "+" else -1
        for comps, mark in ORBIT_TRIPLE_SIGNS[oid]:
            key = tuple(sorted(COMPONENT_LIST.index(c) for c in comps))
            listed[key] = 1 if mark == "+" else -1
        unused = {s: sign for s, sign in found.items() if listed.get(s) != sign}
        for k in (2, 3, 4):
            summary[oid][f"sets_of_{k}"]["relations_found"] = sum(len(s) == k for s in found)
            summary[oid][f"sets_of_{k}"]["of_these_not_in_the_tables"] = sum(
                len(s) == k for s in unused
            )
        summary[oid]["components_with_both_signs"] = len(free)
        summary[oid]["table_relations_not_found"] = sum(s not in found for s in listed)
        table[oid] = unused
    return table, summary


class Recorder:
    """Classifies inputs at one band and counts the answers that contradict unused relations."""

    def __init__(self, unused, band):
        self.band = band
        keys = (
            "changed_by_the_rule",
            "f2_reached_with_det_phi2_zero",
            "contradicted_reported",
            "contradicted_candidate",
            "impossible_on_f8_reported",
            "impossible_on_f8_candidate",
        )
        self.counts = Counter(dict.fromkeys(keys, 0))
        self.by_orbit = Counter()
        self.examples = []
        self.unused = {}
        for oid, rel in unused.items():
            # index 40 is a constant 1 that pads the sets of fewer than 4 components
            index = np.full((len(rel), 4), len(COMPONENT_LIST), dtype=np.int64)
            for row, comps in enumerate(rel):
                index[row, : len(comps)] = comps
            self.unused[oid] = (list(rel), index, np.array(list(rel.values()), dtype=np.int64))

    def contradiction(self, signs, oid):
        sets, index, marks = self.unused[oid]
        values = np.append(signs, 1)[index]
        hit = np.all(values != 0, axis=1) & (np.prod(values, axis=1) == -marks)
        if not hit.any():
            return None
        row = int(np.argmax(hit))
        return [list(COMPONENT_LIST[c]) for c in sets[row]], int(marks[row])

    def __call__(self, stored):
        res = classify(to_map(stored, float), ClassifierConfig(uncertainty_band=self.band))
        c = self.counts
        c["answers"] += 1
        c[res.confidence.value] += 1
        reasons = res.diagnostics["uncertain_reasons"]
        c["changed_by_the_rule"] += any(r.endswith("tolerance is excluded") for r in reasons)
        c["f2_reached_with_det_phi2_zero"] += any(
            r.startswith("f2 reached") and "det_phi2 is zero" in r for r in reasons
        )
        c["candidates_removed"] += bool(res.diagnostics["excluded"])
        signs = None
        for oid in res.candidates:
            if oid == res.exact_orbit_id_real or not self.unused[oid][0]:
                continue
            if signs is None:
                signs = certified_signs(stored, self.band)
            if oid == "f8" and impossible_on_f8(signs):
                key = "reported" if oid == res.orbit_id_real else "candidate"
                c[f"impossible_on_f8_{key}"] += 1
            found = self.contradiction(signs, oid)
            if found is None:
                continue
            reported = oid == res.orbit_id_real
            key = "contradicted_reported" if reported else "contradicted_candidate"
            c[key] += 1
            c[f"{key}_{res.confidence.value}_{len(found[0])}_components"] += 1
            self.by_orbit[f"{key} {oid}"] += 1
            if len(self.examples) < 5:
                self.examples.append(
                    {"input": stored, "answer": str(res), "orbit": oid, "relation": found}
                )


def family(t):
    """Maps of f1_0 with det Phi1 = 16 t^3 and det Phi2 = -16 t^6 (0 < t < 1)."""
    return ((1, 0, -t, 2, 0, 0), (1, t, -t, 2, t * (1 - t), 0))


def floats(f):
    return tuple(tuple(float(v) for v in p) for p in f)


def family_inputs(rng):
    inputs = []
    for k in range(1, 61):
        t = Fr(1, 2**k)
        inputs.append(floats(family(t)))
        for _ in range(3):
            inputs.append(floats(compose(random_affine(rng), family(t), random_affine(rng))))
    for oid in ORBIT_IDS_REAL:
        if oid in ("f1", "f1_0", "f17"):
            continue
        for _ in range(10):
            f = compose(random_affine(rng), normal_form(oid), random_affine(rng))
            direction = [[Fr(rng.randint(-9, 9), rng.randint(1, 9)) for _ in p] for p in f]
            for k in range(2, 53, 2):
                for sign in (1, -1):
                    eps = sign * Fr(1, 2**k)
                    inputs.append(
                        floats(
                            tuple(
                                tuple(v + eps * d for v, d in zip(p, q, strict=True))
                                for p, q in zip(f, direction, strict=True)
                            )
                        )
                    )
    return inputs


def robustness_inputs():
    inputs = []

    def collect(stored, *_):
        inputs.append(stored)

    rng = random.Random(robustness_float.SEED)
    robustness_float.experiment_boundary(rng, collect)
    robustness_float.experiment_perturbation(rng, 100, collect)
    robustness_float.experiment_conditioning(rng, 20, collect)
    return inputs


def main() -> None:
    maps_per_orbit = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    start = time.perf_counter()
    unused, summary = relations(maps_per_orbit, random.Random(SEED))
    sets = {
        "robustness_inputs": robustness_inputs(),
        "families": family_inputs(random.Random(SEED + 1)),
    }
    answers = {}
    for name, inputs in sets.items():
        for band in BANDS:
            rec = Recorder(unused, band)
            for stored in inputs:
                rec(stored)
            answers[f"{name}_band_{band}"] = {
                "counts": dict(rec.counts),
                "by_orbit": dict(sorted(rec.by_orbit.items())),
                "examples": rec.examples,
            }
    results = {
        "seed": SEED,
        "maps_per_orbit": maps_per_orbit,
        "tolerance": str(TOL),
        "relations": summary,
        "relations_not_in_the_tables": {
            f"sets_of_{k}": sum(
                v[f"sets_of_{k}"]["of_these_not_in_the_tables"] for v in summary.values()
            )
            for k in (2, 3, 4)
        },
        "answers": answers,
        "run_time_s": round(time.perf_counter() - start),
    }
    path = save_json("check_consistency", results)
    print(f"relations not in the tables: {results['relations_not_in_the_tables']}")
    for oid, s in summary.items():
        new = [s[f"sets_of_{k}"]["of_these_not_in_the_tables"] for k in (2, 3, 4)]
        if any(new):
            print(f"  {oid}: not in the tables (2, 3, 4 components): {new}")
    for key, value in answers.items():
        print(f"{key}: {value['counts']}")
        print(f"  by orbit: {value['by_orbit']}")
    print(f"run time {results['run_time_s']} s; written: {path}")


if __name__ == "__main__":
    main()
