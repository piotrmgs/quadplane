"""Check that the decision procedure printed in the paper is the one the package runs.

The procedure of Section 2.2 of the paper is implemented below with Python fractions
only (ranks by Gaussian elimination over Q), independently of the package.  Its output
is compared with ``quadplane.classify(..., mode=Mode.EXACT)`` over both fields and,
for maps with integer coefficients (which binary floating-point numbers represent
exactly), also with the exact orbit returned in ``Mode.FLOAT``, on

  (a) random rational conjugates L o f o R of the 21 real normal forms,
  (b) random integer maps with many zero coefficients (these hit degenerate orbits),
  (c) four maps that need the reduction of the case rank(Phi1) = 0 (exchange of the
      components, subtraction of a multiple of g from h).

In (a) the orbit is known by construction, which also tests the package itself.

A further check uses the literature: Nien, Peckham and McGehee (arXiv:1708.09506,
Table 2.1) give 18 normal forms of real quadratic maps of the plane that are not affine;
the exact backend must send them to 18 different real orbits, namely to all orbits
except the affine ones f12, f16, f17.

Usage:  python check_procedure.py [conjugates_per_form] [sparse_maps]
Output: output/check_procedure.json and a summary on stdout.
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from fractions import Fraction as Fr

from common import random_conjugate, save_json, to_map

from quadplane import ORBIT_IDS_REAL, Field, Mode, classify, orbit_representative

SEED = 20261130

H = Fr(1, 2)
# Normal forms of Nien, Peckham and McGehee; coefficients of (x^2, xy, y^2, x, y, 1).
NPM_NORMAL_FORMS = {
    "E1": ((1, 0, -1, 1, 0, 0), (0, 1, 0, 0, 0, 0)),  # (x^2 - y^2 + x, xy)
    "E2": ((1, 0, -1, 0, 0, 0), (0, 1, 0, 0, 0, 0)),  # (x^2 - y^2, xy)
    "H1": ((1, 0, 1, 1, 0, 0), (0, 1, 0, 0, 0, 0)),  # (x^2 + y^2 + x, xy)
    "H2": ((1, 0, 1, 1, 0, 0), (0, 1, 0, H, 0, 0)),  # (x^2 + y^2 + x, xy + x/2)
    "H3": ((1, 0, 1, 0, 0, 0), (0, 1, 0, 0, 0, 0)),  # (x^2 + y^2, xy)
    "P1": ((1, 0, 0, 0, 1, 0), (0, 1, 0, 0, 0, 0)),  # (x^2 + y, xy)
    "P2": ((1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 1, 0)),  # (x^2, xy + y)
    "P3": ((1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0)),  # (x^2, xy)
    "D1E": ((1, 0, -1, 0, 0, 0), (0, 0, 0, 0, 1, 0)),  # (x^2 - y^2, y)
    "D2E": ((1, 0, -1, 0, 0, 0), (0, 0, 0, 1, 1, 0)),  # (x^2 - y^2, x + y)
    "D3E": ((1, 0, -1, 0, 0, 0), (0, 0, 0, 0, 0, 0)),  # (x^2 - y^2, 0)
    "D1H": ((1, 0, 1, 0, 0, 0), (0, 0, 0, 0, 1, 0)),  # (x^2 + y^2, y)
    "D2H": ((1, 0, 1, 0, 0, 0), (0, 0, 0, 0, 0, 0)),  # (x^2 + y^2, 0)
    "D1P": ((1, 0, 0, 0, 1, 0), (0, 0, 0, 1, 0, 0)),  # (x^2 + y, x)
    "D2P": ((1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0)),  # (x^2, y)
    "D3P": ((1, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 0)),  # (x^2 + y, 0)
    "D4P": ((1, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0)),  # (x^2, x)
    "D5P": ((1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)),  # (x^2, 0)
}


# ----------------------------------------------------------------------------
# The procedure as printed in the paper
# ----------------------------------------------------------------------------
def rank(rows) -> int:
    """Rank of a matrix with rational entries (Gaussian elimination)."""
    m = [list(r) for r in rows]
    r = 0
    for col in range(len(m[0])):
        pivot = next((i for i in range(r, len(m)) if m[i][col] != 0), None)
        if pivot is None:
            continue
        m[r], m[pivot] = m[pivot], m[r]
        for i in range(r + 1, len(m)):
            factor = m[i][col] / m[r][col]
            m[i] = [x - factor * y for x, y in zip(m[i], m[r], strict=True)]
        r += 1
        if r == len(m):
            break
    return r


def divides(lin, quad) -> bool:
    """Does the nonzero linear form d*x + e*y divide the form a*x^2 + b*x*y + c*y^2 ?"""
    (d, e), (a, b, c) = lin, quad
    return a * e * e - b * d * e + c * d * d == 0


def procedure(f, real: bool) -> str:
    (a1, b1, c1, d1, e1, _), (a2, b2, c2, d2, e2, _) = f
    A = 2 * (a1 * b2 - a2 * b1)
    B = 4 * (a1 * c2 - a2 * c1)
    C = 2 * (b1 * c2 - b2 * c1)
    D = 2 * a1 * e2 + d1 * b2 - 2 * a2 * e1 - d2 * b1
    E = 2 * d1 * c2 + b1 * e2 - 2 * d2 * c1 - b2 * e1
    F = d1 * e2 - d2 * e1
    phi1 = [[2 * A, B], [B, 2 * C]]
    phi2 = [[2 * A, B, D], [B, 2 * C, E], [D, E, 2 * F]]
    psi1 = [[2 * a1, b1, 2 * a2, b2], [b1, 2 * c1, b2, 2 * c2], [d1, e1, d2, e2]]
    r1, r2, rpsi = rank(phi1), rank(phi2), rank(psi1)
    det_phi1 = 4 * A * C - B * B

    if r1 == 2:
        if r2 == 3:
            return ("f1" if det_phi1 < 0 else "f1_0") if real else "f1"
        if rpsi == 3:
            return "f3"
        return ("f4" if det_phi1 < 0 else "f4_0") if real else "f4"
    if r1 == 1:
        return {3: "f2", 2: "f5", 1: "f6"}[r2]

    # r1 = 0: the quadratic parts g2, h2 are proportional.
    g2, g1, h2, h1 = (a1, b1, c1), (d1, e1), (a2, b2, c2), (d2, e2)
    zero3, zero2 = (0, 0, 0), (0, 0)
    if g2 == zero3 and h2 != zero3:
        g2, g1, h2, h1 = h2, h1, g2, g1
    if g2 != zero3:
        k = next(i for i in range(3) if g2[i] != 0)
        lam = Fr(h2[k]) / g2[k]
        h1 = (h1[0] - lam * g1[0], h1[1] - lam * g1[1])
    if g2 == zero3:
        return {2: "f12", 1: "f16", 0: "f17"}[rank([g1, h1])]
    delta = g2[1] * g2[1] - 4 * g2[0] * g2[2]
    if h1 == zero2:
        if delta != 0:
            return ("f13" if delta > 0 else "f13_0") if real else "f13"
        return "f14" if g1 != zero2 and not divides(g1, g2) else "f15"
    if delta != 0:
        if divides(h1, g2):
            return "f8"
        return ("f7" if delta > 0 else "f7_0") if real else "f7"
    if not divides(h1, g2):
        return "f9"
    return "f11" if g1[0] * h1[1] - g1[1] * h1[0] == 0 else "f10"


# ----------------------------------------------------------------------------
# Comparison with the package
# ----------------------------------------------------------------------------
def package_answer(f, field: Field) -> str:
    return classify(to_map(f), field=field, mode=Mode.EXACT).best_orbit_id()


def float_mode_exact_answer(f, field: Field) -> str:
    """Exact orbit of the stored numbers, computed by the floating-point mode."""
    return classify(to_map(f, float), field=field, mode=Mode.FLOAT).exact_orbit_id()


def main() -> None:
    n_conj = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n_sparse = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    rng = random.Random(SEED)

    cases = []
    for oid in ORBIT_IDS_REAL:
        rep = orbit_representative(oid)
        f0 = (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))
        cases += [("conjugate", oid, random_conjugate(f0, rng)) for _ in range(n_conj)]
    for _ in range(n_sparse):
        p_zero = rng.choice((0.3, 0.5, 0.7))
        f = tuple(
            tuple(Fr(0) if rng.random() < p_zero else Fr(rng.randint(-2, 2)) for _ in range(6))
            for _ in range(2)
        )
        cases.append(("sparse", None, f))
    x, one = (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 0, 1)
    x2, x2y = (1, 0, 0, 0, 0, 0), (1, 0, 0, 0, 1, 0)
    two_x, five = (0, 0, 0, 2, 0, 0), (0, 0, 0, 0, 0, 5)
    special = {
        "(x, 2x)": (x, two_x),
        "(x^2+y, 1)": (x2y, one),
        "(x^2, 5)": (x2, five),
        "(1, x^2+y)": (one, x2y),
    }
    cases += [("special", name, tuple(tuple(map(Fr, p)) for p in f)) for name, f in special.items()]

    disagreements, wrong_conjugates, float_mode_disagreements = [], [], []
    float_mode_comparisons = 0
    hit = {Field.REAL: Counter(), Field.COMPLEX: Counter()}
    special_out = {}
    for kind, label, f in cases:
        for field in (Field.REAL, Field.COMPLEX):
            ours = procedure(f, real=field is Field.REAL)
            theirs = package_answer(f, field)
            hit[field][theirs] += 1
            if ours != theirs:
                disagreements.append((kind, label, field.value, ours, theirs, f))
            if kind == "conjugate":
                expected = label if field is Field.REAL else label.removesuffix("_0")
                if theirs != expected:
                    wrong_conjugates.append((label, field.value, theirs, f))
            if kind == "special" and field is Field.REAL:
                special_out[label] = theirs
            if kind != "conjugate":  # integer coefficients
                float_mode_comparisons += 1
                if float_mode_exact_answer(f, field) != theirs:
                    float_mode_disagreements.append((kind, label, field.value, f))

    sparse_real = Counter(package_answer(f, Field.REAL) for kind, _, f in cases if kind == "sparse")
    npm = {
        name: package_answer(tuple(tuple(map(Fr, p)) for p in f), Field.REAL)
        for name, f in NPM_NORMAL_FORMS.items()
    }
    npm_missing = [oid for oid in ORBIT_IDS_REAL if oid not in npm.values()]
    summary = {
        "seed": SEED,
        "conjugates_per_form": n_conj,
        "sparse_maps": n_sparse,
        "comparisons": 2 * len(cases),
        "disagreements_procedure_vs_package": len(disagreements),
        "float_mode_comparisons": float_mode_comparisons,
        "disagreements_float_mode_exact_orbit": len(float_mode_disagreements),
        "conjugate_classifications": 2 * 21 * n_conj,
        "conjugates_not_in_expected_orbit": len(wrong_conjugates),
        "real_orbits_hit_by_sparse_maps": len(sparse_real),
        "sparse_maps_per_real_orbit": dict(sorted(sparse_real.items())),
        "special_cases_real_orbit": special_out,
        "nien_peckham_mcgehee_normal_forms": npm,
        "nien_peckham_mcgehee_distinct_orbits": len(set(npm.values())),
        "real_orbits_without_such_normal_form": npm_missing,
        "examples_of_disagreement": disagreements[:5],
    }
    path = save_json("check_procedure", summary)
    print(f"comparisons (map, field): {summary['comparisons']}")
    print(f"disagreements between the printed procedure and the package: {len(disagreements)}")
    print(
        f"disagreements of the exact orbit returned in floating-point mode (integer maps): "
        f"{len(float_mode_disagreements)} of {float_mode_comparisons}"
    )
    print(
        f"random conjugates not classified into the orbit of their normal form: "
        f"{len(wrong_conjugates)} of {summary['conjugate_classifications']}"
    )
    print(f"real orbits hit by the sparse integer maps: {len(sparse_real)} of 21")
    print(f"special cases: {special_out}")
    print(
        f"18 normal forms of Nien-Peckham-McGehee -> {len(set(npm.values()))} different "
        f"real orbits; "
        f"orbits not hit: {npm_missing}"
    )
    print(f"written: {path}")
    if (
        disagreements
        or wrong_conjugates
        or float_mode_disagreements
        or len(set(npm.values())) != 18
        or npm_missing != ["f12", "f16", "f17"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
