"""Affine equivalence decided by a general-purpose solver (comparison in the paper).

"Is F affinely equivalent over R to the normal form N?" is the existential statement

    there are affine maps L, R of the plane with L o F o R = N, det L != 0, det R != 0,

i.e. 12 cubic equations and 2 inequations in the 12 real entries of (L, R).  The
statement is passed unchanged to the SMT solver Z3 (logic QF_NRA), which decides
nonlinear real arithmetic with a procedure based on cylindrical algebraic decomposition.

  (a) one random rational conjugate of each of the 21 real normal forms, tested
      against its own normal form (rational L, R exist by construction);
  (b) random maps with integer coefficients in [-3, 3], each tested against all
      21 normal forms.

Every query runs in its own process and is killed at the time limit.
Requires:  pip install z3-solver
Usage:     python generic_solver.py [time_limit_seconds] [random_integer_maps]
Output:    output/generic_solver.json and a summary on stdout.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
import time
from fractions import Fraction as Fr

from common import compose, exact_orbit, random_conjugate, save_json

from quadplane import ORBIT_IDS_REAL, Field, orbit_representative

SEED = 20261130


def normal_form(oid):
    rep = orbit_representative(oid)
    return (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))


def _solve(f, target, conn):
    import z3

    names = "l11 l12 l21 l22 t1 t2 r11 r12 r21 r22 s1 s2"
    l11, l12, l21, l22, t1, t2, r11, r12, r21, r22, s1, s2 = z3.Reals(names)
    L = (((l11, l12), (l21, l22)), (t1, t2))
    R = (((r11, r12), (r21, r22)), (s1, s2))
    fz = tuple(tuple(z3.RealVal(str(v)) for v in p) for p in f)
    image = compose(L, fz, R)
    solver = z3.SolverFor("QF_NRA")
    for lhs, rhs in zip(image[0] + image[1], target[0] + target[1], strict=True):
        solver.add(lhs == z3.RealVal(str(rhs)))
    solver.add(l11 * l22 - l12 * l21 != 0, r11 * r22 - r12 * r21 != 0)
    start = time.perf_counter()
    answer = str(solver.check())
    seconds = time.perf_counter() - start
    witness_ok = None
    if answer == "sat":
        model = solver.model()
        try:  # exact check of the returned transformations when they are rational

            def val(v):
                return Fr(str(model.eval(v, model_completion=True).as_fraction()))

            Lq = (((val(l11), val(l12)), (val(l21), val(l22))), (val(t1), val(t2)))
            Rq = (((val(r11), val(r12)), (val(r21), val(r22))), (val(s1), val(s2)))
            witness_ok = compose(Lq, f, Rq) == target
        except Exception:  # irrational algebraic numbers in the model
            witness_ok = None
    conn.send((answer, seconds, witness_ok))


def query(f, target, limit):
    """Return (answer, seconds, witness_verified); answer is 'timeout' if killed."""
    parent, child = mp.Pipe(duplex=False)
    proc = mp.Process(target=_solve, args=(f, target, child))
    start = time.perf_counter()
    proc.start()
    if parent.poll(limit):
        out = parent.recv()
        proc.join()
        return out
    proc.kill()
    proc.join()
    return ("timeout", time.perf_counter() - start, None)


def main() -> None:
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    n_integer = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    import z3

    rng = random.Random(SEED)

    part_a = []
    for oid in ORBIT_IDS_REAL:
        f = random_conjugate(normal_form(oid), rng)
        answer, seconds, ok = query(f, normal_form(oid), limit)
        part_a.append({"orbit": oid, "answer": answer, "seconds": seconds, "witness_verified": ok})
        print(f"(a) {oid:6s} {answer:8s} {seconds:7.2f} s  witness verified: {ok}", flush=True)

    part_b = []
    for i in range(n_integer):
        f = tuple(tuple(Fr(rng.randint(-3, 3)) for _ in range(6)) for _ in range(2))
        start = time.perf_counter()
        truth = exact_orbit(f, Field.REAL)
        t_exact = time.perf_counter() - start
        answers = {}
        for target in ORBIT_IDS_REAL:
            answer, seconds, ok = query(f, normal_form(target), limit)
            answers[target] = {"answer": answer, "seconds": seconds, "witness_verified": ok}
        refuted = [t for t, a in answers.items() if a["answer"] == "unsat"]
        undecided = [t for t, a in answers.items() if a["answer"] in ("timeout", "unknown")]
        part_b.append(
            {
                "map": [[int(v) for v in p] for p in f],
                "exact_orbit": truth,
                "exact_backend_seconds": t_exact,
                "refuted": len(refuted),
                "refuted_max_seconds": max((answers[t]["seconds"] for t in refuted), default=0.0),
                "undecided": undecided,
                "true_orbit_answer": answers[truth]["answer"],
                "answers": answers,
            }
        )
        print(
            f"(b) map {i}: exact orbit {truth}; refuted {len(refuted)} of 21; "
            f"undecided within {limit:g} s: {undecided}; "
            f"own normal form: {answers[truth]['answer']}",
            flush=True,
        )

    summary = {
        "seed": SEED,
        "z3_version": z3.get_version_string(),
        "time_limit_seconds": limit,
        "rational_conjugates": part_a,
        "integer_maps": part_b,
        "a_sat": sum(r["answer"] == "sat" for r in part_a),
        "a_sat_max_seconds": max(
            (r["seconds"] for r in part_a if r["answer"] == "sat"), default=0.0
        ),
        "a_no_answer": [r["orbit"] for r in part_a if r["answer"] != "sat"],
        "a_witnesses_verified": sum(bool(r["witness_verified"]) for r in part_a),
        "b_true_orbits": [r["exact_orbit"] for r in part_b],
        "b_true_orbit_confirmed": sum(r["true_orbit_answer"] == "sat" for r in part_b),
        "b_refuted_min_max": [min(r["refuted"] for r in part_b), max(r["refuted"] for r in part_b)],
        "b_refuted_max_seconds": max(r["refuted_max_seconds"] for r in part_b),
    }
    path = save_json("generic_solver", summary)
    print(f"Z3 {summary['z3_version']}, time limit {limit:g} s")
    print(
        f"(a) sat: {summary['a_sat']} of 21, witnesses verified exactly: "
        f"{summary['a_witnesses_verified']}, "
        f"slowest sat answer {summary['a_sat_max_seconds']:.2f} s, "
        f"no answer: {summary['a_no_answer']}"
    )
    print(
        f"(b) own normal form confirmed for {summary['b_true_orbit_confirmed']} "
        f"of {n_integer} maps "
        f"(orbits {summary['b_true_orbits']}); other normal forms refuted per map: "
        f"between {summary['b_refuted_min_max'][0]} and {summary['b_refuted_min_max'][1]} of 20, "
        f"slowest refutation {summary['b_refuted_max_seconds']:.1f} s"
    )
    print(f"written: {path}")


if __name__ == "__main__":
    main()
