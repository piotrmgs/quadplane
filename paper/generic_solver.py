"""Classification by quadplane, by a baseline and by a general-purpose solver on the same inputs.

Section 3.3 of the paper.  "Is F affinely equivalent over R to the normal form N?" is the
existential statement

    there are affine maps L, R of the plane with L o F o R = N, det L != 0, det R != 0,

i.e. 12 cubic equations and 2 inequations in the 12 real entries of (L, R).  The statement
is passed unchanged to the SMT solver Z3 (logic QF_NRA), whose solver for nonlinear real
arithmetic uses projection operators of cylindrical algebraic decomposition.  Unlike
quadplane, Z3 returns L and R when the answer is "sat"; quadplane only decides the orbit.

Inputs (the same for every method; the seed and the order of the random choices are those
of the version of this script used for the submitted paper):
  (a) one random rational conjugate of each of the 21 real normal forms;
  (b) random maps with integer coefficients in [-3, 3].

For every input the script records
  * quadplane: classify(..., mode=Mode.EXACT) and classify(..., mode=Mode.FLOAT) (the float
    run on the coefficients rounded to binary64), each the fastest of three runs, and the
    peak memory allocated by Python during one call (tracemalloc, separate run);
  * baseline: the decision procedure as printed in the paper, implemented with Python
    fractions in check_procedure.py, timed in the same way;
  * Z3: the 21 queries "F ~ N?" for the normal forms N in the order of the catalogue
    (f1, f1_0, f2, ..., f17), each in its own process that is killed at the time limit.
    For each query: the answer (sat, unsat, unknown or timeout), the time of the check,
    whether the returned L, R satisfy L o F o R = N exactly (when they are rational), and
    the peak resident memory of the solver process above its size before the check.
Z3's total time for an input is the sum over the 21 queries (a killed query counts with
its time until the kill).  A classification by Z3 that stops at the first "sat" in the
above order takes the time up to and including that query.

Requires:  pip install z3-solver
Usage:     python generic_solver.py [time_limit_seconds] [random_integer_maps]
Output:    output/generic_solver.json and a summary on stdout.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction as Fr
from importlib.metadata import version

from check_procedure import procedure
from common import compose, exact_orbit, random_conjugate, save_json, to_map

from quadplane import ORBIT_IDS_REAL, Field, Mode, classify, orbit_representative

SEED = 20261130
REPEATS = 3


def normal_form(oid):
    rep = orbit_representative(oid)
    return (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))


def _status_kb(pid: int, key: str) -> int | None:
    """VmRSS or VmHWM of a process in kB, read from /proc (None if unavailable)."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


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
    conn.send(("start", _status_kb(os.getpid(), "VmRSS")))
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
    conn.send(("done", answer, seconds, witness_ok, _status_kb(os.getpid(), "VmHWM")))


def query(f, target, limit):
    """Return (answer, seconds, witness_verified, peak_kB); answer is 'timeout' if killed."""
    parent, child = mp.Pipe(duplex=False)
    proc = mp.Process(target=_solve, args=(f, target, child))
    proc.start()
    if not parent.poll(120):  # the formula is built within a fraction of a second
        proc.kill()
        proc.join()
        return ("error", 0.0, None, None)
    _, rss_before = parent.recv()
    start = time.perf_counter()
    if parent.poll(limit):
        _, answer, seconds, witness_ok, hwm = parent.recv()
        proc.join()
    else:
        hwm = _status_kb(proc.pid, "VmHWM")
        proc.kill()
        proc.join()
        answer, seconds, witness_ok = "timeout", time.perf_counter() - start, None
    peak = None if hwm is None or rss_before is None else hwm - rss_before
    return (answer, seconds, witness_ok, peak)


def best_time(call) -> float:
    best = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return best


def peak_kb(call) -> float:
    tracemalloc.start()
    call()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024


def local_methods(f):
    """Times (ms), peak memory (kB) and answers of quadplane and of the baseline on f."""
    exact_map, float_map = to_map(f), to_map(f, float)
    calls = {
        "quadplane_exact": lambda: classify(exact_map, field=Field.REAL, mode=Mode.EXACT),
        "quadplane_float": lambda: classify(float_map, field=Field.REAL, mode=Mode.FLOAT),
        "baseline": lambda: procedure(f, real=True),
    }
    out = {
        name: {"ms": 1e3 * best_time(call), "peak_kB": peak_kb(call)}
        for name, call in calls.items()
    }
    result = calls["quadplane_float"]()
    out["quadplane_float"]["answer"] = [result.orbit_id_real, result.confidence.value]
    out["quadplane_exact"]["answer"] = calls["quadplane_exact"]().orbit_id_real
    out["baseline"]["answer"] = calls["baseline"]()
    return out


def main() -> None:
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    n_integer = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    import z3

    rng = random.Random(SEED)
    inputs = [
        (f"conjugate of {oid}", random_conjugate(normal_form(oid), rng)) for oid in ORBIT_IDS_REAL
    ]
    inputs += [
        (
            f"integer map {i + 1}",
            tuple(tuple(Fr(rng.randint(-3, 3)) for _ in range(6)) for _ in range(2)),
        )
        for i in range(n_integer)
    ]
    local_methods(inputs[0][1])  # warm-up (imports and caches)

    rows = []
    for label, f in inputs:
        truth = exact_orbit(f, Field.REAL)
        local = local_methods(f)
        queries = []
        for target in ORBIT_IDS_REAL:
            answer, seconds, ok, peak = query(f, normal_form(target), limit)
            queries.append(
                {
                    "normal_form": target,
                    "answer": answer,
                    "seconds": seconds,
                    "witness_verified": ok,
                    "peak_kB": peak,
                }
            )
        first = next((i for i, q in enumerate(queries) if q["answer"] == "sat"), None)
        total = sum(q["seconds"] for q in queries)
        row = {
            "input": label,
            "map": [[str(v) for v in p] for p in f],
            "exact_orbit": truth,
            "local": local,
            "z3_queries": queries,
            "z3_total_seconds": total,
            "z3_first_sat": None if first is None else queries[first]["normal_form"],
            "z3_seconds_to_first_sat": None
            if first is None
            else sum(q["seconds"] for q in queries[: first + 1]),
            "z3_answers": {
                a: sum(q["answer"] == a for q in queries)
                for a in ("sat", "unsat", "unknown", "timeout", "error")
            },
            "z3_own_normal_form": queries[ORBIT_IDS_REAL.index(truth)]["answer"],
            "z3_peak_kB_max": max((q["peak_kB"] or 0) for q in queries),
        }
        rows.append(row)
        print(
            f"{label:20s} {truth:5s} | exact {local['quadplane_exact']['ms']:.2f} ms,"
            f" float {local['quadplane_float']['ms']:.2f} ms"
            f" ({'/'.join(local['quadplane_float']['answer'])}),"
            f" baseline {local['baseline']['ms']:.2f} ms | Z3 {row['z3_answers']},"
            f" total {total:.1f} s, first sat {row['z3_first_sat']}",
            flush=True,
        )

    def stats(values):
        return {"median": statistics.median(values), "max": max(values)}

    def column(method, key):
        return stats([r["local"][method][key] for r in rows])

    summary = {
        "seed": SEED,
        "z3_version": z3.get_version_string(),
        "z3_solver_package": version("z3-solver"),
        "time_limit_seconds": limit,
        "query_order": list(ORBIT_IDS_REAL),
        "inputs": rows,
        "inputs_count": len(rows),
        "quadplane_exact_ms": column("quadplane_exact", "ms"),
        "quadplane_float_ms": column("quadplane_float", "ms"),
        "baseline_ms": column("baseline", "ms"),
        "quadplane_exact_peak_kB": column("quadplane_exact", "peak_kB"),
        "quadplane_float_peak_kB": column("quadplane_float", "peak_kB"),
        "baseline_peak_kB": column("baseline", "peak_kB"),
        "baseline_agrees_with_exact_orbit": sum(
            r["local"]["baseline"]["answer"] == r["exact_orbit"] for r in rows
        ),
        "float_mode_answers": sorted(
            {"/".join(r["local"]["quadplane_float"]["answer"]) for r in rows}
        ),
        "float_mode_certified_and_correct": sum(
            r["local"]["quadplane_float"]["answer"] == [r["exact_orbit"], "certified"] for r in rows
        ),
        "z3_total_seconds": stats([r["z3_total_seconds"] for r in rows]),
        "z3_own_normal_form_confirmed": sum(r["z3_own_normal_form"] == "sat" for r in rows),
        "z3_inputs_without_sat": [r["input"] for r in rows if r["z3_first_sat"] is None],
        "z3_wrong_sat": [
            r["input"]
            for r in rows
            if r["z3_first_sat"] is not None and r["z3_first_sat"] != r["exact_orbit"]
        ],
        "z3_answers": {
            a: sum(r["z3_answers"][a] for r in rows)
            for a in ("sat", "unsat", "unknown", "timeout", "error")
        },
        "z3_witnesses_verified": sum(
            bool(q["witness_verified"]) for r in rows for q in r["z3_queries"]
        ),
        "z3_peak_kB_max": max(r["z3_peak_kB_max"] for r in rows),
    }
    path = save_json("generic_solver", summary)
    print(
        f"Z3 {summary['z3_version']} (z3-solver {summary['z3_solver_package']}), limit {limit:g} s"
    )
    for key, value in summary.items():
        if key not in ("inputs", "query_order"):
            print(f"  {key}: {value}")
    print(f"written: {path}")


if __name__ == "__main__":
    main()
