"""Run time, memory and scaling with the size of the coefficients (Section 3.3 of the paper).

(1) Inputs are random rational conjugates L o f o R of the 21 real normal forms (entries
    of L and R are fractions p/q with |p| <= 6, 1 <= q <= 5), i.e. maps with coefficients
    whose numerators and denominators have several digits; the floating-point runs use
    the same maps rounded to binary64.  Each call is repeated three times and the fastest
    run is kept; the summary reports the median and the maximum over all maps.  The
    "baseline" is the decision procedure as printed in the paper, implemented with Python
    fractions in check_procedure.py (ranks by Gaussian elimination over Q).
(2) Memory: the peak of the memory allocated by Python during one call (tracemalloc),
    measured in a separate run of every call of (1).
(3) Scaling: for each k in BITS, one random conjugate of every normal form with entries
    of L and R of the form p/q, |p|, q < 2^k; the size of a coefficient is the number of
    bits of its numerator plus that of its denominator.  Classification (exact mode,
    floating-point mode on the rational input, i.e. exact integer arithmetic, and the
    baseline) for every k; critical values for the k in BITS_GEOMETRY (one run each).
(4) Share of the time of classify (exact mode, inputs of (1)) that is spent in the ranks of
    Phi1, Phi2 and Psi1, which SymPy computes (quadplane.backend_exact.rank_exact).

Usage:  python timings.py [maps_per_orbit_classification] [maps_per_orbit_geometry]
Output: output/timings.json and a summary on stdout.
"""

from __future__ import annotations

import platform
import random
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction as Fr
from functools import partial

from check_procedure import procedure
from common import compose, random_conjugate, save_json, to_map

from quadplane import (
    ORBIT_IDS_REAL,
    Field,
    Mode,
    classification_exact,
    classify,
    critical_analyze,
    critical_values,
    discriminant,
    orbit_representative,
)

SEED = 20261130
REPEATS = 3
BITS = (4, 16, 64, 256, 1024)
BITS_GEOMETRY = (4, 16, 64)


def normal_form(oid):
    rep = orbit_representative(oid)
    return (tuple(map(Fr, rep.g.as_tuple())), tuple(map(Fr, rep.h.as_tuple())))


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


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def random_bits(rng: random.Random, k: int) -> Fr:
    while True:
        p = rng.randint(-(2**k - 1), 2**k - 1)
        if p:
            return Fr(p, rng.randint(1, 2**k - 1))


def random_affine_bits(rng: random.Random, k: int):
    while True:
        m = tuple(tuple(random_bits(rng, k) for _ in range(2)) for _ in range(2))
        if m[0][0] * m[1][1] - m[0][1] * m[1][0] != 0:
            return (m, (random_bits(rng, k), random_bits(rng, k)))


def size_bits(v: Fr) -> int:
    return abs(v.numerator).bit_length() + v.denominator.bit_length()


def scaling(rng: random.Random) -> list[dict]:
    rows = []
    for k in BITS:
        maps = [
            compose(random_affine_bits(rng, k), normal_form(oid), random_affine_bits(rng, k))
            for oid in ORBIT_IDS_REAL
        ]
        sizes = [size_bits(v) for f in maps for p in f for v in p]
        calls = {
            "classify, exact": lambda f: classify(to_map(f), field=Field.REAL, mode=Mode.EXACT),
            "classify, floating-point mode, rational input": lambda f: classify(
                to_map(f), field=Field.REAL, mode=Mode.FLOAT
            ),
            "baseline": lambda f: procedure(f, real=True),
        }
        row = {
            "bits_of_entries_of_L_R": k,
            "coefficient_bits_median": statistics.median(sizes),
            "coefficient_bits_max": max(sizes),
        }
        for name, op in calls.items():
            ts = [best_time(partial(op, f)) for f in maps]
            row[name] = {"median_ms": 1e3 * statistics.median(ts), "max_ms": 1e3 * max(ts)}
        if k in BITS_GEOMETRY:
            ts = []
            for f in maps:
                start = time.perf_counter()
                critical_values(to_map(f), field=Field.REAL, mode=Mode.EXACT)
                ts.append(time.perf_counter() - start)
            row["critical values, exact"] = {
                "median_ms": 1e3 * statistics.median(ts),
                "max_ms": 1e3 * max(ts),
                "slowest_orbit": ORBIT_IDS_REAL[ts.index(max(ts))],
            }
        rows.append(row)
        print(f"scaling k={k}: {row}", flush=True)
    return rows


def share_of_ranks(maps) -> dict:
    """Time of classify (exact mode) on all maps, and the part of it spent in rank_exact."""
    original = classification_exact.rank_exact
    in_ranks = 0.0

    def timed(matrix):
        nonlocal in_ranks
        start = time.perf_counter()
        value = original(matrix)
        in_ranks += time.perf_counter() - start
        return value

    classification_exact.rank_exact = timed
    try:
        start = time.perf_counter()
        for f in maps:
            classify(f, field=Field.REAL, mode=Mode.EXACT)
        total = time.perf_counter() - start
    finally:
        classification_exact.rank_exact = original
    return {"calls": len(maps), "total_s": total, "share_in_ranks": in_ranks / total}


def main() -> None:
    n_classify = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_geometry = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    rng = random.Random(SEED)
    maps = {
        oid: [random_conjugate(normal_form(oid), rng) for _ in range(n_classify)]
        for oid in ORBIT_IDS_REAL
    }
    digits = [
        len(str(abs(v.numerator))) + len(str(v.denominator))
        for ms in maps.values()
        for f in ms
        for p in f
        for v in p
    ]

    # warm-up (imports and caches of the computer algebra system)
    warm = to_map(maps["f1"][0])
    classify(warm, field=Field.REAL, mode=Mode.EXACT)
    critical_values(warm, field=Field.REAL, mode=Mode.EXACT)

    operations = {
        "classify, exact, real": lambda f, ff, q: classify(f, field=Field.REAL, mode=Mode.EXACT),
        "classify, exact, complex": lambda f, ff, q: classify(
            f, field=Field.COMPLEX, mode=Mode.EXACT
        ),
        "classify, floating point, real": lambda f, ff, q: classify(
            ff, field=Field.REAL, mode=Mode.FLOAT
        ),
        "classify, baseline, real": lambda f, ff, q: procedure(q, real=True),
        "critical set (conic type), exact": lambda f, ff, q: critical_analyze(
            f, field=Field.REAL, mode=Mode.EXACT
        ),
    }
    heavy = {
        "critical values, exact, real": lambda f, ff, q: critical_values(
            f, field=Field.REAL, mode=Mode.EXACT
        ),
        "discriminant, exact, complex": lambda f, ff, q: discriminant(
            f, field=Field.COMPLEX, mode=Mode.EXACT
        ),
    }
    times = {name: {} for name in list(operations) + list(heavy)}
    memory = {name: [] for name in list(operations) + list(heavy)}
    for oid in ORBIT_IDS_REAL:
        for i, f in enumerate(maps[oid]):
            exact_map, float_map = to_map(f), to_map(f, float)
            for name, op in operations.items():
                call = partial(op, exact_map, float_map, f)
                times[name].setdefault(oid, []).append(best_time(call))
                memory[name].append(peak_kb(call))
            if i < n_geometry:
                for name, op in heavy.items():
                    call = partial(op, exact_map, float_map, f)
                    times[name].setdefault(oid, []).append(best_time(call))
                    memory[name].append(peak_kb(call))

    rows = []
    for name, per_orbit in times.items():
        values = [t for ts in per_orbit.values() for t in ts]
        worst = max(per_orbit, key=lambda o: max(per_orbit[o]))
        rows.append(
            {
                "operation": name,
                "calls": len(values),
                "median_ms": 1e3 * statistics.median(values),
                "max_ms": 1e3 * max(values),
                "slowest_orbit": worst,
                "peak_memory_kB_median": statistics.median(memory[name]),
                "peak_memory_kB_max": max(memory[name]),
                "median_ms_per_orbit": {
                    o: 1e3 * statistics.median(ts) for o, ts in per_orbit.items()
                },
            }
        )
    data = {
        "seed": SEED,
        "repeats_per_call": REPEATS,
        "cpu": cpu_model(),
        "coefficient_digits_median": statistics.median(digits),
        "coefficient_digits_max": max(digits),
        "rows": rows,
    }
    data["exact_mode_time_in_ranks"] = share_of_ranks(
        [to_map(f) for ms in maps.values() for f in ms]
    )
    data["scaling"] = scaling(random.Random(SEED + 1))
    path = save_json("timings", data)

    print(
        f"CPU: {data['cpu']};  digits per coefficient (numerator + denominator): "
        f"median {data['coefficient_digits_median']}, max {data['coefficient_digits_max']}"
    )
    for r in rows:
        print(
            f"{r['operation']:36s} n={r['calls']:4d}  median {r['median_ms']:9.3f} ms   "
            f"max {r['max_ms']:9.3f} ms  (slowest orbit {r['slowest_orbit']});  peak memory "
            f"median {r['peak_memory_kB_median']:.1f} kB, max {r['peak_memory_kB_max']:.1f} kB"
        )
    share = data["exact_mode_time_in_ranks"]
    print(
        f"exact mode: {100 * share['share_in_ranks']:.1f}% of {share['total_s']:.3f} s in the ranks"
    )
    print(f"written: {path}")


if __name__ == "__main__":
    main()
