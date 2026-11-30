"""Timings on non-canonical inputs (Section 3.3 of the paper).

Inputs are random rational conjugates L o f o R of the 21 real normal forms (entries
of L and R are fractions p/q with |p| <= 6, 1 <= q <= 5), i.e. maps with coefficients
whose numerators and denominators have several digits; the floating-point runs use
the same maps rounded to binary64.  Each call is repeated three times and the fastest
run is kept; the summary reports the median and the maximum over all maps.

Usage:  python timings.py [maps_per_orbit_classification] [maps_per_orbit_geometry]
Output: output/timings.json and a summary on stdout.
"""

from __future__ import annotations

import platform
import random
import statistics
import sys
import time
from fractions import Fraction as Fr
from functools import partial

from common import random_conjugate, save_json, to_map

from quadplane import (
    ORBIT_IDS_REAL,
    Field,
    Mode,
    classify,
    critical_analyze,
    critical_values,
    discriminant,
    orbit_representative,
)

SEED = 20261130
REPEATS = 3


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


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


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
        "classify, exact, real": lambda f, ff: classify(f, field=Field.REAL, mode=Mode.EXACT),
        "classify, exact, complex": lambda f, ff: classify(f, field=Field.COMPLEX, mode=Mode.EXACT),
        "classify, floating point, real": lambda f, ff: classify(
            ff, field=Field.REAL, mode=Mode.FLOAT
        ),
        "critical set (conic type), exact": lambda f, ff: critical_analyze(
            f, field=Field.REAL, mode=Mode.EXACT
        ),
    }
    heavy = {
        "critical values, exact, real": lambda f, ff: critical_values(
            f, field=Field.REAL, mode=Mode.EXACT
        ),
        "discriminant, exact, complex": lambda f, ff: discriminant(
            f, field=Field.COMPLEX, mode=Mode.EXACT
        ),
    }
    times = {name: {} for name in list(operations) + list(heavy)}
    for oid in ORBIT_IDS_REAL:
        for i, f in enumerate(maps[oid]):
            exact_map, float_map = to_map(f), to_map(f, float)
            for name, op in operations.items():
                call = partial(op, exact_map, float_map)
                times[name].setdefault(oid, []).append(best_time(call))
            if i < n_geometry:
                for name, op in heavy.items():
                    call = partial(op, exact_map, float_map)
                    times[name].setdefault(oid, []).append(best_time(call))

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
    path = save_json("timings", data)

    print(
        f"CPU: {data['cpu']};  digits per coefficient (numerator + denominator): "
        f"median {data['coefficient_digits_median']}, max {data['coefficient_digits_max']}"
    )
    for r in rows:
        print(
            f"{r['operation']:36s} n={r['calls']:4d}  median {r['median_ms']:9.3f} ms   "
            f"max {r['max_ms']:9.3f} ms  (slowest orbit {r['slowest_orbit']})"
        )
    print(f"written: {path}")


if __name__ == "__main__":
    main()
