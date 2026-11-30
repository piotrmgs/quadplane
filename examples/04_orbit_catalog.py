"""Print the catalog of orbits and check it with the classifier.

Run from the repository root, after installing the package (see README.md):

    python examples/04_orbit_catalog.py

No extra package is needed.
"""

from __future__ import annotations

from quadplane import (
    ORBIT_IDS_REAL,
    Field,
    classify,
    critical_type,
    orbit_info,
    orbit_representative,
)


def main() -> None:
    header = (
        f"{'orbit':<6} {'normal form':<28} {'dim':>3} {'mu':>3} {'proper':<7} critical set (over R)"
    )
    print(header)
    print("-" * len(header))
    for oid in ORBIT_IDS_REAL:
        f = orbit_representative(oid)
        info = orbit_info(oid, field=Field.REAL)
        mu = "-" if info.mu is None else str(info.mu)
        proper = "-" if info.proper is None else ("yes" if info.proper else "no")
        print(f"{oid:<6} {f!s:<28} {info.dimension:>3} {mu:>3} {proper:<7} {critical_type(f)}")

        res = classify(f)
        assert res.best_orbit_id() == oid, (oid, res.best_orbit_id())

    print("\nEvery normal form is classified into its own orbit.")


if __name__ == "__main__":
    main()
