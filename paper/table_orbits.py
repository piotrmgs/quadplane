"""Table 2 of the paper: the 21 real orbits with their defining conditions.

Normal forms, generic degrees, the type of the real critical set and the ranks
r1 = rank(Phi1), r2 = rank(Phi2) are read from the package (orbit catalogue and
certificate of the exact classification).  The conditions on rank(Psi1) and on the
sign of det(Phi1) are compared with the certificate.  The conditions for
rank(Phi1) = 0 are the ones tested against the package by ``check_procedure.py``.

Usage:  python table_orbits.py
Output: output/table_orbits.tex (the tabular environment used in the paper).
"""

from __future__ import annotations

from common import OUTPUT_DIR

from quadplane import Field, Mode, classify, critical_type, orbit_info, orbit_representative

# (orbit, condition on r_Psi, sign of det(Phi1) over R) for the orbits with r1 >= 1
RANK_ROWS = [
    ("f1", None, "<"),
    ("f1_0", None, ">"),
    ("f2", None, None),
    ("f3", "=3", None),
    ("f4", r"\le 2", "<"),
    ("f4_0", r"\le 2", ">"),
    ("f5", None, None),
    ("f6", None, None),
]
# Rows for r1 = 0, grouped as in the text (conditions refer to the reduced map).
GROUPS = [
    (
        r"After the reduction, $q_g\neq 0$ and $\ell_h\neq 0$:",
        [
            ("f7", r"$\delta>0$, $\ell_h\nmid q_g$"),
            ("f7_0", r"$\delta<0$"),
            ("f8", r"$\delta>0$, $\ell_h\mid q_g$"),
            ("f9", r"$\delta=0$, $\ell_h\nmid q_g$"),
            ("f10", r"$\delta=0$, $\ell_h\mid q_g$, $\ell_g\nparallel\ell_h$"),
            ("f11", r"$\delta=0$, $\ell_h\mid q_g$, $\ell_g\parallel\ell_h$"),
        ],
    ),
    (
        r"After the reduction, $q_g\neq 0$ and $\ell_h=0$:",
        [
            ("f13", r"$\delta>0$"),
            ("f13_0", r"$\delta<0$"),
            ("f14", r"$\delta=0$, $\ell_g\neq 0$, $\ell_g\nmid q_g$"),
            ("f15", r"$\delta=0$; $\ell_g=0$ or $\ell_g\mid q_g$"),
        ],
    ),
    (
        r"$q_g=q_h=0$:",
        [("f12", r"$r_\ell=2$"), ("f16", r"$r_\ell=1$"), ("f17", r"$r_\ell=0$")],
    ),
]
KIND = {
    "intersecting_lines": "intersecting lines",
    "parallel_lines": "parallel lines",
    "double_line": "double line",
}


def polynomial(c) -> str:
    """LaTeX for a*x^2 + b*x*y + c*y^2 + d*x + e*y + f with integer coefficients."""
    terms = []
    for coeff, mono in zip(c.as_tuple(), ("x^2", "xy", "y^2", "x", "y", ""), strict=True):
        coeff = int(coeff)
        if coeff == 0:
            continue
        sign = "-" if coeff < 0 else "+"
        body = mono if abs(coeff) == 1 and mono else f"{abs(coeff)}{mono}"
        terms.append((sign, body))
    if not terms:
        return "0"
    first_sign, first = terms[0]
    out = ("-" if first_sign == "-" else "") + first
    return out + "".join(f"{s}{b}" for s, b in terms[1:])


def certificate(oid: str):
    result = classify(orbit_representative(oid), field=Field.REAL, mode=Mode.EXACT)
    assert result.best_orbit_id() == oid
    return result.certificate.exact


def row(oid: str, conditions: str) -> str:
    rep = orbit_representative(oid)
    info = orbit_info(oid, field=Field.REAL)
    cert = certificate(oid)
    kind = critical_type(rep, field=Field.REAL, mode=Mode.EXACT)
    mu = "--" if info.mu is None else str(info.mu)
    name = oid.replace("_", r"\_")
    return (
        rf"\orb{{{name}}} & $({polynomial(rep.g)},\ {polynomial(rep.h)})$ & "
        rf"{cert.rank_phi1} & {cert.rank_phi2} & "
        rf"{conditions} & {KIND.get(kind, kind)} & {mu} \\"
    )


def main() -> None:
    lines = [
        r"\begin{tabular}{@{}llccllr@{}}",
        r"\toprule",
        r"Orbit & Normal form & $r_1$ & $r_2$ & Further conditions & "
        r"$C(f)$ over $\RR$ & $\mu$ \\",
        r"\midrule",
    ]
    for oid, rpsi, sign in RANK_ROWS:
        cert = certificate(oid)
        assert cert.rank_phi1 >= 1, oid
        assert rpsi is None or (cert.rank_psi1 == 3) == (rpsi == "=3"), oid
        assert sign is None or (cert.det_phi1 < 0) == (sign == "<"), oid
        conditions = []
        if rpsi:
            conditions.append(f"$r_\\Psi{rpsi}$")
        if sign:
            conditions.append(f"$\\det\\Phi_1{sign}0$")
        lines.append(row(oid, ", ".join(conditions)))
    for header, rows in GROUPS:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{header}}} \\")
        for oid, conditions in rows:
            assert certificate(oid).rank_phi1 == 0, oid
            lines.append(row(oid, conditions))
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "table_orbits.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
