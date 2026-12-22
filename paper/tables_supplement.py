"""LaTeX tables of Section 3.3 (Table 3) and of the supplement (Tables S1-S6).

Reads the JSON files written by timings.py, generic_solver.py, bound_f15.py and
float_examples.py (run those first) and writes output/tables_supplement.tex.

Usage:  python tables_supplement.py
Output: output/tables_supplement.tex
"""

from __future__ import annotations

import json

from common import OUTPUT_DIR


def load(name: str) -> dict:
    return json.loads((OUTPUT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def num(x: float, digits: int = 2) -> str:
    """x rounded for a table: integers from 100 on, `digits` significant digits below,
    LaTeX scientific notation outside [1e-3, 1e4)."""
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e4:
        if abs(x) >= 100:
            return f"{x:.0f}"
        text = f"{x:.{digits}g}"
        if "e" not in text:
            return text
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    prefix = "" if mantissa == "1" else rf"{mantissa}\cdot"
    return rf"${prefix}10^{{{int(exponent)}}}$"


def two(x: float) -> str:
    """num(x) with the second significant digit also if it is 0 (1.0 instead of 1)."""
    text = num(x)
    return f"{text}.0" if len(text) == 1 and x else text


def ms(x: float) -> str:
    """A time given in ms, in ms below 100 ms and in s from 100 ms on."""
    if x >= 100:
        return rf"{two(x / 1000)}\,s"
    return rf"{two(x)}\,ms"


def orb(name: str) -> str:
    """LaTeX for an orbit identifier."""
    escaped = name.replace("_", "\\_")
    return "\\orb{" + escaped + "}"


def tex_poly(expr: str) -> str:
    """'128*tau**4 + 192*tau**3 + 144*tau**2' -> '$144\\tau^2+192\\tau^3+128\\tau^4$'."""
    terms = []
    for term in expr.replace(" ", "").replace("-", "+-").split("+"):
        if not term:
            continue
        coeff, _, power = term.partition("*tau")
        power = power.lstrip("*")
        exponent = int(power) if power else (1 if "tau" in term else 0)
        if "tau" not in term:
            coeff, exponent = term, 0
        terms.append((exponent, coeff))
    terms.sort()
    parts = []
    for exponent, coeff in terms:
        sym = "" if exponent == 0 else (r"\tau" if exponent == 1 else rf"\tau^{exponent}")
        c = coeff if not (sym and coeff in ("", "1")) else ""
        parts.append(f"{c}{sym}")
    return "$" + "+".join(parts).replace("+-", "-") + "$" if parts else "$0$"


def table3(t: dict, z: dict) -> list[str]:
    rows = {r["operation"]: r for r in t["rows"]}
    names = [
        ("classify, exact, real", "Classification, exact mode"),
        ("classify, floating point, real", "Classification, floating-point mode"),
        ("classify, baseline, real", "Baseline: Table 2, Python fractions"),
        ("critical values, exact, real", "Critical values"),
        ("discriminant, exact, complex", r"Discriminant over $\mathbb{C}$"),
    ]
    out = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Operation & Inputs & Median & Maximum & Peak memory \\",
        r"\midrule",
    ]
    for key, label in names:
        r = rows[key]
        out.append(
            rf"{label} & {r['calls']} & {ms(r['median_ms'])} & {ms(r['max_ms'])} & "
            rf"{num(r['peak_memory_kB_max'])}\,kB \\"
        )
    zt = z["z3_total_seconds"]
    out.append(
        rf"Z3: 21 queries per input & {z['inputs_count']} & {num(zt['median'])}\,s & "
        rf"{num(zt['max'], 3)}\,s & {num(z['z3_peak_kB_max'] / 1024)}\,MB \\"
    )
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table_worked(e: dict) -> list[str]:
    w = e["worked_example"]
    out = [
        r"\begin{tabular}{@{}lrll@{}}",
        r"\toprule",
        r"$q$ & $q(z)$ & $\omega(q)$ & $\rho(q)$ \\",
        r"\midrule",
    ]
    for name in "ABCDEF":
        q = w[name]
        out.append(rf"${name}$ & {q['value']} & {tex_poly(q['sigma'])} & {tex_poly(q['rho'])} \\")
    for name, label in (("det_phi1", r"$\det\Phi_1$"), ("det_phi2", r"$\det\Phi_2$")):
        q = w[name]
        out.append(rf"{label} & {q['value']} & {tex_poly(q['sigma'])} & {tex_poly(q['rho'])} \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table_first_order(e: dict) -> list[str]:
    out = [
        r"\begin{tabular}{@{}lllll@{}}",
        r"\toprule",
        r"$\varepsilon$ & margin of $\det\Phi_2$ & status & margin of the pair & status \\",
        r"\midrule",
    ]
    for r in e["first_order_tests"]:
        eps = r["eps"].replace("1e-", "")
        out.append(
            rf"$10^{{-{eps}}}$ & {num(r['det_phi2_margin_taylor'])} & "
            rf"{r['det_phi2_status_taylor']} & "
            rf"{num(r['pair_margin_reported_by_quadplane'])} & "
            rf"{r['pair_status_reported_by_quadplane']} \\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table_f15_line(b: dict) -> list[str]:
    out = [
        r"\begin{tabular}{@{}lllllll@{}}",
        r"\toprule",
        r"$\sigma$ & $|A|$ & $|\det\Phi_2|$ & $\omega$ & $\rho$ & Taylor bound & $\rho/\omega$ \\",
        r"\midrule",
    ]
    for r in b["along_a_line"]:
        d = r["delta"].replace("1e-", "")
        out.append(
            rf"$10^{{-{d}}}$ & {num(r['abs_A'])} & {num(r['abs_det_phi2'])} & {num(r['sigma'])} & "
            rf"{num(r['rho'])} & {num(r['taylor_bound'])} & {num(r['rho_over_sigma'])} \\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table_f15_sample(b: dict) -> list[str]:
    out = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"$\sigma$ & \orb{f3} & \orb{f1} & uncertain & $\rho/\omega$ & $\Delta/T$ & $T/V$ & "
        r"$I/\Delta$ \\",
        r"\midrule",
    ]
    for delta, r in b["per_delta"].items():
        d = delta.replace("1e-0", "").replace("1e-", "")
        answers = r["answers"]
        f3 = sum(n for k, n in answers.items() if k.startswith("f3 ") and "uncertain" not in k)
        f1 = sum(n for k, n in answers.items() if k.startswith("f1 ") and "certified" in k)
        unc = sum(n for k, n in answers.items() if "uncertain" in k)
        out.append(
            rf"$10^{{-{d}}}$ & {f3} & {f1} & {unc} & {num(r['median_rho_over_sigma'])} & "
            rf"{num(r['median_delta_over_taylor'])} & "
            rf"{num(r['max_taylor_over_vertex_maximum'], 4)} & "
            rf"{num(r['median_interval_over_delta'])} \\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table_scaling(t: dict) -> list[str]:
    out = [
        r"\begin{tabular}{@{}rrrrrr@{}}",
        r"\toprule",
        r"$k$ & Coefficient bits & Exact mode & Floating-point mode & Baseline & "
        r"Critical values \\",
        r"\midrule",
    ]
    for r in t["scaling"]:
        cv = r.get("critical values, exact")
        cvs = f"{ms(cv['median_ms'])} ({ms(cv['max_ms'])})" if cv else "--"
        out.append(
            rf"{r['bits_of_entries_of_L_R']} & {r['coefficient_bits_median']:.0f} "
            rf"({r['coefficient_bits_max']}) & "
            rf"{ms(r['classify, exact']['median_ms'])} ({ms(r['classify, exact']['max_ms'])}) & "
            + rf"{ms(r['classify, floating-point mode, rational input']['median_ms'])} & "
            + rf"{ms(r['baseline']['median_ms'])} & {cvs} \\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def table_z3(z: dict) -> list[str]:
    out = [
        r"\begin{tabular}{@{}llrrlrrrr@{}}",
        r"\toprule",
        r"Input & Orbit & Exact & Float & Z3 answers & First sat & to it & Total & Peak \\",
        r" & & (ms) & (ms) & sat/unsat/limit & & (s) & (s) & (MB) \\",
        r"\midrule",
    ]
    for r in z["inputs"]:
        a = r["z3_answers"]
        first = r["z3_first_sat"]
        first_s = "--" if first is None else orb(first)
        to_first = "--" if first is None else num(r["z3_seconds_to_first_sat"])
        label = r["input"].replace("conjugate of ", "conj.\\ ").replace("_", r"\_")
        label = label.replace("integer map", "integer")
        loc = r["local"]
        flt = loc["quadplane_float"]
        stopped = a["timeout"] + a["unknown"] + a["error"]
        out.append(
            rf"{label} & {orb(r['exact_orbit'])} & "
            rf"{two(loc['quadplane_exact']['ms'])} & {two(flt['ms'])} & "
            rf"{a['sat']}/{a['unsat']}/{stopped} & {first_s} & {to_first} & "
            rf"{num(r['z3_total_seconds'], 3)} & {num(r['z3_peak_kB_max'] / 1024)} \\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def main() -> None:
    t, z = load("timings"), load("generic_solver")
    b, e = load("bound_f15"), load("float_examples")
    blocks = {
        "Table 3 (Section 3.3)": table3(t, z),
        "Table S1 (worked example)": table_worked(e),
        "Table S2 (first-order tests)": table_first_order(e),
        "Table S3 (f15, one direction)": table_f15_line(b),
        "Table S4 (f15, random perturbations)": table_f15_sample(b),
        "Table S5 (coefficient size)": table_scaling(t),
        "Table S6 (same inputs, Z3)": table_z3(z),
    }
    lines = []
    for title, block in blocks.items():
        lines += [f"% {title}", *block, ""]
    path = OUTPUT_DIR / "tables_supplement.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
