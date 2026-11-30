"""Sample session of Section 2.3 of the paper: the load map of a two-bus network.

Bus 1 is a source with voltage E = 1, bus 2 a load with complex voltage v1 + i*v2, and the
line has impedance z = r + i*x = 1/10 + i/2 (admittance y = 1/z = 5/13 - 25i/13).
The power drawn by the load is

    P = -Re(y) (v1^2 + v2^2 - E v1) + Im(y) E v2,
    Q =  Im(y) (v1^2 + v2^2 - E v1) + Re(y) E v2,

a quadratic map (v1, v2) -> (P, Q).  The script prints the output quoted in the paper
and checks that the critical values computed by the package are the classical boundary
of the feasible loads, E^4 - 4 E^2 (r P + x Q) - 4 (x P - r Q)^2 = 0, obtained here by
eliminating the voltage by hand (existence of a real root of the equation for |V|^2).

Usage:  python example_power_flow.py
Output: output/example_power_flow.json and the session on stdout.
"""

from __future__ import annotations

from fractions import Fraction as Fr

import sympy as sp
from common import save_json

from quadplane import Coeffs, Mode, QuadraticMap, classify, critical_analyze, critical_values

# --- the session shown in the paper -------------------------------------------------
# coefficients of v1^2, v1*v2, v2^2, v1, v2, 1
P = Coeffs(Fr(-5, 13), 0, Fr(-5, 13), Fr(5, 13), Fr(-25, 13), 0)
Q = Coeffs(Fr(-25, 13), 0, Fr(-25, 13), Fr(25, 13), Fr(5, 13), 0)
f = QuadraticMap(g=P, h=Q)
result = classify(f, mode=Mode.EXACT)
print(result.orbit_id_real, result.confidence.value)
print(critical_analyze(f).factors[0])
print(critical_values(f).generators[0].as_expr())
rounded = QuadraticMap(g=Coeffs(*map(float, P)), h=Coeffs(*map(float, Q)))
numeric = classify(rounded)  # floating-point mode
print(numeric.orbit_id_real, numeric.confidence.value)
# -------------------------------------------------------------------------------------
conic = critical_analyze(f)
values = critical_values(f)

# Check of the instance: P and Q are the load of the network described above.
E, r, x = 1, Fr(1, 10), Fr(1, 2)
y_re, y_im = r / (r * r + x * x), -x / (r * r + x * x)
assert tuple(P) == (-y_re, 0, -y_re, y_re * E, y_im * E, 0)
assert tuple(Q) == (y_im, 0, y_im, -y_im * E, y_re * E, 0)

# Classical boundary of the feasible loads.
u, v = values.generators[0].gens
classical = (
    E**4
    - 4 * E**2 * (sp.Rational(1, 10) * u + sp.Rational(1, 2) * v)
    - 4 * (sp.Rational(1, 2) * u - sp.Rational(1, 10) * v) ** 2
)
ratio = sp.simplify(values.generators[0].as_expr() / classical)
assert ratio.is_number, ratio

# Number of real voltages (v1, v2) for two loads, one on each side of the parabola.
e, f_ = sp.symbols("e f", real=True)
p_expr = sum(c * m for c, m in zip(P, (e**2, e * f_, f_**2, e, f_, 1), strict=True))
q_expr = sum(c * m for c, m in zip(Q, (e**2, e * f_, f_**2, e, f_, 1), strict=True))
solutions = {
    load: len(sp.solve([p_expr - load[0], q_expr - load[1]], [e, f_], dict=True))
    for load in ((sp.Rational(1, 5), sp.Rational(1, 10)), (2, 1))
}

path = save_json(
    "example_power_flow",
    {
        "orbit": result.orbit_id_real,
        "critical_set": conic.kind.value,
        "critical_line": str(conic.factors[0]),
        "critical_values": str(values.generators[0].as_expr()),
        "computed_over_classical_boundary": str(ratio),
        "float_mode": [numeric.orbit_id_real, numeric.confidence.value],
        "float_mode_exact_orbit": numeric.exact_orbit_id(),
        "real_solutions": {str(k): n for k, n in solutions.items()},
    },
)
print(f"computed polynomial = ({ratio}) * classical boundary polynomial")
print(f"real solutions (v1, v2) for the loads {list(solutions)}: {list(solutions.values())}")
print(f"written: {path}")
