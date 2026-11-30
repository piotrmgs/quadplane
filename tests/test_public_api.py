"""The public interface: exported names, version, optional dependency."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import quadplane

SRC = Path(quadplane.__file__).resolve().parents[1]

EXPECTED_NAMES = {
    # maps and the affine action
    "Coeffs",
    "QuadraticMap",
    "Affine2",
    "conjugate_map",
    "precompose_map",
    "postcompose_map",
    "map_from_expr",
    # classification
    "Field",
    "Mode",
    "classify",
    "ClassifierConfig",
    "ClassificationResult",
    "ClassificationCertificate",
    "InvariantCertificate",
    "Confidence",
    # catalog
    "ORBIT_IDS_COMPLEX",
    "ORBIT_IDS_REAL",
    "OrbitInfo",
    "orbit_info",
    "orbit_representative",
    # critical set
    "critical_set",
    "critical_analyze",
    "critical_type",
    "CriticalConfig",
    "Conic",
    "ConicAnalysis",
    "ConicFloatConfig",
    "ConicKind",
    "Line",
    "RationalParametrization",
    # critical values and discriminant
    "critical_values",
    "critical_values_for_orbit",
    "discriminant",
    "discriminant_for_orbit",
    "DiscriminantConfig",
    "DiscriminantKind",
    "DiscriminantResult",
    # invariants
    "jacobian_coeffs",
    "phi1_matrix",
    "phi2_matrix",
    "psi1_matrix",
    # exceptions
    "QuadplaneError",
    "InvalidMapError",
    "ExactConversionError",
    "NotSupportedError",
    "MissingOptionalDependencyError",
    "DiscriminantComputationError",
    "__version__",
}


def _run(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter that can import the package under test."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), env.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )


BLOCK_OPTIONAL = r"""
import importlib.abc
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("sympy", "mpmath", "numpy"):
            raise ModuleNotFoundError(f"{fullname} is blocked in this test")
        return None

sys.meta_path.insert(0, Block())
"""


def test_exported_names() -> None:
    exported = set(quadplane.__all__)
    assert exported >= EXPECTED_NAMES
    for name in exported:
        assert hasattr(quadplane, name), name
    assert len(quadplane.__all__) == len(exported)


def test_version() -> None:
    assert quadplane.__version__ == "1.1.0"


def test_float_mode_needs_no_third_party_package() -> None:
    code = (
        BLOCK_OPTIONAL
        + r"""
import quadplane
from quadplane import Coeffs, Mode, QuadraticMap, classify, critical_type, orbit_representative

f = QuadraticMap(g=Coeffs(1, 0, 0, 0, 1, 0), h=Coeffs(0, 0, 1, 1, 0, 0))
res = classify(f)
print(res.best_orbit_id(), res.confidence.value, critical_type(f), str(orbit_representative("f2")))
assert not any(m.split(".")[0] in ("sympy", "mpmath", "numpy") for m in sys.modules)
"""
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["f1", "certified", "hyperbola", "(x^2", "+", "y,", "x*y)"]


def test_exact_mode_without_sympy_raises_a_clear_error() -> None:
    code = (
        BLOCK_OPTIONAL
        + r"""
from quadplane import (
    MissingOptionalDependencyError, Mode, classify, critical_values, map_from_expr,
    orbit_representative,
)

f = orbit_representative("f1")
for call in (
    lambda: classify(f, mode=Mode.EXACT),
    lambda: critical_values(f),
    lambda: map_from_expr("x", "y"),
):
    try:
        call()
    except MissingOptionalDependencyError as exc:
        assert isinstance(exc, ImportError)
        assert "SymPy is required" in str(exc)
    else:
        raise SystemExit("no error raised")
print("ok")
"""
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
