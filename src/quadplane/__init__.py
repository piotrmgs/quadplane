r"""
quadplane: classification of quadratic polynomial maps of the plane.

A quadratic map is a pair ``f = (g, h)`` of polynomials of degree at most two in
``(x, y)`` with real coefficients.  Two maps are equivalent when
``f2 = L o f1 o R`` for affine automorphisms ``L`` and ``R`` of the plane.
Farnik and Jelonek (Linear Algebra Appl. 529 (2017) 441-456) showed that there
are 17 equivalence classes (orbits) over the complex numbers and 21 over the
reals.  This package decides to which orbit a given map belongs.

Main entry points
-----------------
* :func:`classify` - orbit of a map, in ``Mode.FLOAT`` (binary floating-point
  input) or ``Mode.EXACT`` (rational input, needs SymPy).
* :func:`orbit_representative`, :func:`orbit_info` - catalog of normal forms.
* :func:`critical_analyze` - type of the critical set (a conic).
* :func:`critical_values`, :func:`discriminant` - equations of the set of
  critical values and of the discriminant (``Mode.EXACT``).
* :class:`Affine2`, :func:`conjugate_map` - the action ``L o f o R``.
* :func:`map_from_expr` - build a map from formulas (needs SymPy).

The package itself has no dependencies; SymPy is needed only for ``Mode.EXACT``
and for the critical values and the discriminant.
"""

from __future__ import annotations

from .affine2 import Affine2, conjugate_map, postcompose_map, precompose_map
from .cas import map_from_expr
from .classification import ClassifierConfig, classify
from .classification_result import (
    ClassificationCertificate,
    ClassificationResult,
    Confidence,
    InvariantCertificate,
)
from .coef import Coeffs, eval_quadratic
from .conic import (
    Conic,
    ConicAnalysis,
    ConicFloatConfig,
    ConicKind,
    Line,
    RationalParametrization,
)
from .critical import CriticalConfig, critical_analyze, critical_set, critical_type
from .discriminant import (
    DiscriminantConfig,
    DiscriminantKind,
    DiscriminantResult,
    critical_values,
    critical_values_for_orbit,
    discriminant,
    discriminant_for_orbit,
)
from .exceptions import (
    DiscriminantComputationError,
    ExactConversionError,
    InvalidMapError,
    MissingOptionalDependencyError,
    NotSupportedError,
    QuadplaneError,
    QuadplaneInternalError,
)
from .invariants import (
    det2,
    det3,
    jacobian_coeffs,
    phi1_det,
    phi1_from_jacobian,
    phi1_matrix,
    phi2_det,
    phi2_from_jacobian,
    phi2_matrix,
    phi3_matrix,
    phi4_matrix,
    psi1_matrix,
)
from .orbits import ORBIT_IDS_COMPLEX, ORBIT_IDS_REAL, OrbitInfo, orbit_info, orbit_representative
from .quadratic_map import QuadraticMap
from .types import Field, Mode

__version__ = "1.1.0"


__all__ = [
    "ORBIT_IDS_COMPLEX",
    "ORBIT_IDS_REAL",
    "Affine2",
    "ClassificationCertificate",
    "ClassificationResult",
    "ClassifierConfig",
    "Coeffs",
    "Confidence",
    "Conic",
    "ConicAnalysis",
    "ConicFloatConfig",
    "ConicKind",
    "CriticalConfig",
    "DiscriminantComputationError",
    "DiscriminantConfig",
    "DiscriminantKind",
    "DiscriminantResult",
    "ExactConversionError",
    "Field",
    "InvalidMapError",
    "InvariantCertificate",
    "Line",
    "MissingOptionalDependencyError",
    "Mode",
    "NotSupportedError",
    "OrbitInfo",
    "QuadplaneError",
    "QuadplaneInternalError",
    "QuadraticMap",
    "RationalParametrization",
    "__version__",
    "classify",
    "conjugate_map",
    "critical_analyze",
    "critical_set",
    "critical_type",
    "critical_values",
    "critical_values_for_orbit",
    "det2",
    "det3",
    "discriminant",
    "discriminant_for_orbit",
    "eval_quadratic",
    "jacobian_coeffs",
    "map_from_expr",
    "orbit_info",
    "orbit_representative",
    "phi1_det",
    "phi1_from_jacobian",
    "phi1_matrix",
    "phi2_det",
    "phi2_from_jacobian",
    "phi2_matrix",
    "phi3_matrix",
    "phi4_matrix",
    "postcompose_map",
    "precompose_map",
    "psi1_matrix",
]
