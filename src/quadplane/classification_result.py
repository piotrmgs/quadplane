"""
Result types returned by :func:`quadplane.classify`.

A classification result contains

* the orbit identifiers (complex, and real when the input is classified over R),
* a confidence level saying how the identifiers were obtained,
* the orbit of the input exactly as stored (``exact_orbit_id_*``),
* a certificate with the invariants used by the decision procedure.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Generic, TypeVar

from .coef import Coeffs
from .types import Confidence, Field, Matrix2, Matrix3, Matrix3x4, Mode

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class InvariantCertificate(Generic[T]):
    """
    Invariants used by the classification.

    Parameters
    ----------
    mode:
        Mode in which the invariants were computed.
    field:
        Field over which the classification was requested.
    jacobian:
        Coefficients ``(A, B, C, D, E, F)`` of the Jacobian polynomial ``J(f)``.
    phi1, phi2, psi1:
        The matrices Phi1 (2x2), Phi2 (3x3) and Psi1 (3x4) as nested tuples.
    det_phi1, det_phi2:
        Determinants of Phi1 and Phi2.
    rank_phi1, rank_phi2, rank_psi1:
        Exact ranks of the three matrices (for the stored input in
        ``Mode.FLOAT``).
    extras:
        Additional, mode-specific information.

    Notes
    -----
    In ``Mode.FLOAT`` the numerical entries are the exact invariants of the
    stored input rounded to the nearest binary64 number (``0.0`` or ``+-inf``
    outside the range of floats), and the ranks are exact.  The decisions taken
    at the tolerance are listed in ``ClassificationResult.diagnostics["tests"]``.
    """

    mode: Mode
    field: Field

    jacobian: Coeffs[T]
    phi1: Matrix2[T]
    phi2: Matrix3[T]
    psi1: Matrix3x4[T]

    det_phi1: T
    det_phi2: T

    rank_phi1: int
    rank_phi2: int
    rank_psi1: int

    extras: dict[str, Any] = dc_field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ClassificationCertificate:
    """
    Certificates attached to a classification result.

    ``float`` is always present (binary64 view of the invariants).
    ``exact`` is present in ``Mode.EXACT`` (SymPy rationals).
    """

    float: InvariantCertificate[float]
    exact: InvariantCertificate[Any] | None = None


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """
    Result of :func:`quadplane.classify`.

    Attributes
    ----------
    input_field:
        Field over which affine equivalence is considered (R or C).
    orbit_id_complex:
        Reported orbit over C (``"f1"`` ... ``"f17"``).
    orbit_id_real:
        Reported orbit over R (may carry the suffix ``_0``); ``None`` when
        ``input_field`` is ``Field.COMPLEX``.
    mode:
        Mode used for the decisions.
    confidence:
        See :class:`Confidence`.
    certificate:
        Invariants used by the decision.
    exact_orbit_id_complex, exact_orbit_id_real:
        Orbit of the input exactly as stored.  In ``Mode.EXACT`` this equals the
        reported orbit.  In ``Mode.FLOAT`` it is the orbit of the map with
        rational coefficients taken as given and floats as binary64 numbers,
        computed without any tolerance; it differs from the
        reported orbit exactly when ``confidence`` is ``NUMERICAL`` (and
        possibly when it is ``UNCERTAIN``).
    candidates:
        Orbit identifiers (real ones when ``input_field`` is R) compatible with
        the tests: a single entry unless the result is ``NUMERICAL`` or
        ``UNCERTAIN``.  Always contains the reported and the exact orbit.
    diagnostics:
        Additional information (tolerances, the individual tests and margins).
    """

    input_field: Field
    orbit_id_complex: str
    orbit_id_real: str | None

    mode: Mode
    confidence: Confidence

    certificate: ClassificationCertificate

    exact_orbit_id_complex: str
    exact_orbit_id_real: str | None
    candidates: tuple[str, ...]

    diagnostics: dict[str, Any] = dc_field(default_factory=dict)

    def __str__(self) -> str:
        """One-line summary, for example ``orbit f1 over R (certified); stored input: f1``."""
        text = f"orbit {self.best_orbit_id()} over {self.input_field.value}"
        text += f" ({self.confidence.value})"
        if self.mode is Mode.FLOAT:
            text += f"; stored input: {self.exact_orbit_id()}"
            if len(self.candidates) > 1:
                text += f"; candidates: {', '.join(self.candidates)}"
        return text

    def best_orbit_id(self) -> str:
        """Reported orbit: the real identifier when available, else the complex one."""
        return self.orbit_id_real if (self.orbit_id_real is not None) else self.orbit_id_complex

    def exact_orbit_id(self) -> str:
        """Orbit of the stored input: real identifier when available, else complex."""
        if self.exact_orbit_id_real is not None:
            return self.exact_orbit_id_real
        return self.exact_orbit_id_complex

    @property
    def orbit_id_real_candidates(self) -> tuple[str, ...] | None:
        """``candidates`` if the field is R and there are several, else ``None``.

        Kept from version 1.0.0; ``candidates`` carries the same information.
        """
        if self.input_field is Field.REAL and len(self.candidates) > 1:
            return self.candidates
        return None

    def is_exact(self) -> bool:
        return self.confidence is Confidence.EXACT

    def is_certified(self) -> bool:
        return self.confidence is Confidence.CERTIFIED

    def is_numerical(self) -> bool:
        return self.confidence is Confidence.NUMERICAL

    def is_uncertain(self) -> bool:
        return self.confidence is Confidence.UNCERTAIN


__all__ = [
    "ClassificationCertificate",
    "ClassificationResult",
    "Confidence",
    "InvariantCertificate",
]
