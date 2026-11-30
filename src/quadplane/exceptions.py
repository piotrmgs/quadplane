"""
Exceptions raised by quadplane.

All of them derive from :class:`QuadplaneError` and, in addition, from the
built-in exception a caller would expect (``ValueError``, ``ImportError`` or
``RuntimeError``).  Each exception carries a short message, an optional hint and
an optional ``context`` dictionary with machine-readable details.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

_CTX_MAX_REPR: Final[int] = 120


def _safe_repr(value: Any, *, max_len: int = _CTX_MAX_REPR) -> str:
    """Short single-line ``repr`` of a context value (long values are truncated)."""
    try:
        s = repr(value)
    except Exception:  # pragma: no cover
        s = f"<{type(value).__name__}>"
    s = s.replace("\n", " ").replace("\r", " ")

    if max_len >= 8 and len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def _format_context(context: Mapping[str, Any]) -> str:
    """Format context mapping in a stable key order."""
    parts: list[str] = []
    for k in sorted(context):
        parts.append(f"{k}={_safe_repr(context[k])}")
    return ", ".join(parts)


def _enum_value_str(x: object) -> str:
    """``x.value`` for enum members, ``str(x)`` otherwise."""
    v = getattr(x, "value", x)
    return str(v)


class QuadplaneError(Exception):
    """Base class of all exceptions raised by quadplane.

    Parameters
    ----------
    message:
        Short explanation of the failure.
    hint:
        Optional suggestion on how to proceed.
    context:
        Optional machine-readable details.
    """

    #: Short identifier of the error class.
    code: str = "quadplane_error"

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.message: str = str(message)
        self.hint: str | None = hint
        self.context: dict[str, Any] = dict(context) if context is not None else {}
        super().__init__(self.message)

    def __str__(self) -> str:
        extras: list[str] = []
        if self.hint:
            extras.append(f"hint: {self.hint}")
        if self.context:
            extras.append(f"context: {_format_context(self.context)}")
        if extras:
            return f"{self.message} ({'; '.join(extras)})"
        return self.message

    def as_dict(self) -> dict[str, Any]:
        """Dictionary with ``code``, ``message``, ``hint`` and ``context``."""
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "context": dict(self.context),
        }


class InvalidMapError(QuadplaneError, ValueError):
    """The input is not a valid map for the requested operation."""

    code = "invalid_map"


class ExactConversionError(QuadplaneError, ValueError):
    """A coefficient cannot be converted to a rational number without rounding."""

    code = "exact_conversion"

    @classmethod
    def cannot_convert_to_QQ(
        cls,
        *,
        operation: str | None = None,
        max_denominator: int | None = None,
    ) -> ExactConversionError:
        """Error for a failed conversion of the coefficients to rational numbers."""
        msg = "Cannot convert the coefficients to rational numbers without rounding."
        hint = (
            "Use int, Fraction, Decimal or SymPy rationals; a decimal number c can be"
            " converted with Fraction(str(c))."
        )
        ctx: dict[str, Any] = {"operation": operation} if operation else {}
        if max_denominator is not None:
            hint += (
                " A float is accepted only if it is a binary fraction with denominator"
                f" at most {max_denominator}."
            )
            ctx["max_denominator"] = max_denominator
        return cls(msg, hint=hint, context=ctx)


class NotSupportedError(QuadplaneError, ValueError):
    """The operation is not available for the given arguments.

    Examples: an operation that exists only in ``Mode.EXACT`` was requested in
    ``Mode.FLOAT``; an unknown orbit identifier, mode, field or method name was
    given.
    """

    code = "not_supported"

    @classmethod
    def requires_mode(
        cls,
        *,
        required_mode: object,
        operation: str,
    ) -> NotSupportedError:
        rm = _enum_value_str(required_mode)
        msg = f"{operation} requires mode={rm}."
        hint = (
            "This computation uses rational arithmetic. Give the coefficients as int,"
            " Fraction or Decimal (a decimal number c can be converted with"
            " Fraction(str(c))) and do not pass mode=Mode.FLOAT."
        )
        return cls(msg, hint=hint, context={"operation": operation, "required_mode": rm})

    @classmethod
    def unknown_orbit_id(
        cls,
        orbit_id: object,
        *,
        operation: str,
        field: object | None = None,
        valid: Sequence[str] | None = None,
    ) -> NotSupportedError:
        msg = f"Unknown orbit identifier: {orbit_id!r}."
        ctx: dict[str, Any] = {"operation": operation}
        if field is not None:
            field_s = _enum_value_str(field)
            msg = f"Unknown orbit identifier over {field_s}: {orbit_id!r}."
        hint = "The identifiers are listed in ORBIT_IDS_REAL and ORBIT_IDS_COMPLEX."
        if valid is not None:
            hint = "Valid identifiers: " + ", ".join(valid) + "."
        return cls(msg, hint=hint, context=ctx)

    @classmethod
    def unknown_value(cls, name: str, value: object, *, allowed: str) -> NotSupportedError:
        """Error for an argument (``mode``, ``field``, ...) with an unknown value."""
        return cls(f"Unknown {name}: {value!r}.", hint=f"Use {allowed}.")


class MissingOptionalDependencyError(QuadplaneError, ImportError):
    """An optional dependency (SymPy) is needed but not installed."""

    code = "missing_dependency"

    @classmethod
    def sympy_required(cls, *, operation: str | None = None) -> MissingOptionalDependencyError:
        op = f" for {operation}" if operation else ""
        msg = f"SymPy is required{op}."
        hint = (
            "Install SymPy with `python -m pip install sympy`, or install quadplane with"
            " the extra `exact` as described in the README."
        )
        ctx: dict[str, Any] = {"dependency": "sympy"}
        if operation is not None:
            ctx["operation"] = operation
        return cls(msg, hint=hint, context=ctx)


class DiscriminantComputationError(QuadplaneError, RuntimeError):
    """The computation of critical values or of the discriminant failed."""

    code = "discriminant_failure"


class QuadplaneInternalError(QuadplaneError, RuntimeError):
    """An internal consistency check failed (please report it as a bug)."""

    code = "internal_error"


__all__ = [
    "DiscriminantComputationError",
    "ExactConversionError",
    "InvalidMapError",
    "MissingOptionalDependencyError",
    "NotSupportedError",
    "QuadplaneError",
    "QuadplaneInternalError",
]
