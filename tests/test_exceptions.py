"""The exception classes."""

from __future__ import annotations

import json

import pytest

from quadplane import (
    DiscriminantComputationError,
    ExactConversionError,
    InvalidMapError,
    MissingOptionalDependencyError,
    Mode,
    NotSupportedError,
    QuadplaneError,
    QuadplaneInternalError,
)


def test_hierarchy() -> None:
    for cls in (
        InvalidMapError,
        ExactConversionError,
        NotSupportedError,
        MissingOptionalDependencyError,
        DiscriminantComputationError,
        QuadplaneInternalError,
    ):
        assert issubclass(cls, QuadplaneError)
    assert issubclass(InvalidMapError, ValueError)
    assert issubclass(ExactConversionError, ValueError)
    assert issubclass(NotSupportedError, ValueError)
    assert issubclass(MissingOptionalDependencyError, ImportError)
    assert issubclass(DiscriminantComputationError, RuntimeError)
    assert issubclass(QuadplaneInternalError, RuntimeError)


def test_message_hint_and_context() -> None:
    err = QuadplaneError("Something failed.", hint="Try this.", context={"b": 2, "a": "x" * 500})
    assert err.message == "Something failed."
    text = str(err)
    assert text.startswith("Something failed. (hint: Try this.; context: a=")
    assert text.index("a=") < text.index("b=2")  # keys in sorted order
    assert len(text) < 250  # long values are truncated
    assert err.as_dict() == {
        "code": "quadplane_error",
        "message": "Something failed.",
        "hint": "Try this.",
        "context": {"a": "x" * 500, "b": 2},
    }
    assert str(QuadplaneError("Plain.")) == "Plain."


@pytest.mark.parametrize(
    ("error", "code", "fragments"),
    [
        (
            MissingOptionalDependencyError.sympy_required(operation="discriminant"),
            "missing_dependency",
            ("SymPy is required for discriminant.", "pip install sympy", "extra `exact`"),
        ),
        (
            ExactConversionError.cannot_convert_to_QQ(operation="classify", max_denominator=8),
            "exact_conversion",
            ("without rounding", "max_denominator=8"),
        ),
        (
            NotSupportedError.requires_mode(required_mode=Mode.EXACT, operation="discriminant"),
            "not_supported",
            ("discriminant requires mode=exact.", "Fraction(str(c))"),
        ),
        (
            NotSupportedError.unknown_orbit_id("f99", operation="critical_values", field="R"),
            "not_supported",
            ("Unknown orbit identifier over R: 'f99'.",),
        ),
        (
            NotSupportedError.unknown_orbit_id("f99", operation="x", valid=("f1", "f2")),
            "not_supported",
            ("Unknown orbit identifier: 'f99'.", "Valid identifiers: f1, f2."),
        ),
        (
            NotSupportedError.unknown_value("mode", "fast", allowed="Mode.FLOAT or Mode.EXACT"),
            "not_supported",
            ("Unknown mode: 'fast'.", "Use Mode.FLOAT or Mode.EXACT."),
        ),
    ],
)
def test_standard_errors(error: QuadplaneError, code: str, fragments: tuple[str, ...]) -> None:
    assert error.code == code
    for fragment in fragments:
        assert fragment in str(error)
    json.dumps(error.as_dict(), sort_keys=True)
