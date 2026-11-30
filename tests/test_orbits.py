"""The catalog of orbits, compared with the list of Farnik and Jelonek (2017)."""

from __future__ import annotations

import pytest

from quadplane import (
    ORBIT_IDS_COMPLEX,
    ORBIT_IDS_REAL,
    Field,
    NotSupportedError,
    OrbitInfo,
    orbit_info,
    orbit_representative,
)
from quadplane.orbits import ORBIT_INFO_COMPLEX, ORBIT_INFO_REAL, ORBIT_REPRESENTATIVES

# Normal forms as printed in the paper (Section 1; the second real forms of
# f1, f4, f7, f13 carry the suffix _0 here).
NORMAL_FORMS = {
    "f1": "(x^2 + y, y^2 + x)",
    "f1_0": "(x^2 - y^2 + x, 2*x*y - y)",
    "f2": "(x^2 + y, x*y)",
    "f3": "(x^2 + y, y^2)",
    "f4": "(x^2, y^2)",
    "f4_0": "(x^2 - y^2, x*y)",
    "f5": "(x^2 - x, x*y)",
    "f6": "(x^2, x*y)",
    "f7": "(x*y, x + y)",
    "f7_0": "(x^2 + y^2, x)",
    "f8": "(x, x*y)",
    "f9": "(x^2, y)",
    "f10": "(x^2 + y, x)",
    "f11": "(x^2, x)",
    "f12": "(x, y)",
    "f13": "(x*y, 0)",
    "f13_0": "(x^2 + y^2, 0)",
    "f14": "(x^2 + y, 0)",
    "f15": "(x^2, 0)",
    "f16": "(x, 0)",
    "f17": "(0, 0)",
}

# (dimension of the orbit, generic number of preimages over C or None, proper?)
PROPERTIES = {
    "f1": (12, 4, True),
    "f2": (11, 3, True),
    "f3": (11, 4, True),
    "f4": (10, 4, True),
    "f5": (10, 2, False),
    "f6": (9, 2, False),
    "f7": (10, 2, True),
    "f8": (9, 1, False),
    "f9": (9, 2, True),
    "f10": (8, 1, True),
    "f11": (7, None, None),
    "f12": (6, 1, True),
    "f13": (8, None, None),
    "f14": (7, None, None),
    "f15": (6, None, None),
    "f16": (5, None, None),
    "f17": (2, None, None),
}


def test_identifiers() -> None:
    assert tuple(f"f{i}" for i in range(1, 18)) == ORBIT_IDS_COMPLEX
    assert len(ORBIT_IDS_REAL) == 21
    assert set(ORBIT_IDS_REAL) - set(ORBIT_IDS_COMPLEX) == {"f1_0", "f4_0", "f7_0", "f13_0"}
    assert set(ORBIT_REPRESENTATIVES) == set(ORBIT_IDS_REAL)
    assert set(ORBIT_INFO_REAL) == set(ORBIT_IDS_REAL)
    assert set(ORBIT_INFO_COMPLEX) == set(ORBIT_IDS_COMPLEX)


def test_normal_forms(orbit_id: str) -> None:
    f = orbit_representative(orbit_id)
    assert str(f) == NORMAL_FORMS[orbit_id]
    assert all(isinstance(c, int) for c in f.g.as_tuple() + f.h.as_tuple())
    assert orbit_representative(f"  {orbit_id.upper()} ") is f


def test_properties_over_the_complex_numbers() -> None:
    for oid in ORBIT_IDS_COMPLEX:
        info = orbit_info(oid, field=Field.COMPLEX)
        dimension, mu, proper = PROPERTIES[oid]
        assert isinstance(info, OrbitInfo)
        assert (info.orbit_id, info.complex_orbit_id, info.field) == (oid, oid, Field.COMPLEX)
        assert (info.dimension, info.mu, info.proper) == (dimension, mu, proper)
        assert info.generically_finite is (mu is not None)
        assert info.is_automorphism is (oid in {"f10", "f12"})
        assert info.critical_set and info.discriminant


def test_properties_over_the_reals(orbit_id: str) -> None:
    info = orbit_info(orbit_id, field=Field.REAL)
    base = orbit_id[:-2] if orbit_id.endswith("_0") else orbit_id
    dimension, mu, proper = PROPERTIES[base]
    assert (info.orbit_id, info.complex_orbit_id, info.field) == (orbit_id, base, Field.REAL)
    assert (info.dimension, info.mu, info.proper) == (dimension, mu, proper)


def test_unknown_identifiers() -> None:
    for bad in ("f18", "f0", "", "f1_1", 1, None, ("f1",)):
        with pytest.raises(NotSupportedError, match="Unknown orbit identifier"):
            orbit_representative(bad)  # type: ignore[arg-type]
        with pytest.raises(NotSupportedError):
            orbit_info(bad, field=Field.REAL)  # type: ignore[arg-type]
    # The identifiers with suffix _0 exist only over R.
    with pytest.raises(NotSupportedError) as info:
        orbit_info("f1_0", field=Field.COMPLEX)
    assert info.value.message == "Unknown orbit identifier over C: 'f1_0'."
    assert info.value.hint is not None and "f13, f14" in info.value.hint
    assert isinstance(info.value, ValueError)


def test_identifiers_are_normalised_and_the_field_defaults_to_the_reals() -> None:
    assert orbit_representative(" F7_0 ") == orbit_representative("f7_0")
    assert orbit_info("F4").orbit_id == "f4"
    assert orbit_info("f7").field is Field.REAL
    assert orbit_info("f7", field="C").field is Field.COMPLEX
    assert orbit_info("f7_0", field="r").complex_orbit_id == "f7"


def test_tables_are_read_only() -> None:
    with pytest.raises(TypeError):
        ORBIT_REPRESENTATIVES["f1"] = orbit_representative("f2")  # type: ignore[index]
    with pytest.raises(AttributeError):
        orbit_info("f1", field=Field.REAL).dimension = 3  # type: ignore[misc]
