"""Fixtures shared by the test modules."""

from __future__ import annotations

import pytest

from quadplane import ORBIT_IDS_REAL, QuadraticMap, orbit_representative


@pytest.fixture(params=ORBIT_IDS_REAL)
def orbit_id(request: pytest.FixtureRequest) -> str:
    """Each of the 21 real orbit identifiers in turn."""
    return str(request.param)


@pytest.fixture
def normal_form(orbit_id: str) -> QuadraticMap[int]:
    """Normal form of the orbit ``orbit_id``."""
    return orbit_representative(orbit_id)
