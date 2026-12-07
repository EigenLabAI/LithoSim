"""Shared fixtures: one coupled run of two wafers, reused by the library tests."""

import pytest

from lithosim import config as cf
from lithosim.scanner import Scanner

FAST = {"lot": {"wafers": 2}}


@pytest.fixture(scope="session")
def lot():
    sc = Scanner()
    return sc, sc.run(cf.merged(FAST))
