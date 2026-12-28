"""Every starter module must import (up to its first TODO)."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "verifier",
    "loops",
    "data",
    "cases",
    "shared",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
