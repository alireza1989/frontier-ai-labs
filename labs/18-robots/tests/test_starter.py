"""Every starter module must import (up to its first TODO), as the lab rules require."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "stats",
    "rollout",
    "policies",
    "train",
    "shared",
    "step1",
    "step2",
    "step3",
    "step4",
    "vla",
    "step5",
    "step6",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
