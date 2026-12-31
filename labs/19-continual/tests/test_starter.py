"""Every starter module must import (up to its first TODO), as the lab rules require."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "handbook", "retrieval", "suite", "train", "modelio", "shared",
    "step1", "step2", "step3", "step4", "step5",
    "torchio", "distill", "trainer", "skills", "tier1", "step6", "step7", "step8", "step9",
]  # fmt: skip


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
