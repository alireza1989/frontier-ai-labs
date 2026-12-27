"""Every starter module must import (up to its first TODO), as CLAUDE.md requires."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "handbook", "retrieval", "suite", "train", "modelio", "shared",
    "step1", "step2", "step3", "step4", "step5",
]  # fmt: skip


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
