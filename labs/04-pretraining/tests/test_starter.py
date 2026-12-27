"""Every starter module must import (up to its first TODO), as CLAUDE.md requires."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

PURE = [
    "data",
    "classifier",
    "leaks",
    "twins",
    "hellaswag",
    "pipeline",
    "llm",
    "label",
    "step1",
    "step2",
    "step3",
]
NEEDS_MLX = ["gpt", "step4", "step5"]


@pytest.mark.parametrize("module", PURE)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")


@pytest.mark.parametrize("module", NEEDS_MLX)
def test_starter_module_that_needs_mlx_imports(module):
    pytest.importorskip("mlx.core")
    importlib.import_module(f"starter.{module}")
