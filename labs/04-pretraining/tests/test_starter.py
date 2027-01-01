"""Every starter module must import (up to its first TODO), as the repo's conventions require."""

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
    "scaling",
    "corpus",
    "rewrite",
]
NEEDS_MLX = ["gpt", "step4", "step5"]
NEEDS_TORCH = ["torch_gpt", "trainer", "step6", "step7", "step8", "plan"]


@pytest.mark.parametrize("module", PURE)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")


@pytest.mark.parametrize("module", NEEDS_MLX)
def test_starter_module_that_needs_mlx_imports(module):
    pytest.importorskip("mlx.core")
    importlib.import_module(f"starter.{module}")


@pytest.mark.parametrize("module", NEEDS_TORCH)
def test_starter_module_that_needs_torch_imports(module):
    pytest.importorskip("torch")
    importlib.import_module(f"starter.{module}")
