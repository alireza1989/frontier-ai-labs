"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = ["kernels", "cuda_problem", "step1", "step2", "bandwidth"]
# These import Triton at the top, which has no macOS wheels.
TRITON_MODULES = ["triton_puzzles"]
# mlx is imported at the top of these; it exists only on Apple silicon Macs.
MLX_MODULES = ["metal_kernels", "step3", "step4"]


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")


@pytest.mark.cpu
@pytest.mark.parametrize("module", TRITON_MODULES)
def test_starter_triton_module_imports(module):
    pytest.importorskip("triton", reason="Triton has no macOS wheels")
    importlib.import_module(f"starter.{module}")


@pytest.mark.mac
@pytest.mark.parametrize("module", MLX_MODULES)
def test_starter_mlx_module_imports(module):
    pytest.importorskip("mlx.core")
    importlib.import_module(f"starter.{module}")
