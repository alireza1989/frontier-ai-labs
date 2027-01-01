"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = ["kernels", "cuda_problem", "step1", "step2", "bandwidth"]
# Tier 1: these import torch (the lab's main environment has the CPU build) but no GPU library
# at the top, so they import on a laptop.
MODULES += ["roofline", "qwen3_layer", "profiling", "gpu", "nsys_target", "addnorm", "attention"]
MODULES += ["step5", "step6", "step7", "step8", "step9"]
# These import Triton at the top, which has no macOS wheels.
TRITON_MODULES = ["triton_puzzles", "addnorm_triton", "flash_triton"]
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


@pytest.mark.cpu
def test_starter_helion_module_imports():
    pytest.importorskip("helion", reason="Helion is in the Tier 1 environment only")
    importlib.import_module("starter.addnorm_helion")
