"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = [
    "memory",
    "playbook_figures",
    "gpt",
    "muon",
    "data",
    "train",
    "byte_baselines",
    "picotron_launch",
    "step1",
    "step2",
    "step3",
    "llama",
    "parallel",
    "tokens",
    "trainer",
    "runs",
    "flops",
    "traces",
    "nccl_bench",
    "step4",
    "step5",
    "step6",
    "step7",
]


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
