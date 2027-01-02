"""Every starter module must import (up to its first TODO), as the repo's conventions require."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "data",
    "model",
    "diffusion",
    "sampling",
    "scoring",
    "train",
    "facts",
    "shared",
    "step1",
    "step2",
    "step3",
    "step4",
    "gsm8k",
    "decode",
    "measure",
    "fastdllm",
    "serve",
    "bench",
    "smoke",
    "step5",
    "step6",
    "step7",
    "step8",
    "d1",
    "d1_train",
    "step10",
    "blockdiff",
    "step11",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
