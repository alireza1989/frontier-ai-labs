"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = [
    "moe",
    "model",
    "data",
    "corpus",
    "routing",
    "analysis",
    "serving",
    "profiling",
    "offload",
    "probe",
    *(f"step{i}" for i in range(1, 8)),
]


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
