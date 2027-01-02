"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = [
    "kv_calc",
    "capacity",
    "attention",
    "hub",
    "step1",
    "step2",
    "step3",
    "tier1",
    "serve",
    "client",
    "loadtest",
    "longctx",
    "step4",
    "step5",
    "step6",
    "step7",
    "nolima_names",
    "tier2",
    "lm",
    "fineweb",
    "train",
    "recall",
    "stretch",
]


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
