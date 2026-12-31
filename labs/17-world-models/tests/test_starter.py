"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = [
    "camera",
    "carracing",
    "devices",
    "dreamer",
    "dreamer_train",
    "fidelity",
    "flow",
    "gridmodel",
    "gridworld",
    "llm",
    "memory",
    "mg",
    "pictures",
    "ppo",
    "sqlcommon",
    "sqlsim",
    "sqlworld",
    "worldmodel",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
    "step6",
    "step7",
    "step8",
]


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
