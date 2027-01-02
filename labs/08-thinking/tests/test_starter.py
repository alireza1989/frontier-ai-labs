"""Every starter module must import (up to its first TODO)."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "verifier",
    "loops",
    "data",
    "cases",
    "shared",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
    # Tier 1 (harbor_agent imports harbor, which only the tier1-bench environment has)
    "tier1_config",
    "tasks",
    "metrics",
    "tiny",
    "train",
    "traces",
    "evaluate",
    "serve",
    "harbor_math",
    "think_token",
    "step7",
    "step8",
    "step9",
    "step10",
    "step11",
    "step12",
    # Tier 2
    "tier2",
    "tier2_compare",
    "prm",
    "step13",
    "step14",
    "step15",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
