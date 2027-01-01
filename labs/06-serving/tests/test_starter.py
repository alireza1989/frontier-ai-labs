"""Every starter module must import (up to its first TODO), as the repo's conventions require."""

import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "roofline",
    "kvblocks",
    "workloads",
    "simulator",
    "costmodel",
    "agent_chat",
    "serving",
    "shared",
    "mac_decode",
    "step1",
    "step2",
    "step3",
    "step4",
    "tier1",
    "engines",
    "loadgen",
    "analysis",
    "step5",
    "step6",
    "step7",
    "step8",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
