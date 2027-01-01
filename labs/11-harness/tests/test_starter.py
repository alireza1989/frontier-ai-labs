import importlib

import pytest

pytestmark = pytest.mark.cpu

MODULES = [
    "loop",
    "ingredients",
    "context",
    "tools",
    "skills",
    "meta",
    "metrics",
    "splits",
    "stats",
    "bench",
    "harbor_agent",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
    "step6",
    "step7",
    "step8",
    "step9",
    "serve",
    "fakeserver",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
