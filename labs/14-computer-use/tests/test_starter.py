import importlib

import pytest

pytestmark = pytest.mark.cpu
MODULES = [
    "site",
    "tasks",
    "browser",
    "agents",
    "scripted",
    "measure",
    "attacks",
    "defences",
    "harbor_tasks",
    "docs",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
    "step6",
    "step7",
    "step8",
    "step9",
    "tier1",
    "serve",
    "screens",
    "owl",
    "open_agent",
    "osworld_server",
    "step10",
    "step11",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
