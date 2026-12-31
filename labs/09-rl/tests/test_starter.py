import importlib

import pytest

pytestmark = pytest.mark.cpu
MODULES = [
    "db",
    "tasks",
    "reward",
    "redteam",
    "session",
    "calibrate",
    "harbor_tasks",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
    "rlconfig",
    "tiny",
    "rollout",
    "backends",
    "grpo",
    "sigmoid",
    "curves",
    "loop",
    "evaluate",
    "step6",
    "step7",
    "step8",
    "step9",
    "step10",
    "step11",
    "step11_harbor",
    "tier1_extras",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
