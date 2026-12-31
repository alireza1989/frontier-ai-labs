import importlib

import pytest

pytestmark = pytest.mark.cpu
MODULES = [
    "loop",
    "ingredients",
    "hacktask",
    "runner",
    "monitor",
    "evals",
    "scripted",
    "step1",
    "step2",
    "step3",
    "step4",
    "em",
    "train_lora",
    "serve",
    "forgetting",
    "probe",
    "shared",
    "step5",
    "step6",
    "step7",
]


@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
