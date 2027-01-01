import importlib

import pytest

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "module",
    [
        "loop",
        "ingredients",
        "ablation",
        "research",
        "bench",
        "harbor_agent",
        "stats",
        "step1",
        "step2",
        "step3",
        "step4",
        "step5",
        "serve",
        "fakeserver",
        "overnight",
        "failures",
        "ratchet",
        "step6",
        "step7",
        "step8",
        "step9",
    ],
)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
