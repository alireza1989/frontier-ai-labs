"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = [
    "corpus", "chunk", "metrics", "retrieve", "shared", "answer",
    "tools", "agent", "grade", "compare",
    "step1", "step2", "step3", "step4", "step5", "step6", "step7", "step8",
]  # fmt: skip


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
