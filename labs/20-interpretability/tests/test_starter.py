"""The starter must import, so a reader can run it up to the first TODO."""

import importlib

import pytest

MODULES = [
    "lens",
    "probe",
    "steer",
    "injections",
    "judge",
    "shared",
    "questions",
    "step2",
    "step3",
    "step4",
    "step5",
    "gemma",
    "sae",
    "insecure_code",
    "model_diff",
    "nla",
    "transcripts",
    "step6",
    "step7",
    "step8",
    "step9",
    "linear",
    "experts",
    "own_sae",
    "step10",
    "step11",
]


@pytest.mark.cpu
@pytest.mark.parametrize("module", MODULES)
def test_starter_module_imports(module):
    importlib.import_module(f"starter.{module}")
