"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


def fixture_for(module: str):
    @pytest.fixture(scope="session")
    def _fixture():
        return load(module)

    return _fixture


verifier = fixture_for("verifier")
loops = fixture_for("loops")
data = fixture_for("data")
cases = fixture_for("cases")
modelio = fixture_for("modelio")
step6 = fixture_for("step6")

# Tier 1
tasks = fixture_for("tasks")
metrics = fixture_for("metrics")
tier1_config = fixture_for("tier1_config")
tiny = fixture_for("tiny")
train = fixture_for("train")
traces = fixture_for("traces")
evaluate = fixture_for("evaluate")
harbor_math = fixture_for("harbor_math")
step7 = fixture_for("step7")
step12 = fixture_for("step12")

# Tier 2
tier2 = fixture_for("tier2")
shared = fixture_for("shared")
prm = fixture_for("prm")
step13 = fixture_for("step13")
step14 = fixture_for("step14")
step15 = fixture_for("step15")
