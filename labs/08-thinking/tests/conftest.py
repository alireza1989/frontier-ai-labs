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
