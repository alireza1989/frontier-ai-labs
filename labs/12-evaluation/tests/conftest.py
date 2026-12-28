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


datagen = fixture_for("datagen")
refs = fixture_for("refs")
taskgen = fixture_for("taskgen")


@pytest.fixture(scope="session")
def tasks(taskgen):
    return taskgen.build_tasks()
