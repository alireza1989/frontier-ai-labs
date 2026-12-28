"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os
from pathlib import Path

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def dbs(tmp_path_factory):
    tasks = load("tasks")
    return tasks.build_dbs(tmp_path_factory.mktemp("dbs"))


@pytest.fixture(scope="session")
def reward_mod():
    return load("reward")


@pytest.fixture(scope="session")
def tasks_mod():
    return load("tasks")


@pytest.fixture(scope="session")
def all_tasks(tasks_mod, dbs):
    return tasks_mod.make_tasks(dbs)


LAB = Path(__file__).resolve().parents[1]
