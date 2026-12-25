"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def kv_calc():
    return load("kv_calc")


@pytest.fixture(scope="session")
def capacity():
    return load("capacity")


@pytest.fixture(scope="session")
def attention():
    return load("attention")
