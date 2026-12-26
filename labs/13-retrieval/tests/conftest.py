"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def chunk():
    return load("chunk")


@pytest.fixture(scope="session")
def metrics():
    return load("metrics")


@pytest.fixture(scope="session")
def answer():
    return load("answer")
