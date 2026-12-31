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


@pytest.fixture(scope="session")
def tier1():
    return load("tier1")


@pytest.fixture(scope="session")
def serve():
    return load("serve")


@pytest.fixture(scope="session")
def client():
    return load("client")


@pytest.fixture(scope="session")
def loadtest():
    return load("loadtest")


@pytest.fixture(scope="session")
def longctx():
    return load("longctx")


@pytest.fixture(scope="session")
def steps():
    """Steps 4 to 7, as a dict: steps[4] is the step4 module."""
    return {n: load(f"step{n}") for n in (4, 5, 6, 7)}
