"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def moe():
    return load("moe")


@pytest.fixture(scope="session")
def model():
    return load("model")


@pytest.fixture(scope="session")
def data():
    return load("data")


@pytest.fixture(scope="session")
def routing():
    return load("routing")


@pytest.fixture(scope="session")
def corpus():
    return load("corpus")


@pytest.fixture(scope="session")
def analysis():
    return load("analysis")


@pytest.fixture(scope="session")
def serving():
    return load("serving")


@pytest.fixture(scope="session")
def profiling():
    return load("profiling")


@pytest.fixture(scope="session")
def offload():
    return load("offload")


@pytest.fixture(scope="session")
def probe():
    return load("probe")


@pytest.fixture(scope="session")
def parallel():
    return load("parallel")
