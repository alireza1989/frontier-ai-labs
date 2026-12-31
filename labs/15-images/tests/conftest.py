"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def flow():
    return load("flow")


@pytest.fixture(scope="session")
def dit():
    return load("dit")


@pytest.fixture(scope="session")
def metrics():
    return load("metrics")


@pytest.fixture(scope="session")
def distill():
    return load("distill")


@pytest.fixture(scope="session")
def data():
    return load("data")


@pytest.fixture(scope="session")
def shared():
    return load("shared")


@pytest.fixture(scope="session")
def t2i():
    return load("t2i")


@pytest.fixture(scope="session")
def synth():
    return load("synth")
