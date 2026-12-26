"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def lens():
    return load("lens")


@pytest.fixture(scope="session")
def probe():
    return load("probe")


@pytest.fixture(scope="session")
def steer():
    return load("steer")


@pytest.fixture(scope="session")
def injections():
    return load("injections")
