"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def ppo():
    return load("ppo")


@pytest.fixture(scope="session")
def worldmodel():
    return load("worldmodel")


@pytest.fixture(scope="session")
def carracing():
    return load("carracing")


@pytest.fixture(scope="session")
def gridmodel():
    return load("gridmodel")


@pytest.fixture(scope="session")
def gridworld():
    return load("gridworld")


@pytest.fixture(scope="session")
def sqlworld():
    return load("sqlworld")


@pytest.fixture(scope="session")
def sqlsim():
    return load("sqlsim")


@pytest.fixture(scope="session")
def fidelity():
    return load("fidelity")


@pytest.fixture(scope="session")
def llm():
    return load("llm")


# Tier 1 (steps 5 to 8): the parts that need no GPU, no model and no network.
@pytest.fixture(scope="session")
def camera():
    return load("camera")


@pytest.fixture(scope="session")
def flow():
    return load("flow")


@pytest.fixture(scope="session")
def memory():
    return load("memory")


@pytest.fixture(scope="session")
def dreamer():
    return load("dreamer")


@pytest.fixture(scope="session")
def mg():
    return load("mg")


@pytest.fixture(scope="session")
def pictures():
    return load("pictures")
