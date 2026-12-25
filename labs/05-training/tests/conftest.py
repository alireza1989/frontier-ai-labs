"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def memory():
    return load("memory")


@pytest.fixture(scope="session")
def playbook_figures():
    return load("playbook_figures")


@pytest.fixture(scope="session")
def muon():
    return load("muon")


@pytest.fixture(scope="session")
def gpt():
    return load("gpt")


@pytest.fixture(scope="session")
def train():
    return load("train")


@pytest.fixture(scope="session")
def data():
    return load("data")


@pytest.fixture(scope="session")
def step3():
    return load("step3")


@pytest.fixture(scope="session")
def picotron_launch():
    return load("picotron_launch")


@pytest.fixture(scope="session")
def step2():
    return load("step2")


@pytest.fixture(scope="session")
def byte_baselines():
    return load("byte_baselines")
