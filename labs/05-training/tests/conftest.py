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


@pytest.fixture(scope="session")
def llama():
    return load("llama")


@pytest.fixture(scope="session")
def parallel():
    return load("parallel")


@pytest.fixture(scope="session")
def tokens():
    return load("tokens")


@pytest.fixture(scope="session")
def trainer():
    return load("trainer")


@pytest.fixture(scope="session")
def runs():
    return load("runs")


@pytest.fixture(scope="session")
def flops():
    return load("flops")


@pytest.fixture(scope="session")
def traces():
    return load("traces")


@pytest.fixture(scope="session")
def step4():
    return load("step4")


@pytest.fixture(scope="session")
def step5():
    return load("step5")


@pytest.fixture(scope="session")
def step6():
    return load("step6")


@pytest.fixture(scope="session")
def step7():
    return load("step7")
