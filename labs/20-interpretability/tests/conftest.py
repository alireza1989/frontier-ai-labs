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


@pytest.fixture(scope="session")
def gemma():
    return load("gemma")


@pytest.fixture(scope="session")
def sae():
    return load("sae")


@pytest.fixture(scope="session")
def insecure_code():
    return load("insecure_code")


@pytest.fixture(scope="session")
def model_diff():
    return load("model_diff")


@pytest.fixture(scope="session")
def nla():
    return load("nla")


@pytest.fixture(scope="session")
def transcripts():
    return load("transcripts")
