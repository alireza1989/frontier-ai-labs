"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"

# Triton's interpreter mode has to be on before triton is imported anywhere.
os.environ.setdefault("TRITON_INTERPRET", "1")


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def kernels():
    return load("kernels")


@pytest.fixture(scope="session")
def cuda_problem():
    return load("cuda_problem")


@pytest.fixture(scope="session")
def roofline():
    return load("roofline")


@pytest.fixture(scope="session")
def profiling():
    return load("profiling")
