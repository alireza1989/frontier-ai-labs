"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def grpo():
    return load("grpo")


@pytest.fixture(scope="session")
def dpo():
    return load("dpo")


@pytest.fixture(scope="session")
def lm():
    return load("lm")


@pytest.fixture(scope="session")
def sft_data():
    return load("sft_data")


@pytest.fixture(scope="session")
def instructions():
    return load("instructions")


@pytest.fixture(scope="session")
def step1():
    return load("step1")
