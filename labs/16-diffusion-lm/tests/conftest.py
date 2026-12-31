"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest
import torch

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


def fixture_for(module: str):
    @pytest.fixture(scope="session")
    def _fixture():
        return load(module)

    return _fixture


data = fixture_for("data")
diffusion = fixture_for("diffusion")
model_module = fixture_for("model")
sampling = fixture_for("sampling")
scoring = fixture_for("scoring")
train = fixture_for("train")
facts = fixture_for("facts")
step3 = fixture_for("step3")
# Tier 1's parts that run without a GPU
gsm8k = fixture_for("gsm8k")
decode = fixture_for("decode")
measure = fixture_for("measure")
serve = fixture_for("serve")
fastdllm = fixture_for("fastdllm")
step8 = fixture_for("step8")


@pytest.fixture(scope="session")
def tiny_config(model_module):
    return model_module.Config(layers=2, width=32, heads=2)


@pytest.fixture()
def tiny_model(model_module, tiny_config):
    torch.manual_seed(0)
    return model_module.Transformer(tiny_config).eval()


@pytest.fixture(scope="session")
def tokenizer(data, tmp_path_factory):
    """A tokenizer trained on a few sentences, with the real special tokens at ids 0 and 1."""
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    texts = ["the cat is the mentor of the dog. a tall girl mentors a small boy."] * 50
    data.train_tokenizer(iter(texts), path)
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))
