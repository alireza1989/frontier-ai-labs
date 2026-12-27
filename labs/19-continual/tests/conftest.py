"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


def fixture_for(module: str):
    @pytest.fixture(scope="session")
    def _fixture():
        return load(module)

    return _fixture


handbook = fixture_for("handbook")
retrieval = fixture_for("retrieval")
suite = fixture_for("suite")
train = fixture_for("train")
modelio = fixture_for("modelio")


class FakeTokenizer:
    """Just enough of a tokenizer to render chat prompts: no network, no model."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + (
            "<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else ""
        )


@pytest.fixture(scope="session")
def tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="session")
def data(handbook):
    facts = handbook.build(0)
    train_qa, test_qa, test_ids = handbook.split(facts, 0)
    return {"facts": facts, "train_qa": train_qa, "test_qa": test_qa, "test_ids": test_ids}
