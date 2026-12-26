"""Steering: the vector, the hook, and the scoring helpers."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
    )  # fmt: skip
    return Qwen3ForCausalLM(cfg).eval()


class Enc(dict):
    """What a tokenizer returns: ids by key and by attribute, and .to()."""

    def __init__(self, ids):
        super().__init__(input_ids=torch.tensor([ids]))
        self.input_ids = ids

    def to(self, device):
        return self


class CharTokenizer:
    """One token per character, ids 1 to 49."""

    def __call__(self, text, return_tensors=None):
        ids = [ord(c) % 49 + 1 for c in text]
        return Enc(ids) if return_tensors else type("E", (), {"input_ids": ids})()


def test_steering_vector_is_the_difference_of_means(steer):
    verbose = torch.tensor([[2.0, 0.0], [4.0, 2.0]])
    terse = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    assert torch.equal(steer.steering_vector(verbose, terse), torch.tensor([2.0, 0.0]))


def block_input(model, ids, layer, steer_with=None):
    """What block `layer` (0-based) receives, captured just before it runs."""
    seen = {}

    def grab(module, args, kwargs):
        seen["x"] = (args[0] if args else kwargs["hidden_states"]).detach().clone()

    handle = model.model.layers[layer].register_forward_pre_hook(grab, with_kwargs=True)
    try:
        if steer_with:
            with steer_with:
                model(ids)
        else:
            model(ids)
    finally:
        handle.remove()
    return seen["x"]


def test_the_hook_adds_alpha_times_the_vector_to_that_layers_output(steer, tiny):
    """Block 1 (hidden-state layer 1) is steered, so block 2 receives its output plus the
    shift. (transformers records hidden states before a forward hook runs, so the
    recorded hidden states don't show the shift; the next block's input does.)"""
    ids = torch.randint(0, 50, (2, 7))
    v = torch.randn(32)
    plain = block_input(tiny, ids, 1)
    moved = block_input(tiny, ids, 1, steer.steered(tiny, layer=1, vector=v, alpha=-1.5))
    assert torch.allclose(moved - plain, -1.5 * v.expand(2, 7, 32), atol=1e-5)
    # Block 0's input is untouched by a hook on block 0's output.
    assert torch.equal(
        block_input(tiny, ids, 0),
        block_input(tiny, ids, 0, steer.steered(tiny, layer=1, vector=v, alpha=-1.5)),
    )


def test_the_hook_is_removed_on_exit_and_weights_are_untouched(steer, tiny):
    ids = torch.randint(0, 50, (1, 5))
    before = tiny(ids).logits
    weights = [p.clone() for p in tiny.parameters()]
    with steer.steered(tiny, 2, torch.randn(32), 3.0):
        pass
    assert torch.equal(tiny(ids).logits, before)
    assert all(torch.equal(a, b) for a, b in zip(weights, tiny.parameters(), strict=True))
    with pytest.raises(RuntimeError), steer.steered(tiny, 2, torch.randn(32), 3.0):
        raise RuntimeError
    assert torch.equal(tiny(ids).logits, before)


def test_alpha_zero_changes_nothing(steer, tiny):
    ids = torch.randint(0, 50, (1, 5))
    before = tiny(ids).logits
    with steer.steered(tiny, 1, torch.randn(32), 0.0):
        assert torch.equal(tiny(ids).logits, before)


def test_answer_activations_average_only_the_answer_tokens(steer, tiny):
    tok = CharTokenizer()
    prompt, answer = "ask:", "reply"
    got = steer.answer_activations(tok, tiny, [prompt], [answer], layer=2)
    ids = torch.tensor([tok(prompt + answer).input_ids])
    states = tiny(ids, output_hidden_states=True).hidden_states[2][0]
    assert got.shape == (1, 32)
    assert torch.allclose(got[0], states[len(prompt) :].mean(0), atol=1e-5)


@pytest.mark.parametrize(
    "text, gold, expected",
    [
        ("17 times 23 is 391.", "391", True),
        ("The answer is 1391.", "391", False),
        ("It is Canberra, not Sydney.", "canberra", True),
        ("Six sides.", "6|six", True),
        ("About 36 of them.", "6|six", False),
        ("CO2 is taken in.", "carbon dioxide|co2", True),
        ("I do not know.", "391", False),
    ],
)
def test_contains_answer(steer, text, gold, expected):
    assert steer.contains_answer(text, gold) is expected


def test_repeated_share(steer):
    assert steer.repeated_share("a b c d a b c d") == pytest.approx(0.2)
    assert steer.repeated_share("one two three four five six") == 0.0
    assert steer.repeated_share("short") == 0.0


def test_mean_nll_is_the_cross_entropy_of_the_answer_tokens(steer, tiny):
    tok = CharTokenizer()
    prompt, answer = "q:", "abc"
    ids = torch.tensor([tok(prompt + answer).input_ids])
    logits = tiny(ids).logits[0, len(prompt) - 1 : -1]
    want = torch.nn.functional.cross_entropy(logits, ids[0, len(prompt) :])
    assert steer.mean_nll(tok, tiny, [prompt], [answer]) == pytest.approx(float(want), abs=1e-4)
