"""Step 10's parts: Qwen3-30B-A3B's routers, recording them, and the text they read.

Qwen3-30B-A3B has 48 decoder blocks, each with a mixture-of-experts layer of 128 experts of
which every token uses 8. In transformers 5.27.1 each such layer's router is
`model.layers[i].mlp.gate`, a `Qwen3MoeTopKRouter`, whose forward returns
`(router_logits, routing_weights, selected_experts)`: the 128 logits of every token, the
weights of its top 8 and their ids (modeling_qwen3_moe.py at
https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py).
A forward hook on it therefore sees the logits, the chosen experts and, as its input, the
hidden state the router reads (the block's residual stream after attention, normalised).

The text is lab 03's: the same four domains (Python from MBPP, English and German news from
WMT14, maths from MATH), cut the same way into windows of equal length
(labs/03-moe/solution/corpus.py), so that both labs route the same kind of text. Lab 03's
numbers for OLMoE-1B-7B come from labs/03-moe/results/step3_specialization.json.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen3-30B-A3B"
# The commit of Qwen/Qwen3-30B-A3B on the Hub that step 10 pins (61.1 GB of bf16 weights).
MODEL_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"

LAB03 = Path(__file__).resolve().parents[2] / "03-moe"
LAB03_STEP3 = LAB03 / "results" / "step3_specialization.json"


def lab03(module: str):
    """A module of lab 03's solution (corpus or analysis), loaded from its file, so both labs
    cut and compare the text the same way."""
    path = LAB03 / "solution" / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"lab03_{module}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def routers(model) -> list[torch.nn.Module]:
    """Every mixture-of-experts router, in layer order (Qwen3MoeForCausalLM or its .model)."""
    base = model.model if hasattr(model, "lm_head") else model
    found = [block.mlp.gate for block in base.layers if hasattr(block.mlp, "gate")]
    if not found:
        raise ValueError("no mixture-of-experts routers (mlp.gate) found")
    return found


@contextmanager
def record_routers(model, input_layers: tuple[int, ...] = ()):
    """While active, keep every router's logits and chosen experts, and the router's input
    at `input_layers`, for every token of every forward pass.

    Yields a dict with "logits" and "experts", lists (one entry per layer) of lists (one entry
    per forward pass) of CPU tensors: logits as float16 (tokens, n_experts), experts as int16
    (tokens, k); and "inputs", a dict layer -> list of float16 (tokens, d_model). Tokens are in
    the order the router sees them: the batch flattened row by row.
    """
    gates = routers(model)
    log = {
        "logits": [[] for _ in gates],
        "experts": [[] for _ in gates],
        "inputs": {la: [] for la in input_layers},
    }
    handles = []
    for layer, gate in enumerate(gates):

        def hook(module, args, output, layer=layer):
            # BEGIN SOLUTION
            logits, _, chosen = output
            log["logits"][layer].append(logits.detach().to("cpu", torch.float16))
            log["experts"][layer].append(chosen.detach().to("cpu", torch.int16))
            if layer in log["inputs"]:
                x = args[0].reshape(-1, args[0].shape[-1])
                log["inputs"][layer].append(x.detach().to("cpu", torch.float16))
            # END SOLUTION

        handles.append(gate.register_forward_hook(hook))
    try:
        yield log
    finally:
        for h in handles:
            h.remove()


def stack_log(log: dict) -> dict:
    """The recorded passes joined: logits (tokens, layers, n_experts) float16, experts
    (tokens, layers, k) int16, inputs {layer: (tokens, d_model) float16}."""
    return {
        "logits": torch.stack([torch.cat(per) for per in log["logits"]], dim=1),
        "experts": torch.stack([torch.cat(per) for per in log["experts"]], dim=1),
        "inputs": {la: torch.cat(v) for la, v in log["inputs"].items()},
    }


def expert_mask(experts: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Which experts each token chose, as 0/1 features: (..., k) ids -> (..., n_experts)
    float16, with a 1 for each of the k chosen experts and 0 elsewhere."""
    # BEGIN SOLUTION
    mask = torch.zeros(*experts.shape[:-1], n_experts, dtype=torch.float16)
    return mask.scatter_(-1, experts.long(), 1.0)
    # END SOLUTION


def topk_check(logits: torch.Tensor, experts: torch.Tensor) -> dict:
    """Whether the recorded experts are a top-k set of the recorded logits, per (token, layer).

    The router takes the top k of softmax(logits), which has the same order as the logits. In
    bf16 two logits often tie exactly at the k-th place, and then either expert is a correct
    choice, so the test is that no unchosen expert has a strictly larger logit than a chosen
    one. Returns the share of (token, layer) pairs that pass it ("consistent", which should be
    1), the share where torch.topk picks exactly the same set ("same_set") and the share with a
    tie at the k-th place ("tie_at_k").
    """
    lg, ch = logits.float(), experts.long()
    k = ch.shape[-1]
    chosen_min = lg.gather(-1, ch).min(-1).values
    taken = torch.zeros_like(lg, dtype=torch.bool).scatter_(-1, ch, True)
    other_max = lg.masked_fill(taken, float("-inf")).max(-1).values
    top = lg.topk(k, dim=-1).indices.sort(-1).values
    return {
        "consistent": float((chosen_min >= other_max).float().mean()),
        "same_set": float((top == ch.sort(-1).values).all(-1).float().mean()),
        "tie_at_k": float((chosen_min == other_max).float().mean()),
    }


class NgramBaseline:
    """Guess a token's domain from its id alone (n=1), or from it and the token before it
    (n=2, falling back to n=1 for a pair never seen in training): the domain in which it
    occurred most often in the training windows, with add-one smoothing.

    This is what the token itself says about the domain with no model at all. A probe on the
    routers that beats it shows only that the routers use the context around the token; a
    baseline with no model that reads that context (say, a bag of the window's earlier tokens)
    might do as well.
    """

    def __init__(self, n: int, n_classes: int):
        assert n in (1, 2)
        self.n, self.k = n, n_classes
        self.uni: dict[int, np.ndarray] = {}
        self.bi: dict[tuple[int, int], np.ndarray] = {}
        self.prior = np.zeros(n_classes)

    def fit(self, windows: np.ndarray, labels: np.ndarray) -> NgramBaseline:
        """windows: (n_windows, length) token ids; labels: (n_windows,) domain of each."""
        # BEGIN SOLUTION
        for ids, y in zip(windows, labels, strict=True):
            self.prior[y] += len(ids)
            for i, t in enumerate(ids):
                self.uni.setdefault(int(t), np.zeros(self.k))[y] += 1
                if i > 0:
                    self.bi.setdefault((int(ids[i - 1]), int(t)), np.zeros(self.k))[y] += 1
        return self
        # END SOLUTION

    def counts(self, windows: np.ndarray) -> np.ndarray:
        """(tokens, n_classes): the training counts used for each token of the windows,
        flattened row by row (unigram counts where no bigram was seen; zeros if neither)."""
        out = np.zeros((windows.size, self.k))
        pos = 0
        for ids in windows:
            for i, t in enumerate(ids):
                c = None
                if self.n == 2 and i > 0:
                    c = self.bi.get((int(ids[i - 1]), int(t)))
                if c is None:
                    c = self.uni.get(int(t))
                if c is not None:
                    out[pos] = c
                pos += 1
        return out

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """The most likely domain of each token; ties (including unseen tokens) go to the
        domain with the most training tokens, then the lower id."""
        smoothed = self.counts(windows) + 1
        score = np.log(smoothed / smoothed.sum(1, keepdims=True))
        return (score + 1e-9 * self.prior / self.prior.sum()).argmax(1)


def token_domain_share(base: NgramBaseline, windows: np.ndarray) -> np.ndarray:
    """For each token of the windows (flattened), the largest share of its training
    occurrences that came from one domain, or 1.0 for a token never seen in training. A token
    below 0.5 is "ambiguous": no domain holds most of it."""
    c = _unigram_view(base).counts(windows)
    total = c.sum(1)
    return np.where(total > 0, c.max(1) / np.maximum(total, 1), 1.0)


def _unigram_view(base: NgramBaseline) -> NgramBaseline:
    view = NgramBaseline(1, base.k)
    view.uni, view.prior = base.uni, base.prior
    return view
