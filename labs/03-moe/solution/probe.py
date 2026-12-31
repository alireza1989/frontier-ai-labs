"""Step 7: record OLMoE's routing with PyTorch forward hooks, and train linear probes that
predict layer N+1's experts from layer N's hidden state.

The model is OLMoE-1B-7B-0924, as in steps 2 and 3, but in PyTorch through transformers
rather than MLX, and in bfloat16 rather than 4-bit. Step 2's logs kept only the experts, not
the hidden states a probe needs, so step 7 records both again.

In transformers 5.27.1 (src/transformers/models/olmoe/modeling_olmoe.py), every layer's MoE
block has a router at `mlp.gate`, an `OlmoeTopKRouter`. Its forward takes the hidden states
after the layer's post-attention norm, shaped (tokens, hidden), and returns the router
logits, the weights of the chosen experts and their indices: a softmax over the 64 logits,
then torch.topk with k = 8, ordered from the highest probability down. The MoE block passes
those indices straight to its experts, so they are the experts the model runs. A forward
hook on `mlp.gate` sees both its input and its output, which is everything the probe needs.

Which hidden state of layer N: the router's own input at layer N. It exists when layer N's
experts start, a whole MoE block before layer N+1 needs its experts, which is the time a
prefetching system such as Edge0 has to fetch them. The "copy layer N's choice" baseline
uses layer N's routing, known at the same moment, so the comparison is fair.

Sources: https://github.com/huggingface/transformers/tree/v5.27.1

torch and transformers are imported inside functions, so this module imports without them.
"""

from __future__ import annotations

import numpy as np

from .routing import MODEL, REVISION


class RouterTap:
    """Forward hooks on every layer's router. After a forward pass, `inputs[i]` and
    `experts[i]` hold, per call, layer i's router input (tokens, hidden) as float32 and the
    experts it chose (tokens, k), both on the CPU."""

    def __init__(self, model):
        layers = model.model.layers
        self.inputs: list[list] = [[] for _ in layers]
        self.experts: list[list] = [[] for _ in layers]
        self.handles = [
            layer.mlp.gate.register_forward_hook(self._hook(i)) for i, layer in enumerate(layers)
        ]

    def _hook(self, i: int):
        def hook(module, args, output):
            """args[0] is the router's input; output is (logits, weights, indices). Append
            the input, flattened to (tokens, hidden), to self.inputs[i] and the indices to
            self.experts[i], both detached and moved to the CPU (the input as float32)."""
            # BEGIN SOLUTION
            hidden = args[0].reshape(-1, args[0].shape[-1])
            self.inputs[i].append(hidden.detach().float().cpu())
            self.experts[i].append(output[2].detach().cpu())
            # END SOLUTION

        return hook

    def clear(self) -> None:
        for lst in (*self.inputs, *self.experts):
            lst.clear()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def record(model, windows: np.ndarray, batch: int = 8, device: str = "cpu") -> dict:
    """Run windows (count, length) of token ids through the model's transformer (not its
    output head), batch windows at a time, and return in token order:

    - "hidden": float32 (tokens, layers, hidden), each layer's router input;
    - "experts": uint8 (tokens, layers, k), each layer's chosen experts, highest first.
    """
    import torch

    tap = RouterTap(model)
    hidden, experts = [], []
    try:
        with torch.inference_mode():
            for i in range(0, len(windows), batch):
                tap.clear()
                ids = torch.as_tensor(windows[i : i + batch], device=device)
                model.model(input_ids=ids, use_cache=False)
                hidden.append(torch.stack([torch.cat(x) for x in tap.inputs], dim=1).numpy())
                experts.append(torch.stack([torch.cat(x) for x in tap.experts], dim=1).numpy())
    finally:
        tap.remove()
    return {
        "hidden": np.concatenate(hidden),
        "experts": np.concatenate(experts).astype(np.uint8),
    }


def recall_at_k(predicted: np.ndarray, true: np.ndarray) -> float:
    """Top-k recall: the share of each token's k true experts that are among the predicted
    ones, averaged over tokens. predicted is (tokens, k) or one row (k,) used for every
    token; true is (tokens, k)."""
    # BEGIN SOLUTION
    predicted = np.broadcast_to(predicted, true.shape)
    hits = (predicted[:, :, None] == true[:, None, :]).any(axis=1)
    return float(hits.sum(axis=1).mean() / true.shape[1])
    # END SOLUTION


def popular_baseline(train_next: np.ndarray, n_experts: int) -> np.ndarray:
    """The k experts layer N+1 chose most often in the training tokens: the same guess for
    every token."""
    # BEGIN SOLUTION
    counts = np.bincount(train_next.ravel(), minlength=n_experts)
    return np.argsort(-counts, kind="stable")[: train_next.shape[1]]
    # END SOLUTION


def copy_baseline(test_this: np.ndarray) -> np.ndarray:
    """Layer N's experts, guessed as layer N+1's. Expert 5 of one layer and expert 5 of the
    next are different experts with no tie between them, so this is a weak baseline; it is
    the brief's."""
    return test_this


def cooccurrence_baseline(
    train_this: np.ndarray, train_next: np.ndarray, test_this: np.ndarray, n_experts: int
) -> np.ndarray:
    """A baseline of my own, between the brief's two and the probe: from the training
    tokens, how often each expert j of layer N+1 is chosen when expert i of layer N is.
    For a test token, add up those shares over its k experts in layer N and guess the k
    highest. It uses layer N's routing, as copy does, but learns how ids map across layers."""
    k = train_next.shape[1]
    counts = np.zeros((n_experts, n_experts))
    rows = np.repeat(train_this, k, axis=1).ravel()
    cols = np.tile(train_next, (1, train_this.shape[1])).ravel()
    np.add.at(counts, (rows, cols), 1)
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    scores = shares[test_this].sum(axis=1)
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def train_probe(
    x: np.ndarray,
    experts: np.ndarray,
    n_experts: int,
    steps: int = 500,
    lr: float = 1e-3,
    batch_size: int = 1024,
    device: str = "cpu",
    seed: int = 0,
):
    """A linear probe from hidden states x (tokens, hidden) to n_experts scores, trained so
    that softmax(scores) matches the token's k experts with 1/k each.

    Use torch.nn.Linear(hidden, n_experts) with seed `seed` and AdamW at lr, for `steps`
    steps of batch_size tokens: go through the tokens in a random order, and start a new
    random order when they run out. The loss is the cross-entropy between the target (1/k
    on each chosen expert, 0 elsewhere) and log_softmax(scores), averaged over the batch.
    Return the trained probe, on `device`.
    """
    import torch

    # BEGIN SOLUTION
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    xs = torch.as_tensor(x, dtype=torch.float32, device=device)
    ids = torch.as_tensor(experts.astype(np.int64), device=device)
    target = torch.zeros(len(ids), n_experts, device=device)
    target.scatter_(1, ids, 1.0 / ids.shape[1])
    probe = torch.nn.Linear(xs.shape[1], n_experts).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr)
    order, start = torch.randperm(len(xs), generator=gen).to(device), 0
    for _ in range(steps):
        if start >= len(xs):
            order, start = torch.randperm(len(xs), generator=gen).to(device), 0
        idx = order[start : start + batch_size]
        start += batch_size
        logp = torch.log_softmax(probe(xs[idx]), dim=-1)
        loss = -(target[idx] * logp).sum(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return probe
    # END SOLUTION


def predict(probe, x: np.ndarray, k: int, device: str = "cpu") -> np.ndarray:
    """The probe's k highest-scoring experts for each row of x."""
    import torch

    with torch.no_grad():
        scores = probe(torch.as_tensor(x, dtype=torch.float32, device=device))
    return scores.topk(k, dim=-1).indices.cpu().numpy()


def compare(
    hidden: np.ndarray,
    experts: np.ndarray,
    train: np.ndarray,
    n_experts: int,
    device: str = "cpu",
    steps: int = 500,
) -> dict:
    """Everything step 7 reports, from the recorded routing. hidden (tokens, layers,
    hidden), experts (tokens, layers, k), train a boolean mask over tokens (the rest are
    the test set).

    For every pair of neighbouring layers (N, N+1): the test recall of the probe from
    layer N's hidden state to layer N+1's experts (and its recall on its own training
    tokens), and of the three baselines. For every layer N, the recall of the same kind of
    probe predicting layer N's own experts: the router is itself a linear map of that same
    input, so this probe should recall most of them; step7.py asks for at least 0.7 (near-ties
    for 8th place keep it below 1 even for exactly linear routing). If it falls short, the
    training is at fault.
    """
    test = ~train
    k = experts.shape[2]
    pairs, same = [], []
    for n in range(experts.shape[1] - 1):
        probe = train_probe(
            hidden[train, n], experts[train, n + 1], n_experts, steps=steps, device=device
        )
        nxt, this = experts[:, n + 1], experts[:, n]
        pairs.append(
            {
                "layer": n,
                "probe": recall_at_k(predict(probe, hidden[test, n], k, device), nxt[test]),
                "probe_train": recall_at_k(predict(probe, hidden[train, n], k, device), nxt[train]),
                "popular": recall_at_k(popular_baseline(nxt[train], n_experts), nxt[test]),
                "copy": recall_at_k(copy_baseline(this[test]), nxt[test]),
                "cooccurrence": recall_at_k(
                    cooccurrence_baseline(this[train], nxt[train], this[test], n_experts), nxt[test]
                ),
            }
        )
    for n in range(experts.shape[1]):
        probe = train_probe(
            hidden[train, n], experts[train, n], n_experts, steps=steps, device=device
        )
        same.append(recall_at_k(predict(probe, hidden[test, n], k, device), experts[test, n]))
    for p in pairs:
        p["beats_popular_and_copy"] = p["probe"] > max(p["popular"], p["copy"])
    return {"pairs": pairs, "same_layer_probe": same, "chance": k / n_experts}


def ids_check(experts: np.ndarray, n_experts: int) -> bool:
    """Every token logged layers x k expert ids, k different ones in each layer, all valid."""
    ordered = np.sort(experts, axis=-1)
    return bool((ordered[..., 1:] != ordered[..., :-1]).all() and experts.max() < n_experts)


def tiny_olmoe(seed: int = 0):
    """A random OLMoE in transformers' own model code: 4 layers of width 64, 16 experts with
    4 per token, a 512-token vocabulary. For --smoke runs and the tests; no download."""
    import torch
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(seed)
    config = OlmoeConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_experts=16,
        num_experts_per_tok=4,
        max_position_embeddings=512,
    )
    return OlmoeForCausalLM(config).eval()


def load_olmoe(device: str):
    """OLMoE-1B-7B-0924 in bfloat16 at the commit steps 2 and 3 used (13.8 GB, downloaded
    on first use; step 2 may already have it in the Hugging Face cache), and its tokenizer."""
    import torch
    from transformers import AutoTokenizer, OlmoeForCausalLM

    model = OlmoeForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    return model.to(device).eval(), tokenizer


def pick_device(name: str | None = None) -> str:
    """cuda if there is one, else mps, else cpu, unless a device is named."""
    import torch

    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
