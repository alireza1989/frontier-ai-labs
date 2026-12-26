"""Record which experts OLMoE-1B-7B's routers choose for every token, with MLX.

OLMoE has 16 layers, each an MoE of 64 experts with 8 active per token. In mlx-lm's
model (mlx_lm/models/olmoe.py) each layer's `mlp.gate` is the router: a linear map from
the hidden state to 64 logits. The layer takes a softmax of them and keeps the 8 experts
with the highest probabilities. MLX has no forward hooks, so the hook here is a wrapper:
RouterRecorder replaces `mlp.gate`, returns the same logits, and keeps the 8 experts
those logits choose. It can also run the same input through a reference router (the
original bfloat16 weights) to measure what 4-bit quantization of the router changes.

MLX code: this module needs a Mac with Apple silicon. It imports MLX inside functions,
so it still imports (for the tests' sake) where MLX isn't installed.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

MODEL = "allenai/OLMoE-1B-7B-0924"
REVISION = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"  # the commit I read on 2026-12-26
WORK = Path("outputs") / "work"  # ignored by git
MLX_MODEL = WORK / "olmoe-1b-7b-0924-4bit"
CONVERSION = WORK / "olmoe-1b-7b-0924-4bit-conversion.json"  # how long converting took
ORIGINAL_ROUTERS = WORK / "olmoe-1b-7b-0924-routers.npy"


# The checkpoint's config.json doesn't give the RMSNorm epsilon, and mlx-lm 0.32.2's
# OLMoE requires it. transformers fills in 1e-05, its OlmoeConfig default
# (models/olmoe/configuration_olmoe.py in transformers 5.27.1), and uses it in every
# RMSNorm of the model, so that is the value the checkpoint runs with there.
MISSING_CONFIG = {"rms_norm_eps": 1e-05}


def source_folder(path: Path = WORK / "olmoe-1b-7b-0924-source") -> Path:
    """The original checkpoint as a folder mlx-lm can load: links to the downloaded
    files in the Hugging Face cache, and a copy of config.json with MISSING_CONFIG
    added. The first run downloads the weights, 13.8 GB in bfloat16."""
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.safetensors"])
    )
    path.mkdir(parents=True, exist_ok=True)
    for file in snapshot.iterdir():
        target = path / file.name
        if file.name == "config.json":
            config = json.loads(file.read_text())
            target.write_text(json.dumps(config | MISSING_CONFIG, indent=2))
        elif not target.exists():
            target.symlink_to(file.resolve())
    return path


def convert_model(path: Path = MLX_MODEL) -> Path:
    """The model in MLX's 4-bit format, made once with mlx-lm's own converter.

    The same as `mlx_lm.convert --hf-path <source_folder()> -q`, with mlx-lm's
    defaults: 4 bits, groups of 64 weights sharing a scale and an offset. Every linear
    layer whose input width divides into groups of 64 is quantized, the routers too.
    """
    if (path / "config.json").exists():
        return path
    from mlx_lm import convert

    source = source_folder()
    peak_memory_gb(reset=True)
    started = time.perf_counter()
    convert(str(source), str(path), quantize=True)
    info = {
        "seconds": time.perf_counter() - started,
        "peak_memory_gb": peak_memory_gb(),
        "original_gb": folder_gb(source),
        "converted_gb": folder_gb(path),
    }
    CONVERSION.write_text(json.dumps(info))
    return path


def folder_gb(path: Path) -> float:
    """The size of the files in a folder, following links, in GB."""
    return sum(f.stat().st_size for f in path.iterdir() if f.is_file()) / 1e9


def conversion_info() -> dict | None:
    """What convert_model recorded when it made the 4-bit model, if it did."""
    return json.loads(CONVERSION.read_text()) if CONVERSION.exists() else None


def peak_memory_gb(reset: bool = False) -> float:
    """The most memory MLX has held at once since it started (or since the last reset),
    in GB. With reset, start counting again from now."""
    import mlx.core as mx

    peak = mx.get_peak_memory() / 1e9
    if reset:
        mx.reset_peak_memory()
    return peak


def original_routers(path: Path = ORIGINAL_ROUTERS) -> np.ndarray:
    """Every layer's router weights from the original checkpoint: float32 of shape
    (layers, experts, hidden), converted exactly from bfloat16. Cached in path."""
    if path.exists():
        return np.load(path)
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    index_file = hf_hub_download(MODEL, "model.safetensors.index.json", revision=REVISION)
    weight_map = json.loads(Path(index_file).read_text())["weight_map"]
    pattern = re.compile(r"model\.layers\.(\d+)\.mlp\.gate\.weight")
    names = sorted(
        (n for n in weight_map if pattern.fullmatch(n)),
        key=lambda n: int(pattern.fullmatch(n).group(1)),
    )
    routers = []
    for name in names:
        file = hf_hub_download(MODEL, weight_map[name], revision=REVISION)
        with safe_open(file, framework="pt") as f:
            routers.append(f.get_tensor(name).float().numpy())
    out = np.stack(routers)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def top_experts(logits, k: int):
    """The k experts OLMoE's MoE block in mlx-lm keeps for these router logits, ordered
    from the highest probability down: an MLX array of shape (tokens, k).

    The block computes probabilities with mx.softmax(logits, axis=-1, precise=True) and
    keeps mx.argpartition(-probabilities, kth=k - 1, axis=-1)[..., :k]. Do exactly the
    same, so that ties between equal probabilities fall the same way as in the model,
    then sort the k by probability, highest first.
    """
    # BEGIN SOLUTION
    import mlx.core as mx

    probs = mx.softmax(logits, axis=-1, precise=True)
    chosen = mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k]
    order = mx.argsort(-mx.take_along_axis(probs, chosen, axis=-1), axis=-1)
    return mx.take_along_axis(chosen, order, axis=-1)
    # END SOLUTION


class LayerLog:
    """What one layer's recorder keeps: one (tokens, k) array per call, for the model's
    own router and, if there is one, the reference router."""

    def __init__(self, reference=None):
        self.reference = reference  # (experts, hidden) weights, or None
        self.experts: list = []
        self.reference_experts: list = []

    def clear(self) -> None:
        self.experts, self.reference_experts = [], []


def recorder_class():
    """RouterRecorder, defined on first use so that this module imports without MLX."""
    import mlx.nn as nn

    class RouterRecorder(nn.Module):
        """Stands in for a layer's router (`mlp.gate`): the same logits out, and the
        chosen experts appended to `log`."""

        def __init__(self, gate, top_k: int, log: LayerLog):
            super().__init__()
            self.gate = gate
            self.top_k = top_k
            self.log = log  # a plain object, so MLX doesn't treat it as a parameter

        def __call__(self, x):
            """x: (tokens, hidden), the input of the router. Return self.gate(x)
            unchanged. Append top_experts(logits, top_k) to log.experts; if
            log.reference is set, also append the experts that x @ reference.T would
            choose to log.reference_experts."""
            # BEGIN SOLUTION
            logits = self.gate(x)
            self.log.experts.append(top_experts(logits, self.top_k))
            if self.log.reference is not None:
                ref_logits = x @ self.log.reference.T
                self.log.reference_experts.append(top_experts(ref_logits, self.top_k))
            return logits
            # END SOLUTION

    return RouterRecorder


def install_recorders(model, references: np.ndarray | None = None) -> list[LayerLog]:
    """Replace every layer's mlp.gate with a RouterRecorder; return their logs in layer
    order. references, if given, are (layers, experts, hidden) router weights, cast to
    the model's dtype (bfloat16 here), for each recorder to compare against."""
    import mlx.core as mx

    RouterRecorder = recorder_class()
    dtype = model.model.norm.weight.dtype  # norms are never quantized
    logs = []
    for i, layer in enumerate(model.layers):
        mlp = layer.mlp
        gate = mlp.gate.gate if hasattr(mlp.gate, "log") else mlp.gate  # don't wrap twice
        ref = None if references is None else mx.array(references[i]).astype(dtype)
        log = LayerLog(ref)
        mlp.gate = RouterRecorder(gate, mlp.top_k, log)
        logs.append(log)
    return logs


def record(model, logs: list[LayerLog], windows: np.ndarray, batch: int = 8) -> dict:
    """Run windows (count, length) of token ids through the model, batch windows at a
    time, and collect what the recorders saw.

    Returns "experts", a uint8 array (count * length, layers, k) in token order, and, if
    the logs have references, "reference_experts" of the same shape; plus "seconds" and
    "tokens_per_second". Only the transformer runs, not the output layer: routing doesn't
    need the next-token logits.
    """
    import mlx.core as mx

    experts, reference = [], []
    started = time.perf_counter()
    for i in range(0, len(windows), batch):
        for log in logs:
            log.clear()
        hidden = model.model(mx.array(windows[i : i + batch]))
        mx.eval(hidden, [log.experts for log in logs], [log.reference_experts for log in logs])
        experts.append(np.stack([np.array(log.experts[0]) for log in logs], axis=1))
        if logs[0].reference is not None:
            reference.append(np.stack([np.array(log.reference_experts[0]) for log in logs], axis=1))
    seconds = time.perf_counter() - started
    out = {
        "experts": np.concatenate(experts).astype(np.uint8),
        "seconds": seconds,
        "tokens_per_second": windows.size / seconds,
    }
    if reference:
        out["reference_experts"] = np.concatenate(reference).astype(np.uint8)
    return out


def load_model(small: bool = False):
    """The 4-bit model and its tokenizer (converted on first use).

    With small=True (FLAB_SMALL=1), OLMoE's real tokenizer but a tiny random model of
    the same kind (tiny_model), so a quick run goes through every part of a step
    without the 13.8 GB download.
    """
    if small:
        from huggingface_hub import snapshot_download
        from mlx_lm.utils import load_tokenizer

        path = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json"]))
        config = json.loads((path / "config.json").read_text())
        return tiny_model(config["vocab_size"]), load_tokenizer(path)
    from mlx_lm import load

    return load(str(convert_model()))


def tiny_model(vocab_size: int, seed: int = 0):
    """A random OLMoE in mlx-lm's own model code: 4 layers of width 64, but OLMoE's 64
    experts with 8 per token, so the same checks apply."""
    import mlx.core as mx
    from mlx_lm.models import olmoe

    mx.random.seed(seed)
    args = olmoe.ModelArgs(
        model_type="olmoe",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=32,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
        num_experts=64,
        num_experts_per_tok=8,
    )
    model = olmoe.Model(args)
    mx.eval(model.parameters())
    return model


def router_weights(model) -> np.ndarray:
    """(layers, experts, hidden): the routers of an unquantized model, as float32."""
    import mlx.core as mx

    return np.stack([np.array(layer.mlp.gate.weight.astype(mx.float32)) for layer in model.layers])
