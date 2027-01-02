# Starter version of solution/own_sae.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 11's parts: training a sparse autoencoder with SAELens on Qwen2.5-0.5B, and scoring it.

The SAE reads the residual stream after one decoder block of Qwen2.5-0.5B (24 blocks, 896
numbers per token). Layers are counted as in gemma.py: "layer 12" is the output of decoder
block 12, 0-based (`model.layers.12` in Hugging Face's module names, which is the hook name
SAELens uses for a Hugging Face model, and index 13 of `output_hidden_states`).

SAELens 6.59.1, the version tier1/ pins, is checked for what this code relies on
(config.py, load_model.py and llm_sae_training_runner.py, read in the 6.59.1 wheel; on GitHub
at https://github.com/decoderesearch/SAELens/blob/v6.59.1/sae_lens/):

- transformer-lens 4 removed HookedTransformer, so the model is a plain transformers model
  wrapped in SAELens's `HookedProxyLM`, which puts a forward hook on the named module;
- `LanguageModelSAETrainingRunner(cfg, override_dataset=..., override_model=...)` trains
  and `run()` returns the SAE and saves it to `output_path`, from where `SAE.load_from_disk`
  reads it back as an inference SAE;
- the training text is passed as a dataset object, so it can be pinned to a commit;
- `log_to_wandb` defaults to True and is switched off here.

Qwen's tokenizer adds no beginning-of-text token, and SAELens's `prepend_bos` would have
nothing to add, so it is off; documents are joined with Qwen's <|endoftext|>.
"""

from __future__ import annotations

import torch

MODEL_ID = "Qwen/Qwen2.5-0.5B"
# The commit of Qwen/Qwen2.5-0.5B on the Hub that step 11 pins (the base model, not the chat one).
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATA_REPO = "HuggingFaceFW/fineweb-edu"
# The commit of the dataset step 11 pins. Training text comes from the first file of its
# 10-billion-token sample and evaluation text from the last, so no row is read by both. FineWeb
# deduplicates within each crawl only, so the same text may still appear in both files.
DATA_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
TRAIN_FILE = "sample/10BT/000_00000.parquet"
EVAL_FILE = "sample/10BT/013_00000.parquet"


def hook_name(layer: int) -> str:
    return f"model.layers.{layer}"


def data_url(file: str) -> str:
    return f"hf://datasets/{DATA_REPO}@{DATA_REVISION}/{file}"


def _rows(path: str):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(path, "rb") as f:
        batches = pq.ParquetFile(f).iter_batches(
            batch_size=1000, columns=["text"], use_threads=False
        )
        for batch in batches:
            for text in batch.column("text").to_pylist():
                yield {"text": text}


def stream(file: str):
    """One Parquet file of FineWeb-Edu at the pinned commit, read a row group at a time as it
    is needed (nothing is downloaded in full), as a datasets IterableDataset of {"text": ...}.

    datasets' own streaming (`load_dataset("parquet", ..., streaming=True)`) works too, but with
    datasets 5.2.0 and pyarrow 27.0.0 on my Mac the process then hung at exit, in pyarrow's
    thread pool, whenever a stream was left unfinished; reading with pyarrow, without threads,
    exits cleanly.
    """
    from datasets import IterableDataset

    path = f"datasets/{DATA_REPO}@{DATA_REVISION}/{file}"
    return IterableDataset.from_generator(_rows, gen_kwargs={"path": path})


def load_qwen(device: str, dtype: torch.dtype = torch.bfloat16):
    """The tokenizer and the model, pinned, in eval mode with gradients off."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype)
    return tok, model.to(device).eval().requires_grad_(False)


def runner_config(
    layer: int,
    d_sae: int,
    k: int,
    tokens: int,
    device: str,
    out_dir: str,
    context: int = 512,
    batch_tokens: int = 4096,
    lr: float = 2e-4,
):
    """SAELens's configuration for a TopK SAE on block `layer`'s output.

    A TopK SAE keeps exactly the k largest feature activations of every token and sets the rest
    to zero, so its sparsity is fixed by k instead of by a penalty to tune. Position 0 of every
    context is left out of training (seqpos_slice), because the first position of a sequence
    carries a residual vector far larger than the rest (the step measures it), as does the
    separator token (exclude_special_tokens).
    """
    from sae_lens import LanguageModelSAERunnerConfig, LoggingConfig, TopKTrainingSAEConfig

    steps = tokens // batch_tokens
    return LanguageModelSAERunnerConfig(
        sae=TopKTrainingSAEConfig(
            d_in=896,
            d_sae=d_sae,
            k=k,
            dtype="float32",
            device=device,
            normalize_activations="expected_average_only_in",
        ),
        model_name=MODEL_ID,
        model_class_name="AutoModelForCausalLM",
        hook_name=hook_name(layer),
        dataset_path=data_url(TRAIN_FILE),
        is_dataset_tokenized=False,
        streaming=True,
        context_size=context,
        prepend_bos=False,
        sequence_separator_token="eos",
        exclude_special_tokens=True,
        seqpos_slice=(1, None),
        training_tokens=tokens,
        train_batch_size_tokens=batch_tokens,
        store_batch_size_prompts=16,
        n_sequences_in_buffer=256,
        lr=lr,
        lr_warm_up_steps=min(1000, steps // 10),
        lr_decay_steps=steps // 5,
        device=device,
        autocast_lm=device == "cuda",
        dtype="float32",
        seed=0,
        n_batches_for_norm_estimate=100,
        logger=LoggingConfig(log_to_wandb=False),
        checkpoint_path=None,
        output_path=out_dir,
        verbose=False,
    )


def train(cfg, model, tok, dataset):
    """Train the SAE; returns the inference SAE that SAELens saved to cfg.output_path."""
    from sae_lens import SAE, LanguageModelSAETrainingRunner
    from sae_lens.load_model import HookedProxyLM

    hooked = HookedProxyLM(model, tok, hook_names=[cfg.hook_name])
    LanguageModelSAETrainingRunner(cfg, override_dataset=dataset, override_model=hooked).run()
    return SAE.load_from_disk(cfg.output_path, device=cfg.device)


def eval_sequences(tok, n: int, length: int) -> list[list[int]]:
    """n sequences of exactly `length` tokens from the evaluation file: the start of each
    document that is long enough, in the file's order."""
    out = []
    for row in stream(EVAL_FILE):
        ids = tok(row["text"]).input_ids
        if len(ids) >= length:
            out.append(ids[:length])
            if len(out) == n:
                break
    return out


def loss_recovered(clean: float, spliced: float, zero: float) -> float:
    """How much of the language-modelling loss the SAE keeps: 1 when putting the SAE's
    reconstruction in place of the layer's output leaves the loss at its clean value, 0 when
    it is as bad as putting zeros there."""
    raise NotImplementedError("TODO: write loss_recovered, see its docstring")


@torch.no_grad()
def evaluate(model, sae, layer: int, seqs: list[list[int]], batch: int = 8) -> dict:
    """The SAE's scores on held-out text, at every position after the first:

    - fvu: the fraction of the residual stream's variance the reconstruction misses;
    - l0: active features per token (k for a TopK SAE);
    - dead: the share of features that fire on none of these tokens;
    - loss: next-token cross-entropy of the model as it is (clean), with the SAE's
      reconstruction in place of the layer's output (spliced) and with zeros there (zero),
      and the share of the loss recovered.
    """
    from .gemma import decoder_layers
    from .sae import fraction_unexplained

    block = decoder_layers(model)[layer]
    device = next(model.parameters()).device
    mode = {"replace": None}
    seen = []

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        seen.append(h[:, 1:].float())
        if mode["replace"] is None:
            return output
        new = h.clone()
        new[:, 1:] = mode["replace"](h[:, 1:].float()).to(h.dtype)
        return (new, *output[1:]) if isinstance(output, tuple) else new

    handle = block.register_forward_hook(hook)
    losses = {"clean": [], "spliced": [], "zero": []}
    xs, recons, fired, l0 = [], [], None, []
    try:
        for i in range(0, len(seqs), batch):
            ids = torch.tensor(seqs[i : i + batch], device=device)
            for name, fn in [
                ("clean", None),
                ("spliced", lambda x: sae.decode(sae.encode(x))),
                ("zero", torch.zeros_like),
            ]:
                mode["replace"] = fn
                seen.clear()
                out = model(input_ids=ids, labels=ids, use_cache=False)
                losses[name].append(float(out.loss))
                if name == "clean":
                    x = seen[0].reshape(-1, seen[0].shape[-1])
                    f = sae.encode(x)
                    fired = (f > 0).any(0) if fired is None else fired | (f > 0).any(0)
                    l0.append((f > 0).float().sum(1).cpu())
                    xs.append(x.cpu())
                    recons.append(sae.decode(f).cpu())
    finally:
        handle.remove()
    loss = {k: float(sum(v) / len(v)) for k, v in losses.items()}
    return {
        "tokens": int(sum(len(s) - 1 for s in seqs)),
        "fvu": fraction_unexplained(torch.cat(xs), torch.cat(recons)),
        "l0": float(torch.cat(l0).mean()),
        "dead_share": float(1 - fired.float().mean()),
        "loss": loss,
        "loss_recovered": loss_recovered(loss["clean"], loss["spliced"], loss["zero"]),
    }
