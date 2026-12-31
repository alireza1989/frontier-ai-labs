# Same as solution/think_token.py: nothing to write in this file.
"""Why no Tier 1 reply ever contains "</think>": the base model's row for that token is untrained.

Run with ./run.sh think-token on a laptop (it downloads the pinned Qwen3-1.7B-Base, 3.4 GB, and
reads only its embedding matrix). Qwen3-1.7B-Base ties its input embeddings to its output layer, so
a token's row is also the vector its logit is the dot product with. This step measures, for
"</think>" (id 151668):

- its row's norm, against the median and the 1st percentile of the ordinary tokens' norms;
- how many rows are exactly equal to it, and which tokens those are;
- how many ordinary tokens point the same way (cosine similarity above 0.999), and how many of
  those have a larger norm. A token that points the same way with the same norm gets the same
  logit as "</think>" for every hidden state, and one with a larger norm gets a larger logit
  whenever that logit is positive. So whatever weight the model puts on that direction is shared
  by all of them, and "</think>" is one among them. LoRA on the linear layers leaves the
  embedding matrix as it is, so training can't change this.

It also counts the saved Tier 1 replies (results/step8_samples.json) that contain "</think>".
Writes step7_think_token.json.
"""

from __future__ import annotations

import json

from flab import results_dir, write_result

THINK_END = 151668
ORDINARY = 151643  # ids below this are ordinary tokens; <|endoftext|> and the specials follow


def measure(embeddings, tokenizer) -> dict:
    """The numbers above, from an embedding matrix (vocabulary x width) and its tokenizer."""
    import torch

    e = embeddings.float()
    norms = e.norm(dim=1)
    row = e[THINK_END]
    same = (e[: len(tokenizer)] == row).all(dim=1).nonzero().flatten().tolist()
    cos = torch.nn.functional.cosine_similarity(e[:ORDINARY], row[None], dim=1)
    parallel = (cos > 0.999).nonzero().flatten().tolist()
    bigger = [i for i in parallel if norms[i] > norms[THINK_END]]
    return {
        "token": tokenizer.decode([THINK_END]),
        "norm": norms[THINK_END].item(),
        "ordinary_norm_median": norms[:ORDINARY].median().item(),
        "ordinary_norm_p01": norms[:ORDINARY].quantile(0.01).item(),
        "identical_rows": len(same) - 1,
        "identical_tokens": [tokenizer.decode([i]) for i in same if i != THINK_END],
        "parallel_ordinary_tokens": len(parallel),
        "parallel_with_larger_norm": len(bigger),
        "parallel_examples": [tokenizer.decode([i]) for i in bigger[:20]],
    }


def count_in_samples(path) -> dict:
    """Saved replies with a literal "</think>", out of all saved replies, per run."""
    if not path.exists():
        return {}
    samples = json.loads(path.read_text())["result"]["samples"]
    out = {}
    for run, steps in samples.items():
        replies = [r["completion"] for rows in steps.values() for r in rows]
        out[run] = {
            "replies": len(replies),
            "with_think_end": sum("</think>" in c for c in replies),
        }
    return out


def main() -> None:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    from . import tier1_config as C

    cfg = C.load()
    repo, rev = cfg["models"]["base"], cfg["models"]["base_revision"]
    config = json.loads(open(hf_hub_download(repo, "config.json", revision=rev)).read())
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    with safe_open(hf_hub_download(repo, "model.safetensors", revision=rev), "pt") as f:
        emb = f.get_tensor("model.embed_tokens.weight")
    out = results_dir(__package__)
    result = {
        "model": repo,
        "revision": rev,
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        **measure(emb, tok),
        "saved_replies": count_in_samples(out / "step8_samples.json"),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "parallel_examples"}, indent=1))
    print(f"wrote {write_result(out / 'step7_think_token.json', result)}")


if __name__ == "__main__":
    main()
