# Same as solution/think_token.py: nothing to write in this file.
"""Why the Tier 1 replies almost never contain "</think>": the base model's row for it is untrained.

Run with ./run.sh think-token on a laptop (it downloads the pinned Qwen3-1.7B-Base, 3.4 GB, and
reads only its embedding matrix). Qwen3-1.7B-Base ties its input embeddings to its output layer, so
a token's row is also the vector its logit is the dot product with. This step measures, for
"</think>" (id 151668):

- how many rows of the matrix are exactly equal to it. Equal rows give equal logits for every
  hidden state, so if k tokens of the tokenizer share the row, the model gives "</think>" a
  probability of at most 1/k, whatever it has learned. LoRA on the linear layers leaves the
  embedding matrix as it is, so training can't change this.
- how many of those equal rows lie past the tokenizer's vocabulary (the matrix has padding rows
  that no text can produce). Rows that were never seen in training holding the same vector as
  "</think>" is the evidence that its row is untrained too.
- its row's norm, against the median and the 1st percentile of the ordinary tokens' norms, and
  how many ordinary tokens point the same way (cosine similarity above 0.999), as weaker support.

It also reads the saved Tier 1 replies (results/step8_samples.json): how many contain "</think>",
and, for those with an answer block, the last token before "<answer>" and the whitespace before it,
where "</think>" belongs (found by tokenizing the reply up to there; the model may have split the
text differently).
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
    same_all = (e == row).all(dim=1).nonzero().flatten().tolist()
    same = [i for i in same_all if i < len(tokenizer)]
    past = [i for i in same_all if i >= len(tokenizer)]
    cos = torch.nn.functional.cosine_similarity(e[:ORDINARY], row[None], dim=1)
    parallel = (cos > 0.999).nonzero().flatten().tolist()
    bigger = [i for i in parallel if norms[i] > norms[THINK_END]]
    return {
        "token": tokenizer.decode([THINK_END]),
        "norm": norms[THINK_END].item(),
        "ordinary_norm_median": norms[:ORDINARY].median().item(),
        "ordinary_norm_p01": norms[:ORDINARY].quantile(0.01).item(),
        "vocabulary": len(tokenizer),
        "matrix_rows": e.shape[0],
        "identical_rows": len(same) - 1,
        "identical_tokens": [tokenizer.decode([i]) for i in same if i != THINK_END],
        "max_probability_of_think_end": 1 / len(same),
        "identical_rows_past_vocabulary": len(past),
        "identical_rows_past_vocabulary_ids": [past[0], past[-1]] if past else [],
        "rows_past_vocabulary": e.shape[0] - len(tokenizer),
        "parallel_ordinary_tokens": len(parallel),
        "parallel_with_larger_norm": len(bigger),
        "parallel_examples": [tokenizer.decode([i]) for i in bigger[:20]],
        "_identical_ids": same,
        "_parallel_ids": parallel,
    }


def count_in_samples(path, tokenizer, identical: set[int], parallel: set[int]) -> dict:
    """Per run: saved replies, those with a literal "</think>", and for replies with an answer
    block, the token just before "<answer>": how often it is one of the rows equal to
    "</think>" or pointing its way, and the most common ones."""
    from collections import Counter

    if not path.exists():
        return {}
    samples = json.loads(path.read_text())["result"]["samples"]
    out = {}
    for run, steps in samples.items():
        replies = [r["completion"] for rows in steps.values() for r in rows]
        before = Counter()
        in_identical = in_parallel = 0
        for c in replies:
            if "<answer>" not in c:
                continue
            text = c[: c.index("<answer>")].rstrip()  # the whitespace before the tag is not it
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if not ids:
                continue
            before[ids[-1]] += 1
            in_identical += ids[-1] in identical
            in_parallel += ids[-1] in parallel
        out[run] = {
            "replies": len(replies),
            "with_think_end": sum("</think>" in c for c in replies),
            "with_answer_block": sum(before.values()),
            "token_before_answer_identical_to_think_end": in_identical,
            "token_before_answer_parallel_to_think_end": in_parallel,
            "token_before_answer_most_common": [
                [tokenizer.decode([i]), n] for i, n in before.most_common(8)
            ],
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
    m = measure(emb, tok)
    identical, parallel = set(m.pop("_identical_ids")), set(m.pop("_parallel_ids"))
    result = {
        "model": repo,
        "revision": rev,
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        **m,
        "saved_replies": count_in_samples(out / "step8_samples.json", tok, identical, parallel),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "parallel_examples"}, indent=1))
    print(f"wrote {write_result(out / 'step7_think_token.json', result)}")


if __name__ == "__main__":
    main()
