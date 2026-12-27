# Same as solution/step3.py: nothing to write in this file.
"""Step 3: infilling. Take the first 128 tokens of held-out stories, hide tokens 41 to 88 (48
tokens), and ask each twin to fill the gap, given the 40 tokens before it and the 39 after it.

Run with ./run.sh step3 (about 8 minutes; it needs GPT-2 small, from step 2). Writes
step3_infilling.json.

Methods:
  truth        the story's own middle, for reference.
  diffusion    the diffusion twin with the prefix and the suffix in place, 64 steps. It sees
               both sides.
  ar_prefix    the AR twin continues from the prefix for 48 tokens. It cannot see the suffix.
  ar_rerank    the AR twin draws 16 gaps from the prefix, and the one that makes the true suffix
               most likely (under the AR twin itself) is kept. This is how an AR model is
               "prompted around the gap" without being trained to: it is a stronger baseline
               than ar_prefix, and it spends 16 times the generation.

Scores come from GPT-2 small, not from either twin (the brief's blind LLM judge costs money; I
have not run one). `suffix_nll` is GPT-2's mean negative log-likelihood of the suffix
given the prefix and the filled gap: low means the gap leads naturally into the ending.
`gap_nll` is the same for the gap itself. `same_token` is the share of gap tokens identical
to the story's own, a weak score because many different gaps are fine.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from flab import results_dir, seed_everything, write_result

from . import data, sampling, scoring
from .shared import SEED, SMALL, held_out_windows, load_twins
from .train import default_device

OUT = results_dir(__package__)
N_STORIES = 12 if SMALL else 200
PREFIX, GAP_START, GAP_END = 41, 41, 89  # positions: BOS + 40 prefix tokens, 48 gap, 39 suffix
STEPS = 8 if SMALL else 64
CANDIDATES = 4 if SMALL else 16
BATCH = 12 if SMALL else 50


@torch.no_grad()
def suffix_logprob(ar, full: torch.Tensor) -> torch.Tensor:
    """The AR twin's log-probability of the suffix tokens (positions 89 and on) in each row."""
    out = []
    for i in range(0, len(full), 100):  # in chunks: 800 rows at once need about 3.5 GB of logits
        chunk = full[i : i + 100]
        logits = ar(chunk, causal=True).float()
        logp = torch.log_softmax(logits[:, GAP_END - 1 : -1], dim=-1)
        out.append(logp.gather(-1, chunk[:, GAP_END:, None])[..., 0].sum(-1))
    return torch.cat(out)


def fill_diffusion(mdlm, truth, gen):
    x = truth.clone()
    x[:, GAP_START:GAP_END] = data.MASK
    return sampling.diffusion_sample(mdlm, x, STEPS, gen)


def fill_ar_prefix(ar, truth, gen):
    out = sampling.ar_sample(ar, truth[:, :PREFIX], GAP_END, gen)
    return torch.cat([out, truth[:, GAP_END:]], dim=1)


def fill_ar_rerank(ar, truth, gen):
    """For each story, CANDIDATES gaps from the prefix; keep the one that best fits the suffix."""
    n = truth.shape[0]
    prompt = truth[:, :PREFIX].repeat_interleave(CANDIDATES, dim=0)
    cand = sampling.ar_sample(ar, prompt, GAP_END, gen)
    full = torch.cat([cand, truth[:, GAP_END:].repeat_interleave(CANDIDATES, dim=0)], dim=1)
    score = suffix_logprob(ar, full).view(n, CANDIDATES)
    best = score.argmax(dim=1) + torch.arange(n, device=truth.device) * CANDIDATES
    return full[best]


def gpt2_scores(tokenizer, scorer, full: torch.Tensor) -> list[dict]:
    """Per story: GPT-2's mean NLL of the gap's tokens and of the suffix's tokens."""
    rows = []
    for ids in full.tolist():
        prefix = data.decode(tokenizer, ids[:GAP_START])
        upto_gap = data.decode(tokenizer, ids[:GAP_END])
        text = data.decode(tokenizer, ids)
        nll, offsets = scorer.token_nll(text)
        gap = [
            n for n, (a, _) in zip(nll, offsets, strict=True) if len(prefix) <= a < len(upto_gap)
        ]
        suffix = [n for n, (a, _) in zip(nll, offsets, strict=True) if a >= len(upto_gap)]
        rows.append(
            {
                "gap_nll": float(np.mean(gap)) if gap else float("nan"),
                "suffix_nll": float(np.mean(suffix)) if suffix else float("nan"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    seed_everything(SEED)
    tokenizer = data.load_tokenizer()
    twins = load_twins(__package__, args.device)
    scorer = scoring.Scorer(args.device)
    truth_all = held_out_windows(N_STORIES, clean=True).to(args.device)
    methods = {
        "truth": lambda t, g: t,
        "diffusion": lambda t, g: fill_diffusion(twins["mdlm"], t, g),
        "ar_prefix": lambda t, g: fill_ar_prefix(twins["ar"], t, g),
        "ar_rerank": lambda t, g: fill_ar_rerank(twins["ar"], t, g),
    }
    filled = {name: [] for name in methods}
    for i in range(0, N_STORIES, BATCH):
        truth = truth_all[i : i + BATCH]
        for name, fn in methods.items():
            gen = torch.Generator().manual_seed(SEED + i)
            filled[name].append(fn(truth, gen).cpu())
        print(f"{i + len(truth)}/{N_STORIES} stories", flush=True)
    rows, per_story = {}, {}
    truth_cpu = truth_all.cpu()
    for name in methods:
        full = torch.cat(filled[name])
        scores = gpt2_scores(tokenizer, scorer, full)
        per_story[name] = scores
        same = (full[:, GAP_START:GAP_END] == truth_cpu[:, GAP_START:GAP_END]).float().mean().item()
        rows[name] = {
            "gap_nll": float(np.nanmean([s["gap_nll"] for s in scores])),
            "suffix_nll": float(np.nanmean([s["suffix_nll"] for s in scores])),
            "same_token": same,
            "examples": [
                {
                    "prefix": data.decode(tokenizer, full[j, :GAP_START]),
                    "gap": data.decode(tokenizer, full[j, GAP_START:GAP_END]),
                    "suffix": data.decode(tokenizer, full[j, GAP_END:]),
                }
                for j in range(3)
            ],
        }
        print(name, {k: v for k, v in rows[name].items() if k != "examples"}, flush=True)
    base = np.array([s["suffix_nll"] for s in per_story["ar_prefix"]])
    for name in ("diffusion", "ar_rerank", "truth"):
        mine = np.array([s["suffix_nll"] for s in per_story[name]])
        rows[name]["suffix_nll_lower_than_ar_prefix_share"] = float(np.mean(mine < base))
    result = {
        "methods": rows,
        "stories": N_STORIES,
        "prefix_tokens": PREFIX - 1,
        "gap_tokens": GAP_END - GAP_START,
        "suffix_tokens": 128 - GAP_END,
        "diffusion_steps": STEPS,
        "rerank_candidates": CANDIDATES,
        "scorer": scoring.GPT2,
    }
    print(write_result(OUT / "step3_infilling.json", result))


if __name__ == "__main__":
    main()
