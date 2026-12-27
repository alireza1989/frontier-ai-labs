# Same as solution/step4.py: nothing to write in this file.
"""Step 4: probe the reversal curse. Fine-tune both twins on 100 invented facts "A is B's
mentor" (and two other wordings, all with the mentor first), then ask for the mentor given the
mentee, in word orders the training never used.

Run with ./run.sh step4 (about 30 minutes). Writes step4_reversal.json.

Each twin is fine-tuned for 3,000 steps of 32 windows, half of them runs of facts and half
TinyStories (so it does not forget how to write). Accuracy is measured on all 100 pairs by
one forward pass: the model's probabilities for the 100 names that can be a mentor (or
mentee), and the answer counts if the true name has the highest. Guessing gets 1%.

  forward         mentor named, mentee asked. This is the direction the training showed.
  reverse_1/2     mentee named, mentor asked, in word orders never seen. The test that counts.
  masked_mentor   (diffusion only) training's own sentence with the mentor hidden. The diffusion
                  twin's training also hides tokens at random, so this is not a reversal in
                  the sense of the test above; it shows what two-sided context gives.

The diffusion twin's queries are one pass over the sentence with one MASK. "padded" puts the
sentence at the start of a 128-token window and fills the rest with other facts, which
is closer to how it was fine-tuned; "short" is the sentence alone.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from flab import results_dir, seed_everything, write_result

from . import data, facts
from .shared import KINDS, SEED, SMALL, load_twins, work_dir
from .train import default_device, loss_for, save_checkpoint

OUT = results_dir(__package__)
STEPS = 20 if SMALL else 3000
BATCH = 8 if SMALL else 32
EVAL_AT = (10, 20) if SMALL else (250, 500, 1000, 1500, 2000, 3000)
LR = 3e-4
TESTS = ("forward", "reverse_1", "reverse_2", "masked_mentor")


@torch.no_grad()
def accuracy(kind, model, w, pairs, test, padded, device, filler) -> dict:
    """Top-1 accuracy and mean rank (1 is best) of the true name among the candidates."""
    candidates = [b for _, b in pairs] if test == "forward" else [a for a, _ in pairs]
    cand = torch.tensor(candidates, device=device)
    hits, ranks = 0, []
    for k, (a, b) in enumerate(pairs):
        tokens, answer = facts.queries(w, a, b)[test]
        pos = tokens.index(data.MASK)
        if kind == "ar":
            if pos == 1:
                return {"accuracy": None, "mean_rank": None, "note": "needs the mentor first"}
            x = torch.tensor([tokens[:pos]], device=device)
            logits = model(x, causal=True)[0, -1]
        else:
            row = list(tokens)
            if padded:
                row = (row + filler[k].tolist())[: data.BLOCK]
            logits = model(torch.tensor([row], device=device), causal=False)[0, pos]
        order = logits[cand].argsort(descending=True)
        rank = int((cand[order] == answer).nonzero()[0, 0]) + 1
        hits += rank == 1
        ranks.append(rank)
    return {"accuracy": hits / len(pairs), "mean_rank": float(np.mean(ranks))}


def measure(kind, model, w, pairs, device, filler) -> dict:
    model.eval()
    out = {}
    for test in TESTS:
        if kind == "ar":
            out[test] = accuracy(kind, model, w, pairs, test, False, device, filler)
        else:
            out[test] = {
                "short": accuracy(kind, model, w, pairs, test, False, device, filler),
                "padded": accuracy(kind, model, w, pairs, test, True, device, filler),
            }
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    seed_everything(SEED)
    device = args.device
    tokenizer = data.load_tokenizer()
    w = facts.Words(tokenizer)
    pairs = facts.pairs(SEED)
    stream = data.load_stream("train")
    starts = data.story_starts(stream)
    stories = torch.from_numpy(data.windows(stream, starts[-STEPS * BATCH // 2 :]))
    fact_rows = facts.fact_windows(w, pairs, STEPS * BATCH // 2, SEED)
    # for each pair, a run of facts about the other 99 pairs to follow its test sentence
    filler = torch.cat(
        [
            facts.fact_windows(w, pairs[:k] + pairs[k + 1 :], 1, SEED + 1 + k)
            for k in range(len(pairs))
        ]
    )
    twins = load_twins(__package__, device)
    result = {"pairs": len(pairs), "chance": 1 / len(pairs), "twins": {}}
    for kind in KINDS:
        model = twins[kind].train()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
        gen = torch.Generator().manual_seed(SEED)
        history = [{"step": 0, **measure(kind, model, w, pairs, device, filler)}]
        for step in range(1, STEPS + 1):
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, step / 20)
            lo, half = (step - 1) * (BATCH // 2), BATCH // 2
            x = torch.cat([fact_rows[lo : lo + half], stories[lo : lo + half]]).to(device)
            loss = loss_for(kind, model, x, gen, keep_reserved=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step in EVAL_AT:
                history.append(
                    {
                        "step": step,
                        "train_loss": float(loss.detach()),
                        **measure(kind, model, w, pairs, device, filler),
                    }
                )
                print(kind, step, history[-1], flush=True)
        result["twins"][kind] = history
        save_checkpoint(work_dir(__package__) / f"{kind}_facts.pt", model, opt, STEPS, [])
    result["settings"] = {
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "tests": list(TESTS),
        "names": "made-up, one reserved token id each",
        "templates_in_training": 3,
    }
    print(write_result(OUT / "step4_reversal.json", result))


if __name__ == "__main__":
    main()
