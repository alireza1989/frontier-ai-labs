"""Step 15's pieces: steps of a reply, Math-Shepherd step labels, a small process reward model
(PRM), and reward-guided beam search.

- A step is a stretch of a reply up to and including a blank line ("\\n\\n"); Qwen3-0.6B writes
  its solutions in paragraphs, so a step is usually one line of working or one heading.
- A step's label comes from the Tier 0 verifier, as in Math-Shepherd (Wang et al. 2024): from the
  reply cut after that step, the policy writes a few completions, and the label is the share of
  them that reach the right answer. The last step's label is whether the reply itself is right.
- The PRM is Qwen3-0.6B with one linear output on top of its last hidden layer, read at the last
  token of each step, trained with binary cross-entropy against the labels.
- Beam search grows answers one step at a time: from every kept beam the policy samples `expand`
  next steps, the PRM scores every candidate, and the best ones are kept. Finished candidates
  (the model ended its turn, or hit the token limit) are set aside; the search stops when as many
  have finished as beams are kept, and the answer is the finished candidate the PRM scores
  highest.

Everything that is plain Python (steps, labels, the AUC, the beam bookkeeping) is tested on a
CPU; the model parts run on the GPU machine and, with a tiny model, in the smoke runs.
"""

from __future__ import annotations

import json
import random
import re
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path

STEP = re.compile(r".*?(?:\n\n+|$)", re.DOTALL)


def split_steps(text: str, max_steps: int) -> list[str]:
    """The reply's steps: each ends with its blank line(s), except perhaps the last. Joined back
    together they give `text` exactly. Steps after the (max_steps - 1)-th are joined into one."""
    parts = [p for p in STEP.findall(text) if p]
    steps: list[str] = []
    for p in parts:
        if steps and not p.strip():
            steps[-1] += p  # whitespace on its own belongs to the step before
        else:
            steps.append(p)
    if len(steps) > max_steps:
        steps = steps[: max_steps - 1] + ["".join(steps[max_steps - 1 :])]
    return steps


def shepherd_labels(rollouts_right: list[list[bool]], reply_right: bool) -> list[float]:
    """Soft Math-Shepherd labels for a reply's steps. `rollouts_right[k]` says which completions
    from the reply cut after step k + 1 were right (one list per step but the last); a step's
    label is the share that were. The last step's label is 1.0 if the reply itself is right,
    else 0.0. So the result has one more entry than `rollouts_right`."""
    # BEGIN SOLUTION
    labels = [sum(r) / len(r) if r else 0.0 for r in rollouts_right]
    return labels + [1.0 if reply_right else 0.0]
    # END SOLUTION


def auc(scores: list[float], labels: list[bool]) -> float | None:
    """The area under the ROC curve: the chance a random positive scores above a random
    negative (ties count half). None without both kinds."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    ranked = sorted(neg)
    total = 0.0
    for s in pos:
        lo = bisect_left(ranked, s)
        hi = bisect_right(ranked, s)
        total += lo + 0.5 * (hi - lo)
    return total / (len(pos) * len(neg))


def step_positions(tok, prompt: str, steps: list[str]) -> tuple[list[int], list[int]]:
    """Token ids of prompt + reply, and the index of the last token of each step."""
    text = prompt + "".join(steps)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [a for a, _ in enc["offset_mapping"]]
    positions, end = [], len(prompt)
    for s in steps:
        end += len(s)
        positions.append(max(bisect_left(starts, end) - 1, 0))
    return enc["input_ids"], positions


# --- the model ------------------------------------------------------------------------------------


def _modules(model_dir: Path, device, dtype):
    import torch
    from transformers import AutoModel

    body = AutoModel.from_pretrained(model_dir, dtype=dtype).to(device)
    head = torch.nn.Linear(body.config.hidden_size, 1).to(device)
    return body, head


def _batches(lengths: list[int], max_tokens: int, rng: random.Random | None) -> list[list[int]]:
    """Indices grouped by length so that (longest in batch) x (batch size) <= max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and lengths[i] * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    return out


def _forward(body, head, ids: list[list[int]], pad: int, device, amp: bool):
    import torch

    width = max(len(x) for x in ids)
    inp = torch.full((len(ids), width), pad, dtype=torch.long)
    mask = torch.zeros((len(ids), width), dtype=torch.long)
    for j, x in enumerate(ids):
        inp[j, : len(x)] = torch.tensor(x)
        mask[j, : len(x)] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h = body(
            input_ids=inp.to(device), attention_mask=mask.to(device), use_cache=False
        ).last_hidden_state
    return head(h.float()).squeeze(-1)


def train_prm(
    examples: list[dict],
    model_dir: Path,
    out: Path,
    epochs: int,
    lr: float,
    batch_tokens: int,
    seed: int,
) -> dict:
    """Fine-tune the PRM (the whole model and the head) on `examples`, each {"ids", "positions",
    "labels"}, and save it to `out`. Returns the loss curve and timing."""
    import torch
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(seed)
    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    body, head = _modules(model_dir, device, torch.float32)
    if gpu:
        body.gradient_checkpointing_enable()
    body.train()
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    rng = random.Random(seed)
    lengths = [len(e["ids"]) for e in examples]
    steps_per_epoch = len(_batches(lengths, batch_tokens, None))
    total = epochs * steps_per_epoch
    opt = torch.optim.AdamW(
        list(body.parameters()) + list(head.parameters()), lr=lr, weight_decay=0.0
    )
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * total)), total)
    curve, t0, step = [], time.perf_counter(), 0
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        running, count = 0.0, 0
        for batch in _batches(lengths, batch_tokens, rng):
            logits = _forward(body, head, [examples[i]["ids"] for i in batch], pad, device, gpu)
            rows = torch.tensor([j for j, i in enumerate(batch) for _ in examples[i]["positions"]])
            cols = torch.tensor([p for i in batch for p in examples[i]["positions"]])
            target = torch.tensor([y for i in batch for y in examples[i]["labels"]], device=device)
            loss = loss_fn(logits[rows.to(device), cols.to(device)], target.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(body.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            sched.step()
            step += 1
            running, count = running + loss.item(), count + 1
            if step % 10 == 0 or step == total:
                curve.append({"step": step, "epoch": epoch, "loss": running / count})
                print(f"  prm step {step}/{total}: loss {running / count:.4f}", flush=True)
                running, count = 0.0, 0
    if gpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    body.to(torch.bfloat16).save_pretrained(out / "body")
    tok.save_pretrained(out / "body")
    torch.save(head.state_dict(), out / "head.pt")
    meta = {
        "optimizer_steps": total,
        "train_seconds": seconds,
        "gpu_hours": seconds / 3600,
        "examples": len(examples),
        "curve": curve,
    }
    (out / "flab_prm.json").write_text(json.dumps(meta, indent=2))
    return meta


class Scorer:
    """A trained PRM, scoring texts at given token positions (or at the last token)."""

    def __init__(self, folder: Path, batch_tokens: int = 32768):
        import torch
        from transformers import AutoTokenizer

        self.gpu = torch.cuda.is_available()
        self.device = "cuda" if self.gpu else "cpu"
        dtype = torch.bfloat16 if self.gpu else torch.float32
        self.body, self.head = _modules(folder / "body", self.device, dtype)
        self.head.load_state_dict(torch.load(folder / "head.pt", map_location=self.device))
        self.head.float()
        self.body.eval()
        self.tok = AutoTokenizer.from_pretrained(folder / "body")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self.batch_tokens = batch_tokens
        self.tokens_read = 0

    def __call__(self, ids: list[list[int]], positions: list[list[int]] | None = None):
        """Scores in (0, 1): for each sequence, one per position (default: its last token)."""
        import torch

        if positions is None:
            positions = [[len(x) - 1] for x in ids]
        out: list[list[float]] = [[] for _ in ids]
        with torch.no_grad():
            for batch in _batches([len(x) for x in ids], self.batch_tokens, None):
                logits = _forward(
                    self.body, self.head, [ids[i] for i in batch], self.pad, self.device, self.gpu
                )
                for j, i in enumerate(batch):
                    out[i] = torch.sigmoid(logits[j, positions[i]]).tolist()
                self.tokens_read += sum(len(ids[i]) for i in batch)
        return out

    def last(self, texts: list[str]) -> list[float]:
        ids = self.tok(texts, add_special_tokens=False)["input_ids"]
        return [s[-1] for s in self(ids)]


# --- beam search ---------------------------------------------------------------------------------


@dataclass
class Beam:
    text: str  # the reply so far
    tokens: int  # tokens generated along this beam
    score: float = 0.0  # the PRM's score of its last step
    done: bool = False


@dataclass
class Search:
    """One problem's search: the beams kept, the finished candidates, and the cost."""

    active: list[Beam] = field(default_factory=lambda: [Beam("", 0)])
    finished: list[Beam] = field(default_factory=list)
    generated: int = 0  # every token generated for this problem, pruned candidates included
    candidates: int = 0  # candidates the PRM scored
    iterations: int = 0


def select(search: Search, candidates: list[Beam], width: int) -> None:
    """After an iteration: move the finished candidates to `search.finished`, and keep the
    `width` best unfinished ones (by PRM score, highest first) as the new active beams. Once at
    least `width` candidates have finished, keep none, which ends this problem's search."""
    # BEGIN SOLUTION
    search.finished += [c for c in candidates if c.done]
    live = sorted((c for c in candidates if not c.done), key=lambda c: -c.score)
    search.active = [] if len(search.finished) >= width else live[:width]
    # END SOLUTION


def answer(search: Search) -> Beam:
    """The finished candidate the PRM scores highest (or the best active beam if none finished)."""
    pool = search.finished or search.active
    return max(pool, key=lambda b: b.score)


def beam_search(
    prompts: list[str],
    generate,
    score,
    n: int,
    expand: int,
    max_tokens: int,
    step_max: int,
    max_iterations: int,
) -> list[Search]:
    """Reward-guided beam search for every prompt at once.

    `generate(texts, ns, caps)` returns, for each text, `ns[i]` continuations of at most
    `caps[i]` tokens that stop after a blank line (Reply objects with text, tokens, finish).
    `score(texts)` returns the PRM's score of each text's last step. The first iteration samples
    `n` first steps; later ones sample `expand` from each of the n // expand kept beams, so every
    iteration generates n candidates per problem, as many as best-of-n has paths.
    """
    width = n // expand
    searches = [Search() for _ in prompts]
    for it in range(max_iterations):
        jobs = [(i, b) for i, s in enumerate(searches) for b in s.active]
        if not jobs:
            break
        ns = [n if it == 0 else expand for _ in jobs]
        caps = [min(step_max, max_tokens - b.tokens) for _, b in jobs]
        replies = generate([prompts[i] + b.text for i, b in jobs], ns, caps)
        cands: list[list[Beam]] = [[] for _ in prompts]
        for (i, b), reps in zip(jobs, replies, strict=True):
            for r in reps:
                c = Beam(b.text + r.text, b.tokens + r.tokens)
                c.done = r.finish == "eos" or c.tokens >= max_tokens
                searches[i].generated += r.tokens
                cands[i].append(c)
        flat = [(i, c) for i in range(len(prompts)) for c in cands[i]]
        scores = score([prompts[i] + c.text for i, c in flat])
        for (_, c), sc in zip(flat, scores, strict=True):
            c.score = sc
        for i, s in enumerate(searches):
            if cands[i]:
                s.iterations += 1
                s.candidates += len(cands[i])
                select(s, cands[i], width)
    return searches
