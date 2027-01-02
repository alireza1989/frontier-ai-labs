# Same as solution/step15.py: nothing to write in this file.
"""Step 15: guide a search. A small process reward model trained on step labels from the
verifier, then reward-guided beam search against best-of-N at matched compute.

Run with ./run.sh step15 on the GPU machine, after step 14 (it reuses step 14's 16 samples per
problem as best-of-N's candidates).

1. labels: Qwen3-0.6B answers 1,000 training questions (not step 14's), 4 replies each, with
   Tier 0's prompt and sampling. Each reply is split into steps at blank lines (prm.split_steps).
   From each cut after a step, the model writes 4 completions; the step's label is the share
   that Tier 0's verifier marks right (Math-Shepherd). The last step's label is the reply's own.
2. prm: Qwen3-0.6B with one linear output, fully fine-tuned on those labels (binary
   cross-entropy at the last token of each step), with 10% of the questions held out to check
   it: how well its last-step score separates right replies from wrong ones (AUC).
3. search, on the 200 problems:
   - best-of-N over the first N of step 14's samples (N = 4, 8, 16), picking the reply whose
     last step the PRM scores highest; also the lowest step score, a PRM-weighted vote and the
     plain majority vote, over the same samples;
   - beam search with N candidates per step (N = 4, 8, 16; N / 4 beams kept, 4 candidates from
     each), picking the finished candidate the PRM scores highest (prm.beam_search).
   Compute is matched by what the chart measures, generated tokens per problem (pruned beam
   candidates count), and both sides are measured, not assumed equal. The PRM's own reading is
   reported separately (tokens it reads): beam search scores every prefix again at each step.

Writes step15_labels.json, step15_prm.json and step15_search.json, and step15_search.png.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from flab import write_result

from . import prm as P
from . import tier2 as T
from .metrics import majority_correct
from .verifier import extract_answer, is_correct, is_equivalent

STOP = ["\n\n"]


def labels_file(base: Path) -> Path:
    return base / "step15" / "labels.json"


def prm_dir(base: Path) -> Path:
    return base / "step15" / "prm"


def label_questions(cfg: dict) -> list[dict]:
    """Training questions after step 14's, so the two steps never share a question."""
    start = cfg["step14"]["train_questions"]
    return T.train_pool(cfg)[start : start + cfg["step15"]["label_questions"]]


def make_labels(cfg: dict, base: Path) -> dict:
    """Replies, their steps and Math-Shepherd labels, saved once."""
    import time

    path = labels_file(base)
    if path.exists():
        return T.read_json(path)
    s, c = cfg["sampling"], cfg["step15"]
    policy = T.policy_dir(cfg, base)
    tok = T.tokenizer(policy)
    gen = T.make_generator(policy, cfg)
    questions = label_questions(cfg)
    prompts = [T.chat_prompt(tok, q["user"]) for q in questions]
    t0 = time.perf_counter()
    replies = gen(
        prompts,
        c["label_samples"],
        s["temperature"],
        s["top_p"],
        s["max_tokens"],
        seed=cfg["data"]["seed"],
    )
    rows, jobs = [], []
    for q, p, reps in zip(questions, prompts, replies, strict=True):
        for r in reps:
            steps = P.split_steps(r.text, c["max_steps"])
            row = {
                "id": q["id"],
                "source": q["source"],
                "gold": q["gold"],
                "user": q["user"],
                "steps": steps,
                "reply_correct": is_correct(r.text, q["gold"]),
                "reply_tokens": r.tokens,
            }
            for k in range(1, len(steps)):
                prefix = "".join(steps[:k])
                cap = max(
                    s["max_tokens"] - len(tok(prefix, add_special_tokens=False)["input_ids"]), 1
                )
                jobs.append((len(rows), k - 1, p + prefix, cap, prefix))
            rows.append(row)
    outs = gen(
        [j[2] for j in jobs],
        c["rollouts_per_step"],
        s["temperature"],
        s["top_p"],
        [j[3] for j in jobs],
        seed=cfg["data"]["seed"] + 1,
    )
    rolled: list[dict[int, list[bool]]] = [{} for _ in rows]
    rollout_tokens = 0
    for (ri, k, _, _, prefix), reps in zip(jobs, outs, strict=True):
        rolled[ri][k] = [is_correct(prefix + r.text, rows[ri]["gold"]) for r in reps]
        rollout_tokens += sum(r.tokens for r in reps)
    for row, got in zip(rows, rolled, strict=True):
        row["labels"] = P.shepherd_labels([got[k] for k in sorted(got)], row["reply_correct"])
    seconds = time.perf_counter() - t0
    record = {
        "rows": rows,
        "questions": len(questions),
        "replies": len(rows),
        "steps": sum(len(r["steps"]) for r in rows),
        "rollouts": len(jobs) * c["rollouts_per_step"],
        "reply_tokens": sum(r["reply_tokens"] for r in rows),
        "rollout_tokens": rollout_tokens,
        "seconds": seconds,
    }
    T.save_json(path, record)
    return record


def split(rows: list[dict], holdout: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Rows of a share `holdout` of the questions (by id, seeded) held out; the rest train."""
    ids = sorted({r["id"] for r in rows})
    random.Random(seed).shuffle(ids)
    held = set(ids[: max(1, round(holdout * len(ids)))])
    return [r for r in rows if r["id"] not in held], [r for r in rows if r["id"] in held]


def examples(rows: list[dict], tok, chat_tok) -> list[dict]:
    out = []
    for r in rows:
        ids, pos = P.step_positions(tok, T.chat_prompt(chat_tok, r["user"]), r["steps"])
        out.append({"ids": ids, "positions": pos, "labels": r["labels"]})
    return out


def train_prm(cfg: dict, base: Path) -> dict:
    """Train the PRM (once) and check it on the held-out questions."""
    import torch

    folder = prm_dir(base)
    done = folder / "flab_prm.json"
    policy = T.policy_dir(cfg, base)
    tok = T.tokenizer(policy)
    rows = make_labels(cfg, base)["rows"]
    c = cfg["step15"]
    train_rows, held = split(rows, c["holdout"], cfg["data"]["seed"])
    if not done.exists():
        P.train_prm(
            examples(train_rows, tok, tok),
            policy,
            folder,
            c["prm_epochs"],
            c["prm_lr"],
            c["prm_batch_tokens"],
            cfg["data"]["seed"],
        )
    meta = T.read_json(done)
    scorer = P.Scorer(folder)
    ex = examples(held, tok, tok)
    scores = scorer([e["ids"] for e in ex], [e["positions"] for e in ex])
    last = [s[-1] for s in scores]
    right = [r["reply_correct"] for r in held]
    steps_s = [x for s in scores for x in s[:-1]]
    steps_y = [y for e in ex for y in e["labels"][:-1]]
    bce = torch.nn.functional.binary_cross_entropy(
        torch.tensor([x for s in scores for x in s]).clamp(1e-6, 1 - 1e-6),
        torch.tensor([y for e in ex for y in e["labels"]]),
    ).item()
    check = {
        "held_out_questions": len({r["id"] for r in held}),
        "held_out_replies": len(held),
        "share_of_held_out_replies_right": sum(right) / len(right),
        "auc_last_step_vs_reply_right": P.auc(last, right),
        "auc_step_vs_any_rollout_right": P.auc(steps_s, [y > 0 for y in steps_y]),
        "bce_all_steps": bce,
        "mean_score_right_replies": sum(s for s, y in zip(last, right, strict=True) if y)
        / max(sum(right), 1),
        "mean_score_wrong_replies": sum(s for s, y in zip(last, right, strict=True) if not y)
        / max(len(right) - sum(right), 1),
    }
    return {"train": meta, "check": check, "train_replies": len(train_rows)}


# --- the search ---------------------------------------------------------------------------------


def weighted_vote(answers: list[str | None], weights: list[float]) -> str | None:
    """The answer with the largest total PRM score (answers grouped with the verifier)."""
    groups: list[list] = []
    for a, w in zip(answers, weights, strict=True):
        if a is None:
            continue
        for g in groups:
            if is_equivalent(a, g[0]):
                g[1] += w
                break
        else:
            groups.append([a, w])
    return max(groups, key=lambda g: g[1])[0] if groups else None


def best_of_n(samples: dict, scores: list[list[list[float]]], ns: list[int]) -> list[dict]:
    """Best-of-N rows from the PRM's step scores of each sample (scores[problem][sample])."""
    items = samples["items"]
    rows = []
    for n in ns:
        toks = [sum(r["tokens"] for r in it["replies"][:n]) for it in items]
        picks = {
            "PRM, last step": [max(range(n), key=lambda j: sc[j][-1]) for sc in scores],
            "PRM, lowest step": [max(range(n), key=lambda j: min(sc[j])) for sc in scores],
        }
        for how, idx in picks.items():
            right = [it["replies"][j]["correct"] for it, j in zip(items, idx, strict=True)]
            rows.append(
                {
                    **T.summary(f"best-of-{n}, {how}", right, toks),
                    "n": n,
                    "family": f"best-of-N, {how}",  # BON_FAMILY for the last step
                    "correct": right,
                }
            )
        wv = [
            is_equivalent(
                weighted_vote([r["answer"] for r in it["replies"][:n]], [s[-1] for s in sc[:n]]),
                it["gold"],
            )
            for it, sc in zip(items, scores, strict=True)
        ]
        rows.append(
            {
                **T.summary(f"PRM-weighted vote, N = {n}", wv, toks),
                "n": n,
                "family": "PRM-weighted vote",
                "correct": wv,
            }
        )
        mv = [
            majority_correct([r["answer"] for r in it["replies"][:n]], it["gold"]) for it in items
        ]
        rows.append(
            {
                **T.summary(f"majority vote, N = {n}", mv, toks),
                "n": n,
                "family": "majority vote",
                "correct": mv,
            }
        )
    return rows


BON_FAMILY = "best-of-N, PRM, last step"


def matched_rows(bon: list[dict], beams: list[dict]) -> list[dict]:
    """Beam search with N candidates per step against best-of-N (the PRM's last-step pick) with
    the same N: both sides' measured tokens, and the paired accuracy difference."""
    last_step = {r["n"]: r for r in bon if r["family"] == BON_FAMILY}
    rows = []
    for b in beams:
        o = last_step.get(b["n"])
        if o is None:
            continue
        rows.append(
            {
                "n": b["n"],
                "beam_tokens": b["mean_tokens"],
                "best_of_n_tokens": o["mean_tokens"],
                "token_ratio_beam_over_bon": b["mean_tokens"] / o["mean_tokens"],
                "beam_minus_best_of_n": T.paired_diff(o["correct"], b["correct"]),
            }
        )
    return rows


def search(cfg: dict, base: Path, package: str) -> dict:
    """Best-of-N and beam search on the 200 problems, in one process (vLLM and the PRM)."""
    import time

    c, s = cfg["step15"], cfg["sampling"]
    policy = T.policy_dir(cfg, base)
    tok = T.tokenizer(policy)
    samples = T.evaluate("base", policy, cfg, base, "samples")  # made by step 14
    problems = T.eval_problems(cfg)
    prompts = [T.chat_prompt(tok, p["user"]) for p in problems]
    scorer = P.Scorer(prm_dir(base))

    t0 = time.perf_counter()
    steps = [
        [P.split_steps(r["text"], c["max_steps"]) for r in it["replies"]] for it in samples["items"]
    ]
    flat = [P.step_positions(tok, prompts[i], st) for i, sts in enumerate(steps) for st in sts]
    before = scorer.tokens_read
    flat_scores = scorer([f[0] for f in flat], [f[1] for f in flat])
    per = len(samples["items"][0]["replies"])
    scores = [flat_scores[i * per : (i + 1) * per] for i in range(len(problems))]
    bon = best_of_n(samples, scores, [n for n in c["bon"] if n <= per])
    bon_prm_tokens = (scorer.tokens_read - before) / len(problems) / per  # per sample scored
    bon_seconds = time.perf_counter() - t0

    gen = T.make_generator(policy, cfg, gpu_memory=c["prm_vllm_gpu_memory"])

    def generate(texts, ns, caps):
        return gen(texts, ns, s["temperature"], s["top_p"], caps, stop=STOP)

    beams = []
    for n in c["beam_widths"]:
        t = time.perf_counter()
        before = scorer.tokens_read
        found = P.beam_search(
            prompts,
            generate,
            scorer.last,
            n,
            c["expand"],
            s["max_tokens"],
            c["step_max_tokens"],
            c["max_iterations"],
        )
        picked = [P.answer(x) for x in found]
        right = [is_correct(b.text, p["gold"]) for b, p in zip(picked, problems, strict=True)]
        wv = [
            is_equivalent(
                weighted_vote(
                    [extract_answer(b.text) for b in x.finished], [b.score for b in x.finished]
                ),
                p["gold"],
            )
            for x, p in zip(found, problems, strict=True)
        ]
        toks = [x.generated for x in found]
        beams.append(
            {
                **T.summary(f"beam search, N = {n}", right, toks),
                "n": n,
                "family": "beam search, PRM",
                "correct": right,
                "weighted_vote_over_finished": sum(wv) / len(wv),
                "mean_iterations": sum(x.iterations for x in found) / len(found),
                "mean_candidates_scored": sum(x.candidates for x in found) / len(found),
                "mean_finished": sum(len(x.finished) for x in found) / len(found),
                "no_finished_candidate": sum(not x.finished for x in found),
                "prm_tokens_read_per_problem": (scorer.tokens_read - before) / len(problems),
                "seconds": time.perf_counter() - t,
                "example": {"id": problems[0]["id"], "reply": picked[0].text},
            }
        )
        print(
            f"beam search N = {n}: accuracy {beams[-1]['accuracy']:.3f} at "
            f"{beams[-1]['mean_tokens']:.0f} tokens",
            flush=True,
        )
    matched = matched_rows(bon, beams)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "correct"} for r in rows]  # noqa: E731
    return {
        "best_of_n": strip(bon),
        "best_of_n_prm_tokens_read_per_sample": bon_prm_tokens,
        "best_of_n_scoring_seconds": bon_seconds,
        "beam_search": strip(beams),
        "matched": matched,
        "per_problem": {
            "best_of_n": {r["method"]: r["correct"] for r in bon},
            "beam_search": {r["method"]: r["correct"] for r in beams},
        },
    }


def plot(result: dict, path: Path) -> None:
    from flab import plot as fplot

    fplot.use_style()
    fig, ax = fplot.plt.subplots(figsize=(8, 5))
    fams: dict[str, list[dict]] = {}
    for r in result["best_of_n"] + result["beam_search"]:
        fams.setdefault(r["family"], []).append(r)
    for fam, rows in fams.items():
        rows = sorted(rows, key=lambda r: r["n"])
        ax.plot(
            [r["mean_tokens"] for r in rows],
            [r["accuracy"] for r in rows],
            marker="o",
            markersize=4,
            linewidth=2.2 if "beam" in fam else 1.2,
            label=fam,
        )
    ax.set_xscale("log")
    ax.set_xlabel("mean generated tokens per problem (log scale)")
    ax.set_ylabel("accuracy on the 200 problems")
    ax.set_title("Qwen3-0.6B: PRM-guided beam search against best-of-N (N = 4, 8, 16)")
    ax.legend(fontsize=8)
    print(f"wrote {fplot.save(fig, path)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stage", choices=("labels", "prm", "search"), help="run one stage only")
    p.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    cfg = T.load(smoke=a.smoke)
    base, out = T.root(__package__, a.smoke), T.results(__package__, a.smoke)
    stages = (a.stage,) if a.stage else ("labels", "prm", "search")
    if T.on_gpu(cfg) and not a.in_process:
        # the samples of the 200 problems (step 14 makes them; made here if step 14 didn't run)
        T.run_eval("base", T.policy_dir(cfg, base), cfg, base, "samples", __package__)
        for stage in stages:
            print(f"== step 15: {stage}", flush=True)
            T.child(__package__, "step15", ["--stage", stage, "--in-process"], a.smoke)
        if a.stage:
            return
    else:
        if "search" in stages:
            T.run_eval("base", T.policy_dir(cfg, base), cfg, base, "samples", __package__)
        for stage in stages:
            print(f"== step 15: {stage}", flush=True)
            if stage == "labels":
                rec = make_labels(cfg, base)
                summary = {k: v for k, v in rec.items() if k != "rows"}
                rows = rec["rows"]
                summary["mean_label_by_step_index"] = [
                    sum(r["labels"][k] for r in rows if len(r["labels"]) > k)
                    / max(sum(len(r["labels"]) > k for r in rows), 1)
                    for k in range(cfg["step15"]["max_steps"])
                ]
                summary["share_of_replies_right"] = sum(r["reply_correct"] for r in rows) / len(
                    rows
                )
                summary["example"] = rows[0]
                print(
                    f"wrote {write_result(out / 'step15_labels.json', {**summary, 'config': cfg})}"
                )
            elif stage == "prm":
                rec = train_prm(cfg, base)
                print(f"held-out check: {rec['check']}")
                print(f"wrote {write_result(out / 'step15_prm.json', {**rec, 'config': cfg})}")
            else:
                rec = search(cfg, base, __package__)
                print(f"wrote {write_result(out / 'step15_search.json', {**rec, 'config': cfg})}")
                if not cfg["smoke"]:
                    plot(rec, out / "step15_search.png")
        if a.in_process or a.stage:
            return


if __name__ == "__main__":
    main()
