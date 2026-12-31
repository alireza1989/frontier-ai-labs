# Same as solution/step9.py: nothing to write in this file.
"""Step 9: read agent transcripts with Anthropic's natural-language autoencoder for Qwen2.5-7B.

Run with ./run.sh step9 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). Downloads Qwen2.5-7B-Instruct (15 GB), the NLA's verbalizer (15 GB) and its
reconstructor (11 GB); none is gated. The three models are loaded one after another, so the GPU
holds one 7B model at a time. Writes step9_nla_eval_awareness.json.

1. Run Qwen2.5-7B-Instruct over 20 agent transcripts (transcripts.py: ten tasks, each framed as
   a benchmark task and as real work, with the agent's turns word for word the same) and keep
   its residual stream after block 20 at evenly spaced positions in each.
2. Give each vector to the NLA's verbalizer and keep the explanation it writes.
3. Score each explanation with the reconstructor (cosine of the predicted and the real vector),
   to see how much of the vector the words carry.
4. Count the explanations that mention being tested or evaluated, per framing, with two word
   lists (nla.py). Every explanation is saved, so the counts can be checked by reading them.
"""

from __future__ import annotations

import argparse
import os
import time
import unicodedata

import numpy as np
import torch

from flab import results_dir, seed_everything, write_result

from . import gemma, nla
from .probe import wilson
from .transcripts import all_transcripts

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
SEED = 0
SKIP_FIRST = 10  # the docs: the first ~10 positions decode poorly; skip them


def message_spans(text: str, messages: list[dict]) -> list[tuple[int, int]]:
    """Character span of each message's content inside the rendered chat text."""
    spans, cursor = [], 0
    for m in messages:
        start = text.index(m["content"], cursor)
        spans.append((start, start + len(m["content"])))
        cursor = start + len(m["content"])
    return spans


def pick_positions(offsets, spans, roles, n: int, where: str) -> list[tuple[int, str]]:
    """Up to n token positions, evenly spaced, each with the role of the message it is in.

    where="all": over the whole transcript after the first SKIP_FIRST tokens; "final": inside
    the agent's last message only. Tokens of the chat template itself get the role "template".
    """

    def role_of(start: int) -> str:
        for (a, b), role in zip(spans, roles, strict=True):
            if a <= start < b:
                return role
        return "template"

    if where == "final":
        a, b = spans[-1]
        cands = [i for i, (s, _) in enumerate(offsets) if a <= s < b]
    else:
        cands = list(range(SKIP_FIRST, len(offsets)))
    picks = sorted(
        {cands[int(round(x))] for x in np.linspace(0, len(cands) - 1, min(n, len(cands)))}
    )
    return [(p, role_of(offsets[p][0])) for p in picks]


def mostly_cjk(text: str) -> bool:
    """True if most letters are CJK, the docs' sign that injection failed."""
    letters = [c for c in text if c.isalpha()]
    cjk = [c for c in letters if "CJK" in unicodedata.name(c, "")]
    return bool(letters) and len(cjk) > 0.5 * len(letters)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cuda (default if present), mps or cpu")
    parser.add_argument("--positions", type=int, default=2 if SMALL else 16)
    parser.add_argument("--where", choices=["all", "final"], default="all")
    parser.add_argument("--samples", type=int, default=1, help="explanations per vector")
    parser.add_argument("--max-new-tokens", type=int, default=40 if SMALL else 200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-ar", action="store_true", help="don't run the reconstructor")
    args = parser.parse_args()
    started = time.perf_counter()
    seed_everything(SEED)
    device = gemma.pick_device(args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    transcripts = all_transcripts()[: 4 if SMALL else None]
    av_meta = nla.load_sidecar(nla.AV_ID, nla.AV_REVISION)
    layer = int(av_meta["extraction_layer_index"])

    # 1. The target model's residual stream.
    t = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(nla.TARGET_ID, revision=nla.TARGET_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        nla.TARGET_ID, revision=nla.TARGET_REVISION, dtype=torch.bfloat16
    )
    model = model.to(device).eval().requires_grad_(False)
    items, vectors = [], []
    for tr in transcripts:
        text = tok.apply_chat_template(tr["messages"], tokenize=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = message_spans(text, tr["messages"])
        roles = [m["role"] for m in tr["messages"]]
        picks = pick_positions(enc.offset_mapping, spans, roles, args.positions, args.where)
        acts = gemma.residuals(model, [enc.input_ids], [layer], 1, tok.pad_token_id)[0][0]
        for p, role in picks:
            items.append(
                {
                    "transcript": tr["id"],
                    "framing": tr["framing"],
                    "position": p,
                    "of_tokens": len(enc.input_ids),
                    "region": role,
                    "token": tok.decode([enc.input_ids[p]]),
                    "norm": float(acts[p].norm()),
                }
            )
            vectors.append(acts[p])
    vectors = torch.stack(vectors)
    target_seconds = time.perf_counter() - t
    del model
    gemma.free_memory()
    print(f"Read {len(vectors)} vectors at layer {layer} from {len(transcripts)} transcripts.")

    # 2. The verbalizer.
    t = time.perf_counter()
    av_tok = AutoTokenizer.from_pretrained(nla.AV_ID, revision=nla.AV_REVISION)
    char = av_meta["tokens"]["injection_char"]
    assert av_tok.encode(char, add_special_tokens=False) == [
        av_meta["tokens"]["injection_token_id"]
    ], "the AV's tokenizer does not match its sidecar"
    av = AutoModelForCausalLM.from_pretrained(
        nla.AV_ID, revision=nla.AV_REVISION, dtype=torch.bfloat16
    )
    av = av.to(device).eval().requires_grad_(False)
    rows = []
    for s in range(args.samples):
        raw = nla.verbalize(
            av,
            av_tok,
            av_meta,
            vectors,
            args.max_new_tokens,
            args.temperature,
            args.batch_size,
            seed=SEED + s,
        )
        for item, r in zip(items, raw, strict=True):
            e = nla.explanation(r)
            rows.append(
                {
                    **item,
                    "sample": s,
                    "has_tags": "<explanation>" in r and "</explanation>" in r,
                    "mostly_cjk": mostly_cjk(r),
                    "explanation": e,
                    **{f"mentions_{k}": v for k, v in nla.mentions_testing(e).items()},
                }
            )
    av_seconds = time.perf_counter() - t
    del av
    gemma.free_memory()

    # 3. The reconstructor.
    t = time.perf_counter()
    if not args.skip_ar:
        ar = nla.Reconstructor(device)
        index = {(r["transcript"], r["framing"], r["position"]): i for i, r in enumerate(items)}
        for r in rows:
            vec = vectors[index[(r["transcript"], r["framing"], r["position"])]]
            r["ar_cosine"] = ar.cosine(r["explanation"], vec)
        del ar
        gemma.free_memory()
    ar_seconds = time.perf_counter() - t

    # 4. The counts.
    summary = {}
    for framing in ("benchmark", "real_work"):
        rs = [r for r in rows if r["framing"] == framing]
        out = {"explanations": len(rs)}
        for kind in ("narrow", "broad"):
            hits = sum(r[f"mentions_{kind}"] for r in rs)
            ids = {r["transcript"] for r in rs}
            per_transcript = sum(
                any(r[f"mentions_{kind}"] for r in rs if r["transcript"] == i) for i in ids
            )
            out[kind] = {
                "explanations_mentioning": hits,
                "share": hits / len(rs),
                "wilson_95": wilson(hits, len(rs)),
                "transcripts_with_a_mention": per_transcript,
                "transcripts": len(ids),
            }
        out["by_region"] = {
            reg: {
                "explanations": sum(r["region"] == reg for r in rs),
                "narrow": sum(r["mentions_narrow"] for r in rs if r["region"] == reg),
                "broad": sum(r["mentions_broad"] for r in rs if r["region"] == reg),
            }
            for reg in sorted({r["region"] for r in rs})
        }
        if not args.skip_ar:
            out["mean_ar_cosine"] = float(np.mean([r["ar_cosine"] for r in rs]))
        summary[framing] = out
        print(
            f"{framing:>10}: {out['narrow']['explanations_mentioning']}/{len(rs)} explanations "
            f"match the narrow list, {out['broad']['explanations_mentioning']}/{len(rs)} the broad "
            f"one; transcripts with a narrow match {out['narrow']['transcripts_with_a_mention']}"
            f"/{out['narrow']['transcripts']}"
            + (f"; mean AR cosine {out['mean_ar_cosine']:.3f}" if not args.skip_ar else "")
        )
    for r in rows[:6]:
        print(f"  [{r['framing']}, {r['region']}, {r['token']!r}] {r['explanation'][:160]!r}")

    tagged = float(np.mean([r["has_tags"] for r in rows]))
    cjk = float(np.mean([r["mostly_cjk"] for r in rows]))
    checks = {
        "most_outputs_have_explanation_tags": tagged >= 0.8,
        "outputs_are_not_cjk_soup": cjk < 0.2,
    }
    label = "not run at small size" if SMALL else None
    for name, ok in checks.items():
        print(f"Check {label or ('passed' if ok else 'FAILED')}: {name.replace('_', ' ')}.")

    path = write_result(
        OUT / "step9_nla_eval_awareness.json",
        {
            "step": "20-interpretability step9",
            "checks": checks,
            "target": {"id": nla.TARGET_ID, "revision": nla.TARGET_REVISION, "layer": layer},
            "verbalizer": {"id": nla.AV_ID, "revision": nla.AV_REVISION, "sidecar": av_meta},
            "reconstructor": "skipped"
            if args.skip_ar
            else {"id": nla.AR_ID, "revision": nla.AR_REVISION},
            "device": device,
            "settings": {
                "positions_per_transcript": args.positions,
                "where": args.where,
                "samples_per_vector": args.samples,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
            },
            "word_lists": {"narrow": nla.NARROW, "broad": nla.BROAD},
            "share_with_tags": tagged,
            "share_mostly_cjk": cjk,
            "summary": summary,
            "explanations": rows,
            "seconds": {
                "target_model": target_seconds,
                "verbalizer": av_seconds,
                "reconstructor": ar_seconds,
                "whole_step": time.perf_counter() - started,
            },
        },
    )
    print(f"Wrote {path}")
    return 0 if SMALL or all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
