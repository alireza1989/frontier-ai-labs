# Same as solution/step5.py: nothing to write in this file.
"""Step 5: check for leaks, with 13-word overlaps.

Run with ./run.sh step5. Writes step5_leaks.json to results/.

Searches both training corpora (the filtered top 20% and the raw WET text, every page of
each, not only the tokens the twins saw) for runs of 13 words shared with
  - HellaSwag's validation set (each context joined with each of its four endings), and
  - my own evaluation set: the 3,000 FineWeb-Edu pages that step 4 reports its loss on.
For each pair it reports the pages that share a run, the evaluation texts they touch, and
the share of the corpus's pages affected, even when that is zero.
"""

from __future__ import annotations

import os
import time

import numpy as np

from flab import results_dir, write_result

from . import data, hellaswag, leaks

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"


def rescore(edu: list[str], result: dict) -> dict | None:
    """Each twin's loss on the evaluation pages that share no 13-word run with either corpus.
    It needs the twins' final weights from step 4 (outputs/, not committed)."""
    work = data.DATA / ("twins_small" if SMALL else "twins")
    ckpts = {arm: work / f"{arm}_ckpt.npz" for arm in data.ARMS}
    if not all(p.exists() for p in ckpts.values()):
        return None
    from tokenizers import Tokenizer

    from . import twins
    from .gpt import GPT, GPTConfig

    touched = set()
    for arm in data.ARMS:
        touched |= set(result[arm]["fineweb_edu_eval"]["touched_item_indices"])
    clean = [t for i, t in enumerate(edu) if i not in touched]
    tok = Tokenizer.from_file(str(work / "tokenizer.json"))
    tokens = np.concatenate(twins.encode_docs(tok, clean))
    every_page = np.concatenate(twins.encode_docs(tok, edu))
    out = {
        "pages_without_overlap": len(clean),
        "pages_total": len(edu),
        "tokens_without_overlap": int(len(tokens)),
        "tokens_all_pages": int(len(every_page)),
        "note": "Both losses use every token of their pages, so they compare like with like. The "
        "step 4 numbers use only the first 1 M tokens.",
    }
    for arm in data.ARMS:
        model = GPT(GPTConfig())
        twins.load_weights(ckpts[arm], model)
        out[f"{arm}_loss_without_overlap"] = twins.eval_loss(model, tokens, 512, len(tokens))
        out[f"{arm}_loss_all_pages"] = twins.eval_loss(model, every_page, 512, len(every_page))
    return out


def main() -> None:
    hs = hellaswag.load(data.DATA / "hellaswag" / data.HELLASWAG_FILE, 200 if SMALL else None)
    hs_texts = [ex["ctx"] + " " + e for ex in hs for e in ex["endings"]]  # 4 texts per example
    edu = [
        r["text"]
        for r in data.parquet_rows(data.DATA / "eval" / "fineweb_edu_eval.parquet", ["text"])
    ]
    sets = {"hellaswag": leaks.Index(hs_texts), "fineweb_edu_eval": leaks.Index(edu)}
    sizes = {"hellaswag": len(hs), "fineweb_edu_eval": len(edu)}
    print({k: len(v.keys) for k, v in sets.items()}, "shingles indexed", flush=True)

    result: dict = {"ngram_words": leaks.N, "evaluation_sets": sizes}
    for arm in data.ARMS:
        t0 = time.perf_counter()
        pages = 0
        stat = {
            k: {"pages_with_overlap": 0, "shared_runs": 0, "touched": set(), "examples": []}
            for k in sets
        }
        for d in data.corpus_docs(arm, SMALL):
            pages += 1
            for name, index in sets.items():
                n, owners = index.matches(d["text"])
                if n:
                    s = stat[name]
                    s["pages_with_overlap"] += 1
                    s["shared_runs"] += n
                    s["touched"] |= owners
                    if len(s["examples"]) < 3:
                        s["examples"].append(
                            {"page": d.get("url") or d.get("id", ""), "shared_runs": n}
                        )
        out = {"pages_searched": pages, "seconds": round(time.perf_counter() - t0, 1)}
        for name, s in stat.items():
            touched = sorted(s["touched"])
            # a HellaSwag example is 4 texts (one per ending); an evaluation page is one text
            units = {o // 4 for o in touched} if name == "hellaswag" else set(touched)
            out[name] = {
                "pages_with_overlap": s["pages_with_overlap"],
                "share_of_pages": round(s["pages_with_overlap"] / max(pages, 1), 6),
                "shared_runs": s["shared_runs"],
                "evaluation_items_touched": len(units),
                "share_of_evaluation_items": round(len(units) / sizes[name], 4),
                "first_matching_pages": s["examples"],
            }
            if name == "fineweb_edu_eval":
                out[name]["touched_item_indices"] = sorted(units)
        result[arm] = out
        print(arm, {k: v for k, v in out.items() if k != "seconds"}, flush=True)
    result["fineweb_edu_eval_without_overlap"] = rescore(edu, result)
    print(write_result(OUT / "step5_leaks.json", result))


if __name__ == "__main__":
    main()
