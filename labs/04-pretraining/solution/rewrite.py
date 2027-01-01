"""Step 8's rewriting: cut filtered pages into chunks, have a small open instruct model rewrite
each chunk as an FAQ or a tutorial, and build three training mixes with equal tokens.

The model is Qwen2.5-1.5B-Instruct (Apache 2.0, not gated on Hugging Face), pinned to a commit,
run with vLLM's offline batch API (`LLM.chat`, checked in vllm/entrypoints/llm.py at v0.36.0:
https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/llm.py). Even chunks
become FAQs and odd chunks tutorials. With FLAB_SMALL=1 there is no vLLM (it needs an NVIDIA
GPU), and a stand-in that only reformats the text checks the rest of the code.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MAX_WORDS = 350  # per chunk, so a chunk and its rewrite fit easily in the model's context
MAX_NEW_TOKENS = 768
TEMPERATURE, TOP_P = 0.7, 0.9

PROMPTS = {
    "faq": (
        "Rewrite the text below as a list of questions and answers (an FAQ) that covers what "
        "the text says. Keep the facts of the text and add no facts that are not in it. Write "
        "plain English. Reply with the FAQ only.\n\nText:\n{text}"
    ),
    "tutorial": (
        "Rewrite the text below as a short tutorial that teaches what the text says, step by "
        "step, to a student. Keep the facts of the text and add no facts that are not in it. "
        "Write plain English. Reply with the tutorial only.\n\nText:\n{text}"
    ),
}


def chunks(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Cut a page into pieces of at most `max_words` words, at line breaks, keeping them.

    FineWeb's text separates paragraphs with single line breaks, so each line is a paragraph
    (or a list item or a heading). Whole lines are packed into a chunk until the next one would
    pass `max_words`, and a chunk's lines are joined with the same line breaks the page had, so
    the original text in step 8's mixes is formatted like the validation pages and the rewrites.
    Only a single line longer than `max_words` is cut, at word boundaries. Chunks that are only
    whitespace are dropped.

    The first run of step 8 (31 December 2026) used a version that looked for paragraphs at
    blank lines and joined their words with spaces. FineWeb has no blank lines, so every chunk
    lost all of its line breaks; the README describes what that did to the result.
    """
    # BEGIN SOLUTION
    out, current, n = [], [], 0

    def flush() -> None:
        nonlocal current, n
        if current:
            out.append("\n".join(current))
        current, n = [], 0

    for line in text.split("\n"):
        words = line.split()
        if len(words) > max_words:
            # A line too long for one chunk: its full pieces become chunks of their own, and the
            # rest carries on as a shorter line.
            flush()
            while len(words) > max_words:
                out.append(" ".join(words[:max_words]))
                words = words[max_words:]
            if not words:
                continue
            line = " ".join(words)
        if n + len(words) > max_words:
            flush()
        current.append(line)
        n += len(words)
    flush()
    return [c for c in out if c.strip()]
    # END SOLUTION


def style(i: int) -> str:
    return "faq" if i % 2 == 0 else "tutorial"


def fake_rewrite(text: str, kind: str) -> str:
    """The FLAB_SMALL=1 stand-in for the model: the same words, in an FAQ or tutorial frame.
    It only exists so the smoke run can check the mixing and the training."""
    first = text.split(".")[0][:80]
    if kind == "faq":
        return f"Q: What does this say about {first}?\nA: {text}"
    return f"Tutorial: {first}\n\nStep 1. {text}"


def generate(texts: list[str], out: Path, backend: str, batch: int = 4096, seed: int = 0) -> dict:
    """Rewrite texts[i] in style(i), appending {"i", "style", "text", ...} lines to `out`.
    Lines already in `out` are kept and skipped, so a stopped run resumes. Returns counts."""
    done = set()
    if out.exists():
        done = {json.loads(line)["i"] for line in out.read_text().splitlines()}
    todo = [i for i in range(len(texts)) if i not in done]
    stats = {"chunks": len(texts), "already_done": len(done), "input_tokens": 0, "output_tokens": 0}
    stats |= {"truncated": 0, "seconds": 0.0}
    if not todo:
        return stats
    llm = sampling = None
    if backend == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=MODEL,
            revision=REVISION,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.9,
            seed=seed,
        )
        sampling = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out.open("a") as f:
        for start in range(0, len(todo), batch):
            ids = todo[start : start + batch]
            if backend == "vllm":
                convs = [
                    [{"role": "user", "content": PROMPTS[style(i)].format(text=texts[i])}]
                    for i in ids
                ]
                results = llm.chat(convs, sampling, use_tqdm=False)
                rows = [
                    {
                        "i": i,
                        "style": style(i),
                        "text": r.outputs[0].text.strip(),
                        "input_tokens": len(r.prompt_token_ids),
                        "output_tokens": len(r.outputs[0].token_ids),
                        "finish_reason": r.outputs[0].finish_reason,
                    }
                    for i, r in zip(ids, results, strict=True)
                ]
            else:
                rows = [
                    {"i": i, "style": style(i), "text": fake_rewrite(texts[i], style(i))}
                    | {"input_tokens": 0, "output_tokens": 0, "finish_reason": "stop"}
                    for i in ids
                ]
            for r in rows:
                f.write(json.dumps(r) + "\n")
                stats["input_tokens"] += r["input_tokens"]
                stats["output_tokens"] += r["output_tokens"]
                stats["truncated"] += r["finish_reason"] == "length"
            f.flush()
            elapsed = time.perf_counter() - t0
            print(
                f"rewrote {start + len(ids):,} of {len(todo):,} chunks, "
                f"{stats['output_tokens'] / elapsed:,.0f} output tokens/s",
                flush=True,
            )
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    return stats


def read_rewrites(path: Path) -> dict[int, str]:
    return {r["i"]: r["text"] for r in map(json.loads, path.read_text().splitlines())}


def take(pieces: list[np.ndarray], start: int, n: int) -> tuple[np.ndarray, int]:
    """The first n tokens of pieces[start:], joined, and the index of the piece after the last
    one used. Raises if there are not n tokens."""
    got, used, j = [], 0, start
    while used < n:
        if j >= len(pieces):
            raise ValueError(f"only {used:,} tokens from piece {start} on, need {n:,}")
        got.append(pieces[j])
        used += len(pieces[j])
        j += 1
    return (np.concatenate(got)[:n] if got else np.zeros(0, np.uint16)), j


def mix(original: list[np.ndarray], rewritten: list[np.ndarray], share: float, total: int) -> dict:
    """A training stream of exactly `total` tokens, round(share * total) of them rewritten.

    original[i] and rewritten[i] are the same chunk before and after rewriting. The rewritten
    part takes chunks from the start; the original part takes chunks after the last rewritten
    one, so no chunk appears in both forms. share 0 is all original text from the start,
    share 1 all rewritten. Returns {"tokens", "rewritten_tokens", "original_tokens"}; the
    training loop shuffles its blocks, so the two parts are mixed in training.
    """
    # BEGIN SOLUTION
    n_rew = round(share * total)
    rew, next_chunk = take(rewritten, 0, n_rew)
    orig, _ = take(original, next_chunk, total - n_rew)
    return {
        "tokens": np.concatenate([rew, orig]).astype(np.uint16),
        "rewritten_tokens": len(rew),
        "original_tokens": len(orig),
    }
    # END SOLUTION
