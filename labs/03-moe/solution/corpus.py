"""The text steps 2 and 3 feed to OLMoE: four domains, cut into windows of equal length.

- code: the Python solutions of all 974 MBPP problems (CC BY 4.0).
- english, german: the 3,003 sentences of the WMT14 news test set (newstest2014), in
  English and in German, which are translations of each other. German takes more
  tokens per sentence, so the same number of tokens covers fewer German sentences, and
  the two domains' windows hold the same news only in part.
- math: problems and worked solutions from the MATH test set (MIT), which write their
  formulas in LaTeX, taking one problem from each of its seven subjects in turn. It
  stands in for the brief's "your own domain documents"; add your own with --add-domain.

Each domain's documents are joined into one text, tokenized, and cut into windows of a
fixed number of tokens. Every domain gives the same number of windows, so every domain
contributes the same number of tokens: the check before any claim about domains.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

# repo, revision (the commit I read on 2026-12-26), Parquet files
MBPP = (
    "google-research-datasets/mbpp",
    "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    [f"full/{s}-00000-of-00001.parquet" for s in ("train", "test", "validation", "prompt")],
)
WMT14 = (
    "wmt/wmt14",
    "b199e406369ec1b7634206d3ded5ba45de2fe696",
    ["de-en/test-00000-of-00001.parquet"],
)
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
MATH = (
    "EleutherAI/hendrycks_math",
    "21a5633873b6a120296cce3e2df9d5550074f4a3",
    [f"{s}/test-00000-of-00001.parquet" for s in MATH_SUBJECTS],
)
DOMAINS = ("code", "english", "german", "math")
LANGUAGES = {"english": "en", "german": "de"}  # the keys of WMT14's translation column


def read_parquet(repo: str, revision: str, filename: str) -> list[dict]:
    """The rows of one Parquet file of a Hugging Face dataset, downloaded on first use."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    return pq.read_table(path).to_pylist()


def code_documents(rows: Sequence[dict]) -> list[str]:
    """MBPP's solutions, with Windows line endings made Unix ones."""
    return [r["code"].replace("\r\n", "\n").strip() for r in rows]


def news_documents(rows: Sequence[dict], language: str) -> list[str]:
    """One sentence of the news test set per document, in the given language."""
    return [r["translation"][language].strip() for r in rows]


def math_documents(subjects: Sequence[Sequence[dict]]) -> list[str]:
    """Problem and solution, one problem from each subject in turn."""
    out = []
    for i in range(max(len(rows) for rows in subjects)):
        for rows in subjects:
            if i < len(rows):
                out.append(f"Problem: {rows[i]['problem']}\nSolution: {rows[i]['solution']}")
    return out


def folder_documents(folder: Path) -> list[str]:
    """Every .txt and .md file in a folder (not its subfolders), in name order."""
    files = sorted(p for p in folder.iterdir() if p.suffix in (".txt", ".md") and p.is_file())
    if not files:
        raise SystemExit(f"{folder} has no .txt or .md files.")
    return [p.read_text(encoding="utf-8").strip() for p in files]


def load_documents(domain: str) -> list[str]:
    if domain == "code":
        repo, rev, files = MBPP
        return code_documents([r for f in files for r in read_parquet(repo, rev, f)])
    if domain in ("english", "german"):
        repo, rev, files = WMT14
        return news_documents(read_parquet(repo, rev, files[0]), LANGUAGES[domain])
    if domain == "math":
        repo, rev, files = MATH
        return math_documents([read_parquet(repo, rev, f) for f in files])
    raise ValueError(f"unknown domain {domain!r}")


def separator(domain: str) -> str:
    """What goes between two documents: a blank line, except between the sentences of
    the news set, which follow each other within an article."""
    return "\n" if domain in ("english", "german") else "\n\n"


def windows(
    documents: Sequence[str], sep: str, encode: Callable[[str], list[int]], length: int, count: int
) -> np.ndarray:
    """count windows of exactly `length` tokens from the documents joined by sep:
    an int array of shape (count, length).

    Tokenize the joined text once, cut it into consecutive windows that don't overlap,
    and keep the first count. Raise ValueError if the text has fewer tokens than
    count * length, so no domain can end up with fewer tokens than another.
    """
    # BEGIN SOLUTION
    ids = encode(sep.join(documents))
    need = count * length
    if len(ids) < need:
        raise ValueError(f"only {len(ids):,} tokens, need {need:,}")
    return np.asarray(ids[:need], dtype=np.int64).reshape(count, length)
    # END SOLUTION


def build(
    domains: dict[str, list[str]],
    separators: dict[str, str],
    encode: Callable[[str], list[int]],
    length: int,
    count: int,
) -> dict[str, np.ndarray]:
    """Windows for every domain, the same count of the same length for each."""
    out = {}
    for d, docs in domains.items():
        try:
            out[d] = windows(docs, separators[d], encode, length, count)
        except ValueError as err:
            raise ValueError(f"domain {d!r}: {err}") from err
    return out
