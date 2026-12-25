# Lab 13 · Build retrieval up one part at a time

Course chapter 25, "Retrieval and memory", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `retrieval`.

This lab builds question answering over a document set one part at a time (BM25, embeddings, rank fusion, a re-ranker, then answers with citations) and measures recall after each part. It then gives an agent search tools over the same corpus and compares it with the fixed pipeline on accuracy, tokens and latency.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, plus up to $10 of API credit for the answering step. | $0–10, 8–10 h |
| Tier 1 | About $10 of API credit for agentic search. | about $10, 4–6 h |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/13-retrieval
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: bm25s 0.3.17, sentence-transformers 6.3.0, lancedb 0.42.1, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch (which comes in through sentence-transformers) from PyTorch's own index, so it doesn't download several GB of CUDA libraries. This lab's Tier 1 needs API credit, not a GPU, so the CPU build is the one it always uses.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Pick a corpus

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: Write the 100 questions before you build anything, and record the page that answers each one, so the gold labels don't bend toward your system.

#### Step 2 · Keyword baseline

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: Recall@10 = the share of questions whose answering page appears in the top 10 results. A chunk from the right page counts as a hit.

#### Step 3 · Add embeddings

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step3`

Check: An open embedding model such as Qwen/Qwen3-Embedding-0.6B or BAAI/bge-small-en-v1.5 runs on a laptop. Fusion should beat BM25 alone, especially on paraphrased questions.

#### Step 4 · Add a re-ranker

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step4`

Check: An open cross-encoder such as Qwen/Qwen3-Reranker-0.6B or cross-encoder/ms-marco-MiniLM-L6-v2 works. Re-ranking can only reorder the 50 it is given, so recall@50 caps it.

#### Step 5 · Answer with citations

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step5`

Check: Mark an answer unsupported if any claim in it is missing from the chunk it cites, not only when the whole answer is wrong.

### Tier 1 · Agentic search

#### Step 6 · Give an agent tools

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step6`

#### Step 7 · Compare

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step7`

Check: Use the same model for the fixed pipeline's answer step and the agent, so the comparison is about retrieval.

#### Step 8 · Try multi-hop questions

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step8`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A table of recall@10 for each step, with the gain each part added.
- [ ] A cost and latency comparison between the fixed pipeline and the agent.
- [ ] A list of failure types with an example of each: chunking, synonyms, exact codes, multi-hop.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 25
- bm25s: https://github.com/xhluca/bm25s
- OpenSearch: https://opensearch.org/
- pgvector: https://github.com/pgvector/pgvector
- LanceDB: https://github.com/lancedb/lancedb
