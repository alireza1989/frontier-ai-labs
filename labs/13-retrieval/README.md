# Lab 13 · Build retrieval up one part at a time

Course chapter 25, "Retrieval and memory", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `retrieval`.

This lab builds question answering over a document set one part at a time (BM25, embeddings, rank fusion, a re-ranker, then answers with citations) and measures recall after each part. It then gives an agent search tools over the same corpus and compares it with the fixed pipeline on accuracy, tokens and latency.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Steps 1 to 4 ran on my Mac and their results are committed in `results/`. Step 5 is written and not run: it calls a paid model API. Steps 6 to 8 (Tier 1) are not written; they also need API credit. The Qwen3 embedding model in step 3 is written and was not run, see below.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, plus up to $10 of API credit for the answering step. | $0 to 10, 8 to 10 h |
| Tier 1 | About $10 of API credit for agentic search. | about $10, 4 to 6 h |

Everything I ran used an M1 Pro with 16 GB, CPU and MPS. No GPU is needed. Tier 1 needs API credit only, so the CPU build of torch is always the one it uses on Linux.

## Setup

```bash
cd labs/13-retrieval
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps
```

Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/. Pinned in `pyproject.toml`: bm25s 0.3.17, sentence-transformers 6.3.0, lancedb 0.42.1, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Steps that call a model read the key from the provider's environment variable, such as `ANTHROPIC_API_KEY`. Never put a key in a file in this repo.

## The corpus and the questions

The corpus is the PostgreSQL 18.7 documentation, one page per HTML file: 1,132 pages and 7.1 million characters, downloaded from ftp.postgresql.org and checked against a SHA-256 hash in `solution/corpus.py`. I chose it because I know it well enough to write questions and judge answers, and its licence allows this use. The course suggests 2,000 to 5,000 pages. Mine is smaller, which makes finding the right page easier, so recall numbers here would be lower on a bigger corpus.

The 100 questions are in `gold/questions.jsonl`: 25 `keyword` (they use the page's own words), 24 `paraphrase` (they avoid them), 26 `code` (exact names such as settings and error codes) and 25 `natural` (how someone would ask). Each has one gold page and a short phrase of evidence that must appear on that page. I wrote them, and committed them with the corpus loader, before any retrieval code existed: the first commit on the lab-13 branch, "the corpus loader and 100 questions with gold pages, before any retrieval code", comes before the chunker, BM25 or anything else. I did not change any question after seeing results.

Two weaknesses of these labels. A question can have more than one good page, and I counted only one. For 56 of the 100 questions the evidence phrase also appears on another page. So recall here is a lower bound on how often a useful page is found. Also, I wrote the questions after reading the corpus, so they lean toward what I thought was findable.

## Steps

Each step runs with `./run.sh <step>`. Times are from the committed result files, on the M1 Pro.

### Tier 0 · Laptop

#### Step 1 · Pick a corpus

Status: ran. Needs: laptop CPU. Run: `./run.sh step1`. Took 22 s, mostly counting tokens. It downloads the 4 MB archive the first time.

It loads the pages, splits them into chunks of at most 400 tokens (counted with the bge-small tokenizer) with the page title first, and checks every question's label against the text of its gold page. Result: 5,260 chunks, median 363 tokens, largest 400. 100 of 100 labels are fine, meaning the gold page exists and the evidence phrase is on it. This is the course's check that the questions come first; the order is visible in the git history.

#### Step 2 · Keyword baseline

Status: ran. Needs: laptop CPU. Run: `./run.sh step2`. Took 0.7 s.

BM25 from bm25s 0.3.17 with its defaults (k1 1.5, b 0.75) and English stop words removed. Recall@k is the share of the 100 questions with a chunk from the gold page in the top k results. Recall@10 is 85%.

#### Step 3 · Add embeddings

Status: ran with bge-small only. Needs: laptop CPU or MPS. Run: `./run.sh step3`. Took 9 s with the vectors already cached; embedding the 5,260 chunks the first time took about a minute (judging by file times; I did not time it separately).

Embeds every chunk with BAAI/bge-small-en-v1.5, stores the vectors in LanceDB, searches by cosine distance, and fuses BM25 and dense results with reciprocal rank fusion (RRF, k = 60).

`./run.sh step3 --models bge-small qwen3-0.6b` also tries Qwen/Qwen3-Embedding-0.6B. Status: not run. I started it with batch size 16 and then 4. Both times my Mac ran out of free memory (swap at 7.6 of 8 GB, other apps open) and the process got 29 CPU seconds in 8.5 minutes, so I stopped it. It needs a machine with several GB free; it is in `gpu/BACKLOG.md`.

#### Step 4 · Add a re-ranker

Status: ran. Needs: laptop CPU or MPS. Run: `./run.sh step4`. Took 24 s, of which re-ranking 100 times 50 chunks was 20 s on MPS.

Takes the fused top 50 (BM25 plus bge-small) and re-orders it with cross-encoder/ms-marco-MiniLM-L6-v2. It can only reorder those 50, so the fused list's recall@50 (98%) is the ceiling.

#### Step 5 · Answer with citations

Status: not run yet. Needs: laptop and an API key. Run: `./run.sh step5 --model <litellm model id>`

Shows the model the top 5 chunks from the full pipeline, asks it to answer and cite chunk ids in square brackets, and records every answer, the ids it cited, the tokens and the cost. It stops before going over `--budget` (default $5). The automatic check is only that every cited id was one of the five chunks shown. The course's real check is by hand: read 30 answers against their cited chunks and mark an answer unsupported if any claim is missing from the chunk it cites. That has not been done.

Expected cost: about 100 calls of roughly 2,500 input tokens and 150 output tokens, so 0.25 M input and 0.015 M output tokens in all. That is under $1 for any small hosted model, and I will say the real figure once a model is chosen. It is in `gpu/BACKLOG.md` with the other steps that wait for a key.

### Tier 1 · Agentic search

Steps 6 (give an agent tools), 7 (compare) and 8 (try multi-hop questions) are not written and not run. They need about $10 of API credit and a model id from me.

## What the results show

Recall on the 100 questions. These numbers are from `results/step4_rerank.json` and `results/step2_bm25.json`.

| System | recall@1 | recall@5 | recall@10 | recall@50 |
|---|---|---|---|---|
| BM25 | 50% | 78% | 85% | 95% |
| bge-small embeddings alone | 65% | 88% | 92% | 96% |
| BM25 + bge-small, fused by RRF | 61% | 86% | 90% | 98% |
| fused, then re-ranked | 62% | 88% | 94% | 98% |

What each part added at recall@10, with a 95% bootstrap interval for the difference (resampling questions; with 100 questions these intervals are wide):

- Embeddings alone over BM25: +7 points. 9 questions gained, 2 lost (+1 to +14).
- Fusing BM25 with embeddings over BM25 alone: +5 points. 8 gained, 3 lost (-1 to +12). The interval includes zero.
- Re-ranking over the fused list: +4 points. 4 gained, 0 lost (+1 to +8).
- The whole pipeline over BM25: +9 points.

Two things I did not expect. First, fusion did worse than embeddings alone (90% against 92% at recall@10, 86% against 88% at recall@5). The course says fusion should beat BM25 alone, and it did, but here BM25 pulled the fused list down on the questions written in everyday words (`natural`: 88% dense, 80% fused). I used RRF with k = 60 and did not tune it, since tuning on these 100 questions would bend the result. Second, BM25 is already at 85%, which is a strong baseline. The corpus is small and has its own vocabulary, which suits keyword search.

Recall@10 by question type:

| System | keyword | paraphrase | code | natural |
|---|---|---|---|---|
| BM25 | 100% | 83% | 88% | 68% |
| embeddings alone | 100% | 83% | 96% | 88% |
| fused | 100% | 83% | 96% | 80% |
| fused, re-ranked | 100% | 92% | 100% | 84% |

With 24 to 26 questions per type, one question is about 4 points, so differences of one or two questions mean little. The course expects fusion to help paraphrased questions most; here fusion left `paraphrase` at 83% and only the re-ranker moved it, to 92%.

### Where the final pipeline fails

Six questions are still missed at recall@10: q040, q049, q077, q078, q093 and q096. I looked at what ranked first for the ones below.

- Wording the page does not use (synonyms). q078 asks how to make a column "count up automatically"; the gold page is on identity columns and the top results were `plpgsql-statements` and `sql-update`. q096 asks for words "regardless of their form" and the page says "stemmer dictionaries remove word endings". q049 asks how many rows to "sample" and the page is about `default_statistics_target`.
- More than one valid page. q093 asks how to promote a standby; the gold page is `app-pg-ctl`, but the top results were `hot-standby` and `warm-standby-failover`, which are fair answers. The same goes for q077 (top results all `ddl-schemas`, which covers schema privileges). These are partly my labelling, not purely retrieval errors.
- Wrong sense of a word. q040 asks how to limit how long a query may run and got `queries-limit` (the SQL LIMIT clause) first. The answer is the `statement_timeout` setting.
- Exact codes in a long table. q050 asks about SQLSTATE 40P01. The gold page is the list of all error codes; the gold page's best chunk came 6th, behind pages that mention serialization failures.
- Chunking and multi-hop. I did not find an example of a chunk boundary splitting an answer, and the 100 questions have no multi-hop question (they each have one gold page), so I have no example of those two failure types. The multi-hop questions are Tier 1.

## Lab checks

The course's success criteria for the whole lab.

- [x] A table of recall for each step, with the gain each part added (above; recall@10 and recall@5).
- [ ] A cost and latency comparison between the fixed pipeline and the agent. Needs Tier 1.
- [ ] A list of failure types with an example of each: chunking, synonyms, exact codes, multi-hop. Synonyms and exact codes have examples above; chunking and multi-hop do not.

## What is not done or not tested

- Step 5 has not run, so there are no answers, no cost and no hand check.
- Tier 1 is not written.
- Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B were not run.
- One corpus, one embedding model, one re-ranker, one set of questions I wrote myself, one run each. No hyperparameter was tuned, on purpose.
- The result files record the commit the code was based on with `-dirty`, because I ran the steps before committing the code that produced them.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. They need no network: RRF against hand-computed scores, recall@k, the chunker (every chunk starts with the title, fits the budget, no text lost), the citation parser, the shape of the questions, that every evidence phrase is on its gold page (skipped until step 1 has downloaded the corpus), and that the committed results carry no home paths and passed their checks. `FLAB_CODE=starter ./run.sh test` runs them on the starter, where the tests of the functions with a `TODO` fail until you fill them in.

## Results

In `results/`, each with the date, hardware, OS, Python version and package versions: `step1_corpus.json`, `step2_bm25.json`, `step3_embeddings.json`, `step4_rerank.json`.

## Where I checked tool behaviour

- bm25s 0.3.17 defaults (k1 1.5, b 0.75, method "lucene"): read from `bm25s.BM25.__init__` in the installed package.
- bge-small: its sentence-transformers config has empty prompts, so the retrieval instruction "Represent this sentence for searching relevant passages: " is added to queries by hand, as the [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) says. Documents get no prefix.
- LanceDB 0.42.1 `table.search(vector).metric("cosine")`: checked by running it on a toy set.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 25
- bm25s: https://github.com/xhluca/bm25s
- OpenSearch: https://opensearch.org/
- pgvector: https://github.com/pgvector/pgvector
- LanceDB: https://github.com/lancedb/lancedb
