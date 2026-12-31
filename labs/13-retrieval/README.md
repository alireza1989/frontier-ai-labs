# Lab 13 · Build retrieval up one part at a time

Course chapter 25, "Retrieval and memory", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `retrieval`.

This lab builds question answering over a document set one part at a time (BM25, embeddings, rank fusion, a re-ranker, then answers with citations) and measures recall after each part. It then gives an agent search tools over the same corpus and compares it with the fixed pipeline on accuracy, tokens and latency.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Steps 1 to 4 ran on my Mac and their results are committed in `results/`. Step 5 ran on 29 December 2026 on my new Mac (M5 Pro) with `claude-haiku-5-5`, for $0.042; its hand check of 30 answers was done by a language model, not by me (see step 5). Steps 6 to 8 (Tier 1) are not written; they also need API credit. Step 3 also ran with the Qwen3 embedding model on the M5 Pro.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, plus up to $10 of API credit for the answering step. | $0 to 10, 8 to 10 h |
| Tier 1 | About $10 of API credit for agentic search. | about $10, 4 to 6 h |

Steps 1, 2 and 4 ran on an M1 Pro with 16 GB. Step 3's committed run and step 5 ran on an M5 Pro with 48 GB; step 5, apart from retrieving the top 5 chunks, it only makes API calls. No GPU is needed. Tier 1 needs API credit only, so the CPU build of torch is always the one it uses on Linux.

## Setup

```bash
cd labs/13-retrieval
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps
```

Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/. Pinned in `pyproject.toml`: bm25s 0.3.17, sentence-transformers 6.3.0, lancedb 0.42.1, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Steps that call a model read the key from the provider's environment variable, such as `ANTHROPIC_API_KEY`. Never put a key in a file in this repo.

## The corpus and the questions

The corpus is the PostgreSQL 18.7 documentation, one page per HTML file: 1,132 pages and 7,064,603 characters (recorded in `results/step1_corpus.json`), downloaded from ftp.postgresql.org and checked against a SHA-256 hash in `solution/corpus.py`. I chose it because I know it well enough to write questions and judge answers, and its licence allows this use. The course suggests 2,000 to 5,000 pages. Mine is smaller, which makes finding the right page easier, so recall numbers here would be lower on a bigger corpus.

The 100 questions are in `gold/questions.jsonl`: 25 `keyword` (they use the page's own words), 24 `paraphrase` (they avoid them), 26 `code` (exact names such as settings and error codes) and 25 `natural` (how someone would ask). Each has one gold page and a short phrase of evidence that must appear on that page. I wrote them, and committed them with the corpus loader, before any retrieval code existed: the first commit on the lab-13 branch, "the corpus loader and 100 questions with gold pages, before any retrieval code", comes before the chunker, BM25 or anything else. I did not change any question after seeing results.

Two weaknesses of these labels. A question can have more than one good page, and I counted only one. For 56 of the 100 questions the evidence phrase also appears on another page. So recall here is a lower bound on how often a useful page is found. Also, I wrote the questions after reading the corpus, so they lean toward what I thought was findable.

## Steps

Each step runs with `./run.sh <step>`. Times are from the committed result files, on the M1 Pro except where a step says otherwise.

### Tier 0 · Laptop

#### Step 1 · Pick a corpus

Status: ran. Needs: laptop CPU. Run: `./run.sh step1`. Took about 22 s, mostly counting tokens. It downloads the 4 MB archive the first time.

It loads the pages, splits them into chunks of at most 400 tokens (counted with the bge-small tokenizer) with the page title first, and checks every question's label against the text of its gold page. Result: 5,260 chunks, median 363 tokens, largest 400. 100 of 100 labels are fine, meaning the gold page exists and the evidence phrase is on it. This is the course's check that the questions come first; the order is visible in the git history.

#### Step 2 · Keyword baseline

Status: ran. Needs: laptop CPU. Run: `./run.sh step2`. Took 0.7 s.

BM25 from bm25s 0.3.17 with its defaults (k1 1.5, b 0.75) and English stop words removed. Recall@k is the share of the 100 questions with a chunk from the gold page in the top k results. Recall@10 is 85%.

#### Step 3 · Add embeddings

Status: ran with bge-small and Qwen3-Embedding-0.6B, on 30 December 2026 on an M5 Pro. Needs: laptop CPU or MPS (several GB free for Qwen3). Run: `./run.sh step3`. The committed run took 145 s, about 4 s of it for bge-small with its vectors already cached and 141 s for Qwen3-Embedding-0.6B.

Embeds every chunk with BAAI/bge-small-en-v1.5, stores the vectors in LanceDB, searches by cosine distance, and fuses BM25 and dense results with reciprocal rank fusion (RRF, k = 60).

`./run.sh step3 --models bge-small qwen3-0.6b` also tries Qwen/Qwen3-Embedding-0.6B. Status: ran on 30 December 2026 on my new Mac (M5 Pro, 48 GB) in 141 seconds for embedding and search; on the M1 Pro with 16 GB it ran out of memory. Result (`results/step3_embeddings.json`): Qwen3-Embedding-0.6B alone reaches recall@1, @5, @10 and @50 of 66%, 88%, 92% and 95%, and fused with BM25 62%, 87%, 90% and 97%; bge-small gives 65%, 88%, 92% and 96% alone and 61%, 86%, 90% and 98% fused, the same as in its first run. So on these 100 questions the larger model buys nothing measurable: the two differ by at most one question at each cutoff, though at recall@10 alone each finds three questions the other misses. Both fused results beat BM25 alone at recall@10 (90% against 85%), which is the step's check.

#### Step 4 · Add a re-ranker

Status: ran. Needs: laptop CPU or MPS. Run: `./run.sh step4`. Took 24 s, of which re-ranking 100 times 50 chunks was 20 s on MPS.

Takes the fused top 50 (BM25 plus bge-small) and re-orders it with cross-encoder/ms-marco-MiniLM-L6-v2. It can only reorder those 50, so the fused list's recall@50 (98%) is the ceiling.

#### Step 5 · Answer with citations

Status: ran on 29 December 2026 with `claude-haiku-5-5`, 100 answers in about 3 minutes for $0.042. The hand check was done by a language model. Run: `./run.sh step5 --model claude-haiku-5-5`

Shows the model the top 5 chunks from the full pipeline, asks it to answer and cite chunk ids in square brackets, and records every answer, the ids it cited, the tokens and the cost. It stops once the running cost reaches `--budget` (default $5), so the last call can go a little over, and it saves after every answer. The automatic check is only that every cited id was one of the five chunks shown. The course's real check is by hand: read 30 answers against their cited chunks and mark an answer unsupported if any claim is missing from the chunk it cites.

Result (`results/step5_answers.json`): every cited id was one of the five chunks shown, so the automatic check passed. 85 of the 100 answers cite a chunk of the gold page, and the gold page was among the five chunks shown for 88 questions. 3 answers cite nothing. The 100 calls used 278,622 input and 27,308 output tokens. A 3-question check run before it cost $0.0012 (`results/dev_runs.json`), so step 5 cost about $0.043 in all.

The hand check (`results/step5_hand_check.md`) was done by a language model, not by me: it read 30 randomly chosen answers against their cited chunks, and a second model pass spot-checked it. I have not read them myself, so it is weaker than a person's check. By that reading, 25 of the 30 answers are correct, 3 partly and 2 wrong; 22 are fully supported by the chunks they cite, 6 partly, and the 2 wrong ones are refusals that cite nothing. No answer contradicts its chunks, though two state a chunk's claim more broadly or more softly than it does. Both wrong answers are questions whose gold page retrieval did not find (statement_timeout, identity columns), where the model said the sources did not contain the answer instead of guessing.

The answer call asks for temperature 0 with LiteLLM's `drop_params`, so the temperature is left out for models that take none, such as this one, and it allows 2,000 output tokens, because this model thinks before answering by default and the thinking counts against the limit (21 of the 100 answers used more than the 400 the code allowed before). So the answers are sampled at the model's default temperature, and a rerun will not give the same 100 answers. The calls went through a gateway, and the cost is the provider's list price for the tokens used (see `NOTES.md`).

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

Two things I did not expect. First, fusion did worse than embeddings alone (90% against 92% at recall@10, 86% against 88% at recall@5). The course says fusion should beat BM25 alone. It did by 5 points, though the interval includes zero. Fusion lost to embeddings alone mostly on the questions written in everyday words (`natural`: 88% dense, 80% fused). I did not test why; the fused list holds the gold page more often at depth 50 (98% against 96%), so it is the ordering that suffered. I used RRF with k = 60 and did not tune it, since tuning on these 100 questions would bend the result. Second, BM25 is already at 85%, which is a strong baseline. The corpus is small and has its own vocabulary, which suits keyword search.

Recall@10 by question type:

| System | keyword | paraphrase | code | natural |
|---|---|---|---|---|
| BM25 | 100% | 83% | 88% | 68% |
| embeddings alone | 100% | 83% | 96% | 88% |
| fused | 100% | 83% | 96% | 80% |
| fused, re-ranked | 100% | 92% | 100% | 84% |

With 24 to 26 questions per type, one question is about 4 points, so differences of one or two questions mean little. The course expects fusion to help paraphrased questions most; here fusion left `paraphrase` at 83% and only the re-ranker moved it, to 92%.

### Where the final pipeline fails

Six questions are still missed at recall@10: q040, q049, q077, q078, q093 and q096. The pages that ranked first for them are stored in `results/step4_rerank.json` (`top3_pages_of_missed_at_10`). The rank of the gold page per system is in the same file (`first_rank_of_gold_page`). What I make of them:

- Fusion and re-ranking made two of them worse. q096 ("search text for words regardless of their form"; the page says "stemmer dictionaries remove word endings"): BM25 had the gold page first, bge-small third, the fused list 27th and the re-ranked list 18th. The final top results were `textsearch-tables` and `textsearch-intro`, which are reasonable pages for the question. q077 (read access to every table in a schema): bge-small had it 10th (a hit), BM25 not in the top 50, fused 22nd, re-ranked 34th. All three top results were `ddl-schemas`.
- Wording the page does not use. q078 asks how to make a column "count up automatically"; the gold page is on identity columns. BM25 had it 13th, the final pipeline 13th, and the top results were `plpgsql-statements` and `sql-update`.
- More than one valid page. q093 asks how to promote a standby. The gold page is `app-pg-ctl`, never in the top 50 for any system, and the top results (`hot-standby`, `warm-standby-failover`) are fair answers. q049 (how many rows to "sample" for statistics) has gold `runtime-config-query` at rank 14 to 20 everywhere, and its top results (`planner-stats`, `sql-analyze`) are also fair. Both are partly my labels: the evidence phrase of q049 is on 11 pages and q093's on 19.
- Wrong sense of a word. q040 asks how to limit how long a query may run and got `queries-limit` (the SQL LIMIT clause) first. The answer is the `statement_timeout` setting, which no system found in its top 50.
- Exact codes in a long table, a recall@5 miss rather than a recall@10 one. q050 asks about SQLSTATE 40P01. The gold page is the list of all error codes, and its best chunk came 6th in the final pipeline, behind pages that mention serialization failures. It is a hit at 10.
- Chunking and multi-hop. I did not find an example of a chunk boundary splitting an answer, and every question has one gold page, so I have no multi-hop example. Multi-hop is Tier 1.

## Lab checks

The course's success criteria for the whole lab.

- [x] A table of recall for each step, with the gain each part added (above; recall@10 and recall@5).
- [ ] A cost and latency comparison between the fixed pipeline and the agent. Needs Tier 1.
- [ ] A list of failure types with an example of each: chunking, synonyms, exact codes, multi-hop. Synonyms and exact codes have examples above; chunking and multi-hop do not.

## What is not done or not tested

- Tier 1 is not written.
- Qwen3-Reranker-0.6B was not run.
- One corpus, two embedding models, one re-ranker, one set of questions I wrote myself, one run each. No hyperparameter was tuned, on purpose.
- The result files record the commit the code was based on with `-dirty`, because I ran the steps before committing the code that produced them; step 3's was rerun from a clean commit.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. They need no network: RRF against hand-computed scores, recall@k, the chunker (every chunk starts with the title, fits the budget, no text lost), the citation parser, the shape of the questions, that every evidence phrase is on its gold page (skipped until step 1 has downloaded the corpus), and that the committed results carry no home paths and passed their checks. `FLAB_CODE=starter ./run.sh test` runs them on the starter, where the tests of the functions with a `TODO` fail until you fill them in.

## Results

In `results/`, each with the date, hardware, OS, Python version and package versions: `step1_corpus.json`, `step2_bm25.json`, `step3_embeddings.json`, `step4_rerank.json`.

## Where I checked tool behaviour

- bm25s 0.3.17 defaults (k1 1.5, b 0.75, method "lucene"): read from `BM25.__init__` in [bm25s/__init__.py at 0.3.17](https://github.com/xhluca/bm25s/blob/0.3.17/bm25s/__init__.py) and confirmed against the installed package's signature.
- bge-small: its sentence-transformers config has empty prompts, so the retrieval instruction "Represent this sentence for searching relevant passages: " is added to queries by hand, as the [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) says. Documents get no prefix.
- LanceDB 0.42.1: I use `table.search(vector).metric("cosine").limit(k)`. I ran it once on a toy set and the step 3 numbers came out as expected for bge-small, but there is no test of it in `tests/`.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 25
- bm25s: https://github.com/xhluca/bm25s
- OpenSearch: https://opensearch.org/
- pgvector: https://github.com/pgvector/pgvector
- LanceDB: https://github.com/lancedb/lancedb
