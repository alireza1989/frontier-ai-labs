# Lab 13 · Build retrieval up one part at a time

Course chapter 25, "Retrieval and memory", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `retrieval`.

This lab builds question answering over a document set one part at a time (BM25, embeddings, rank fusion, a re-ranker, then answers with citations) and measures recall after each part. It then gives an agent search tools over the same corpus and compares it with the fixed pipeline on accuracy, tokens and latency.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Steps 1 to 4 ran on my Mac and their results are committed in `results/`. Step 5 ran on 29 December 2026 on my new Mac (M5 Pro) with `claude-haiku-5-5`, for $0.042; its hand check of 30 answers was done by a language model, not by me (see step 5). Step 3 also ran with the Qwen3 embedding model on the M5 Pro. Tier 1 (steps 6 to 8, agentic search) ran on 1 January 2027 (UTC, the date in the result files) on the M5 Pro with the same `claude-haiku-5-5`, for $0.18 in all ($0.1847), dry runs included. Its hand checks were also done by a language model, and the 20 multi-hop questions of step 8 were written by a language model.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, plus up to $10 of API credit for the answering step. | $0 to 10, 8 to 10 h |
| Tier 1 | About $10 of API credit for agentic search. | about $10, 4 to 6 h |

Steps 1, 2 and 4 ran on an M1 Pro with 16 GB. Step 3's committed run and steps 5 to 8 ran on an M5 Pro with 48 GB; apart from retrieval, which runs the Tier 0 models on the laptop, steps 5 to 8 only make API calls. No GPU is needed. Tier 1 needs API credit only, so the CPU build of torch is always the one it uses on Linux. The course estimates about $10 for Tier 1; with `claude-haiku-5-5` at $0.10 and $0.50 per million input and output tokens it cost $0.18.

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

All three steps call a paid API and take a litellm model id with `--model`; use step 5's, `claude-haiku-5-5`, so that the answer model is the same and only retrieval differs. Each prints a cost estimate before it starts, stops once the running cost reaches `--budget` (default $5), and records the model id, the tokens and the dollars of every call. `--limit N` runs only the first N questions and writes to `outputs/dry/` instead of `results/`, which is how I did the 3-question dry run first (`results/dev_runs.json`).

#### Step 6 · Give an agent tools

Status: ran on 1 January 2027 with `claude-haiku-5-5`, six questions in 29 s, model loading included, for $0.0065. Run: `./run.sh step6 --model claude-haiku-5-5`

The agent (`solution/agent.py`) is a plain loop around the model's tool calls, with three tools (`solution/tools.py`):

- `search(query)` runs the best Tier 0 pipeline (BM25 and bge-small fused by RRF, then re-ranked) on the agent's own query and returns the top 5 chunks, each after its id in square brackets. That is exactly what the fixed pipeline shows the model, so one search with the question itself gives the agent the fixed pipeline's view.
- `read_page(page, start)` returns a page's chunks in order, three at a time, with a header saying how many chunks the page has.
- `grep(pattern)` finds lines matching a case-insensitive regular expression anywhere in the corpus and returns up to 20, each after its chunk id, plus how many matched in all. It skips each chunk's title line, or a pattern matching a page title would match every chunk of that page.

The model can call them as often as it likes, several at once if it wants, until it answers without a tool call. Two caps limit each run: 10 model calls that may use tools, and 100,000 input and output tokens summed over the calls. After a cap, one more call with tools switched off (`tool_choice="none"`) asks for an answer from what it has found, so every question gets an answer. The system prompt asks it to cite chunk ids as step 5's does, to cite only ids its tools showed it, and to say so if the documentation does not have the answer. The answer call uses the same settings as step 5's (temperature 0 with `drop_params`, so this model samples at its default; at most 2,000 output tokens per call).

Step 6 runs the agent on the six questions whose gold page the Tier 0 pipeline did not have in its top 10 (step 4) and prints every tool call. Result (`results/step6_agent.json`): all six answers cite the gold page. For q040 (limit how long a query may run) it searched for `statement_timeout` by name, which the question never mentions; for q078 ("count up automatically") it searched for identity columns and `serial`; for q093 (promote a standby) a grep for `pg_ctl promote|pg_promote` found the `pg_ctl` page the pipeline never ranked. It needed two or three tool calls each. I ran this step twice, because I changed the citation parser after the first run (one answer put two ids in one bracket). The first run got 4 of 6: it cited other fair pages for q093 and q096. The parser change did not cause the difference; the answers are sampled, so a rerun can differ.

#### Step 7 · Compare

Status: ran on 1 January 2027 with `claude-haiku-5-5`, 100 questions in 8 minutes for $0.135. The hand check of 30 answers per approach was done by a language model. Run: `./run.sh step7 --model claude-haiku-5-5`

For each of the 100 questions it runs the fixed pipeline (the top 5 chunks and one answer call, the code of step 5) and then the agent, and records both answers, the chunk ids each was shown, the tokens, the dollars and the seconds from the question to the answer, retrieval and tool time included. The models are warmed up first, so the first question's time does not include loading them. Accuracy is graded as in step 5: automatically, whether the answer cites a chunk of the gold page, and by hand for the same 30 random questions as step 5's hand check (`results/step7_hand_check.md`). The step checks that the model id is step 5's. `./run.sh step7 --rescore` recomputes the automatic checks from the saved answers without calling the API; I used it after teaching the citation parser to read several ids in one bracket (`[a.html#1, b.html#0]`), which four of the agent's answers used. The parser reads all of step 5's answers the same way as before, and in step 7 it changed no hit: only the citation lists of q037, q038, q084 and q097 parse differently.

The fixed pipeline here is a fresh run, not step 5's answers, because step 5 did not time each question. Its top 5 chunks were the same as step 5's for all 100 questions, and it used the same 278,622 input tokens; its answers are new samples.

Result (`results/step7_compare.json`, `results/step7_hand_check.md`):

| | cites the gold page (of 100) | correct in the hand check (of 30) | input tokens per question (mean) | output tokens per question (mean) | dollars per question (mean) | seconds per question (median / mean / max) |
|---|---|---|---|---|---|---|
| fixed pipeline | 85 | 26 (2 partly, 2 wrong) | 2,786 | 268 | $0.00041 | 1.4 / 1.6 / 4.7 |
| agent | 99 | 30 | 7,010 | 467 | $0.00093 | 2.7 / 3.1 / 8.8 |

- The agent cited the gold page for 14 questions the fixed pipeline missed and lost none: +14 points, with a 95% bootstrap interval of +8 to +21. Its only miss, q093 (promote a standby), cites `warm-standby` pages, which also answer it (one of my two-valid-pages labels from step 4).
- It cost 2.3 times as much per question and took about twice as long, because each answer needs at least two model calls (2.16 on average) and each call resends the history. The most expensive question used 32,728 input tokens, far under the 100,000 cap; no run hit either cap. The code does not ask for prompt caching, and the costs count every input token at the full price; caching the resent history would cut the agent's cost.
- It searched little: 88 of 100 runs were one round of tool calls and then the answer. It made 146 searches, 40 greps and 8 `read_page` calls in all (1.94 tool calls per question; 23 questions used one call, 65 used two, the rest three to five).
- By type, the agent cited the gold page for 25 of 25 keyword, 24 of 24 paraphrase, 26 of 26 code and 24 of 25 natural questions; the fixed pipeline for 24, 19, 24 and 18. 11 of the 14 gains are on paraphrase (5) and natural (6) questions, where the agent rewrites the question in the documentation's words before searching; the other three are one keyword question (q023) and two code questions (q050, q051). In 3 of the 14 (q023, q051, q098) the fixed pipeline had been shown the gold page and cited another, so those gains are about citing, not retrieval (`gained_where_fixed_was_shown_all_gold_pages` in the summary).
- In the hand check the agent answered all 30 correctly, the fixed pipeline 26. Its two wrong answers (q040, q078) and one partly right answer (q061) are questions whose answering chunk was not among its five, and it said so rather than guess; its other partly right answer, q043, goes beyond its chunks. The agent's answers are longer (median 655 characters against 411) and are not much better supported by their citations: 24 of 30 fully supported against 21 of 30. Its typical lapse is a claim that is in none of the chunks it cites, or a correct claim after the wrong citation.
- The automatic check undercounts both: q050 and q098 are correct fixed-pipeline answers that cite a page other than the gold one.
- The automatic check also rewards breadth. The agent cites 2.78 chunk ids on 1.69 pages per answer, against 1.70 ids on 1.37 pages for the fixed pipeline, and sees 7.6 distinct chunks per question against 5 (`cited_ids_mean`, `cited_pages_mean` and `chunks_shown_mean` in the summary). Citing more pages raises the chance that one of them is the gold page, so part of the gap in the first column comes from citing more, not only from finding more.

#### Step 8 · Try multi-hop questions

Status: ran on 1 January 2027 with `claude-haiku-5-5`, 20 questions in 1.5 minutes for $0.031. The questions and the check of the answers were made by a language model. Run: `./run.sh step8 --model claude-haiku-5-5`

The 20 questions are in `gold/multihop.jsonl`. **They were written by a language model, not by me**, from the corpus, on 1 January 2027 after steps 6 and 7 had been written but before step 8 ran. Each needs two facts from two different pages: 13 are bridges (the first page gives a name that leads to the second, for example "what type does `now()` return, and how many bytes does that type take?"), 6 ask for two unrelated facts from two pages, and 1 compares two values (m13 was labelled a comparison when written and relabelled after the run, since it asks for two values without comparing them). Each lists the pages that answer each part (its hops), an evidence phrase for each hop, and a reference answer. `tests/test_gold.py` checks that each evidence phrase is on its pages and rules out pages that contain both evidence phrases. That does not make every question need two pages: a page can state both facts in other words. After the run I found three that one page can answer: m14 (the agent answered correctly from `app-pgrestore.html` alone, whose #3 says `-j` works only with the custom and directory formats), m08 (`app-postgres.html` gives both the default port, "normally 5432", and `PGPORT`; the fixed pipeline answered from it) and, arguably, m19 (`runtime-config-replication.html` gives `max_replication_slots` and mentions the `pg_replication_slots` view in passing). So at least 17 of the 20 need two pages. The questions lean toward settings, types and error codes, because those have facts that can be checked exactly; they are easier than real multi-hop questions, which often need reasoning across pages rather than two lookups. After the run, one reference answer (m11) was corrected, and the correction decides the agent's score. The original reference said a SCRAM-stored password does not work with the md5 method; the agent's answer said it does. Checked against the text of `auth-password.html`, which says "The authentication method specification md5 will automatically switch to using the scram-sha-256 method in this case, as explained above, so it will also work", the agent was right and the reference was wrong. Against the original reference the agent would have 19 of 20 at best. The same language-model process wrote the questions and the references, graded the answers, and made this correction after reading the agent's answer, so it is not an independent check. No question or gold page was changed.

Result (`results/step8_multihop.json`, `results/step8_hand_check.md`):

| | correct (of 20) | partly | wrong | both hops cited | both hops shown | dollars per question (mean) | seconds per question (median) |
|---|---|---|---|---|---|---|---|
| fixed pipeline | 11 | 7 | 2 | 9 | 11 | $0.00040 | 1.5 |
| agent | 20 | 0 | 0 | 19 | 20 | $0.00116 | 2.8 |

The agent handles them and the fixed pipeline does not. The fixed pipeline's five chunks held a chunk from both gold pages for only 11 of the 20 questions, because one query has to find two pages at once; eight of its nine partly right or wrong answers are questions where a gold page was missing, and in each it answered the part it could and said which part the chunks did not cover, without guessing (the ninth, m11, is a chunk-level miss; see the failure list). It also answered m08 and m09 fully from pages other than the listed gold pages. The agent usually searched once per part (14 of the 20 runs made exactly two tool calls) and was shown both gold pages every time. The "both hops cited" count undercounts both approaches a little: fixed m08 and agent m14 are correct but cite another page for one part.

### Failure types

The course asks for a list of failure types with an example of each. These are from the committed runs.

- **Chunking.** q061 asks what the `relkind` column of `pg_class` contains. The catalog page is a long table of columns that the chunker cut into pieces, and the row defining `relkind` landed in `catalog-pg-class.html#2`. The fixed pipeline was shown chunks #0 (which says "see relkind") and #3 but not #2, so its answer inferred two codes from a query on another page and said the list was not in its sources (step 7, partly correct). The agent's first search had already returned #2; its grep for `relkind` found it again, and it quoted the full list from #2. A second case is m11 in step 8: the fixed pipeline was shown the gold page `auth-password.html`, but its chunk #2, not #1, which holds the answer, so page-level recall counted a hit that did not help. A third is in the grep tool itself: in step 6 the agent grepped for `ON ALL TABLES IN SCHEMA` and got nothing, because the synopsis on `sql-grant.html` puts `ON` and `ALL TABLES IN SCHEMA` on separate lines and grep works line by line. Its first search, made before the grep, had already returned `sql-grant.html#0`.
- **Synonyms.** q078 asks how to make a column "count up automatically". None of the fixed pipeline's five chunks is about identity columns or `serial`, and it answered that its sources do not cover this. The agent's first search was for "identity column GENERATED AS IDENTITY auto-increment", words the question does not use. q040 ("limit how long a query may run") is the same kind: the fixed pipeline was shown the SQL `LIMIT` clause, and the agent searched for `statement_timeout` by name.
- **Exact codes.** q050 asks what SQLSTATE 40P01 means. The gold page, the list of error codes, was not in the fixed pipeline's top 5 (its chunk ranked 6th in step 4); the answer was right but came from another page. The agent's first call was `grep("40P01")`, which finds the code's line in the list at once. In step 8 the fixed pipeline could not find 57014 (m06) or 25006 (m18) at all, while the agent found both.
- **Multi-hop.** m02 asks what type `now()` returns and how many bytes that type takes. The fixed pipeline's one query found neither page and it answered nothing; the agent searched for each part and answered. Across the 20 questions, the fixed pipeline was shown both pages for 11 and the agent for all 20 (step 8).
- **More than one valid page (a labelling failure, not a retrieval one).** The agent's one miss in step 7, q093, cites `warm-standby` pages that do answer the question; my gold page is `app-pg-ctl`.

## What the results show

This section covers Tier 0's retrieval. The comparison of the fixed pipeline with the agent (Tier 1) is under steps 7 and 8 above: on these questions the agent cited the gold page for 99 of 100 against 85, answered all 30 hand-checked questions and all 20 multi-hop questions correctly (against 26 and 11; the 20 depends on a reference answer corrected after the run, see step 8), and cost about 2.3 to 2.9 times as much per question and took about twice as long.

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
- Chunking and multi-hop. I did not find an example of a chunk boundary splitting an answer in Tier 0, and every question has one gold page. Tier 1 has examples of both (see "Failure types" under Tier 1).

## Lab checks

The course's success criteria for the whole lab.

- [x] A table of recall for each step, with the gain each part added (above; recall@10 and recall@5).
- [x] A cost and latency comparison between the fixed pipeline and the agent (step 7, with step 8 for the multi-hop questions).
- [x] A list of failure types with an example of each: chunking, synonyms, exact codes, multi-hop ("Failure types" under Tier 1).

## What is not done or not tested

- Tier 1 ran once, with one model. The agent and the fixed pipeline both sample at the model's default temperature, so a rerun gives different answers; with 100 and 20 questions, differences of a few questions mean little. I did not try another model, other caps, or other tools.
- All hand checks in Tier 1 (30 answers per approach in step 7, 40 answers in step 8) were done by a language model, with no second pass, and I have not read them myself. The checking model is from the same family as the model that wrote the answers, which may make it lenient toward them. In step 8 the same model also wrote the questions and the reference answers, and it corrected the m11 reference after reading the agent's answer; that correction decides the agent's 20 of 20. The step 8 check compares each answer with the reference answer only; it does not check that every claim is in the cited chunks.
- The 20 multi-hop questions were written by a language model and lean toward exact facts (defaults, types, error codes). At least two of them (m08, m14), and arguably m19, can be answered from one page. Its reference answer for m11 was wrong and was corrected after the run, as described under step 8.
- The latency numbers are from one Mac and one network, through the gateway described in `NOTES.md`; they include the retrieval models running on the laptop (0.14 s per question for the fixed pipeline's search, 0.21 s of tool time per question for the agent, on average) and say nothing about a server under load. The code does not ask for prompt caching.
- Qwen3-Reranker-0.6B was not run.
- One corpus, two embedding models, one re-ranker, one set of questions I wrote myself, one run each. No hyperparameter was tuned, on purpose.
- The result files record the commit the code was based on with `-dirty`, because I ran the steps before committing the code that produced them; step 3's was rerun from a clean commit.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. They need no network: RRF against hand-computed scores, recall@k, the chunker (every chunk starts with the title, fits the budget, no text lost), the citation parser (including several ids in one bracket), the shape of the questions, that every evidence phrase is on its gold page (skipped until step 1 has downloaded the corpus), and that the committed results carry no home paths and passed their checks. For Tier 1 they test the three tools on a tiny made-up corpus (paging, chunk ids, case-insensitive grep, the grep cap, bad arguments), the agent loop with a scripted model (it stops on an answer, at the step cap and at the token cap, and after a cap asks once more with tools off), the scoring of one-hop and two-hop answers, that step 7's hand-check sample is step 5's, that step 7 used step 5's model, and that the multi-hop questions have two hops whose evidence phrases are on their pages and never both on one page. `FLAB_CODE=starter ./run.sh test` runs them on the starter, where the tests of the functions with a `TODO` fail until you fill them in.

## Results

In `results/`, each with the date, hardware, OS, Python version and package versions: `step1_corpus.json`, `step2_bm25.json`, `step3_embeddings.json`, `step4_rerank.json`, `step5_answers.json`, `step6_agent.json` (the traces of step 6), `step7_compare.json` (every answer, the chunks each approach was shown, tokens, dollars and seconds, and a summary), `step8_multihop.json`. The hand checks are `step5_hand_check.md`, `step7_hand_check.md` and `step8_hand_check.md`, and the check runs are in `dev_runs.json`. The result files record the commit the code was based on with `-dirty`, because I ran the Tier 1 steps before committing their code.

API cost of Tier 1, all with `claude-haiku-5-5`: step 6 $0.0065 (plus $0.0090 for its first run), step 7 $0.1347 (plus $0.0034 for the dry run), step 8 $0.0311, $0.18 in all ($0.1847). The calls went through a gateway, and the costs are the provider's list price for the tokens used (see `NOTES.md`).

## Where I checked tool behaviour

- bm25s 0.3.17 defaults (k1 1.5, b 0.75, method "lucene"): read from `BM25.__init__` in [bm25s/__init__.py at 0.3.17](https://github.com/xhluca/bm25s/blob/0.3.17/bm25s/__init__.py) and confirmed against the installed package's signature.
- bge-small: its sentence-transformers config has empty prompts, so the retrieval instruction "Represent this sentence for searching relevant passages: " is added to queries by hand, as the [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) says. Documents get no prefix.
- litellm 1.115.0 turns `tool_choice="none"`, which the agent uses for its answer call after a cap, into Anthropic's `{"type": "none"}`: `_map_tool_choice` in `litellm/llms/anthropic/chat/transformation.py` of the installed package ([on GitHub](https://github.com/BerriAI/litellm/blob/v1.115.0/litellm/llms/anthropic/chat/transformation.py)). No run hit a cap, so that call was never made in the committed runs; the tests cover it with a scripted model.
- LanceDB 0.42.1: I use `table.search(vector).metric("cosine").limit(k)`. I ran it once on a toy set and the step 3 numbers came out as expected for bge-small, but there is no test of it in `tests/`.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 25
- bm25s: https://github.com/xhluca/bm25s
- OpenSearch: https://opensearch.org/
- pgvector: https://github.com/pgvector/pgvector
- LanceDB: https://github.com/lancedb/lancedb
