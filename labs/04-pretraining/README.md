# Lab 04 · Build a small corpus, then train on it twice

Course chapter 08, "Pretraining: data and scaling laws", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `pretraining`.

This lab builds a small web-text pipeline (language filter, quality rules, deduplication and a quality classifier trained on LLM labels), then trains the same small GPT on filtered and unfiltered text to see what data quality is worth. On a rented GPU it fits a scaling law, tests the prediction, and tries training on rewritten text.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 to 5 are written and ran on my Mac (M1 Pro, 16 GB, MLX and CPU) on 27 December 2026. The twins are smaller than the brief asks for: 17.1 M parameters and 48 M tokens each, where the brief says 20 to 30 M parameters and about 300 M tokens. I made them smaller so both finish in about 80 minutes on this machine.
- Step 3 trained its main classifier on free labels (see step 3). The LLM labelling (`./run.sh label`) ran on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with `claude-haiku-5-5`, for $0.18, and a classifier trained on its 2,000 labels is compared with the others in step 3. With a first labelling run that failed and a small check ($0.13 together, `results/dev_runs.json`), the labelling cost $0.31.
- Tier 1 (steps 6 to 8) ran on 31 December 2026 on NVIDIA A100 40GB machines on Google Cloud: 8.53 machine-hours, about $27.38 in all (steps 6 to 8 on a spot machine that was taken back, then an on-demand one; then a second attempt at step 8 on a fresh spot machine). The models are smaller than the brief's (9 M to 54 M parameters and a 105 M test model, where the brief says 10 M to 150 M and 300 M), because the brief's sizes do not fit the course's time estimate. The scaling-law prediction for the 105 M model landed 1.16% from its measured loss. Step 8's first attempt was flawed (my chunking removed the original text's line breaks, and the short runs trained badly). The second attempt fixed both and found that rewritten text did not help at this scale: replacing 30% of the training text with rewrites made the loss on held-out web pages 0.11 nats worse, all of it 0.48 worse.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with about 9 GB of free disk. Apple silicon for the twins (the code uses MLX). An LLM API key only for the labelling step. | $0, 8 to 10 h |
| Tier 1 | One NVIDIA GPU. It ran on an A100 40GB (Google Cloud `a2-highgpu-1g`) with a 200 GB disk, of which the corpus took 31 GB; the most GPU memory a model used was 15.1 GB (model E). | about 8 GPU-hours, $15 to 40 |

On my M1 Pro, step 2 took about 35 minutes, step 4 about 90 minutes (a learning-rate check, then the two twins), and steps 1, 3 and 5 a few minutes each. Other programs on the machine (a virtual machine and several GB of swap in use by other apps) were running the whole time, so the timings are what I got on a busy laptop, not the best case. The twin training peaks at 3.5 GB of memory.

The twins can only run on Apple silicon as written. The model in `gpt.py` is MLX. The data steps (1, 2, 3, 5) and the tests that do not need MLX run on any machine with Python 3.12 or 3.13, and CI runs them on Linux.

Code the course points to as a reference (read, not installed by `uv sync`): karpathy/nanoGPT and datatrove's `examples/fineweb.py`. My GPT follows nanoGPT's layout.

Tier 1 runs on rented hardware in its own environment, `tier1/` (Linux on x86-64 only), because it needs the CUDA build of torch 2.14.0 and, for step 8, vLLM 0.36.0. vLLM pins torch 2.14.0 and, through numba 0.65.0, numpy below 2.5, so `tier1/` has numpy 2.4.6 where the main environment has 2.5.5. vLLM is in a dependency group of its own (`rewrite`), which only step 8's generation installs. The main environment has the CPU build of the same torch, for the tests and the smoke runs.

Steps that call a model API read the key from the provider's environment variable, such as `ANTHROPIC_API_KEY`. Never put a key in a file in this repo. Only `label` calls an API.

## Setup

```bash
cd labs/04-pretraining
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps and the hardware each one needs
```

`uv sync` uses Python 3.12 and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Pinned packages (main environment): datatrove 0.11.0, fasttext-numpy2-wheel 0.9.2, scikit-learn 1.10.0, mlx 0.33.0 (macOS only), tokenizers 0.23.3, numpy 2.5.5, pyarrow 27.0.0, matplotlib 3.11.2, litellm 1.115.0, torch 2.14.0 (the CPU build on Linux), and the extra packages datatrove's filters import (see `NOTES.md`). The brief's `fasttext-wheel` does not work with numpy 2, so this lab uses `fasttext-numpy2-wheel`; `NOTES.md` has the details and links.

Every step downloads what it needs into `outputs/data/` (ignored by git, about 9 GB for everything) and writes its result to `results/`. Nothing downloaded or trained is committed.

I pinned each dataset to a commit, so a rerun reads the same files: FineWeb, FineWeb-Edu, FineWeb-Edu's LLM annotations and HellaSwag. The revisions are in `solution/data.py`.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of some functions replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs up to the first TODO.

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `data.py` | The pinned sources, the Common Crawl WET reader, readers for parquet and jsonl | none |
| `pipeline.py` | The datatrove pipeline: filters, exact dedup, MinHash, and reading its stats | none |
| `classifier.py` | The fastText classifier, scoring, and the metrics | `select_top` |
| `label.py`, `llm.py` | The LLM labelling and its cost meter (paid; ran on 29 December 2026) | none |
| `gpt.py` | The small GPT in MLX | `Attention.__call__`, `loss_fn` |
| `twins.py` | The learning-rate schedule, batching, the tokenizer, token files, checkpoints, and the gap measured in tokens | `lr_at`, `tokens_to_reach` |
| `hellaswag.py` | HellaSwag scoring by ending log-probability | `pick` |
| `leaks.py` | The 13-word overlap index | `shingles` |
| `step1.py` to `step5.py` | Run a step: print a table, write the result files | none |
| `scaling.py` | Tier 1's model sizes, C = 6 N D, the learning-rate and batch rule, both scaling-law fits, the time estimates | `compute_6nd`, `fit_power_law`, `fit_with_floor` |
| `corpus.py` | Tier 1's corpus: more FineWeb shards through Tier 0's classifier, the tokenizer, the token files | none |
| `torch_gpt.py` | The small GPT in PyTorch (the same design as `gpt.py`) | `CausalSelfAttention.forward` |
| `trainer.py` | Tier 1's training loop: batches, AdamW, evaluation, checkpoints and resuming | none |
| `rewrite.py` | Step 8: chunks, the two prompts, generation with vLLM, and the mixes | `chunks`, `mix` |
| `plan.py`, `step6.py` to `step8.py` | Print the plan; run a Tier 1 step | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step4   # runs starter/step4.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 3 needs `select_top`. Step 4 needs `lr_at`, `tokens_to_reach`, `pick` and the two GPT functions. Step 5 needs `shingles`. Steps 6 and 7 need `lr_at`, `compute_6nd`, the two fits and `CausalSelfAttention.forward`; step 8 also needs `chunks` and `mix`. Starter runs write to `outputs/starter/`, which git ignores, so they never overwrite the committed results. `./run.sh <step>` with `FLAB_SMALL=1` runs a step at a tiny size (a few thousand pages, 150 k tokens) in about a minute; that is what `scripts/run_all.sh` does, and it writes to `outputs/solution-small/`, not to `results/`.

## Steps

Each step runs with `./run.sh <step>`. The checks are the course's own; where one can be automated it is a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Get raw text

Status: run on 27 December 2026. Needs: about 3 GB of download. Run: `./run.sh step1`

This downloads the text everything else uses: one FineWeb parquet shard (CC-MAIN-2024-10, 2,153 MB, 973,991 pages), three Common Crawl WET files as the unfiltered text (107 to 108 MB each, 103,483 pages), 3,000 pages of FineWeb-Edu from a different crawl (CC-MAIN-2023-50) to evaluate on, FineWeb-Edu's published LLM annotations (58,428 pages with a 0 to 5 score, used as labels in step 3), and the HellaSwag validation set (10,042 items). The brief says a shard is about 1 GB; the real sizes are above (`NOTES.md`). WET files are plain text already, so I read them with 40 lines of my own code instead of datatrove's `WarcReader`.

Result: `results/step1_raw_text.json`. Its `seconds` field (4.6) does not include the first download of the FineWeb shard, which I had on disk from an earlier run that crashed on a wrong file name.

Check: Common Crawl WET files are already plain text, so HTML extraction is skipped for the unfiltered text. Done.

#### Step 2 · Build a pipeline with datatrove

Status: run on 27 December 2026. Needs: about 35 minutes. Run: `./run.sh step2`

This runs datatrove's `LanguageFilter` (English, score at least 0.65), `GopherRepetitionFilter`, `GopherQualityFilter`, exact deduplication and MinHash deduplication (5-word shingles, 14 buckets of 8 hashes) over both sources, and counts documents at each stage. I ran it on 4 of the 8 pieces I cut the FineWeb shard into (487,000 pages), because that gives 88.0 M tokens of filtered text, more than the 64 M the token file holds. The three WET files ran whole.

| Stage | FineWeb in | dropped | out | WET in | dropped | out |
|---|---|---|---|---|---|---|
| language (English, score at least 0.65) | 487,000 | 274 | 486,726 | 103,483 | 68,243 | 35,240 |
| Gopher repetition | 486,726 | 721 | 486,005 | 35,240 | 12,812 | 22,428 |
| Gopher quality | 486,005 | 5,417 | 480,588 | 22,428 | 7,159 | 15,269 |
| exact duplicates | 480,588 | 0 | 480,588 | 15,269 | 139 | 15,130 |
| MinHash near duplicates | 480,588 | 111 | 480,477 | 15,130 | 611 | 14,519 |

How to read it: 98.7% of the FineWeb pages survive and 14.0% of the WET pages do. FineWeb was made with these same kinds of filters (and deduplicated within its crawl), so there is little left for them to remove; the stages that drop 0 to 111 pages are working, there is just nothing to catch. The raw WET text is where each stage bites: most of it is not English at 0.65 confidence (66% of pages), and the repetition and quality rules remove more than half of what remains (35,240 pages down to 15,269). Exact dedup finds nothing in FineWeb, which was deduplicated within its crawl, and my MinHash runs on this one shard only, so it cannot see duplicates in the other shards.

Timings on my Mac (4 workers): the filters took 1,115 s for FineWeb and 138 s for WET; MinHash signatures took 709 s and 47 s; the other stages took under 30 s each. The result is `results/step2_pipeline.json`, with `wall_seconds_by_stage` per source. Datatrove is resumable, and a stage that has finished is skipped on a rerun.

Check: each stage drops a share I can explain, as above. Not done: I did not compare these drop shares with the numbers in the FineWeb write-up.

#### Step 3 · Train a quality classifier

Status: run on 27 December 2026 with free labels; the LLM labelling and a classifier on its labels ran on 29 December 2026 with `claude-haiku-5-5`, for $0.18. Needs: laptop CPU; `./run.sh label` needs an API key and money. Run: `./run.sh step3`, and `./run.sh label --model claude-haiku-5-5` then `./run.sh step3 --labels llm`

The brief has an LLM label a few thousand pages and trains a classifier on them. The main run uses labels FineWeb-Edu already published instead, because they are free and there are many more of them: Llama-3-70B's 0 to 5 educational score for 58,428 FineWeb pages, with a label of 1 when the score is 3 or more. 1,000 pages are held out and the rest train a fastText classifier (50 dimensions, 8 epochs, word bigrams, the first 400 words of each page). I ran it with 2,000, 10,000 and 50,000 labels to see what the number of labels is worth. The 1,000 held-out pages are 10.7% educational, so a classifier that always says "no" scores 0.893 on accuracy, and the best possible precision in a top 20% is about 0.535.

| Labels | AUC | accuracy | precision in the top 20% |
|---|---|---|---|
| 2,000 | 0.696 | 0.893 | 0.215 |
| 10,000 | 0.876 | 0.900 | 0.380 |
| 50,000 | 0.926 | 0.917 | 0.445 |

Accuracy hardly moves, which is why I report AUC and precision at the top. With 2,000 labels the classifier is no better than always saying no on accuracy, and 50,000 labels reach a precision of 0.445 against the best possible 0.535. I used the 50,000-label classifier to score the 480,477 pages that came out of step 2 and kept the top 20%: 96,095 pages, about 77.8 million words, with a score cut of 0.0766. As a check on a different distribution, 90.6% of my held-out FineWeb-Edu pages score above that cut. fastText with two threads is not exactly repeatable: in earlier runs, which I did not keep, the AUC differed in the fourth decimal.

What I read: 20 random pages from the top 20% and 20 from the lowest 20% (printed in `results/step3_classifier.json`, with their scores and URLs). The lowest 20 are mostly shops, listings, forms and spam (a few are news or blog posts). The top 20 are mixed. By my reading (a judgement I did not record anywhere but here) about 6 were clearly educational, 5 borderline and 9 not, for example a product listing and a personal blog got in. That fits the numbers: only about 10% of this web text is educational, so the top 20% has to include pages that are not.

With labels from an LLM (`results/label_llm.json`, `results/step3_classifier_llm.json`): `claude-haiku-5-5` scored 2,000 random pages from step 2's output with my own 0 to 5 prompt (`solution/label.py`; the brief only asks for pages to be labelled educational or not), and a classifier with the same settings trained on them. It is tested on the same 1,000 held-out pages, whose labels are Llama-3-70B's, so this measures how well a classifier trained on one model's labels agrees with another model's.

| Labels | AUC | accuracy | precision in the top 20% |
|---|---|---|---|
| 2,000 from `claude-haiku-5-5` | 0.656 | 0.891 | 0.170 |
| 2,000 from Llama-3-70B (the first row above) | 0.696 | 0.893 | 0.215 |

The scores it gave: 449 pages 0, 758 pages 1, 454 pages 2, 327 pages 3, 12 pages 4 and none 5, so 17.0% of them count as educational (3 or more). That is more than the 10.7% of the held-out pages, but they are different pages (step 2's output, not FineWeb-Edu's annotation set), so I can't say whether it is more generous. With 2,000 labels both classifiers are weak, and the one on the Llama labels scored a little higher in this one run. The gap may be noise: the test has 107 educational pages, and my rough estimate of the standard error of each AUC on that many (the Hanley and McNeil formula) is about 0.03, close to the 0.04 gap (both are measured on the same pages, which this rough estimate ignores); in the top 20% it is 34 pages against 43. It also mixes three differences, not one: the labeller, the prompt (Llama used FineWeb-Edu's prompt, `claude-haiku-5-5` mine), and the training pages (the Llama labels come from the same annotation set as the test pages, the others from step 2's output). A test labelled by Llama would favour the Llama classifier even if the two labellers were equally good.

Used to filter step 2's pages, the LLM-label classifier keeps 96,095 pages (64.3 million words) above a cut of 0.244, and 48.3% of the held-out FineWeb-Edu pages score above that cut, against 90.6% for the 50,000-label classifier. That gap mixes the number of labels (2,000 against 50,000) with the labeller, and FineWeb-Edu's pages were themselves chosen by a classifier trained on Llama-3-70B labels, so this check favours classifiers trained on Llama labels. I did not filter with the 2,000-label Llama classifier, which would be the fair comparison. I have not read the 20 top and 20 lowest pages of this run (they are in `step3_classifier_llm.json`). Step 4's twins were trained on the 50,000-label selection, not this one.

The labelling cost $0.18 for 1.22 million input and 116,000 output tokens. Before the run, the dry run had estimated about $0.09 (`results/dev_runs.json`), for two reasons: it assumed 2 output tokens a page, and the pages averaged 58, because this model thinks before answering by default; and it counted input as characters divided by 4, about 0.9 million tokens against the 1.22 million billed. The dry run now assumes 200 output tokens a page and prints about $0.29. That thinking also broke the first run: with `max_tokens` 20, 758 of the 2,000 replies came back empty, because the thinking used up the limit before the number was written. The committed run allows 1,000 output tokens and has no empty replies. The first run and a small check cost $0.13 (`results/dev_runs.json`, a hand copy of the first run's numbers made before its file was overwritten). If every empty reply used the full 20 tokens and each of the others 3, that gives 758 × 20 + 1,242 × 3 = 18,886, exactly the recorded total. The calls went through a gateway, and the cost is the provider's list price for the tokens used (see `NOTES.md`).

Check: hold out labelled pages, read 20 top and 20 lowest. Done.

#### Step 4 · Train two twins

Status: run on 27 December 2026, at a smaller size than the brief. Needs: a Mac with Apple silicon, about 80 minutes. Run: `./run.sh step4` (and `./run.sh step4 --lr-check` first)

The two twins are the same GPT, with the same seed, the same tokenizer, the same batches and the same settings. Only the text differs. Filtered: the top 20% from step 3 (FineWeb text). Unfiltered: the raw WET pages, all 103,483 of them, with none of step 2's filters applied (the brief suggests raw WET text for the unfiltered side; it is not the same source as the filtered side, see below).

The model has 6 layers, 384 width, 6 heads, a block of 512 tokens and a 16,384-token vocabulary, 17.1 million parameters in all. I trained my own byte-level BPE tokenizer on both corpora, half each: GPT-2's 50k vocabulary made a 30 M-parameter model that, in a short benchmark I did not keep a log of, ran at about 11.6 k tokens a second and used about 7 GB, which is too much on this machine. Each twin trains for 11,718 steps of 8 × 512 tokens, 48.0 M tokens in one pass, at about 21 k tokens a second and 3.5 GB of memory. The optimiser is AdamW, a peak learning rate of 1e-3, 300 warm-up steps and a cosine decay to 10%.

Learning rate: I ran 800 steps at 3e-4, 1e-3 and 3e-3 on the unfiltered corpus and picked the lowest loss on the held-out FineWeb-Edu pages.

| Peak learning rate | train loss | loss on held-out FineWeb-Edu |
|---|---|---|
| 3e-4 | 6.435 | 7.047 |
| 1e-3 | 6.277 | 6.937 |
| 3e-3 | 6.368 | 7.006 |

I tuned on the unfiltered arm only, and used the same rate for both. The final losses (nats per token, 1 M tokens of each set):

| Held-out set | filtered twin | unfiltered twin |
|---|---|---|
| FineWeb-Edu pages (a different crawl) | 3.952 | 5.826 |
| 300 pages held out of the filtered corpus | 4.032 | 5.809 |
| 300 pages held out of the raw WET corpus | 6.279 | 4.763 |
| HellaSwag accuracy, length-normalised (10,042 items) | 26.6% | 24.3% |
| HellaSwag accuracy, unnormalised | 26.7% | 26.0% |

![Loss curves of the two twins, and their final losses on three held-out sets](results/step4_twins.png)

The loss gap on FineWeb-Edu is 1.87 nats (1.86 over all the pages; see step 5). In tokens, the filtered twin reached the unfiltered twin's final loss (5.83) after about 2.9 M of its 48 M tokens, so filtering is worth about 45 M tokens here, or about 17 times less data to the same loss. Read that figure as rough: I evaluate every 2.56 M tokens, so the filtered twin crossed the line between its evaluations at 2.56 M and 5.12 M tokens and I interpolated. It undercounts if anything, because mid-run losses are at a higher learning rate than a run that had finished its schedule would have.

What this does and does not show. The gap bundles three things: the datatrove pipeline, the classifier, and the fact that one corpus is FineWeb (already curated by HuggingFace) and the other is raw WET text from three Common Crawl files. The held-out sets show it: each twin does best on the kind of text it was trained on, and the unfiltered twin wins by 1.5 nats on raw WET text. So the gap on FineWeb-Edu pages says "text like the evaluation set beats text unlike it", and I cannot split it into how much comes from my classifier. I did not run the control that would, a twin on a random 20% of FineWeb.

HellaSwag is close to chance (25%) for both. At 17 M parameters and 48 M tokens neither model can really do it. On 10,042 items the sampling error is about 0.4 points, so 26.6% and 24.3% are each a point or two from chance, and I do not know whether that is a small real effect or a bias in how the scores are normalised for length; the unnormalised scores are 26.7% and 26.0%. I ran one seed, so I have no measure of how much these numbers move between runs, and the same goes for the loss numbers. I also chose the learning rate on the same FineWeb-Edu pages I report; with three choices and a small effect I do not think it matters, but it is tuning on the test set.

Smaller than the brief: 17.1 M parameters (brief: 20 to 30 M), 48 M tokens (brief: about 300 M), 16 k-token vocabulary (brief: GPT-2's). The token files hold 64 M tokens each, and each twin uses the first 48 M of them, once.

Results: `results/step4_lr_check.json`, `step4_filtered.json`, `step4_unfiltered.json` (each with the loss curve, evaluated every 625 steps), `step4_twins.json` (the gap and the tokens saved) and `step4_twins.png`. The training takes about 39 and 38 minutes. A step 4 run saves a checkpoint at each evaluation and picks up from it if stopped.

Check: both twins use the same tokenizer, seed and settings. Done; the only difference is the data (and the number of documents it took to reach 48 M tokens).

#### Step 5 · Check for leaks

Status: run on 27 December 2026. Needs: laptop CPU. Run: `./run.sh step5`

This looks for any run of 13 words in a row that appears both in an evaluation set's text and in either training corpus. It searches the text (lower-cased, punctuation removed), not ids. It checks the whole corpora, 96,095 filtered pages and 103,483 unfiltered pages, against HellaSwag (each context joined with each ending) and my FineWeb-Edu evaluation pages.

| Evaluation set | corpus | pages with a shared run | evaluation items touched |
|---|---|---|---|
| HellaSwag (10,042) | filtered | 4 | 4 (0.04%) |
| HellaSwag | unfiltered | 0 | 0 |
| FineWeb-Edu pages (3,000) | filtered | 827 | 231 (7.7%) |
| FineWeb-Edu pages | unfiltered | 2,193 | 82 (2.7%) |

I read the four HellaSwag matches. They are web pages that contain the same text as an item (an ombre hair guide that shares 24 runs, iPhone reset steps, an SSI eligibility page, and a page quoting a Bible verse that one ending quotes). With four items out of 10,042 and models at chance, it changes nothing in step 4.

The FineWeb-Edu evaluation pages are from a different crawl (2023-50) than the training shard (2024-10), but the same site often appears in both, and I did not read them. A page shares up to 25 runs with an evaluation page, which looks more like the same articles appearing in both crawls than like boilerplate. I did not drop them, because I found out after training. Instead step 5 recomputes each twin's loss over every token of the evaluation pages (3.7 M tokens; step 4 used the first 1 M) and over the 2,752 pages that touch neither corpus (3.1 M tokens): 3.972 and 5.836 on all pages, 3.968 and 5.831 without the overlapping ones. The gap is 1.864 on all pages and 1.863 without the overlap, so the overlap does not explain the result. That recomputation needs the twins' checkpoints from step 4, which are not committed.

Result: `results/step5_leaks.json`. Check: the search runs on the evaluation sets' text, and I report the counts even though HellaSwag's are near zero. Done.

### Tier 1 · One rented GPU

Status of all three steps: run on 31 December 2026 on NVIDIA A100 40GB machines on Google Cloud (`a2-highgpu-1g`), three of them, one at a time, at smaller sizes than the brief (see step 6). It took 7.12 machine-hours and cost about $24.28 (`results/gpu_runs.json`); step 8's second attempt took another 1.41 hours and $3.10 on a fresh spot machine. The first $24.28 is more than the $14 or so that `./run.sh plan` prints for training and rewriting on spot (which leaves out the data step, setup and compiling), mostly because the spot machine was taken back after 1.28 hours and I finished on an on-demand machine at $3.67 an hour (spot is $2.20). The disk and the snapshot that carried the data from one machine to the other cost a few cents more, which I did not count.

What happened: the spot machine built the corpus and trained the learning-rate sweep, and Google took it back in the middle of model B. I copied its disk to a new on-demand machine in another zone and ran `./run.sh step6` again. It skipped the finished shards and models and resumed B from its checkpoint at step 1,917 of 4,278 (`results/step6_runs/B_lr2.json` records the 2,361 steps of that second session). Steps 7 and 8 followed. Step 8's first launch failed before generating anything: vLLM forked its engine process after the parent had used CUDA, which CUDA does not allow. `run.sh` now sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and the relaunch ran; that run is step 8's first attempt below. Steps 6 and 7 ran from commit b882b88, step 8's first attempt from f04044a.

How to run it (`gpu/README.md` has the general steps):

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab04 a2-highgpu-1g us-central1-a
gpu/gcp.sh setup lab04
gpu/gcp.sh run lab04 04-pretraining step6     # data, the learning-rate check, five models, the fit
gpu/gcp.sh log lab04 04-pretraining           # repeat until it prints the prediction
gpu/gcp.sh run lab04 04-pretraining step7     # the 105 M model and the comparison
gpu/gcp.sh run lab04 04-pretraining step8     # rewriting with vLLM, then three models
gpu/gcp.sh fetch lab04 04-pretraining
gpu/gcp.sh delete lab04
```

`PROVISIONING=STANDARD` in front of `create` makes an on-demand machine, which Google does not take back. `TERMINATION_ACTION=STOP` makes Google stop a spot machine when it takes it back, instead of deleting it with its disk. Then `gpu/gcp.sh start lab04` and the same `run` command carry on where it stopped: the data step skips finished shards, a model with a result file is skipped, and a model that was cut off resumes from its last checkpoint (one every 5% of its steps). A stopped machine still pays for its disk, so delete it when the run is done. The first `uv run --project tier1` installs torch with its CUDA libraries, and step 8 adds vLLM; that takes some minutes and several GB.

On a laptop, `FLAB_SMALL=1 ./run.sh step6` (then `step7`, `step8`) runs the same code at a toy size in a minute or less each, on the CPU or (the default on a Mac) MPS: 20,000 pages of one shard, models of 38 k to 430 k parameters, a 2,048-token vocabulary, 2 tokens per parameter, and a stand-in for the rewriting model that only reformats the text. It writes to `outputs/solution-small/`. Its numbers mean nothing; it only shows that the steps run from start to end.

**The corpus.** Steps 6 to 8 share one corpus, which step 6 builds first (`solution/corpus.py`). Every model trains on the start of the same token file, so the corpus has to hold as many tokens as the largest run, 2.1 B for step 7's model. It is built on the GPU machine from scratch with Tier 0's code: shards of FineWeb's CC-MAIN-2024-10 crawl at the pinned commit, step 3's fastText classifier trained on 50,000 of FineWeb-Edu's published labels, and the top 20% of each shard by its score. A 16,384-token BPE (Tier 0's tokenizer code) is trained on kept pages of the first shard. The first 5,000 kept pages of that shard are held out, and their first 4 M tokens are the validation set of every Tier 1 model.

What it made (`results/step6_corpus.json`):

| | |
|---|---|
| Shards | 10 (`000_00000` to `000_00009`), 9,673,807 pages |
| Kept (top 20% of each shard) | 1,934,758 pages; the score cut was 0.0723 to 0.0747 depending on the shard |
| Training tokens | 2,183,961,064 (214 M to 220 M a shard, about 1,130 tokens a kept page) |
| Validation tokens | 4,000,000, from 5,000 held-out pages of shard 0 |
| Classifier on 1,000 held-out labelled pages | AUC 0.925, precision in the top 20% 0.445 (Tier 0's was 0.926 and 0.445) |
| Time | 37 minutes on the machine's 12 vCPUs: 3.4 minutes of downloads, 14.6 of scoring, 18.8 of tokenizing, the rest training the classifier |

I had guessed 11 or 12 shards at about 190 M tokens each; the shards held more (about 218 M), so 10 were enough.

What I left out: step 2's datatrove stages. In Tier 0 they removed 1.3% of FineWeb's pages, because FineWeb already went through filters of the same kinds and a MinHash deduplication within its crawl, and they took about 35 minutes for half a shard on my Mac. The classifier, which does nearly all of the filtering here, scored a shard in a few minutes. `./run.sh step6 --datatrove` runs the three per-page filters before the classifier; I have not run it.

#### Step 6 · Fit a scaling law

Status: run on 31 December 2026 on two A100 40GB machines in turn (the first was taken back mid-step). Needs: one NVIDIA GPU; it took 37 minutes for the corpus and 1.96 hours of training (the sum of the runs' `seconds_this_session`; that sum leaves out model B's work before the preemption, about 3 minutes by my estimate). Run: `./run.sh step6`

Check: Use C = 6 × parameters × tokens for compute. The five points on a log-log plot should fall close to a straight line; one that does not usually had a bad learning rate.

**Smaller than the brief.** The brief asks for five models from 10 M to 150 M parameters at 20 tokens per parameter (the Chinchilla ratio), and a test model twice the largest. That is about 12 B tokens of training and 1.4 × 10^19 FLOPs. At the throughput this run measured on its largest model (about 46% of the A100's peak, below), that is about 28 hours on one A100, far over the course's "about 8 GPU-hours". So I scaled the sizes down to 9 M to 54 M parameters and a test model of 105 M, with the same design otherwise.

The model is Tier 0's GPT rewritten in PyTorch (`solution/torch_gpt.py`): nanoGPT's layout, a context of 512 tokens, a 16,384-token vocabulary, tied embeddings, AdamW (0.9, 0.95, weight decay 0.1 on the matrices), gradient clipping at 1.0, Tier 0's schedule (linear warm-up for 5% of the steps, cosine decay to a tenth), bfloat16 autocast and torch.compile. The parameter count is every parameter once, including the token embedding, which is also the output layer, so its matrix multiply is part of 6 N.

**Learning rate and batch size.** A single learning rate for all sizes would favour some sizes and put others off the line, which is what the brief warns about. I took the peak learning rate and the batch size from the fits in the DeepSeek LLM paper (section 3.1): learning rate 0.3118 × C^-0.125 and batch 0.2920 × C^0.3271 tokens, the batch rounded to a power of two of sequences. Those fits come from DeepSeek's models, data and schedule, at 1e17 to 2e19 FLOPs, and my three smallest models are below that, so step 6 first trains A and C at 0.5, 1 and 2 times that learning rate (`results/step6_scaling.json`, validation loss in nats per token):

| Model | 0.5 × | 1 × | 2 × |
|---|---|---|---|
| A (9.05 M) | 4.0106 | 3.9434 | 3.9059 |
| C (20.7 M) | 3.5768 | 3.5365 | 3.5381 |

The step uses the multiplier with the lowest mean loss over the two sizes, and that was 2 (mean 3.7220, against 3.7400 for 1). A was best at 2 by 0.038 nats; C was best at 1, by 0.002 nats, which I read as a tie. So the best value lies at the edge of my grid for the smallest model, and the result file says so. The DeepSeek rule's learning rates look too low for my smallest model and about right for C. Every model from here on, F in step 7 included, trained at 2 times the rule: 6.2e-3 for A down to 3.4e-3 for F.

**The five models** (`results/step6_runs/`, `results/step6_scaling.json`). Losses are on the fixed 4 M validation tokens; "off the line" is the distance from the straight-line fit; tokens per second are this session's, and the share of the A100's 312 TFLOPs peak is my arithmetic from them, counting 6 N plus attention per token:

| Model | layers, width | parameters | tokens | batch (sequences) | C = 6 N D | validation loss | off the line | FineWeb-Edu loss | tokens per second | share of peak |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 6, 256 | 9,050,624 | 181,010,432 | 128 | 9.83e15 | 3.9059 | +0.38% | 3.8257 | 1,407,627 | 27% |
| B | 7, 320 | 14,017,920 | 280,363,008 | 128 | 2.36e16 | 3.6916 | -0.33% | 3.6045 | 682,385 | 20% |
| C | 8, 384 | 20,656,896 | 413,138,944 | 128 | 5.12e16 | 3.5381 | -0.21% | 3.4469 | 831,663 | 36% |
| D | 8, 512 | 33,833,984 | 676,724,736 | 256 | 1.37e17 | 3.3524 | -0.04% | 3.2603 | 552,316 | 38% |
| E | 11, 576 | 53,553,024 | 1,071,120,384 | 256 | 3.44e17 | 3.1911 | +0.21% | 3.0977 | 290,368 | 32% |

B's speed is low because its session was the resumed one, and it counts compiling the model again against a shorter run. The fits:

| Fit | parameters | RMS residual of log loss |
|---|---|---|
| loss = a × C^-b (main) | a = 31.02, b = 0.0564 | 0.0026 |
| loss = e + a × C^-b | e = 1.854, a = 167.3, b = 0.1196 | 0.0012 |

![Validation loss against compute for models A to E, the two fits, and the prediction for F](results/step6_scaling.png)

All five points are within 0.4% of the straight line, so the check passes: no point falls off it. The fit with a floor is closer still, and it curves slightly upward. The two fits agree within the five points and part beyond them: at F's compute (1.32e18 FLOPs), the line predicts a loss of 2.952 and the curve with a floor 2.994. I chose the straight line as the main fit before step 7 ran, because it is what the brief's check describes and because five points over 1.5 decades of compute pin down three parameters poorly. The floor of 1.85 nats should not be read as the irreducible loss of this data; nearby values of e fit almost as well.

The FineWeb-Edu losses (Tier 0's 3,000 pages from another crawl) run 0.08 to 0.09 nats below the validation losses at every size, so the ranking of the models is the same on either set. I did not fit them. These are all of those pages, about 3.7 M tokens by my estimate, not 4 M. I did not check Tier 1's corpus for overlaps with them; Tier 0's step 5 found 13-word overlaps touching 7.7% of them from half a shard, and Tier 1's corpus is ten shards, so these losses may read a little low.

#### Step 7 · Test the prediction

Status: run on 31 December 2026 on one A100 40GB. Needs: one NVIDIA GPU, after step 6; it took 2.71 hours of training. Run: `./run.sh step7`

Model F has 13 layers, width 768 and 105,030,144 parameters, 1.96 times E. It trained on 2,100,559,872 tokens (20 per parameter, batches of 512 sequences, 8,013 steps) at 2 times the DeepSeek learning rate, as step 6 chose, at 215,155 tokens a second (about 46% of the A100's peak by my arithmetic) and 8.5 GB of peak memory. Then it was compared with the loss step 6 wrote down before F was trained (`results/step7_prediction.json`):

| | loss | error against the measured loss | within 2%? |
|---|---|---|---|
| Measured (4 M validation tokens) | 2.9863 | | |
| Predicted by the straight line (main) | 2.9516 | +1.16% (the measured loss is higher) | yes |
| Predicted by the fit with a floor | 2.9940 | -0.26% | yes |

![The same plot with F's measured loss added next to the prediction](results/step7_prediction.png)

The main prediction lands within the course's 2%. The measured loss is above the line, which is the direction a loss floor would push it, and the fit with a floor was about four times closer. Refitting the line with F as a sixth point gives b = 0.0545 instead of 0.0564, the slope flattening as the floor would make it. This is one model, one seed and one extrapolation of 0.6 decades, so it shows that both fits held this far, not that the floor fit is the right model; a model several times larger would tell them apart better.

What I don't know: how much the losses move between seeds. With one seed per size, I can't say whether the 1.16% error is mostly the fit or mostly noise. The learning rate also matters here: the sweep chose 2 times the rule at the edge of its grid, and F trained at that multiplier without a check at its own size.

#### Step 8 · Try rewriting

Status: run twice on 31 December 2026, each time on one A100 40GB. The first attempt is flawed (below); its files are kept with `_first_attempt` in their names. The second attempt fixed both flaws and its files are the plain `step8_*` ones. Needs: one NVIDIA GPU; on a fresh machine step 8 builds the part of the corpus it needs itself (shard 0), and it does not need step 6's trained models, only its committed result files. Run: `./run.sh step8` (or `--tokens N` to change the size)

Check: Keep total tokens equal across the three mixes, so the only change is the share of rewritten text. Done in both attempts: each mix had 39,976,961 tokens, and `results/step8_mixes.json` (and `step8_mixes_first_attempt.json`) record `equal_tokens_in_every_mix: true`. A test also checks it (`test_mixes_have_equal_tokens_and_the_asked_share_of_rewritten_text`).

##### First attempt (31 December 2026, flawed)

Generation took 1.08 hours and the three models 2.4 minutes in all. The step cuts training pages into chunks of up to 350 words and has Qwen2.5-1.5B-Instruct (Apache 2.0, not gated, pinned to commit 989aa79) rewrite them in order with vLLM 0.36.0's offline batch API, even chunks as an FAQ and odd chunks as a tutorial, with my own two prompts (in `solution/rewrite.py` and the result file). It also rewrites the chunks of 300 validation pages, as a held-out set of rewritten text. Then it trains three copies of model A on exactly the same number of tokens with 0%, 30% and 100% of them rewritten. The rewritten part of a mix takes the first chunks and the original part takes chunks after them, so no chunk is in a mix twice. Each model is scored on step 6's validation set, the FineWeb-Edu pages and the held-out rewrites.

The rewriting (`results/step8_rewrite_first_attempt.json`): 106,329 chunks (53,165 FAQs, 53,164 tutorials), 47.3 M input and 45.4 M output tokens (Qwen's tokenizer) in 3,876 seconds, 11,706 output tokens a second; 3,319 rewrites (3.1%) stopped at the 768-token limit. I had guessed 12,000 tokens a second. The first round rewrote more chunks than the mixes needed, because the rewrites came out longer than the chunks, so some of the rewrites went unused. The three examples in the result file are faithful FAQs and tutorials of the start of their chunks, formatted as Markdown lists; I read only those three, cut at 600 characters, so I can't say how often the model adds facts.

Smaller than the brief: 40 M training tokens of rewritten text instead of 100 M. At the measured speed, 100 M output tokens would have taken about 2.4 hours of generation. Model A on 40 M tokens is about 4 tokens per parameter, under the Chinchilla 20, the same for all three mixes.

The three mixes (`results/step8_mixes_first_attempt.json` and `results/step8_runs_first_attempt/`, losses in nats per token):

| Rewritten | rewritten tokens | original tokens | held-out filtered pages | FineWeb-Edu pages | held-out rewrites |
|---|---|---|---|---|---|
| 0% | 0 | 39,976,961 | 6.2607 | 6.2708 | 6.9985 |
| 30% | 11,993,088 | 27,983,873 | 5.8607 | 5.8483 | 4.4537 |
| 100% | 39,976,961 | 0 | 6.2223 | 6.1915 | 4.4287 |

![Final losses of the three mixes on three held-out sets, first attempt](results/step8_mixes_first_attempt.png)

As measured, the 30% mix has the lowest loss on original web text by 0.4 nats, and both mixes with rewrites are far better on held-out rewrites. **I don't trust the first of those, for two reasons.**

The first is a flaw in my chunking. `rewrite.chunks` split a page at blank lines and joined the words of each piece with single spaces. FineWeb's text separates paragraphs with single line breaks, not blank lines (I checked on the kept pages of the smoke run's sample of shard 0), so every chunk lost all of its line breaks. The original text in the mixes is one long line per chunk, while the validation pages and the FineWeb-Edu pages are full of line breaks, and so are the rewrites (the examples are Markdown lists). The 0% model never saw a line break; the 30% and 100% models saw them in the rewrites. The losses show the mismatch: every step 6 model ended with its validation loss within 0.01 nats of its training loss over the last full evaluation interval (within 0.04 if you take the shorter interval at the very end), while the 0% model ended at 5.87 on its training text (the same last full interval) and 6.26 on the validation pages, 0.39 apart.

The second is that the three short runs trained badly. The 0% model's training loss of 5.87 after 40 M tokens is worse than step 6's model A, the same model, managed on its training text after 36 M tokens, 5.00, and A was then still in the middle of its schedule (`results/step6_runs/A_lr2.json`). I don't think line breaks explain that. The step 8 runs used step 6's learning-rate multiplier, which gives 7.6e-3 at their smaller compute, with a warm-up of only 30 steps of 610. The cause may be the short warm-up, the higher peak, or both; I didn't test them apart.

My verdict, the brief's success criterion: at this scale, and with these two problems, I can't say whether rewritten text helped. What the run does show is narrower: a model trained only on rewrites is no better on ordinary web text than one trained on the line-break-free originals (6.22 against 6.26), while it is much better on text in the rewrites' own style (4.43 against 7.00). To answer the question, step 8 had to run again with both problems fixed, rewriting included, since the chunks change. That is the second attempt.

##### Second attempt (31 December 2026)

Status: run on 31 December 2026 on a fresh spot A100 40GB, from commit 6dc6e12: 1.41 machine-hours including setup, $3.10, no preemption (`results/gpu_runs.json`). Generation took 0.80 hours and the three models 148 seconds of training. It built only shard 0 of the corpus and used no model from step 6. The run's log, with home paths replaced by `~` and progress bars removed, is `results/step8_second_attempt.log`; the shard count, the rewrite overshoot and the classifier's cut below come from it.

What changed from the first attempt (the code in `solution/`):

- `rewrite.chunks` splits a page at its single line breaks and keeps them: a chunk is whole lines of the page joined with the same line breaks, and only a single line longer than 350 words is cut, at word boundaries. So the original text, the rewrites and the validation pages all have line breaks. Two new tests check it on FineWeb-style text (`test_chunks_keep_fineweb_line_breaks`, `test_a_line_longer_than_a_chunk_is_cut_at_words_and_keeps_its_neighbours`); the old test checked only that every word was kept, which is how the flaw got through.
- The three runs train model A exactly as step 6 trained it: the same peak learning rate (6.2e-3, the DeepSeek rule times step 6's multiplier of 2 at A's step 6 compute), the same batch (128 sequences) and the same warm-up length, 138 steps, capped at a quarter of the run. The first attempt put its own, smaller compute into the rule, which gave a higher peak (7.6e-3), and it kept step 6's warm-up share of 5%, which at 610 steps is only 30 steps. The first attempt's bad training may have come from the short warm-up, the higher peak, or both (its chunks were also different), and I did not test them apart. So I went back to the settings that had worked for this model, the peak and the warm-up length rather than the warm-up share: a short run climbs to the same peak and, I assume, needs as many steps to get there safely. The cosine decay then has 472 steps instead of 580.
- A check: after the 0% run, step 8 reads step 6's model A off its curve at the same number of tokens, on the same 1 M validation tokens. A's loss there is mid-schedule, at a high learning rate, so a run that has finished its schedule should be at or below it. If the 0% run is more than 0.15 nats worse, step 8 stops before the other two runs and says why (`--no-check` goes on anyway). The first attempt would have failed it by about 1.5 nats (6.23 against 4.76 for A at 40 M tokens). The result is recorded in `step8_mixes.json` as `check_against_step6`.
- The rewriting wastes less: the first round rewrites half of what an equal length would need, and later rounds use the measured tokens per rewrite. In the first attempt the first round rewrote more chunks than the mixes needed (its log, which is not committed, has the count). In the second, the first round stopped short and the second round overshot by 1.05%: 40,394,767 rewritten tokens for 39,976,961 needed (`results/step8_second_attempt.log`).
- On a fresh machine step 8 builds only what it needs. It needs about 3 × 40 M = 120 M tokens of filtered text as the source of its chunks, and one shard holds about 214 M, so `corpus.prepare` stops after shard 0 (about 10 minutes by step 6's timings). `--corpus-tokens` changes that amount. Step 8 does not use step 6's models. It reads step 6's learning-rate multiplier from `results/step6_scaling.json` and A's curve from `results/step6_runs/A_lr2.json`, both committed. The classifier is retrained on the new machine with several threads, which fastText does not make repeatable, so its kept pages can differ from step 6's. They did: by the run's log, the cut on shard 0 was 0.0689 against step 6's 0.0723 (`results/step6_corpus.json`), with the same number of pages kept (194,798), so some pages differ. `shuffled_pages` shuffles by position, so with a different list the 5,000 validation pages are likely mostly different pages, and the tokenizer, trained on the next 60,000, is a different tokenizer. So step 8's validation set and tokenizer are likely a different sample of the same distribution than step 6's, and losses in nats per token under two different tokenizers are not strictly comparable. I have not measured how much that moves the losses; the check's comparison with step 6 carries this mismatch.

Checks (`results/step8_mixes.json`, `results/step8_runs/`, `results/step8_rewrite.json`):

- Equal tokens: each mix had 39,976,961 tokens (11,993,088 of them rewritten in the 30% mix), and `equal_tokens_in_every_mix` is true.
- Training settings: all three runs used peak learning rate 6.25e-3, 138 warm-up steps and 610 steps of 128 sequences, as planned.
- Line breaks: the three example chunks in `step8_rewrite.json` keep their page's line breaks (1 to 3 each in the first 600 characters), and the rewrites have them too.
- Against step 6: the 0% run ended at 4.809 on the first 1 M validation tokens, and step 6's model A was at 4.755 after the same number of tokens, 0.054 nats worse, inside the 0.15 allowed, so it passed. Its training loss over its last full evaluation interval (4.79) and its final validation loss (4.82) are now within 0.04 of each other, where the first attempt's were 0.39 apart. The small gap to step 6 can come from the chunks (each at most 350 words with an end-of-text token, against whole pages in step 6) and from the different validation pages and tokenizer.

The rewriting: 83,576 chunks (41,788 FAQs and 41,788 tutorials), 35.5 M input and 34.1 M output tokens (Qwen's tokenizer) in 2,868 seconds, 11,903 output tokens a second; 1,953 rewrites (2.3%) stopped at the 768-token limit. I read the three examples in the result file, cut at 600 characters. They are Markdown FAQs and step-by-step tutorials. The third FAQ's chunk starts with a table about energy storage, and its rewrite's first two answers are about solar energy's initial cost compared with other renewables (it says lower) and about cloudy days, neither of which is in the visible 600 characters of the chunk. The rest of the chunk may cover them, but it looks like the model adds claims. I have not measured how often.

The three mixes (losses in nats per token). The final evaluation scores at most 4 M tokens of each held-out set. The validation pages have 4 M, but the other two sets are smaller and were scored whole: the FineWeb-Edu pages are about 3.7 M tokens and the 856 held-out rewrites about 0.4 M (both my estimates; the committed files record only the 4 M cap, and the trainer now records the tokens it scored for each set). Tier 0 found 13-word overlaps between half a shard of its filtered corpus and 7.7% of the FineWeb-Edu pages, and I did not check Tier 1's corpus, so the FineWeb-Edu column may read a little low:

| Rewritten | rewritten tokens | original tokens | held-out filtered pages | FineWeb-Edu pages | held-out rewrites |
|---|---|---|---|---|---|
| 0% | 0 | 39,976,961 | 4.8231 | 4.7594 | 4.6953 |
| 30% | 11,993,088 | 27,983,873 | 4.9291 | 4.8683 | 3.5804 |
| 100% | 39,976,961 | 0 | 5.3022 | 5.2225 | 3.4635 |

![Final losses of the three mixes on three held-out sets, second attempt](results/step8_mixes.png)

(The legend overlaps the 0% bar of the last group; the numbers are in the table.)

What it shows: with the formatting the same and the training fixed, the order on ordinary web text flips from the first attempt. Both mixes with rewritten text (30% and 100%) had higher loss on held-out web pages, 0.11 nats with 30% rewritten and 0.48 with all of it, on the filtered pages and almost the same on FineWeb-Edu's pages from another crawl. On text in the rewrites' own style, the mixes with rewrites are about 1.1 to 1.2 nats better, and 30% of rewrites already gets most of that. The 0% model scores lower on the held-out rewrites (4.70) than on web pages (4.82): FAQ and tutorial text is easier to predict.

**Verdict** (the brief's success criterion): at my scale, rewriting a filtered web corpus into FAQs and tutorials with a 1.5 B model did not help. A 9 M-parameter model trained on 40 M tokens predicts held-out web text best with no rewritten text at all; both mixes with rewritten text (30% and 100%, the only shares I tried) had higher loss on held-out web pages (0.11 nats at 30%, 0.48 at 100%). What I measured is loss on web text, which favours a model trained on web text by construction; the case for rewriting is usually made on downstream tasks and larger models, and my models are too small for a task score that is not at chance (HellaSwag was close to chance for Tier 0's 17 M-parameter twins). Each mix was run once, so I don't know the seed-to-seed spread; the 0.48 gap is far larger than any run-to-run difference I would expect, the 0.11 gap probably is too, but I haven't measured it.

Also not done, in both attempts: HellaSwag (Tier 0's 17 M-parameter twins scored close to chance, and model A is smaller), any check of faithfulness beyond the three examples, and more than one seed.

## Lab checks

The course's success criteria for the whole lab.

- [x] A table of documents kept at each pipeline stage. Step 2.
- [x] A loss gap between the filtered and unfiltered twins, stated in tokens of extra training it is worth. Step 4: 1.87 nats on held-out FineWeb-Edu pages, worth about 45 M of 48 M tokens, with the caveats above (one seed, and the gap bundles the pipeline, the classifier and the source).
- [x] A scaling-law prediction that lands within 2% of the measured loss. Steps 6 and 7: the straight-line fit predicted 2.952 for the 105 M model and it measured 2.986, 1.16% off (the fit with a floor was 0.26% off). One seed, at smaller sizes than the brief.
- [x] A one-paragraph verdict on whether rewritten text helped at your scale. Step 8: no. At 9 M parameters and 40 M tokens, both mixes with rewritten text (30% and 100%) had higher loss on held-out web pages (0.11 nats at 30%, 0.48 at 100%), while helping on text in the rewrites' style. One seed, and loss on web text rather than a task score. (A first attempt with two flaws pointed the other way; it is kept and explained in step 8.)

## Tests

`./run.sh test` runs the tests in `tests/`, the same ones CI runs. There are 89, and they take about 5 seconds. They download nothing, call no API and need no trained model or GPU. The MLX GPT tests skip themselves where MLX is not installed. Against the starter, the ones that test the TODO functions fail until you write them (38 do; the two step 8 tests that need step 6's results skip themselves against the starter, whose results go to `outputs/`). They check:

- The classifier (`classifier.py`): labels from scores, that `select_top` keeps the right share in the original order and breaks ties toward the earlier page, and precision at a share.
- The schedule and the gap (`twins.py`): the learning rate warms up, peaks and ends at a tenth and never rises after the warm-up; `tokens_to_reach` interpolates, returns nothing when the loss is never reached, and handles a curve that starts below it; the batches are shifted by one token, one pass sees every token once, and a batch depends only on the step and the seed; token files have the exact count.
- The GPT (`gpt.py`): changing a later token does not change earlier logits, the untrained loss is about the log of the vocabulary, and one step lowers the loss on a fixed batch.
- HellaSwag (`hellaswag.py`): the preprocessing, and that the unnormalised pick prefers the short ending and the normalised pick does not punish length.
- The leak search (`leaks.py`): fewer than 13 words give no shingles, a text of n words gives n minus 12, case and punctuation do not matter, a planted text is found with its source named, 12 shared words are not enough, and an unrelated page has no overlap.
- The labelling (`label.py`, `llm.py`): the prompt, parsing a score from a reply, the budget stop and an unpriced model, all against a fake model.
- The pipeline's stats reader and the data helpers, that no result file contains a home folder path or the machine's user name, and that every starter module imports.
- Tier 1 (`test_tier1.py`), from the brief's checks: C = 6 N D for a run; the five sizes grow and the step 7 model has 1.8 to 2.2 times the largest one's parameters; every run gets 20 tokens per parameter in whole batches; the parameter count in `scaling.py` matches the PyTorch model; the straight-line fit recovers the exponent of synthetic power-law points (exactly, and within 0.005 with noise), and the fit with a floor recovers its floor and exponent; the 2% bar; the three mixes have exactly the same number of tokens and the asked share of rewritten tokens, and no chunk appears in a mix in both forms; chunks keep every word, stay under the limit and keep FineWeb's line breaks; step 8 trains model A with step 6's learning rate, batch and warm-up, and its check against step 6 passes a good run and stops a run as bad as the first attempt's. For the PyTorch model: later tokens do not change earlier logits, the untrained loss is about the log of the vocabulary, the targets are the inputs shifted by one, a few dozen steps on the CPU lower the loss, and a run stopped after a checkpoint resumes to the same final loss as a run that was not stopped.

Not tested: the steps themselves end to end (I ran them; Tier 1 also has the `FLAB_SMALL=1` smoke run), anything on CUDA (bfloat16, torch.compile, fused AdamW, memory), vLLM, the datatrove stages (their own tests cover them), and the numbers in the README (they come from the result files). The first chunking test checked only that every word is kept, not the line breaks, which is how step 8's first-attempt flaw got through; two tests now check line breaks.

## Results

| File | From |
|---|---|
| `step1_raw_text.json` | Step 1 |
| `step2_pipeline.json` | Step 2: documents and seconds per stage, for both sources |
| `step3_classifier.json` | Step 3: the table by number of labels, the cut, the pages I read |
| `label_llm.json` | The LLM labelling: score counts, tokens and cost |
| `step3_classifier_llm.json` | Step 3 trained on the LLM labels (`--labels llm`) |
| `dev_runs.json` | The labelling runs before the committed one (a hand copy of numbers from a file that was overwritten; no environment block) |
| `step4_lr_check.json` | Step 4 `--lr-check` |
| `step4_filtered.json`, `step4_unfiltered.json`, `step4_twins.json`, `step4_twins.png` | Step 4 |
| `step5_leaks.json` | Step 5, including the loss on the pages without overlap |
| `step6_corpus.json` | Step 6's corpus: shards, pages kept, tokens, the classifier's scores, timings. Its date stamp is step 7's, because step 7 wrote it again with the same content (fixed since) |
| `step6_runs/` | One file per model of step 6 (the sweep and the five sizes): settings, loss curve, final losses, speed, memory |
| `step6_scaling.json`, `step6_scaling.png` | Step 6: the sweep, the points, both fits, the prediction for F |
| `step7_F.json`, `step7_prediction.json`, `step7_prediction.png` | Step 7: the run, and the prediction against the measured loss |
| `step8_rewrite.json` | Step 8's second attempt: the rewriting's model, prompts, tokens, speed, three examples |
| `step8_runs/`, `step8_mixes.json`, `step8_mixes.png` | Step 8's second attempt: the three models, their losses, and the check against step 6 |
| `step8_rewrite_first_attempt.json` | Step 8's first attempt (flawed): the rewriting's model, prompts, tokens, speed, three examples |
| `step8_runs_first_attempt/`, `step8_mixes_first_attempt.json`, `step8_mixes_first_attempt.png` | Step 8's first attempt (flawed): the three models and their losses |
| `gpu_runs.json` | The machines, hours and cost of the Tier 1 run (written by hand) |

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run. The `git_commit` field in a result file is the last commit before the run, marked dirty when the code that produced it was not committed yet; `label_llm.json` and `step3_classifier_llm.json` record a clean commit. The trained models are not saved. The paid steps are `label` ($0.18 for the committed run and $0.31 with the runs before it) and the Tier 1 GPU time (about $27.38, `gpu_runs.json`). The Tier 1 result files were written on the GPU machine, which had no `.git`; their `git_commit` comes from the `COMMIT` file `gpu/gcp.sh` copies there (b882b88 for steps 6 and 7, f04044a for step 8's first attempt, 6dc6e12 for its second).

## What I did not do

- A control twin on a random sample of FineWeb, which would separate the classifier's value from FineWeb's. Also a second seed.
- All 8 pieces of the FineWeb shard, or more than one shard.
- The full size of the brief for the twins.
- Tier 1 at the brief's sizes (10 M to 150 M parameters and a 300 M test model). Mine are 9 M to 54 M and 105 M; see step 6.
- More than one seed per Tier 1 model, so I have no measure of the run-to-run spread next to the 2% bar.
- A learning-rate sweep wider than 0.5 to 2 times the rule; the best value for model A was at the edge.
- 100 M tokens of rewriting in step 8 instead of 40 M, a larger model for step 8, a task score, a measure of how often the rewrites add claims, and more than one seed per mix.
- Step 2's datatrove stages on Tier 1's shards (`--datatrove` runs the three per-page filters, and has not run); HellaSwag for the Tier 1 models.
- A leak check of Tier 1's corpus against the FineWeb-Edu pages, as step 5 did for Tier 0 (which found overlaps touching 7.7% of those pages from half a shard).

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 08
- MLX: https://github.com/ml-explore/mlx
- FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- FineWeb: https://huggingface.co/datasets/HuggingFaceFW/fineweb
- Common Crawl: https://commoncrawl.org/get-started
- datatrove: https://github.com/huggingface/datatrove
- fastText: https://fasttext.cc/
- nanoGPT: https://github.com/karpathy/nanoGPT
- HellaSwag: https://huggingface.co/datasets/Rowan/hellaswag
- Chinchilla (Hoffmann et al. 2022), the 20 tokens per parameter: https://arxiv.org/abs/2203.15556
- DeepSeek LLM (2024), the learning-rate and batch-size fits in section 3.1: https://arxiv.org/abs/2401.02954
- vLLM: https://github.com/vllm-project/vllm
- Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
