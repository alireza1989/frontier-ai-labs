# Lab 04 · Build a small corpus, then train on it twice

Course chapter 08, "Pretraining: data and scaling laws", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `pretraining`.

This lab builds a small web-text pipeline (language filter, quality rules, deduplication and a quality classifier trained on LLM labels), then trains the same small GPT on filtered and unfiltered text to see what data quality is worth. On a rented GPU it fits a scaling law, tests the prediction, and tries training on rewritten text.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 to 5 are written and ran on my Mac (M1 Pro, 16 GB, MLX and CPU) on 27 December 2026. The twins are smaller than the brief asks for: 17.1 M parameters and 48 M tokens each, where the brief says 20 to 30 M parameters and about 300 M tokens. I made them smaller so both finish in about 80 minutes on this machine.
- Step 3 trained its main classifier on free labels (see step 3). The LLM labelling (`./run.sh label`) ran on 29 December 2026 on my new Mac (M5 Pro, 48 GB) with `claude-haiku-5-5`, for $0.18, and a classifier trained on its 2,000 labels is compared with the others in step 3. With a first labelling run that failed and a small check ($0.13 together, `results/dev_runs.json`), the labelling cost $0.31.
- Tier 1 (steps 6 to 8) is written and has not run. It needs an NVIDIA GPU (I plan one A100 40GB). Only its tests and a tiny smoke run on my Mac's CPU (`FLAB_SMALL=1`, which writes to `outputs/`, not `results/`) have run. The model sizes are smaller than the brief's, because the brief's sizes do not fit the course's time estimate (see step 6).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with about 9 GB of free disk. Apple silicon for the twins (the code uses MLX). An LLM API key only for the labelling step. | $0, 8 to 10 h |
| Tier 1 | One NVIDIA GPU. I plan an A100 40GB (Google Cloud `a2-highgpu-1g`, spot) and about 200 GB of disk. | about 8 GPU-hours, $15 to 40 |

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
| `rewrite.py` | Step 8: chunks, the two prompts, generation with vLLM, and the mixes | `mix` |
| `plan.py`, `step6.py` to `step8.py` | Print the plan; run a Tier 1 step | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step4   # runs starter/step4.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 3 needs `select_top`. Step 4 needs `lr_at`, `tokens_to_reach`, `pick` and the two GPT functions. Step 5 needs `shingles`. Steps 6 and 7 need `lr_at`, `compute_6nd`, the two fits and `CausalSelfAttention.forward`; step 8 also needs `mix`. Starter runs write to `outputs/starter/`, which git ignores, so they never overwrite the committed results. `./run.sh <step>` with `FLAB_SMALL=1` runs a step at a tiny size (a few thousand pages, 150 k tokens) in about a minute; that is what `scripts/run_all.sh` does, and it writes to `outputs/solution-small/`, not to `results/`.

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

Status of all three steps: not run yet. They need one NVIDIA GPU. I plan an A100 40GB on Google Cloud (`a2-highgpu-1g`, $2.20 an hour on spot), with about 200 GB of disk. Every hour and dollar figure in this section is an estimate, not a measurement: `./run.sh plan` prints them, from an assumed 35% of the A100's peak bfloat16 throughput (25% for an H100) and an assumed vLLM speed. When the steps have run, the result files will have the real tokens per second, and this section will use those.

By that estimate the whole of Tier 1 takes about 7 to 8 hours on one A100 40GB, about $17 on spot: the data step (my guess is 30 to 60 minutes; I have nothing to base it on but the smoke run), step 6 about 1.9 hours of training, step 7 about 3.5 hours, step 8 about 1 hour (nearly all of it generation), and some minutes per model for torch.compile and evaluation. An H100 would take less than half the training time by the same estimate, but it costs three times as much an hour, so at the utilisation I assume it comes out about the same or dearer, and one-GPU H100 machines on Google Cloud are sold as spot or flex-start only. So I recommend the A100 40GB; the largest model fits in 40 GB with micro-batches of 32 sequences (not measured yet).

How to run it on a fresh machine (`gpu/README.md` has the general steps):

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

The first run of `uv run --project tier1` installs torch with its CUDA libraries, and step 8 adds vLLM; that takes some minutes and several GB. `TERMINATION_ACTION=STOP` makes Google stop the spot machine if it takes it back, instead of deleting it with its disk. Then `gpu/gcp.sh start lab04` and the same `run` command carry on where it stopped: the data step skips finished shards, a model with a result file is skipped, and a model that was cut off resumes from its last checkpoint (one every 5% of its steps). Don't run `setup` again on a stopped machine; it replaces the copy, `outputs/` with the data and checkpoints included. A stopped machine still pays for its disk, so delete it when the run is done.

On a laptop, `FLAB_SMALL=1 ./run.sh step6` (then `step7`, `step8`) runs the same code at a toy size in about a minute or less each, on the CPU or (the default on a Mac) MPS: 20,000 pages of one shard, models of 38 k to 430 k parameters, a 2,048-token vocabulary, 2 tokens per parameter, and a stand-in for the rewriting model that only reformats the text. It writes to `outputs/solution-small/`. Its numbers mean nothing; it only shows that the steps run from start to end.

**The corpus.** Steps 6 to 8 share one corpus, which step 6 builds first (`solution/corpus.py`). Step 7's model trains on 2.1 B tokens, and every model trains on the start of the same token file, so the corpus has to hold 2.1 B tokens of filtered text, about twenty times what Tier 0 made. It is built on the GPU machine from scratch with Tier 0's code: FineWeb shards of the same crawl (CC-MAIN-2024-10) at the pinned commit, step 3's fastText classifier trained on 50,000 of FineWeb-Edu's published labels, and the top 20% of each shard by its score. A 16,384-token BPE (Tier 0's tokenizer code) is trained on the kept pages of the first shard. The first 5,000 kept pages of that shard are held out, and the first 4 M tokens of them are the validation set of every Tier 1 model. The step downloads shards until it has enough tokens; at about 190 M kept tokens a shard (my estimate, from the 810 words per kept page in Tier 0 and a guess of 1.2 tokens a word), that is 11 or 12 shards, about 25 GB.

What I left out: step 2's datatrove stages. In Tier 0 they removed 1.3% of FineWeb's pages, because FineWeb already went through filters of the same kinds and a MinHash deduplication within its crawl, and they took about 35 minutes for half a shard on my Mac. For a dozen shards that would be many hours of the GPU machine's CPU time, by my estimate. The classifier, which does nearly all of the filtering here, takes a few minutes a shard. `./run.sh step6 --datatrove` runs the three per-page filters before the classifier anyway; I have not run it.

#### Step 6 · Fit a scaling law

Status: not run yet. Needs: one NVIDIA GPU; on an A100 40GB about 1.9 hours of training plus the data step (estimate). Run: `./run.sh step6`

Check: Use C = 6 × parameters × tokens for compute. The five points on a log-log plot should fall close to a straight line; one that does not usually had a bad learning rate.

The brief asks for five models from 10 M to 150 M parameters at 20 tokens per parameter (the Chinchilla ratio), and a test model twice the largest. That is about 12 B tokens of training and 1.4 × 10^19 FLOPs, which by my estimate is about 37 hours on one A100, or about 16 hours on an H100 at the utilisation I assume, far over the course's "about 8 GPU-hours". So I scaled the sizes down until steps 6 and 7 together fit in about 5.4 hours of A100 training (estimate), with the same design otherwise:

| Model | layers | width | heads | parameters | tokens (20 per parameter) | batch (sequences of 512) | steps | C = 6 N D |
|---|---|---|---|---|---|---|---|---|
| A | 6 | 256 | 4 | 9.05 M | 181 M | 128 | 2,762 | 9.8e15 |
| B | 7 | 320 | 5 | 14.0 M | 280 M | 128 | 4,278 | 2.4e16 |
| C | 8 | 384 | 6 | 20.7 M | 413 M | 128 | 6,304 | 5.1e16 |
| D | 8 | 512 | 8 | 33.8 M | 677 M | 256 | 5,163 | 1.4e17 |
| E | 11 | 576 | 9 | 53.6 M | 1.07 B | 256 | 8,172 | 3.4e17 |
| F (step 7) | 13 | 768 | 12 | 105.0 M | 2.10 B | 512 | 8,013 | 1.3e18 |

These numbers come from `scaling.py` (`./run.sh plan` prints them), not from a run. The parameter count is every parameter once, including the token embedding, which is also the output layer, so its matrix multiply is part of 6 N. F has 1.96 times E's parameters. The fit spans 1.5 decades of compute and step 7 is 0.6 decades beyond the last point.

The model is Tier 0's GPT rewritten in PyTorch (`solution/torch_gpt.py`): nanoGPT's layout, a context of 512 tokens, tied embeddings, AdamW (0.9, 0.95, weight decay 0.1 on the matrices), gradient clipping at 1.0, Tier 0's schedule (linear warm-up for 5% of the steps, cosine decay to a tenth), bfloat16 autocast and torch.compile.

Learning rate and batch size: a single learning rate for all sizes would favour some sizes and put others off the line, which is what the brief warns about. I took the peak learning rate and the batch size from the fits in the DeepSeek LLM paper (section 3.1): learning rate 0.3118 × C^-0.125 and batch 0.2920 × C^0.3271 tokens, the batch rounded to a power of two of sequences. That gives 3.1e-3 for A down to 1.7e-3 for F, and batches of 65 k to 262 k tokens. Those fits come from DeepSeek's models, data and schedule, at 1e17 to 2e19 FLOPs (my three smallest models are below that), so step 6 checks them first: it trains A and C at 0.5, 1 and 2 times that learning rate and uses the multiplier with the lowest mean validation loss for every size, F included. If the best multiplier is at the edge of that grid, the result file says so. `--no-sweep` skips the check and uses 1.

The fit: validation loss (nats per token on the fixed 4 M held-out tokens) against C = 6 N D, as a straight line on log-log axes, loss = a × C^-b. That is the main fit and the one step 7 judges, because it is what the brief's check describes and because five points over 1.5 decades cannot pin down three parameters well. Step 6 also fits loss = e + a × C^-b, with an irreducible loss e, and reports its prediction next to the main one. A curve with a floor bends upward in log-log, so if there is a floor the straight line will predict too low a loss for F. The result file also gives each point's distance from the line in percent.

Results it writes: `results/step6_corpus.json` (shards, pages kept, the classifier's held-out scores, tokens, timings), `results/step6_runs/<model>_lr<multiplier>.json` (each model's settings, loss curve, final losses on the validation set and the FineWeb-Edu pages, tokens per second, peak memory), `results/step6_scaling.json` (the sweep, the points, both fits and the predictions for F) and `results/step6_scaling.png`.

#### Step 7 · Test the prediction

Status: not run yet. Needs: one NVIDIA GPU, after step 6; on an A100 40GB about 3.5 hours (estimate). Run: `./run.sh step7`

This trains F, 105 M parameters on 2.1 B tokens, with the same recipe and the learning-rate multiplier step 6 chose, and compares its validation loss with the loss step 6 wrote down before F was trained. The course's bar is within 2% of the measured loss. It also reports the error of the fit with a floor, and the line refitted with F as a sixth point, for information. It stops if `scaling.py` was changed since step 6, so the prediction and the run are for the same model.

Results it writes: `results/step7_F.json` (the run), `results/step7_prediction.json` (measured and predicted losses, the errors in percent and whether each is within 2%) and `results/step7_prediction.png`.

Not done: one seed per model, so I will have no measure of the run-to-run spread, which matters next to a 2% bar.

#### Step 8 · Try rewriting

Status: not run yet. Needs: one NVIDIA GPU, after step 6 has built the corpus; on an A100 40GB about 1 hour (estimate), nearly all of it generation. Run: `./run.sh step8` (or `--tokens N` to change the size)

Check: Keep total tokens equal across the three mixes, so the only change is the share of rewritten text. Automated: `test_mixes_have_equal_tokens_and_the_asked_share_of_rewritten_text`, and the step records `equal_tokens_in_every_mix`.

The step cuts training pages into chunks of up to 350 words, at paragraph breaks, and has Qwen2.5-1.5B-Instruct (Apache 2.0, not gated, pinned to a commit in `solution/rewrite.py`) rewrite them in order with vLLM's offline batch API, even chunks as an FAQ and odd chunks as a tutorial, with my own two prompts (in `rewrite.py` and the result file). It rewrites until the rewrites hold as many tokens as each model trains on, and also rewrites the chunks of 300 validation pages, as a held-out set of rewritten text. Then it trains three copies of model A on exactly the same number of tokens, with 0%, 30% and 100% of them rewritten. The rewritten part of a mix takes the first chunks and the original part takes chunks after them, so no chunk is in a mix twice; the training loop shuffles the blocks, so the two parts are mixed. Each model is scored on step 6's validation set (original filtered pages), the FineWeb-Edu pages and the held-out rewrites.

Smaller than the brief: the brief rewrites 100 M tokens. My default is 40 M, about 1 hour of generation on an A100 if vLLM makes about 12,000 output tokens a second with this model (a guess); 100 M would take about 2.3 hours at that speed. Each mix trains on 40 M tokens, one pass, so even the 100% mix sees no text twice, and model A gets about 4 tokens per parameter, under the Chinchilla 20, the same for all three mixes. Rewriting runs in its own process before training, so vLLM has released the GPU, and it resumes: finished rewrites are kept in a file and skipped on a rerun.

Results it writes: `results/step8_rewrite.json` (the model and commit, the prompts, chunks rewritten, how many hit the output limit, tokens in and out, seconds and output tokens per second, and three rewrites next to their originals to read), `results/step8_runs/rewritten_<share>.json`, `results/step8_mixes.json` and `results/step8_mixes.png`.

Not done: HellaSwag (Tier 0's 17 M-parameter twins scored close to chance, and model A is smaller), a check of the rewrites' faithfulness beyond reading the three examples, and more than one seed.

## Lab checks

The course's success criteria for the whole lab.

- [x] A table of documents kept at each pipeline stage. Step 2.
- [x] A loss gap between the filtered and unfiltered twins, stated in tokens of extra training it is worth. Step 4: 1.87 nats on held-out FineWeb-Edu pages, worth about 45 M of 48 M tokens, with the caveats above (one seed, and the gap bundles the pipeline, the classifier and the source).
- [ ] A scaling-law prediction that lands within 2% of the measured loss. Written (steps 6 and 7), not run yet; needs a GPU.
- [ ] A one-paragraph verdict on whether rewritten text helped at your scale. Written (step 8), not run yet; needs a GPU.

## Tests

`./run.sh test` runs the tests in `tests/`, the same ones CI runs. There are 85, and they take about 5 seconds. They download nothing, call no API and need no trained model or GPU. The MLX GPT tests skip themselves where MLX is not installed. Against the starter, the ones that test the TODO functions fail until you write them (35 do). They check:

- The classifier (`classifier.py`): labels from scores, that `select_top` keeps the right share in the original order and breaks ties toward the earlier page, and precision at a share.
- The schedule and the gap (`twins.py`): the learning rate warms up, peaks and ends at a tenth and never rises after the warm-up; `tokens_to_reach` interpolates, returns nothing when the loss is never reached, and handles a curve that starts below it; the batches are shifted by one token, one pass sees every token once, and a batch depends only on the step and the seed; token files have the exact count.
- The GPT (`gpt.py`): changing a later token does not change earlier logits, the untrained loss is about the log of the vocabulary, and one step lowers the loss on a fixed batch.
- HellaSwag (`hellaswag.py`): the preprocessing, and that the unnormalised pick prefers the short ending and the normalised pick does not punish length.
- The leak search (`leaks.py`): fewer than 13 words give no shingles, a text of n words gives n minus 12, case and punctuation do not matter, a planted text is found with its source named, 12 shared words are not enough, and an unrelated page has no overlap.
- The labelling (`label.py`, `llm.py`): the prompt, parsing a score from a reply, the budget stop and an unpriced model, all against a fake model.
- The pipeline's stats reader and the data helpers, that no result file contains a home folder path or the machine's user name, and that every starter module imports.
- Tier 1 (`test_tier1.py`), from the brief's checks: C = 6 N D for a run; the five sizes grow and the step 7 model has 1.8 to 2.2 times the largest one's parameters; every run gets 20 tokens per parameter in whole batches; the parameter count in `scaling.py` matches the PyTorch model; the straight-line fit recovers the exponent of synthetic power-law points (exactly, and within 0.005 with noise), and the fit with a floor recovers its floor and exponent; the 2% bar; the three mixes have exactly the same number of tokens and the asked share of rewritten tokens, and no chunk appears in a mix in both forms; chunks keep every word and stay under the limit. For the PyTorch model: later tokens do not change earlier logits, the untrained loss is about the log of the vocabulary, the targets are the inputs shifted by one, a few dozen steps on the CPU lower the loss, and a run stopped after a checkpoint resumes to the same final loss as a run that was not stopped.

Not tested: the steps themselves end to end (I ran Tier 0's; Tier 1's have only had the `FLAB_SMALL=1` smoke run on a CPU), anything on CUDA (bfloat16, torch.compile, fused AdamW, memory), vLLM, the datatrove stages (their own tests cover them), and the numbers in the README (they come from the result files).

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
| `step6_corpus.json`, `step6_runs/`, `step6_scaling.json`, `step6_scaling.png` | Step 6 (not run yet) |
| `step7_F.json`, `step7_prediction.json`, `step7_prediction.png` | Step 7 (not run yet) |
| `step8_rewrite.json`, `step8_runs/`, `step8_mixes.json`, `step8_mixes.png` | Step 8 (not run yet) |
| `gpu_runs.json` | The machine, hours and cost of the Tier 1 run (not run yet) |

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run. The `git_commit` field in a result file is the last commit before the run, marked dirty when the code that produced it was not committed yet; `label_llm.json` and `step3_classifier_llm.json` record a clean commit. The trained models are not saved. The only paid step is `label`: $0.18 for the committed run and $0.31 with the runs before it.

## What I did not do

- A control twin on a random sample of FineWeb, which would separate the classifier's value from FineWeb's. Also a second seed.
- All 8 pieces of the FineWeb shard, or more than one shard.
- The full size of the brief for the twins.
- Running steps 6 to 8. They are written and have only had a tiny smoke run on a CPU.
- Tier 1 at the brief's sizes (10 M to 150 M parameters and a 300 M test model). Mine are 9 M to 54 M and 105 M; see step 6.
- Rewriting 100 M tokens in step 8; the default is 40 M.
- Step 2's datatrove stages on Tier 1's shards (`--datatrove` runs the three per-page filters, and has not run); HellaSwag for the Tier 1 models; more than one seed per model.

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
