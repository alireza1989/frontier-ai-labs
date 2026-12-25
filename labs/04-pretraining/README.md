# Lab 04 · Build a small corpus, then train on it twice

Course chapter 08, "Pretraining: data and scaling laws", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `pretraining`.

This lab builds a small web-text pipeline (language filter, quality rules, deduplication and a quality classifier trained on LLM labels), then trains the same small GPT on filtered and unfiltered text to see what data quality is worth. On a rented GPU it fits a scaling law, tests the prediction, and tries training on rewritten text.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with about 20 GB of free disk, and an LLM API key for the labelling step. The twin training runs take hours. | $0, 8–10 h |
| Tier 1 | One rented GPU. | about 8 GPU-hours, $15–40 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

nanoGPT also runs on CUDA or the CPU. A free Colab GPU is much faster than a CPU for the twins.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/04-pretraining
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: datatrove 0.11.0, fasttext-wheel 0.9.2, scikit-learn 1.10.0, datasketch 2.1.0, datasets 5.2.0, mlx 0.33.0 (macOS only), torch 2.16.0, numpy 2.5.5, matplotlib 3.11.2, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): karpathy/nanoGPT; datatrove's examples/fineweb.py (the full FineWeb recipe).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: the same packages, with a CUDA build of torch. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Get raw text

Status: not run yet. Needs: laptop CPU, about 20 GB of free disk. Run: `./run.sh step1`

Check: Common Crawl WET files are already plain text, so you can skip HTML extraction for the unfiltered shard.

#### Step 2 · Build a pipeline with datatrove

Status: not run yet. Needs: laptop CPU, about 20 GB of free disk. Run: `./run.sh step2`

Check: Datatrove's `LanguageFilter`, `GopherRepetitionFilter`, `GopherQualityFilter` and the MinHash dedup steps write stats per stage. Each stage should drop a share you can explain; a stage that drops almost nothing or almost everything is misconfigured.

#### Step 3 · Train a quality classifier

Status: not run yet. Needs: laptop and an LLM API key. Run: `./run.sh step3`

Check: Hold out a few hundred labelled documents. Read 20 of the top-scored and 20 of the lowest-scored before you trust the classifier.

#### Step 4 · Train two twins

Status: not run yet. Needs: Mac with Apple silicon (MLX) or a GPU; takes hours. Run: `./run.sh step4`

Check: Tokenize both corpora with the same tokenizer and train with the same seed and settings. The only difference between the twins should be the data.

#### Step 5 · Check for leaks

Status: not run yet. Needs: laptop CPU, about 20 GB of free disk. Run: `./run.sh step5`

Check: Run the overlap search on the evaluation sets' text, not their ids, and report the count even if it is zero.

### Tier 1 · One rented GPU

#### Step 6 · Fit a scaling law

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step6`

Check: Use C ≈ 6 × parameters × tokens for compute. Five points on a log-log plot should fall close to a straight line; one that doesn't usually has a bad learning rate.

#### Step 7 · Test the prediction

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step7`

#### Step 8 · Try rewriting

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step8`

Check: Keep total tokens equal across the three mixes, so the only change is the share of rewritten text.

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A table of documents kept at each pipeline stage.
- [ ] A loss gap between the filtered and unfiltered twins, stated in tokens of extra training it is worth.
- [ ] A scaling-law prediction that lands within 2% of the measured loss.
- [ ] A one-paragraph verdict on whether rewritten text helped at your scale.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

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
