# Lab 19 · Teach a model new things without breaking it

Course chapter 35, "Continual learning", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `continual`.

This lab teaches a small model facts about a fictional company through retrieval, full fine-tuning and LoRA, and plots how much each route learns against how much it forgets on a fixed suite. On a rented H100 it adds self-distillation, trains skills in sequence, and tests whether KL divergence from the base model predicts forgetting.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with 16 GB or more. | $0, about 10 hours |
| Tier 1 | One rented H100 for about 15 hours. | about 15 GPU-hours, $30–60 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Without a Mac, fine-tune with transformers and PEFT on a free Colab GPU or any 16 GB GPU; Qwen3-0.6B fits for both LoRA and full fine-tuning.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/19-continual
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: mlx-lm 0.32.2 (macOS only), datasets 5.2.0, torch 2.16.0, transformers 5.27.1, peft 0.22.0, trl 1.20.0, lm-eval 0.4.13, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: the same packages, on a CUDA machine. Their setup scripts are not written yet.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Make knowledge the model cannot already have

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: Invent names and numbers that cannot be guessed, then ask the untouched model 20 of the questions. It should get close to none right.

#### Step 2 · Build a forgetting suite

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: Save these untouched scores; every later point on your plot is a difference from them.

#### Step 3 · Run the memory baseline

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step3`

Check: If retrieval scores well below 100% on held-out questions, fix retrieval before you blame the weight-update methods.

#### Step 4 · Fine-tune on a Mac

Status: not run yet. Needs: Mac with 16 GB+ (MLX). Run: `./run.sh step4`

Check: With MLX, `--fine-tune-type full` switches from LoRA to full fine-tuning. Hold the paraphrases of each test fact out of training, so the test measures learning, not recall of a phrasing.

#### Step 5 · Plot the trade

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step5`

Check: Compute KL on the same prompts for every method and checkpoint, so the points share an axis.

### Tier 1 · One rented H100

#### Step 6 · Implement self-distillation

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: The teacher sees the handbook section in context and the student does not; both are the same weights. Check the teacher answers the questions correctly before you distil from it.

#### Step 7 · Learn skills in sequence

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: Re-score every earlier task after every stage, not only at the end, so you can see when forgetting happens.

#### Step 8 · Test the forgetting law

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

#### Step 9 · Repair damage

Status: not run yet. Needs: one H100. Run: `./run.sh step9`

Check: Measure instruction following and the new facts both before and after the repair.

### Tier 2 · Stretch

#### Step 10 · Sparse memory updates

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · An online loop

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

#### Step 12 · Test-time memory

Status: not run yet. Needs: not stated. Run: `./run.sh step12`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A learning-versus-forgetting plot with retrieval, full fine-tuning, LoRA and self-distillation on it.
- [ ] A KL-versus-forgetting scatter and a one-sentence verdict on the forgetting law.
- [ ] A backward-transfer table for the three-skill sequence.
- [ ] Refusal-rate and instruction-following checks before and after every update, with any regressions flagged.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 35
- MLX: https://github.com/ml-explore/mlx
- mlx-lm: https://github.com/ml-explore/mlx-lm
- IFEval: https://huggingface.co/datasets/google/IFEval
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- TriviaQA: https://huggingface.co/datasets/mandarjoshi/trivia_qa
- NaturalQuestions: https://huggingface.co/datasets/google-research-datasets/natural_questions
- RL's Razor: https://arxiv.org/abs/2509.04259
