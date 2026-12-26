# Lab 18 · Train a policy in simulation, then fight latency

Course chapter 34, "Robots: vision-language-action models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `robots`.

This lab trains ACT and Diffusion Policy in simulation with LeRobot, measures what action chunking buys, and adds artificial inference latency to see why running the current chunk while computing the next one matters. On a rented GPU it fine-tunes an open vision-language-action model and compares it with the small policies.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. | $0, 6–8 h |
| Tier 1 | One rented GPU for 4 to 6 hours. An SO-101 arm is optional. | about $15–25, 4–6 h |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/18-robots
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: lerobot[pusht] 0.7.1, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: lerobot[smolvla] 0.7.1. Their setup scripts are not written yet.

lerobot 0.7.1 requires torch below 2.16, so this lab pins torch 2.14.1 and torchvision 0.29.1 rather than the torch 2.16.0 the other labs pin. PyTorch released them together with torchcodec 0.17.0, the newest torchcodec lerobot allows (see NOTES.md).

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Install LeRobot

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: `lerobot-info` prints the installed version and backends; run it before you train.

#### Step 2 · Train ACT and Diffusion Policy

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: For 50 episodes and a success rate p, a 95% interval is roughly p ± 1.96 × √(p(1−p)/50), about ±14 points at p = 0.5. Use the Wilson interval near 0% or 100%.

#### Step 3 · Vary the chunk size

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step3`

Check: ACT's chunk length is `--policy.chunk_size`, and `--policy.n_action_steps` (how many actions run before the next inference) must not exceed it.

#### Step 4 · Add latency

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step4`

Check: With 0 ms delay, synchronous and asynchronous runs should score the same; if not, the async loop has a bug.

### Tier 1 · Fine-tune a VLA

#### Step 5 · Fine-tune an open VLA

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step5`

#### Step 6 · Compare

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step6`

Check: Measure inference time per action chunk on the same GPU for every policy.

#### Step 7 · Optional hardware

Status: not run yet. Needs: an SO-101 arm (optional, about $250). Run: `./run.sh step7`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Success rates with intervals for each policy and chunk size.
- [ ] A plot of success against added latency, synchronous and asynchronous.
- [ ] A paragraph on what a 2B-parameter VLA bought over a 50M-parameter policy on your task.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 34
- LeRobot: https://github.com/huggingface/lerobot
- PushT: https://huggingface.co/datasets/lerobot/pusht
- ALOHA transfer-cube: https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human
- Diffusion Policy: https://diffusion-policy.cs.columbia.edu/
- SmolVLA: https://huggingface.co/lerobot/smolvla_base
- π0: https://github.com/Physical-Intelligence/openpi
- SO-101: https://github.com/TheRobotStudio/SO-ARM100
