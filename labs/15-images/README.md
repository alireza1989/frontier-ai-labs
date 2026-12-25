# Lab 15 · Train a tiny flow model, then distil it

Course chapter 31, "Generating images and video", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `images`.

This lab trains rectified flow from scratch, first on 2D points and then as a small DiT on MNIST with classifier-free guidance, and distils it into a two-step student. On a rented GPU it benchmarks an open text-to-image model and a distilled version of it, and tests whether synthetic images help a small classifier.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop. MPS or a GPU helps for the MNIST model. | $0, 6–8 h |
| Tier 1 | One rented GPU for about 4 hours. | about $10–20, 4 h |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/15-images
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, datasets 5.2.0, matplotlib 3.11.2, scikit-learn 1.10.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: diffusers 0.43.0, transformers 5.27.1, accelerate 1.16.0. Their setup scripts are not written yet.

MNIST and Fashion-MNIST come from Hugging Face datasets rather than torchvision, because the newest torchvision (0.29.2) was released for torch 2.14 and this lab pins torch 2.16.0.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Train on 2D points first

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: With 32 Euler steps the samples should trace the two moons cleanly; at 1 step they blur into the space between the moons.

#### Step 2 · Move to images

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step2`

Check: At guidance 1 (no guidance) samples should still look like digits of roughly the right class, only less crisp.

#### Step 3 · Sweep guidance

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step3`

Check: As guidance rises, samples of one class start to look alike. That loss of variety is the collapse to note.

#### Step 4 · Distil

Status: not run yet. Needs: laptop (MPS or a GPU helps). Run: `./run.sh step4`

Check: Compare the 2-step student with the teacher run at 2 steps, as well as at 32, so you see what distillation bought.

### Tier 1 · One rented GPU

#### Step 5 · Benchmark an open model

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step5`

Check: Fix the seed and the 20 prompts across all step counts so differences come from the steps alone.

#### Step 6 · Try a distilled checkpoint

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step6`

#### Step 7 · Make synthetic data

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step7`

Check: Test on real images only, never on generated ones, and keep the real training set identical with and without the synthetic images.

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A grid of samples by steps and guidance for your own model.
- [ ] A latency and quality table for the open model, distilled and not.
- [ ] A short verdict on whether synthetic images helped the classifier.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 31
- MLX: https://github.com/ml-explore/mlx
- MNIST: https://huggingface.co/datasets/ylecun/mnist
- Fashion-MNIST: https://huggingface.co/datasets/zalando-datasets/fashion_mnist
- diffusers: https://huggingface.co/docs/diffusers
