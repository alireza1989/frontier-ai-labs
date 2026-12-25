# Lab 16 · Train a tiny diffusion LM, then race a real one against autoregression

Course chapter 32, "Diffusion language models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `diffusion-lm`.

This lab trains a small masked diffusion language model and an autoregressive twin of the same size, and compares them on quality against sampling steps, on infilling and on the reversal problem. On a rented H100 it races open diffusion LLMs against an autoregressive model at several batch sizes, and tries a diffusion drafter for speculative decoding.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, ideally with Apple silicon or a GPU. | $0, about 10 hours |
| Tier 1 | One rented H100. | about 6 GPU-hours, $15–30 |
| Tier 2 | 2 to 8 GPUs. | 2–8 GPUs |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

MDLM is written for CUDA, so on Linux it runs as written on a GPU or a free Colab GPU.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/16-diffusion-lm
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, transformers 5.27.1, datasets 5.2.0, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): kuleshov-group/mdlm.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: Fast-dLLM (from git), vllm 0.35.0, sglang 1.0.1, dflash 0.1.1. Their setup scripts are not written yet.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Train two twins

Status: not run yet. Needs: Mac with Apple silicon or a CUDA GPU. Run: `./run.sh step1`

Check: Match parameter count and training FLOPs between the twins, and evaluate both on the same held-out TinyStories text.

#### Step 2 · Turn the step dial

Status: not run yet. Needs: Mac with Apple silicon or a CUDA GPU. Run: `./run.sh step2`

Check: Quality should improve with more steps and flatten well before 128. Wall-clock time grows roughly linearly with steps.

#### Step 3 · Test infilling

Status: not run yet. Needs: Mac with Apple silicon or a CUDA GPU. Run: `./run.sh step3`

Check: Use the same held-out stories for both models and judge the infills blind.

#### Step 4 · Probe reversal

Status: not run yet. Needs: Mac with Apple silicon or a CUDA GPU. Run: `./run.sh step4`

Check: Test only the direction the models never saw in training; the seen direction tells you nothing about reversal.

### Tier 1 · One rented H100

#### Step 5 · Run open dLLMs fast

Status: not run yet. Needs: one H100. Run: `./run.sh step5`

Check: Fast-dLLM's README shows `python llada/chat.py --gen_length 128 --steps 128 --block_size 32` for a first LLaDA run.

#### Step 6 · Map the frontier

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: Keep the prompt format and answer extraction identical across all three models, so accuracy differences come from decoding.

#### Step 7 · Find the crossover

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: Measure throughput as generated tokens per second across the whole batch, the same way for both servers.

#### Step 8 · Draft with diffusion

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

Check: Z-lab/Qwen3-8B-DFlash-b16 is the DFlash drafter for Qwen3-8B; for EAGLE-3, RedHatAI/Qwen3-8B-speculator.eagle3. Compare at the same concurrency.

#### Step 9 · Try the commercial edge

Status: not run yet. Needs: an API key for Mercury 2 (a few dollars). Run: `./run.sh step9`

### Tier 2 · Stretch

#### Step 10 · RL a dLLM

Status: not run yet. Needs: 2 to 8 GPUs. Run: `./run.sh step10`

#### Step 11 · Convert an AR model

Status: not run yet. Needs: 2 to 8 GPUs. Run: `./run.sh step11`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] A quality-versus-time curve across step counts for your tiny diffusion model, with the AR twin marked.
- [ ] Infilling and reversal comparisons with concrete examples.
- [ ] An accuracy-versus-throughput plot for LLaDA and Dream against the AR baseline at batch 1 and 32, with the crossover batch size named.
- [ ] A speculative-decoding comparison of DFlash and EAGLE-3 on the same model.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 32
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- MDLM code: https://github.com/kuleshov-group/mdlm
- LLaDA-8B-Instruct: https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct
- Dream-7B: https://huggingface.co/Dream-org/Dream-v0-Instruct-7B
- Fast-dLLM: https://github.com/NVlabs/Fast-dLLM
- Qwen2.5-7B-Instruct: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
- DFlash: https://github.com/z-lab/dflash
- d1: https://github.com/dllm-reasoning/d1
- Mercury 2: https://www.inceptionlabs.ai/
