# Lab 03 · Build, route and serve an MoE

Course chapter 07, "Mixture of experts", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `moe`.

This lab builds a small mixture-of-experts model with two ways of balancing the experts, records which experts a real MoE picks for each token, and tests claims about what experts specialise in. On rented GPUs it measures when an MoE is really cheaper to serve than a dense model, and what expert offloading and expert parallelism cost.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon. Logging routing in Qwen3-30B-A3B needs 32 GB or more; with less memory, use OLMoE or gpt-oss-20b instead. | $0, 8–10 h |
| Tier 1 | One rented H100. | 5–7 h, $15–30 |
| Tier 2 | One 8×H100 node. | 2–3 h, about $110–150 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Without a Mac, train on CUDA or the CPU, and record routing with forward hooks in transformers. OLMoE fits a 24 GB GPU in BF16.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/03-moe
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, numpy 2.5.5, matplotlib 3.11.2, datasets 5.2.0, transformers 5.27.1, mlx-lm 0.32.2 (macOS only). Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): wolfecameron/nanoMoE.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0; llama.cpp built from source for the offload step; Tier 2: sglang 1.0.1 or vllm 0.35.0. Their setup scripts are not written yet.

My Mac has 16 GB, below the 32 GB that Qwen3-30B-A3B needs, so when I run steps 2 and 3 I will use OLMoE or gpt-oss-20b, as the course allows.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Build it

Status: not run yet. Needs: Mac with Apple silicon (MPS) or CPU. Run: `./run.sh step1`

Check: With the bias switch on, no auxiliary loss enters the gradient; only the per-expert bias moves. With top-k of 2 over 8 experts, a balanced layer gives each expert about a quarter of the tokens. Adjust for your k and expert count.

#### Step 2 · Log real routing

Status: not run yet. Needs: Mac with 32 GB+ for Qwen3-30B-A3B, or a smaller MoE on less. Run: `./run.sh step2`

Check: Qwen3-30B-A3B has 48 layers, 128 experts per layer and 8 active per token, so each token should log 48 × 8 expert ids. A perfectly balanced layer gives each expert 1/16 of the tokens.

#### Step 3 · Probe specialization

Status: not run yet. Needs: Mac with 32 GB+ for Qwen3-30B-A3B, or a smaller MoE on less. Run: `./run.sh step3`

Check: Before you make a claim about domains, keep the token counts per domain equal, since a bigger domain will dominate the heatmap.

### Tier 1 · One rented H100

#### Step 4 · Fewer FLOPs ≠ cheaper

Status: not run yet. Needs: one H100. Run: `./run.sh step4`

Check: At batch 1, the MoE reads only its active experts, so it should beat the dense model with the same total parameters. As batch grows, more experts are hit per step and the gap narrows.

#### Step 5 · Profile

Status: not run yet. Needs: one H100. Run: `./run.sh step5`

Check: The three parts plus everything else should add up to the measured step time within a few percent; if not, you are missing a category.

#### Step 6 · Offloading

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: `--n-cpu-moe N` keeps the expert weights of the first N layers on the CPU (`--cpu-moe` keeps all of them). Tokens/s should fall as N rises.

#### Step 7 · Is routing predictable?

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: Compare against two baselines: always predicting the most popular experts, and copying layer N's choice. The probe is only interesting if it beats both.

### Tier 2 · Stretch on one 8×H100 node

#### Tier 2 stretch · Serve a large MoE with tensor and expert parallelism

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh tier2`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Bias balancing reaches similar loss with a flatter expert load than the auxiliary loss, or you can explain why it does not.
- [ ] Your heatmaps support a claim about specialization and include at least one result that contradicts it.
- [ ] You can name the batch size where the MoE becomes cheaper per token than the dense model of equal total size, and explain it with the roofline.
- [ ] Tier 2: you can say what fraction of a decode step is communication under expert parallelism.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 07
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- MLX: https://github.com/ml-explore/mlx
- mlx-lm: https://github.com/ml-explore/mlx-lm
- llama.cpp: https://github.com/ggml-org/llama.cpp
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- Qwen3-30B-A3B: https://huggingface.co/Qwen/Qwen3-30B-A3B
- Qwen3-4B: https://huggingface.co/Qwen/Qwen3-4B
- Qwen3-32B: https://huggingface.co/Qwen/Qwen3-32B
- gpt-oss-20b: https://huggingface.co/openai/gpt-oss-20b
- OLMoE: https://huggingface.co/allenai/OLMoE-1B-7B-0924
- Nsight Systems: https://developer.nvidia.com/nsight-systems
- nanoMoE: https://github.com/wolfecameron/nanoMoE
- MiniMax M3: https://huggingface.co/MiniMaxAI/MiniMax-M3
