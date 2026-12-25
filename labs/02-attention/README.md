# Lab 02 · Hit the KV-cache wall, then go around it

Course chapter 05, "Attention and the KV cache", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `attention`.

This lab works out how much memory the KV cache needs for real model configs, and how many long sessions that leaves room for on one GPU. It then builds MHA, GQA, MLA and sliding-window attention from scratch and compares their cache sizes. On a rented H100 it checks the predictions against vLLM and measures how much of a long context each model really uses.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. The CPU is enough; MPS or a GPU is faster. | $0, 6–8 h |
| Tier 1 | One rented H100 with 80 GB. | 4–6 h, $10–25 |
| Tier 2 | One rented H100 for 12 to 20 hours. | 12–20 h, $30–80 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/02-attention
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, transformers 5.27.1, huggingface-hub 2.8.0, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): rasbt/LLMs-from-scratch, chapter 4 (GQA, MLA and sliding-window notebooks).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0; Tier 2: flash-linear-attention 0.6.2. Their setup scripts are not written yet.

Llama-3.1-8B is a gated model. Before step 1 can read its config, accept its licence on its Hugging Face page and log in with `uv run hf auth login`. The course says `huggingface-cli login`, but huggingface-hub 2.8.0 no longer ships that command (see NOTES.md).

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · KV calculator

Status: not run yet. Needs: laptop CPU, network, and a Hugging Face login for Llama-3.1-8B. Run: `./run.sh step1`

Check: Standard attention stores K and V for every layer and KV head: 2 × layers × KV heads × head dim × bytes. Qwen3-8B's config (36 layers, 8 KV heads, head dim 128) gives 147,456 bytes, or 144 KiB, per token in BF16. Hybrid and MLA models need their own formula, so read their configs closely. Llama-3.1-8B is gated: accept its licence on Hugging Face and run `hf auth login` before you can read its config.

#### Step 2 · Capacity

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: Qwen3-8B at 128k tokens needs about 18 GiB of BF16 cache per session, and its weights take about 16 GB. So expect roughly three sessions on an 80 GB GPU before runtime overhead, and about twice that with an FP8 cache.

#### Step 3 · Build the variants

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step3`

Check: Each variant's output matches your MHA reference when its weights are set to be equivalent, and the printed cache sizes shrink in the order MHA, GQA, MLA. Sliding window stops growing at the window length.

### Tier 1 · One rented H100

#### Step 4 · Serve two architectures

Status: not run yet. Needs: one H100 (80 GB). Run: `./run.sh step4`

Check: Confirm the hybrid model is on vLLM's supported-models list for your version before you rent the GPU, and use the same context lengths for both models.

#### Step 5 · Check the calculator

Status: not run yet. Needs: one H100 (80 GB). Run: `./run.sh step5`

Check: vLLM logs the KV cache size and maximum concurrency at startup. Compare with your calculator at the same `--gpu-memory-utilization` and cache dtype.

#### Step 6 · Measure effective context

Status: not run yet. Needs: one H100 (80 GB). Run: `./run.sh step6`

Check: Score the short-context baseline first, on the same items, so the 85% threshold has something to stand on.

#### Step 7 · Write up

Status: not run yet. Needs: nothing new; it uses the results of steps 4 to 6. Run: `./run.sh step7`

### Tier 2 · Stretch on one H100

#### Tier 2 stretch · Full attention against a Gated DeltaNet hybrid, trained from scratch

Status: not run yet. Needs: one H100 for 12 to 20 hours. Run: `./run.sh tier2`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Your KV calculator lands within 10% of vLLM's reported cache capacity.
- [ ] You can say which model serves more 128k-token sessions per GPU before you measure it.
- [ ] Tier 2: you can show the recall gap between full attention and the hybrid at equal compute, with numbers.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 05
- vLLM: https://github.com/vllm-project/vllm
- FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Raschka's notebooks: https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04
- Llama-3.1-8B: https://huggingface.co/meta-llama/Llama-3.1-8B
- DeepSeek-V3: https://huggingface.co/deepseek-ai/DeepSeek-V3
- Qwen3-Next-80B-A3B: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
- Kimi-Linear-48B-A3B: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct
- RULER: https://github.com/NVIDIA/RULER
- NoLiMa: https://github.com/adobe-research/NoLiMa
- flash-linear-attention: https://github.com/fla-org/flash-linear-attention
