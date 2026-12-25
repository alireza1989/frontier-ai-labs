# Lab 06 · Build a serving cost model, then test it on real agent traffic

Course chapter 11, "Serving: from one request to thousands", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `serving`.

This lab turns the roofline and KV cache numbers from labs 01 and 02 into a serving simulator, with paged KV blocks, continuous batching and chunked prefill, and into a cost model. It measures local serving with prompt caching on and off, then on a rented H100 tests the cost model against vLLM and SGLang on unique prompts and on agent traffic.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop. Local serving uses mlx-lm on a Mac, or llama.cpp elsewhere. | $0, 6–8 h |
| Tier 1 | One rented H100. | 5–8 h, $15–35 |
| Tier 2 | One 8×H100 node. | 3–4 h, about $150–200 |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

Without a Mac, build llama.cpp and use `llama-server`, which also caches prompts and reports timings per request.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/06-serving
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: numpy 2.5.5, matplotlib 3.11.2, mlx-lm 0.32.2 (macOS only). Each lab also installs `flab`, the shared helpers in `common/`.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): GeeeekExplorer/nano-vllm (read only; it needs a CUDA GPU to run).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0 and sglang 1.0.1, each in its own environment; Tier 2: llm-d or Dynamo. Their setup scripts are not written yet.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Read nano-vllm

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step1`

Check: Run a trace where every request has the same length. Continuous batching should then match static batching, which tells you the scheduler is not inventing speed.

#### Step 2 · Simulate

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step2`

Check: Chunked prefill should mostly improve TPOT tails while long prompts are arriving, at a small cost in TTFT.

#### Step 3 · Local serving

Status: not run yet. Needs: Mac (mlx-lm) or llama.cpp on any laptop. Run: `./run.sh step3`

Check: With prompt caching on, the second turn's TTFT should drop sharply because the shared prefix is not recomputed.

#### Step 4 · Cost model

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step4`

### Tier 1 · One rented H100

#### Step 5 · Two engines, two workloads

Status: not run yet. Needs: one H100. Run: `./run.sh step5`

Check: Run vLLM's `vllm bench serve` (or one script of your own) against both engines so the load generator is identical; only the server changes.

#### Step 6 · Ablations

Status: not run yet. Needs: one H100. Run: `./run.sh step6`

Check: Change one knob per run and repeat each run at least twice; a knob that moves results less than the run-to-run spread did not matter.

#### Step 7 · Speculative decoding

Status: not run yet. Needs: one H100. Run: `./run.sh step7`

Check: For EAGLE-3 on Qwen3-8B, a drafter such as RedHatAI/Qwen3-8B-speculator.eagle3 works with vLLM's `--speculative-config '{"method": "eagle3", "model": "...", "num_speculative_tokens": 3}'`. Use `"method": "ngram"` for prompt lookup.

#### Step 8 · Close the loop

Status: not run yet. Needs: one H100. Run: `./run.sh step8`

Check: Write down which parameter you changed in the cost model and why, so the fix is a reason, not a fudge factor.

### Tier 2 · Stretch on one 8×H100 node

#### Tier 2 stretch · Disaggregated prefill and decode with prefix-aware routing

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh tier2`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Your cost model predicts TPOT within 25% across batch sizes.
- [ ] You can say which engine wins on each workload and name the mechanism (prefix reuse, kernels or scheduling).
- [ ] You can show the concurrency at which speculative decoding stops helping.
- [ ] Tier 2: you can describe the TTFT/TPOT trade-off of disaggregation with your own numbers.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 11
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- Harbor: https://github.com/laude-institute/harbor
- mlx-lm: https://github.com/ml-explore/mlx-lm
- llama.cpp: https://github.com/ggml-org/llama.cpp
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Qwen3-30B-A3B: https://huggingface.co/Qwen/Qwen3-30B-A3B
- nano-vllm: https://github.com/GeeeekExplorer/nano-vllm
- EAGLE-3: https://github.com/SafeAILab/EAGLE
- llm-d: https://github.com/llm-d/llm-d
- Dynamo: https://github.com/ai-dynamo/dynamo
