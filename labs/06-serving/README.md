# Lab 06 · Build a serving cost model, then test it on real agent traffic

Course chapter 11, "Serving: from one request to thousands", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `serving`.

This lab turns the roofline and KV cache numbers from labs 01 and 02 into a serving simulator, with paged KV blocks, continuous batching and chunked prefill, and into a cost model. It measures local serving with prompt caching on and off, then on a rented H100 tests the cost model against vLLM and SGLang on unique prompts and on agent traffic.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 to 4 are written and ran on my Mac (M1 Pro, 16 GB) on 27 December 2026. Their automated checks pass.
- The simulator runs a roofline for Qwen3-8B on an H100 with efficiency numbers I assumed. Tier 1 later measured real engines on an H100 and found those assumptions close for bf16 decode (step 8); the simulator itself was not re-run with the fitted values.
- The agent workload is synthetic. The brief asks for traces recorded from my Harbor runs, and I have none yet.
- The local server runs a 4-bit Qwen3-1.7B, not Qwen3-8B, to fit 16 GB and the two-hour budget.
- The cost model is checked against the Mac (success criterion 9 holds there, with three fitted parameters) and, in Tier 1, against vLLM and SGLang on an H100.
- Tier 1 (steps 5 to 8) ran on 31 December 2026 on one rented H100 (2.70 machine-hours, about $17.79). Step 4's bf16 predictions were within 9.4% of both engines at every batch size before any change; FP8 was up to 28% too optimistic. Neither engine reached its limits at the arrival rates I chose, so goodput does not separate them. EAGLE-3 still paid at 64 requests in flight, the highest concurrency tried.
- Tier 2 is not written and waits in `gpu/BACKLOG.md`. No step of this lab calls a paid API.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop. Local serving uses mlx-lm on a Mac, or llama.cpp elsewhere. About 1.2 GB of disk. | $0, 6–8 h |
| Tier 1 | One rented H100. | 5–8 h, $15–35 |
| Tier 2 | One 8×H100 node. | 3–4 h, about $150–200 |

On my M1 Pro, step 1 takes a few seconds, step 2 about 20 seconds (1,500 requests, three seeds, all the sweeps) and step 4 about 75 seconds. Those three I read off the shell's timer; they are not in the result files. Step 3 took about 10 minutes for three repeats, a rough reading of the clock. The first run of step 3 downloads 1 GB. Other programs were open the whole time. The course's estimates are its own.

Steps 3 and 4 need a Mac with Apple silicon because they use MLX. Steps 1 and 2 run on any CPU. Without a Mac, the brief suggests building llama.cpp and using `llama-server`. I did not try that, so I can't say how it compares.

## Setup

```bash
cd labs/06-serving
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: numpy 2.5.5, matplotlib 3.11.2, mlx-lm 0.32.2 (macOS only). Each lab also installs `flab`, the shared helpers in `common/`. The lab does not use torch.

Step 3 downloads `mlx-community/Qwen3-1.7B-4bit` (968 MB of weights, pinned to commit `3b1b1768f8f8cf8351c712464f906e86c2b8269e`) into the Hugging Face cache the first time.

Code the course points to as a reference (read, not installed): GeeeekExplorer/nano-vllm. It needs a CUDA GPU to run.

Tier 1 runs on a rented Linux machine with an NVIDIA GPU. The client is this environment; the two engines have their own, `tier1/vllm/` (vllm 0.36.0, torch 2.14.0) and `tier1/sglang/` (sglang 1.0.1, torch 2.15.0), because they pin different builds of torch. The steps install them when they first need them, so there is nothing to set up by hand beyond `uv`. The course names vllm 0.35.0, the newest on its date; I use 0.36.0, which came out a day later and which lab 21's Tier 1 pins too (see NOTES.md). Tier 2 (llm-d or Dynamo) is not written.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of some functions replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs up to the first TODO.

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `roofline.py` | Model shapes, hardware, and the time of one forward pass | `step_flops`, `step_bytes` |
| `kvblocks.py` | Paged KV blocks, reference counts, prefix cache keys, LRU eviction | `block_keys`, `BlockManager.allocate` |
| `simulator.py` | The three policies (static, continuous, chunked prefill), preemption, metrics | none |
| `workloads.py` | Unique-prompt, equal-length and agent-session traces | none |
| `costmodel.py` | TPOT against batch size, and dollars per million tokens | `tpot`, `output_cost_per_million` |
| `agent_chat.py`, `serving.py` | The multi-turn trace for the local server, and the client that times it | none |
| `mac_decode.py` | Decode timing against batch size with mlx-lm, and a 4-bit matmul probe | none |
| `shared.py`, `step1.py` to `step4.py` | Settings and the steps | none |
| `tier1.py`, `engines.py` | Tier 1 settings; starting vLLM or SGLang with a set of knobs | none |
| `loadgen.py` | The client: traces as token ids, streaming requests, replay, summaries | `steady_step_time` |
| `analysis.py` | Ranking knobs, where speculative decoding stops paying, the cost-model fit | `rank_knobs`, `fit_bandwidth_and_overhead` |
| `step5.py` to `step8.py` | The Tier 1 steps | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Starter runs write to `outputs/starter/`, which git ignores. `FLAB_SMALL=1` runs any step at a small size; `scripts/run_all.sh` does this and the small runs write to `outputs/solution-small/`, not to `results/`.

## Steps

Each step runs with `./run.sh <step>`. The checks are the course's own; where one can be automated it is a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Read nano-vllm

Status: run on 27 December 2026. Needs: any laptop CPU, a few seconds. Run: `./run.sh step1`

What I took from [nano-vllm at commit bb823b3](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine) (about 640 lines in `engine/`):

- `scheduler.py` is prefill-first. A step is either a prefill step or a decode step, never both. While anything waits, no running sequence decodes. Chunked prefill exists only for the first waiting sequence of a step, when its prompt is longer than the token budget (16,384 by default).
- `block_manager.py` uses blocks of 256 tokens, reference counts, and prefix caching by hash: each full block's key is an xxhash of its token ids chained with the previous block's key. A block nobody uses stays findable by hash until it is reused.
- A sequence that cannot get a block for its next token is preempted: its blocks are freed and it goes to the front of the waiting queue to recompute.

My scheduler (`simulator.py`) has the same three ideas and two differences. It has no token ids, only segments of identical content (the cache key is a hash of the segments a block covers), and its block size is 16 as in vLLM's default. And besides the prefill-first policy I wrote the one nano-vllm does not have, chunked prefill that mixes decode tokens and prompt chunks in one step, because that is what the brief's step 2 compares. Step times come from `roofline.py`: each step costs the larger of its FLOPs over the assumed compute rate and its bytes over the assumed bandwidth, plus 0.5 ms. Labs 01 and 02 are separate uv projects, so I rewrote the small pieces of arithmetic I needed instead of importing them. A test checks the Qwen3-8B KV cache is 147,456 bytes per token, and that the parameter count and the 4-bit model's size match the model's files. (The "1.2 GB of disk" above and the step timings are my own readings, not in a result file.)

Check: with every request the same length, continuous batching should match static batching.

| Requests × (prompt + output tokens), batch size | Static, seconds | Continuous, seconds |
|---|---|---|
| 128 × (1000 + 200), 32 | 10.1099 | 10.1099 |
| 100 × (500 + 100), 16 | 5.9834 | 5.9834 |
| 192 × (4000 + 50), 64 | 26.3965 | 26.3965 |
| 40 × (200 + 400), 8 | 12.8445 | 12.8445 |

They match to the last digit (the test demands one part in a billion). With one prefill step and the batch size equal to the slot count, the two policies build the same schedule, so this check rules out invented speed but is weak evidence beyond that. As a control, 300 requests with mixed lengths that all arrive at once take 44.2 s with static batching and 18.1 s with continuous, so the scheduler does show a gain when there is one to find. Static batching here keeps a finished request in its batch as padding until the slowest one is done.

#### Step 2 · Simulate

Status: run on 27 December 2026. Needs: any laptop CPU, about 20 seconds. Run: `./run.sh step2`

The simulator replays 1,500 requests per trace through static, continuous and chunked-prefill batching on a simulated H100 serving Qwen3-8B. Prompts are log-normal (median 500 tokens), 5% of requests are long documents of 8,000 to 16,000 tokens, outputs are log-normal (median 150), and arrivals are Poisson at 5 requests per second. Three seeds. TTFT is arrival to first token. TPOT is a request's mean time per token after the first, so a stall while someone else's prompt is processed counts. "Longest gap" is the largest time between two tokens of one request, in the worst request. Goodput is requests per second with TTFT under 1 s and TPOT under 50 ms. Mean over three seeds; the file has the lowest and highest seed too.

| Policy | TTFT p50 | TTFT p99 | TPOT p99 | Longest gap | Goodput (req/s) |
|---|---|---|---|---|---|
| static, batch 64 | 8.95 s | 24.9 s | 13.9 ms | 14 ms | 0.04 |
| continuous | 0.024 s | 0.619 s | 24.1 ms | 1.78 s | 4.93 |
| chunked, 2048 tokens a step | 0.024 s | 0.646 s | 20.1 ms | 0.091 s | 4.93 |
| chunked, 512 tokens a step | 0.027 s | 0.649 s | 13.9 ms | 0.024 s | 4.93 |

![TTFT, TPOT and the longest gap for each policy](results/step2_policies.png)

What it shows, in this model:

- Static batching looks good on TPOT because a batch decodes in lockstep, and terrible on TTFT, because a request waits for the whole batch ahead of it. I tried batch sizes 8 to 256; the best (256) still had a median TTFT of 7.2 s (`static_batch_sweep` in the result file).
- Chunked prefill does what the check says. The p99 TPOT falls from 24.1 ms to 20.1 ms (budget 2048) and 13.9 ms (budget 512), and the longest stall inside a request falls from 1.78 s to 0.09 s and 0.02 s. The cost in p99 TTFT is 4% and 5%. Total goodput is the same, as it should be: chunking moves work around and does not remove any.
- The p99 of the gaps between tokens, with all requests pooled, got worse with chunking at all four rates I tried, 3 to 9 requests per second (0.064 s for 2048 against 0.036 s for continuous at 5, first seed). Chunking turns a few very long stalls into many shorter ones, and the pooled p99 counts the shorter ones. The longest gap and the p99.9 (0.085 s against 0.486 s, mean of three seeds) show the other side. So "chunked prefill improves the tail" depends on which tail you read.
- With no long prompts at all (the control in the file), chunking still lowers the longest gap, from 0.40 s to 0.07 s, but the TPOT p99 moves little (10.1 ms to 9.4 ms). Most of the benefit comes from the long prompts.

![The effect of the arrival rate and of the token budget](results/step2_sweeps.png)

The token budget is the knob. At 256 tokens a step the longest gap is 12 ms and p99 TTFT is 0.641 s; at 16,384 it is 0.611 s and 0.739 s (first seed, all in `chunk_budget_sweep`). I only looked at the longest-gap trend; I did not search for a best budget.

Agent traffic, with and without a prefix cache (synthetic: 150 sessions of 4 to 12 turns, a 3,000-token system prompt shared by all, a history that grows each turn; 1,183 requests; one seed):

| Policy | Prefix cache | TTFT p50 | TTFT p99 | Share of prompt tokens from cache | Goodput (req/s) |
|---|---|---|---|---|---|
| continuous | off | 15.1 s | 21.8 s | 0 | 0.46 |
| continuous | on | 0.018 s | 0.086 s | 0.92 | 3.44 |
| chunked, 2048 | off | 0.456 s | 2.25 s | 0 | 2.07 |
| chunked, 2048 | on | 0.018 s | 0.096 s | 0.92 | 3.44 |

With the cache on, every request meets both limits, and goodput is 3.44 requests per second because that is how fast the trace arrives. With it off, this load overloads the simulated GPU. The sessions are my own guesses at what an agent sends (see Status), so only the direction is worth reading. The big gap between continuous and chunked with the cache off I did not isolate. My reading is that continuous batching decodes only when nothing waits, so under a constant queue its decodes stall, running sequences pile up and their long contexts make each later decode step expensive; the chunked policy decodes inside the compute-bound prefill steps. I have not tested that. Another candidate is preemption: continuous batching preempted 15 times with the cache off and chunked never, and each preempted sequence recomputes thousands of tokens.

A pool of 8,000 tokens of KV cache with continuous batching preempts 299 times and still finishes every request, which is a test of the preemption code and nothing else.

#### Step 3 · Local serving

Status: run on 27 December 2026. Needs: an Apple silicon Mac, a 1 GB download the first time, about 10 minutes. Run: `./run.sh step3`

`mlx_lm server` (mlx-lm 0.32.2) serves Qwen3-1.7B in 4-bit, with thinking off in the chat template. One client sends requests one at a time, at temperature 0: three sessions of six turns that share a system prompt of about 1,650 tokens. Each turn's prompt is the last turn's prompt plus a scripted assistant message and tool answer, a few hundred tokens, so prompts grow from 1,675 to 2,720 tokens. Replies are limited to 48 tokens and the replies themselves are discarded, so both settings see identical prompts. TTFT is the time to the first text chunk of the stream, TPOT the mean time per token after it, both measured by the client over HTTP.

Cache on is the server's default (`--prompt-cache-size 10`). Cache off is `--prompt-cache-size 0`. I checked the second does what it says: the server's own usage report (`cached_tokens`) is 0 for every request with the cache off. Each setting runs in a fresh server, so its cache starts empty, and the whole comparison ran three times. Table: median over the group's requests, then the median of the three repeats, with the lowest and highest repeat in brackets.

| Which request | Prompt cache | TTFT | Prompt tokens from the cache | TPOT |
|---|---|---|---|---|
| the first of the trace | on | 2.07 s (2.06 to 2.07) | 1 of 1,675 | 10.7 ms |
| the first of the trace | off | 2.04 s (2.03 to 2.04) | 0 | 11.1 ms |
| turn 1 of a later session | on | 0.131 s (0.130 to 0.133) | 1,653 of 1,675 | 11.5 ms |
| turn 1 of a later session | off | 2.04 s (1.99 to 2.07) | 0 | 10.8 ms |
| turns 2 to 6 | on | 0.370 s (0.367 to 0.372) | 2,089 of 2,302 | 11.2 ms |
| turns 2 to 6 | off | 2.80 s (2.76 to 2.82) | 0 | 11.1 ms |

![Median TTFT by turn, sessions 2 and later](results/step3_ttft_by_turn.png)

With the cache on, TTFT falls by a factor of 16 for the first turn of a later session (the shared system prompt is found) and by 7.6 for later turns (the previous turn's whole prompt is found). That is the check. With the cache off, TTFT grows with every turn as the history grows, from 2.0 s to 3.4 s; with it on it stays near 0.37 s, which is the time to process the 200 or so new tokens. The first request of the trace has 1 token "cached": the warm-up request before it shares a single special token with it. TPOT does not depend on the cache, as expected.

Not done: more than one client at a time (so nothing about the server's batching under load), a larger model, a llama.cpp run, and the Mac's timing with other applications closed. The spread between repeats is small because it is three runs on one machine, which is not the same as a confidence interval.

#### Step 4 · Cost model

Status: run on 27 December 2026 (part B on my Mac). Needs: part A any CPU, part B an Apple silicon Mac, about 75 seconds. Run: `./run.sh step4`

`costmodel.py` asks the roofline three questions: the time of a decode step with B sequences of context L (that is TPOT), how many sequences fit in the KV cache, and the dollars per million tokens at a GPU price, which is `price / 3600 / (B / TPOT)` per token. Prompt tokens cost less, because a prefill is compute-bound and handles thousands of tokens per read of the weights, and a prefix cache hit costs nothing.

Part A: predictions for Qwen3-8B on an H100 SXM (989 TFLOP/s BF16 dense, 3.35 TB/s and 80 GB, from [NVIDIA's H100 page](https://www.nvidia.com/en-us/data-center/h100/); I assume 50% of the FLOPs, 80% of the bandwidth and 0.5 ms a step). The price is an example, $3.00 an hour, not a quote. They are predictions, nothing was run on an H100, and they are in the result file so Tier 1 can be held to them.

| Batch | TPOT, context 1,000 | Bound by | $ per million output tokens | TPOT, context 8,000 | $ per million |
|---|---|---|---|---|---|
| 1 | 6.2 ms | memory | 5.17 | 6.6 ms | 5.49 |
| 8 | 6.6 ms | memory | 0.69 | 9.7 ms | 1.01 |
| 32 | 7.9 ms | memory | 0.21 | 20.2 ms | 0.53 |
| 64 | 9.7 ms | memory | 0.13 | does not fit | |
| 256 | 20.2 ms | memory | 0.066 | does not fit | |

At 8,000 tokens of context only 45 sequences fit next to the weights, at 1,000 tokens 362 do. Reading the weights costs about 5.7 ms of that 6.2 whatever the batch, so a bigger batch is almost free until the KV reads take over, which is why the cost per token falls by a factor of 78 from batch 1 to 256. Every row is memory-bound; a decode step does not turn compute-bound within what fits. With FP8 weights the model predicts TPOT of 3.4 ms at batch 1. An agent request of 6,000 prompt tokens and 150 output tokens at batch 32 costs $0.00023 with no cache hits and $0.00008 with 90% of the prompt from cache.

Part B: the same model of a decode step, pointed at hardware I can measure. mlx-lm's batch generator decodes 1 to 32 sequences of 256-token prompts for 48 tokens each, three repeats, a 4-bit Qwen3-1.7B on the M1 Pro. The measured TPOT is 7.7 ms at batch 1 and 58.6 ms at batch 32.

| Batch | Measured | From the spec | After fitting batch 1 | After also fitting batch 4 | After also fitting batch 32 |
|---|---|---|---|---|---|
| 1 | 7.7 ms | 6.1 ms (−21%) | 7.7 ms (0%) | 7.7 ms (0%) | 7.7 ms (0%) |
| 2 | 11.7 ms | 6.3 ms (−46%) | 8.0 ms (−32%) | 13.5 ms (+16%) | 13.5 ms (+16%) |
| 4 | 14.3 ms | 6.7 ms (−53%) | 8.5 ms (−41%) | 14.3 ms (0%) | 14.3 ms (0%) |
| 8 | 15.8 ms | 7.5 ms (−53%) | 9.5 ms (−40%) | 16.0 ms (+1%) | 16.0 ms (+1%) |
| 16 | 29.7 ms | 11.9 ms (−60%) | 11.9 ms (−60%) | 19.3 ms (−35%) | 29.3 ms (−1%) |
| 32 | 58.6 ms | 23.8 ms (−59%) | 23.8 ms (−59%) | 26.1 ms (−56%) | 58.6 ms (0%) |

![Predicted and measured TPOT on the Mac, and predicted cost on an H100](results/step4_cost_model.png)

The spec numbers (200 GB/s from Apple's announcement, a measured 4.7 TFLOP/s float16 matmul peak, 82% of the bandwidth as lab 01's best copy kernel reached) miss at every batch size, by 21% to 60%. I changed three parameters, each for a reason:

1. The share of bandwidth at batch 1, from 0.82 to 0.65. At batch 1 the step is memory-bound, so this measures how fast the chip really reads this model's weights. It also covers launch overhead, which I did not separate out.
2. A second bandwidth share for steps with more than one row, 0.38, fitted at batch 4. The measured step jumps by 3.9 ms from batch 1 to batch 2 while the roofline says it should barely move. I timed single 4-bit matmuls (`kernel_probe`, in the result file): for the 175 MB output head, 1 row takes 1.16 ms, 2 rows 1.70 ms, 4 rows 1.92 ms. Smaller layers slow by a smaller amount, and across 28 layers that adds up. So 4-bit matmuls read weights more slowly once there is a second row. That is what the probe shows; I did not read the Metal kernels to find out why.
3. The share of the matmul peak at batch 32, 0.41. By batch 16 the step is limited by dequantising and multiplying, not by reading, and the float16 matmul peak I measured is not what the 4-bit kernel reaches.

I fitted at batches 1, 4 and 32 and left 2, 8 and 16 alone. On those the final model is off by +16%, +1% and −1%, within the 25% the brief asks for. All three lie between fitted batches, so nothing here is extrapolated to another batch range, context or model. That is three parameters and six points, so it shows the model has the right shape, not that it predicts a new chip. I fitted the second parameter after seeing the first fit fail, which is the kind of choice that is easy to overfit; the held-out batches are the only evidence against that. On the H100 the second parameter is unset, so Tier 1 will show whether it is needed there.

Check (the brief's Tier 1 step 8, done here on the Mac): the changed parameters and the reasons are the list above.

### Tier 1 · One rented H100

Status: run on 31 December 2026, steps 5 to 8 once each, on one H100 80 GB (Google Cloud a3-highgpu-1g, spot, 2.70 machine-hours including setup, about $17.79; `results/gpu_runs.json`), after a short dry run on an L4. No measurement failed. Needs: Linux with one NVIDIA GPU. The lab's numbers need an H100: step 8 compares against step 4's predictions, which are for an H100, and FP8 needs a Hopper or Ada GPU. No step calls a paid API.

#### How the Tier 1 code works

- **Two engines, one client.** The client (`loadgen.py`, standard library only) runs in the lab's main environment. vLLM 0.36.0 runs from `tier1/vllm/` and SGLang 1.0.1 from `tier1/sglang/`, two more uv projects with their own lock files. They can't share one environment: vLLM 0.36.0 pins torch 2.14.0 and flashinfer-python 0.7.6.post1, SGLang 1.0.1 pins torch 2.15.0 and flashinfer-python 0.7.7. Each step installs the environment it needs (`uv sync --locked --project tier1/<engine>`) and starts the server itself (`engines.py`). Server logs go to `outputs/tier1_logs/`, which git ignores, because they name local paths.
- **Same model, same limits.** Both engines serve `Qwen/Qwen3-8B` at commit `b968826`, the commit the roofline's shapes come from, with a 32,768-token context limit, a chunked-prefill budget of 8,192 tokens (both engines' default on an H100, set explicitly so a dry run on another GPU uses it too), seed 0, and a report of the prompt tokens that came from the prefix cache in every response. Everything else is each engine's default. `engines.py` lists every flag with the file in the pinned source I read it in.
- **Prompts are token ids.** Steps 5, 6 and 8 send prompts as lists of token ids built from step 2's traces: each named segment (the shared system prompt, a session's history, a unique document) always becomes the same pseudo-random ids, so lengths are exact and two prompts share a prefix exactly when the trace says so. Each run has its own salt, which changes every id but no length, so no run finds the last run's prompts in the cache. Every request asks for a fixed number of tokens with `ignore_eos`, at temperature 0. The text the model writes is meaningless, which does not matter for timing.
- **What is measured.** TTFT is the client's time from sending a request to the first streamed token, and TPOT the time from the first to the last token divided by the tokens after the first. Percentiles and goodput (requests per second with TTFT under 1 s and TPOT under 50 ms) come from step 2's own summary code, so a measured run and a simulated one are summarised the same way. A test checks that.
- **Resumable.** Every measurement is saved as soon as it finishes, and a rerun skips what exists. On a spot machine that was taken back, running the same command again carries on.
- **Plan and dry run.** `./run.sh stepN --plan` prints the server commands and the runs without starting anything; it works on a laptop. `FLAB_SMALL=1 ./run.sh stepN` runs every step at small sizes (an 8,192-token context limit, short traces, few batch sizes, an L4 roofline in step 8) and writes to `outputs/solution-small/`, not `results/`.

To run all four steps on the GPU machine, one after the other:

```bash
cd labs/06-serving
./run.sh tier1            # steps 5, 6, 7 and 8; each skips what is already measured
```

With `gpu/gcp.sh` (see `gpu/README.md`), from my laptop, after committing:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab06 a3-highgpu-1g us-central1-a   # one H100, spot
gpu/gcp.sh setup lab06
gpu/gcp.sh run lab06 06-serving tier1
gpu/gcp.sh log lab06 06-serving          # repeat until it prints "wrote results/step8_..."
gpu/gcp.sh fetch lab06 06-serving
gpu/gcp.sh delete lab06
```

If Google takes the machine back, `gpu/gcp.sh start lab06` and the same `run` command again.

#### Step 5 · Two engines, two workloads

Status: run on 31 December 2026 on one H100 80 GB (Google Cloud a3-highgpu-1g). Needs: one H100. Run: `./run.sh step5` (options: `--engines vllm`, `--repeats 2`, `--plan`)

Both engines replay the same two traces from step 2, at the same seed, with the same client:

- **unique**: 600 requests with unique prompts (log-normal, median 500 tokens, 5% of them documents of 8,000 to 16,000 tokens) and log-normal outputs (median 150 tokens), arriving as a Poisson process at 2, 4, 8 and 12 requests per second.
- **agent**: 100 sessions (803 requests) that share a 3,000-token system prompt and grow by an output and a tool answer each turn (4 to 12 turns), starting at 0.25, 0.5, 1 and 2 sessions per second. This trace is synthetic: the brief asks for traces recorded from my Harbor runs, and I have none committed (see NOTES.md). A turn goes out at its time in the trace or when the session's previous reply has finished, whichever is later. The model's output inside the next prompt is made of trace tokens, not the tokens the model wrote, so a prefix cache can reuse the previous prompt but not the previous answer.

One run per engine and rate. "Longest gap" is the longest time between two tokens of any one request. "Met both" is the share of requests with TTFT under 1 s and TPOT under 50 ms; goodput is those requests per second of the run. "From cache" is the share of prompt tokens the engine reported as prefix-cache hits.

| Workload, rate | Engine | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Longest gap | Output tok/s | Goodput (req/s) | Met both | From cache |
|---|---|---|---|---|---|---|---|---|---|---|
| unique, 2 req/s | vLLM | 27.1 ms | 449 ms | 7.15 ms | 11.0 ms | 269 ms | 373 | 1.94 | 100% | 0.00 |
| unique, 2 req/s | SGLang | 27.0 ms | 461 ms | 7.18 ms | 11.3 ms | 541 ms | 373 | 1.94 | 100% | 0.00 |
| unique, 4 req/s | vLLM | 29.0 ms | 456 ms | 7.71 ms | 12.6 ms | 271 ms | 739 | 3.84 | 100% | 0.00 |
| unique, 4 req/s | SGLang | 28.3 ms | 460 ms | 7.89 ms | 12.9 ms | 725 ms | 739 | 3.84 | 100% | 0.00 |
| unique, 8 req/s | vLLM | 34.7 ms | 501 ms | 9.20 ms | 17.8 ms | 274 ms | 1441 | 7.49 | 100% | 0.00 |
| unique, 8 req/s | SGLang | 31.6 ms | 504 ms | 9.80 ms | 19.5 ms | 781 ms | 1439 | 7.48 | 100% | 0.00 |
| unique, 12 req/s | vLLM | 43.8 ms | 537 ms | 11.67 ms | 24.6 ms | 291 ms | 2082 | 10.82 | 100% | 0.00 |
| unique, 12 req/s | SGLang | 38.1 ms | 535 ms | 13.25 ms | 30.0 ms | 881 ms | 2079 | 10.81 | 100% | 0.00 |
| agent, 0.25 sessions/s | vLLM | 32.6 ms | 77 ms | 7.79 ms | 9.5 ms | 87 ms | 277 | 1.91 | 100% | 0.89 |
| agent, 0.25 sessions/s | SGLang | 31.2 ms | 80 ms | 7.80 ms | 9.7 ms | 105 ms | 277 | 1.91 | 100% | 0.90 |
| agent, 0.5 sessions/s | vLLM | 35.9 ms | 99 ms | 8.88 ms | 10.9 ms | 89 ms | 476 | 3.29 | 100% | 0.89 |
| agent, 0.5 sessions/s | SGLang | 33.2 ms | 101 ms | 8.97 ms | 11.3 ms | 111 ms | 476 | 3.29 | 100% | 0.90 |
| agent, 1 session/s | vLLM | 41.7 ms | 117 ms | 10.83 ms | 14.3 ms | 117 ms | 745 | 5.14 | 100% | 0.89 |
| agent, 1 session/s | SGLang | 37.2 ms | 104 ms | 11.13 ms | 15.3 ms | 127 ms | 745 | 5.15 | 100% | 0.89 |
| agent, 2 sessions/s | vLLM | 49.1 ms | 121 ms | 13.92 ms | 18.7 ms | 145 ms | 948 | 6.55 | 100% | 0.89 |
| agent, 2 sessions/s | SGLang | 42.2 ms | 121 ms | 15.16 ms | 21.1 ms | 162 ms | 948 | 6.55 | 100% | 0.89 |

![TTFT, TPOT and goodput against the arrival rate, both engines and both workloads](results/step5_engines.png)

What it shows:

- **I did not load the engines hard enough.** Every request of every run met both targets, so goodput is just the rate at which the trace arrived (a little under it, because the run includes the time to finish the last requests). The highest rates I chose (12 requests and 2 sessions per second) leave TPOT p99 at 30 ms or below, well inside 50 ms. Goodput can't tell the engines apart here; I would need higher rates to find where each one stops meeting the targets.
- **The two engines are close.** At the lowest rates their medians agree within 1.5 ms. As the load grows, SGLang has the lower median TTFT on both workloads (38.1 against 43.8 ms at 12 requests per second, 42.2 against 49.1 ms at 2 sessions per second), and vLLM the lower TPOT (11.67 against 13.25 ms median and 24.6 against 30.0 ms p99 at 12 requests per second).
- **The clearest difference is the longest stall on the unique trace.** No vLLM request waited more than 291 ms between two tokens; SGLang requests waited up to 541 to 881 ms. That trace has documents of 8,000 to 16,000 tokens, and a stall of that size looks like decodes waiting while a long prompt is processed. On the agent trace, where the new part of each prompt is short, the two are within 25 ms of each other.
- **Both reuse the agent prefix equally.** 89% of the agent's prompt tokens came from the cache on vLLM and 89 to 90% on SGLang.

Which engine wins, and why (success criterion 10): at these loads, neither on goodput. vLLM wins on TPOT and on stalls under the heavier unique load; SGLang wins on median TTFT. Step 8 shows their decode steps at a fixed batch differ by at most 3.5%, and their prefix reuse is the same, so I put the difference down to scheduling: how each engine interleaves prefill chunks with decodes. That is my reading of the numbers; I did not trace either scheduler to confirm it.

Check: Run vLLM's `vllm bench serve` (or one script of your own) against both engines so the load generator is identical; only the server changes.

I used one script of my own, `loadgen.py`: both engines got the same requests from the same code, and only the server command changed. In every one of the 16 runs, the client's mean time between tokens equals each engine's own mean inter-token latency from `/metrics` within 0.07%, over the same number of token gaps, so the Python client kept up with both engines. I did not also run `vllm bench serve`.

Results: `results/step5_engines.json` and `step5_engines.png`; every run in `results/step5/<engine>/` (gzipped, see Results).

#### Step 6 · Ablations

Status: run on 31 December 2026 on the same H100, vLLM only. Needs: one H100, after step 5. Run: `./run.sh step6` (options: `--engine sglang`, `--rate-unique`, `--rate-agent`, `--plan`)

Starting from step 5's vLLM setup, the step changes one knob at a time and replays both traces twice with each:

| Knob | vLLM 0.36.0 | SGLang 1.0.1 |
|---|---|---|
| prefix cache off | `--no-enable-prefix-caching` | `--disable-radix-cache` |
| chunked prefill 2,048 instead of 8,192 | `--max-num-batched-tokens 2048` | `--chunked-prefill-size 2048` |
| FP8 weights, quantized as the server loads the bf16 checkpoint | `--quantization fp8_per_tensor` | `--quantization fp8` |
| FP8 KV cache | `--kv-cache-dtype fp8` | `--kv-cache-dtype fp8_e4m3` |

vLLM 0.36.0 no longer quantizes a bf16 checkpoint with plain `--quantization fp8` (see NOTES.md). Neither engine has scales for the FP8 KV cache in this checkpoint, so both use 1.0; I do not check what that does to the answers. The step picked the highest of step 5's rates at which the baseline met both targets for 90% of requests, which was the highest rate of each: 12 requests per second and 2 sessions per second. Both repeats ran on the same server with different token ids.

Each cell gives the two repeats (one value when they agree to the digits shown). The last column lists the metrics whose change of the mean was larger than the run-to-run spread and at least 1%, with the change against the baseline; the rows are in the order `analysis.rank_knobs` ranked them. Changes under 1% that were also beyond the spread are listed below each table.

Unique prompts, 12 requests per second:

| Knob | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Longest gap | Met both | Moved beyond the spread |
|---|---|---|---|---|---|---|---|
| baseline | 43.5 to 43.7 ms | 533 to 543 ms | 11.60 to 11.68 ms | 24.7 to 25.0 ms | 274 to 276 ms | 100% | |
| FP8 weights | 32.2 to 32.4 ms | 374 to 377 ms | 7.45 to 7.46 ms | 14.9 ms | 210 to 211 ms | 100% | TPOT p99 −40%, TPOT p50 −36%, TTFT p99 −30%, TTFT p50 −26%, goodput +3% |
| FP8 KV cache | 46.4 to 50.9 ms | 508 to 2,924 ms | 12.91 to 13.24 ms | 26.5 to 51.1 ms | 253 to 3,072 ms | 88.5% and 100% | TPOT p50 +12%, TTFT p50 +12% |
| chunk 2,048 | 43.4 to 43.7 ms | 584 to 587 ms | 11.43 to 11.44 ms | 22.7 to 22.9 ms | 81 to 114 ms | 100% | TTFT p99 +9%, TPOT p99 −8%, TPOT p50 −2% |
| prefix cache off | 43.0 to 43.9 ms | 536 to 538 ms | 11.67 to 11.71 ms | 25.1 ms | 274 to 289 ms | 100% | none of 1% or more |

Under 1% and beyond the spread: chunk 2,048, goodput and output throughput +0.09%; FP8 KV cache, output throughput −0.14%; prefix cache off, goodput and output throughput −0.02%.

Agent trace, 2 sessions per second:

| Knob | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Longest gap | Met both | From cache | Moved beyond the spread |
|---|---|---|---|---|---|---|---|---|
| baseline | 49.5 to 49.7 ms | 120 to 123 ms | 13.82 to 13.89 ms | 18.6 ms | 125 to 127 ms | 100% | 0.89 | |
| prefix cache off | 667 to 713 ms | 4,307 to 4,471 ms | 90.20 to 90.32 ms | 116.3 to 116.9 ms | 384 to 423 ms | 17.2 to 17.8% | 0.00 | goodput −88%, output throughput −32%, TTFT p50 +1,292%, TTFT p99 +3,502%, TPOT p50 +551%, TPOT p99 +527% |
| FP8 weights | 39.7 to 39.8 ms | 93 to 94 ms | 9.62 to 9.63 ms | 13.6 to 13.7 ms | 76 ms | 100% | 0.89 | TPOT p50 −31%, TPOT p99 −27%, TTFT p99 −24%, TTFT p50 −20% |
| FP8 KV cache | 42.5 to 42.6 ms | 107 to 118 ms | 10.92 to 10.96 ms | 14.5 ms | 83 to 85 ms | 99.8% and 100% | 0.89 | TPOT p99 −22%, TPOT p50 −21%, TTFT p50 −14% |
| chunk 2,048 | 48.9 to 49.1 ms | 126 to 130 ms | 13.79 to 13.88 ms | 18.6 ms | 67 to 68 ms | 100% | 0.89 | TTFT p99 +5%, TTFT p50 −1% |

Under 1% and beyond the spread: FP8 weights, goodput and output throughput +0.24% and share of prompt tokens from cache +0.09%; FP8 KV cache, output throughput +0.03% and share from cache +0.09%; chunk 2,048, goodput and output throughput +0.001%.

Which knob mattered most:

- **Unique prompts: FP8 weights**, by a wide margin. It cut TPOT by 36% at the median and 40% at p99. A memory-bound decode step reads every weight once, and FP8 halves those bytes; step 8 shows the same thing at a fixed batch. Second, by its score, is the FP8 KV cache, but in the wrong direction (see below). Prefix caching did nothing here, as it should: no two unique prompts share a prefix.
- **Agent trace: prefix caching**, by far. Turned off, the share of prompt tokens from cache falls from 0.89 to 0, every turn recomputes its whole history, median TTFT goes from 50 ms to about 0.7 s and median TPOT from 14 ms to 90 ms, and only 17 to 18% of requests meet both targets. The engine can't keep up with the trace any more. Then FP8 weights (TPOT −31%) and the FP8 KV cache (TPOT −21%).
- **Chunk 2,048** made little difference to the medians on either trace, but it cut the longest stall from about 275 ms to 81 to 114 ms on the unique trace and from about 126 ms to 67 to 68 ms on the agent trace, at a cost of 9% and 5% in p99 TTFT. That is step 2's finding about chunked prefill again, now measured: smaller chunks trade a little TTFT for shorter stalls. The longest gap is not one of the metrics the ranking scores, so this does not show in its order.

What surprised me:

- **The FP8 KV cache helped the agent trace and hurt the unique one.** On the agent trace, decodes read long contexts and the new part of each prompt is short, and halving the KV bytes cut TPOT by 21%. On the unique trace, TPOT rose by 12% and TTFT by 12%. The unique trace has long new prompts that must be prefilled and written into the cache. My guess is that the cost is on that side, in writing or attending over an FP8 cache during prefill, or that vLLM chose a different attention kernel for an FP8 cache; the server logs that would say which kernel it chose were not kept, so I can't tell.
- **One repeat of the FP8 KV cache run had a 3-second stall.** About 32 seconds into the first unique repeat, every running request waited about 3.07 s at once. That one event explains the 2.9 s p99 TTFT and the 88.5% share in that repeat. The second repeat on the same server had no such stall. An engine-wide pause on first use of something (a kernel compiled late, for example) would look like this; I have not confirmed it.
- **The FP8 KV cache doubled the KV pool**, from 422,912 to 849,920 tokens, which none of these traces needed.
- **Two repeats on one server agree very closely**, often to the third digit, so the spread is tiny. Then the check flags changes too small to matter, such as the goodput changes of 0.001% to 0.24% listed under the tables, which are beyond a spread of almost zero. I read the sizes of the changes as well as the flags. A spread from separate server starts, or from more repeats, would be a fairer measure of run-to-run noise.

Check: Change one knob per run and repeat each run at least twice; a knob that moves results less than the run-to-run spread did not matter.

Done as asked: one knob per configuration (a test checks the server commands differ by exactly that flag), two repeats each, and `analysis.rank_knobs` counts a change only when the difference of the means is larger than the larger of the two configurations' ranges. Its score is the largest |log(knob mean / baseline mean)| among the metrics a knob really moved. For "prefix cache off" on the agent trace the score is dominated by the cache share falling to zero, whose logarithm has no limit, so I report the changes themselves.

Results: `results/step6_ablations_vllm.json`; every run in `results/step6/vllm/` (gzipped).

#### Step 7 · Speculative decoding

Status: run on 31 December 2026 on the same H100. Needs: one H100. Run: `./run.sh step7` (vLLM only; option: `--plan`)

vLLM ran with no drafter, with the EAGLE-3 drafter `RedHatAI/Qwen3-8B-speculator.eagle3` (3 tokens a step, pinned to commit `1bd6def`), and with n-gram speculation (5 tokens, n-grams up to 4, the values in vLLM's own example). Prompts are real chat messages, greedy, with Qwen3's thinking off, in two sets:

- **chat**: the first question of each of the 80 in MT-Bench (`HuggingFaceH4/mt_bench_prompts`, pinned to a commit), up to 512 output tokens. The answers are new text.
- **edit**: six of this lab's own Tier 0 files, each with the request to return the file with one comment added, up to 1,600 output tokens. The answer copies the prompt.

At each concurrency the step sent max(16, 2 × concurrency) requests, twice, in a closed loop. The concurrency is the most requests in flight: as the last requests of a measurement finish, fewer are left running (at 64, the 128 requests run as about two rounds, and the second round thins out as answers finish). Speedup is the no-drafter median TPOT over the drafter's, mean of the two repeats. "Does not pay" means even the drafter's slowest repeat was not faster than the baseline's fastest. Throughput is output tokens per second of wall time; answers differ in length between configurations on the chat set, so throughput there is less comparable than TPOT.

| Chat, in flight | No drafter: TPOT, tok/s | EAGLE-3: TPOT, tok/s, speedup | n-gram: TPOT, tok/s, speedup |
|---|---|---|---|
| 1 | 6.75 ms, 147 | 3.70 ms, 263, 1.82× | 6.82 ms, 146, 0.99× (does not pay) |
| 4 | 6.82 ms, 511 | 3.75 ms, 852, 1.82× | 6.86 ms, 510, 0.99× (does not pay) |
| 8 | 6.90 ms, 838 | 3.84 ms, 1,389, 1.79× | 7.01 ms, 812, 0.98× (does not pay) |
| 16 | 7.02 ms, 1,507 | 3.80 ms, 2,810, 1.85× | 7.22 ms, 1,605, 0.97× (does not pay) |
| 32 | 7.33 ms, 2,845 | 3.77 ms, 5,075, 1.94× | 7.77 ms, 2,742, 0.94× (does not pay) |
| 64 | 7.95 ms, 5,343 | 4.75 ms, 9,233, 1.67× | 11.39 ms, 4,288, 0.70× (does not pay) |

| Edit, in flight | No drafter: TPOT, tok/s | EAGLE-3: TPOT, tok/s, speedup | n-gram: TPOT, tok/s, speedup |
|---|---|---|---|
| 1 | 6.87 ms, 145 | 2.35 ms, 421, 2.92× | 1.35 ms, 739, 5.10× |
| 4 | 7.15 ms, 525 | 2.46 ms, 1,521, 2.90× | 1.39 ms, 2,676, 5.15× |
| 8 | 7.50 ms, 941 | 2.56 ms, 2,737, 2.92× | 1.48 ms, 4,676, 5.07× |
| 16 | 7.92 ms, 1,777 | 2.76 ms, 5,136, 2.87× | 1.60 ms, 8,660, 4.96× |
| 32 | 8.67 ms, 3,286 | 3.03 ms, 9,334, 2.86× | 1.86 ms, 14,988, 4.66× |
| 64 | 10.50 ms, 5,341 | 4.06 ms, 13,929, 2.59× | 2.80 ms, 20,051, 3.75× |

vLLM's own counts give the mean number of tokens each step produced per request: with EAGLE-3, 2.10 to 2.35 on chat and 3.40 on edit (3 drafted, so 4 is the most); with n-gram, 1.01 to 1.08 on chat and 5.26 to 5.27 on edit (5 drafted, so 6 is the most).

![Median TPOT against requests in flight, chat and edit prompts](results/step7_speculative.png)

What it shows (success criterion 11):

- **EAGLE-3 did not stop paying anywhere up to 64 requests in flight.** On chat it held a speedup of 1.79 to 1.94 up to 32 and fell to 1.67 at 64; on edit it fell from 2.92 to 2.59. The speedup does start to shrink at 64, but the crossover is beyond the range the brief asked for, so I can't show where it is. The next run should go to 128 and 256.
- **n-gram speculation never paid on chat.** Almost nothing is accepted (1.01 to 1.08 tokens a step), so each step does the proposal and verification work for nothing; it costs 1% at one request in flight and 30% at 64. So for chat, it stops paying at the first concurrency I tried, 1.
- **On edit, n-gram is the best of the three**: 5.10× at one request in flight and still 3.75× at 64, because the answer copies the prompt and prompt lookup finds it. This is the agent case that rewrites files, and here speculation multiplied throughput as well as cutting TPOT (20,051 against 5,341 tokens per second at 64).
- **Without a drafter, TPOT barely grows with load**: from 6.75 ms at one request to 7.95 ms at 64 on chat. Decode is memory-bound, so a bigger batch is nearly free, and that is why speculative decoding, which spends spare compute, keeps paying at 64.

What surprised me: with greedy decoding a drafter should not change the answer, but in vLLM 0.36.0 both did change chat answers. Over all concurrencies, 30% (EAGLE-3) and 28% (n-gram) of chat answers were identical to the no-drafter run of the same repeat. Edit answers were identical in every configuration at every concurrency. The no-drafter run is not perfectly repeatable either: its two repeats gave identical chat answers for 38 to 55% of requests at 8 to 64 in flight, so at those concurrencies the drafters' 12 to 38% is hard to separate from the baseline's own variation. But at 1 and 4 in flight the no-drafter run repeated itself for 94% and 100% of chat answers, while EAGLE-3 matched it for only 31% at both, and n-gram for 31% and 25%. There the drafters changed greedy answers well beyond the baseline's variation. My guess at the cause is that the pass that verifies several drafted tokens at once computes slightly different floating-point results from a one-token decode step, which tips near-ties between tokens; I did not test that. I also did not test whether the drafters change the distribution of answers when sampling, which is what "lossless" promises; this run used greedy decoding only.

Check: For EAGLE-3 on Qwen3-8B, a drafter such as RedHatAI/Qwen3-8B-speculator.eagle3 works with vLLM's `--speculative-config '{"method": "eagle3", "model": "...", "num_speculative_tokens": 3}'`. Use `"method": "ngram"` for prompt lookup.

Both worked as written in vLLM 0.36.0, with the drafter's commit added to the config.

Results: `results/step7_speculative.json` and `step7_speculative.png`; every measurement in `results/step7/` (gzipped).

#### Step 8 · Close the loop

Status: run on 31 December 2026 on the same H100. Needs: one H100. Run: `./run.sh step8` (options: `--engines`, `--analyse`, `--plan`)

For each engine, with bf16 and with FP8 weights, at the two contexts of step 4 (1,000 and 8,000 tokens) and every batch size step 4 predicted for, the step measured the time of one decode step. It first sent the B prompts with one output token each, which left them in the prefix cache, then sent all B again at once for 128 tokens, so all B decoded together. At least 95.7% of the prompt tokens of the second pass came from the cache. The step time comes from the client's token times while all B decode together; each engine's own inter-token latency from `/metrics` is between 0.4% lower and 7.7% higher. Two repeats, which agree within 0.6%.

Measured TPOT next to step 4's prediction (written down on 27 December, before any measurement) and next to the model after the fit described below. Context 1,000 tokens:

| Batch | vLLM bf16 | SGLang bf16 | Step 4, bf16 | vLLM FP8 | SGLang FP8 | Step 4, FP8 |
|---|---|---|---|---|---|---|
| 1 | 6.84 ms | 6.61 ms | 6.20 ms | 4.54 ms | 4.51 ms | 3.38 ms |
| 4 | 7.03 ms | 6.95 ms | 6.37 ms | 4.73 ms | 4.89 ms | 3.54 ms |
| 16 | 7.72 ms | 7.61 ms | 7.03 ms | 5.38 ms | 5.54 ms | 4.20 ms |
| 64 | 10.38 ms | 10.39 ms | 9.67 ms | 8.04 ms | 8.31 ms | 6.85 ms |
| 256 | 21.32 ms | 21.62 ms | 20.23 ms | 19.09 ms | 19.76 ms | 17.41 ms |

Context 8,000 tokens:

| Batch | vLLM bf16 | SGLang bf16 | Step 4, bf16 | vLLM FP8 | SGLang FP8 | Step 4, FP8 |
|---|---|---|---|---|---|---|
| 1 | 7.22 ms | 7.00 ms | 6.59 ms | 4.93 ms | 4.90 ms | 3.76 ms |
| 4 | 8.42 ms | 8.33 ms | 7.91 ms | 6.13 ms | 6.28 ms | 5.08 ms |
| 16 | 13.16 ms | 13.07 ms | 13.19 ms | 10.79 ms | 10.98 ms | 10.37 ms |
| 32 | 19.28 ms | 19.31 ms | 20.23 ms | 17.20 ms | 17.21 ms | 17.41 ms |

The result file has every batch (1, 2, 4, ..., 256 at 1,000 tokens and 1 to 32 at 8,000).

![Measured TPOT against batch size, with step 4's prediction and the model after the fit](results/step8_cost_model_check.png)

How step 4's model did, before any change:

- **bf16: within 9.4% at every batch size and both contexts, on both engines.** The model's errors run from −9.4% to +4.9% on vLLM and −8.4% to +4.8% on SGLang. Success criterion 9 (within 25% across batch sizes) holds for bf16 with the assumptions I wrote down before measuring.
- **FP8 weights: too optimistic by up to 26% (vLLM) and 28% (SGLang)**, worst at small batches. That is where the worst errors before the fit, 25.7% and 27.5%, come from. At batch 1 and 1,000 tokens, FP8 takes 0.66 of bf16's time on vLLM (4.54 against 6.84 ms) where the model, which halves the weight bytes, says 0.55 (3.38 against 6.20 ms).

The fix: I changed two parameters, fitted for each engine on the nine bf16 points at 1,000 tokens.

| | Assumed in step 4 | vLLM, fitted | SGLang, fitted |
|---|---|---|---|
| Share of peak bandwidth a decode step reaches (`mbu`) | 0.80 | 0.781 | 0.757 |
| Fixed time per step (`overhead_s`) | 0.50 ms | 0.98 ms | 0.69 ms |
| Worst error on the 21 held-out points (bf16 at 8,000 tokens, every FP8 point) | 25.7% and 27.5% before the fit | 13.7% | 20.1% |

Why these two: for a memory-bound decode step, time = bytes read / (bandwidth × `mbu`) + `overhead_s`, a straight line in the bytes, so the slope says how fast the engine really reads memory and the intercept what a step costs whatever it reads (scheduling, kernel launches, sampling). The fitted values are close to my assumptions; the main change is the fixed cost per step, about twice my guess on vLLM. With them, both engines are within 25% on every held-out point, so criterion 9 holds on points the fit did not see, for both engines and both weight formats. It is two parameters fitted to nine points and tested on 21 more of the same model on the same GPU; nothing here is checked on another model or GPU.

What the fit still gets wrong, and is not fixed:

- **The cost of long contexts is overestimated.** At batch 32, going from 1,000 to 8,000 tokens added 10.72 ms on vLLM (8.56 to 19.28 ms) and 10.75 ms on SGLang, where the fitted model adds 12.63 and 13.03 ms. So after the fit the 8,000-token points are too high by up to 10% (vLLM) and 12% (SGLang). Reading the KV cache seems to reach more of the bandwidth than reading the weights does. A separate bandwidth share for attention would fix it; I did not add one.
- **FP8 is still too optimistic, by 11 to 14% on vLLM and 14 to 20% on SGLang at batches 1 to 32 and 1,000 tokens.** The model counts every weight at one byte. vLLM's documentation of online quantization ("Quantizing the lm_head" in [docs/features/quantization/online.md at v0.36.0](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/features/quantization/online.md)) says the output head is quantized only when a `targets` pattern selects it, so with plain `--quantization fp8_per_tensor`, as here, its 622 million weights stay in bf16. Counted at two bytes, they would add about 0.24 ms per step, which may be about 40% of the 0.61 ms that remains at batch 1 on vLLM; that share is my arithmetic from the fitted bandwidth, not a measurement. I don't know whether SGLang's `--quantization fp8` quantizes its head. The rest may be the dynamic quantization of activations before each FP8 matmul, which the roofline does not count. I did not check either in the run.
- **KV cache size**: vLLM allocated 422,912 tokens for bf16 where the cost model expects 362,627 (17% more), and 468,480 for FP8 weights against 418,172. SGLang allocated 363,109 and 408,194, within 3% of the model. vLLM leaves less memory in reserve than the model's 2 GiB plus 10%.

Cost per million output tokens, from the measured TPOT, with vLLM and bf16 at 1,000 tokens: $12.52 at batch 1 and $0.152 at batch 256 at the spot list price of $6.59 an hour. At step 4's example price of $3.00 an hour that is $5.70 and $0.069, against step 4's predictions of $5.17 and $0.066.

Check: Write down which parameter you changed in the cost model and why, so the fix is a reason, not a fudge factor.

The two parameters and the reasons are above. The two errors that remain have reasons too (attention reads faster than weight reads; the FP8 model counts bytes that may not be FP8), and each would be one more parameter with a meaning, which I have not added.

Results: `results/step8_cost_model_check.json` and `step8_cost_model_check.png`; the measurements in `results/step8/`.

#### The L4 dry run

Before the H100, I ran `FLAB_SMALL=1 ./run.sh tier1` on one L4 (24 GB, 0.45 machine-hours, `results/gpu_runs.json`). It wrote to `outputs/`, so nothing from it is committed. vLLM started and ran. SGLang refused to start: its default memory share left no room for the KV cache. SGLang computes that default by setting aside about 1.5 MB of memory per chunked-prefill token for activations (`handle_mem_fraction_static` in [python/sglang/srt/arg_groups/memory_hook.py at v1.0.1](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/arg_groups/memory_hook.py)), and the lab forced a chunk of 8,192 tokens where SGLang's own default on a GPU of that size is 4,096, so the set-aside was about twice SGLang's usual. The dry run then passed `--mem-fraction-static 0.88` to SGLang (only when `FLAB_SMALL=1`), and SGLang ran out of GPU memory while starting with Qwen3-8B in bf16; I stopped the dry run there and moved to the H100. Since then the dry run also uses a 4,096-token chunk (`tier1.CHUNK` when `FLAB_SMALL=1`), which has not been tried. So the dry run tested vLLM's path and found the SGLang memory problem, but SGLang's small-size path has never completed on an L4.


### Tier 2 · Stretch on one 8×H100 node

#### Tier 2 stretch · Disaggregated prefill and decode with prefix-aware routing

Status: not run yet. Needs: one 8×H100 node. Not written.

## Lab checks

The course's success criteria for the whole lab.

- [x] Your cost model predicts TPOT within 25% across batch sizes. On the H100 (step 8): with step 4's assumptions unchanged, within 9.4% for bf16 at every batch size on both engines, but up to 28% off for FP8 weights; after fitting two parameters on nine bf16 points, within 13.7% (vLLM) and 20.1% (SGLang) on the 21 held-out points per engine. On the Mac, for three interpolated batches held out of a three-parameter fit.
- [ ] You can say which engine wins on each workload and name the mechanism (prefix reuse, kernels or scheduling). Partly. At the rates I ran, both engines met both targets for every request, so neither wins on goodput. Under the heaviest load vLLM had the lower TPOT and much shorter stalls on the unique trace, and SGLang the lower median TTFT on both; kernels (step 8) and prefix reuse (step 5) are the same within a few percent, so I attribute the difference to scheduling, without having traced it in either engine.
- [ ] You can show the concurrency at which speculative decoding stops helping. Partly. n-gram speculation never helped on chat (it stops at 1) and still helped 3.75× at 64 on file edits. EAGLE-3 still helped at 64, the highest concurrency I ran (1.67× on chat, 2.59× on edits), so its crossover is beyond the range measured.
- [ ] Tier 2: you can describe the TTFT/TPOT trade-off of disaggregation with your own numbers. Needs Tier 2.

## Tests

`./run.sh test` runs the 116 tests marked `cpu`, the same ones CI runs. They check the roofline's sizes against the models' configs and files, the block manager's accounting, every policy's conservation (each request finishes with exactly its tokens, in time order), the brief's equal-length check, preemption, the prefix cache, the cost model's agreement with the simulator, the client's timing against a fake streaming server, and that the committed result files back the claims in this README.

`tests/test_tier1.py` holds the Tier 1 checks that need no GPU: that agent prompts as token ids share exactly the prefixes the trace says, that measured runs are summarised by step 2's code, the step time read from overlapping streams, that each ablation changes exactly one server flag, the speculative configs, ranking knobs against the run-to-run spread, where a drafter stops paying, that step 4's predictions are what `costmodel.tpot` computes, the cost-model fit, and steps 5, 7 and 8 measuring end to end against a fake streaming engine. Nothing in them starts vLLM or SGLang.

## Results

All in `results/`, each with the date, hardware, OS, Python and package versions.

| File | From |
|---|---|
| `step1_scheduler.json` | step 1: the equal-length check and its control |
| `step2_simulation.json`, `step2_policies.png`, `step2_sweeps.png` | step 2: the policy comparison, sweeps, agent trace |
| `step3_local_serving.json`, `step3_ttft_by_turn.png` | step 3: every request of every repeat, and the summary |
| `step4_cost_model.json`, `step4_cost_model.png` | step 4: the H100 predictions and the Mac check |
| `step5_engines.json`, `step5_engines.png` | step 5: the summary of every run, both engines and workloads |
| `step5/<engine>/*.json.gz` | step 5: one file per run, with one line per request |
| `step6_ablations_vllm.json` | step 6: every run's summary and the ranking |
| `step6/vllm/*.json.gz` | step 6: one file per run, with one line per request |
| `step7_speculative.json`, `step7_speculative.png` | step 7: every measurement's summary, speedups and where each drafter stops paying |
| `step7/vllm-*.json.gz` | step 7: one file per configuration, with one line per request |
| `step8_cost_model_check.json`, `step8_cost_model_check.png` | step 8: measured against predicted TPOT, the fit, KV cache sizes and costs |
| `step8/*.json` | step 8: every measured point, both repeats |
| `gpu_runs.json` | the rented machines, their hours and cost, written by hand |

The `git_commit` in each Tier 0 file is the last commit before the runs, with `-dirty`, because the code and results of this lab were committed after the runs (see NOTES.md). Here that is `4d5b166`, two commits before the one holding the results. The Tier 1 files name `50ee91a`, the commit the H100 ran.

The per-run files of steps 5 to 7 are gzipped (`gzip -9 -n`) after the run, which takes them from about 9 MB to about 1.2 MB. Nothing was dropped from them: they hold one line per request (sent time, TTFT, TPOT, longest gap, token counts, cache hits, a hash of the answer), not every token's time, which the client never saved. The summary files were written by the steps from these per-run files, and `solution/tier1.py` reads a `.json.gz` wherever the `.json` is missing, so rerunning a step's summary works on the committed files.

## What I did not do

- The simulator's numbers rest on assumed efficiencies (50% of peak FLOPs, 80% of bandwidth, 0.5 ms per step). Tier 1 measured the last two for decode on an H100 but I did not re-run the simulator with them.
- No recorded agent traces: the agent workload is a made-up shape. In step 2 the session turns are spaced by a fixed gap rather than waiting for the last reply; Tier 1's replay waits for the reply, but the previous answer inside the next prompt is trace tokens, not what the model wrote.
- Tier 1's arrival rates were too low: every request met both targets on both engines, so step 5 does not find either engine's limit, and step 6's rate (the highest where 90% met the targets) was simply the highest one tried. Higher rates are the first thing to add.
- Step 7 stopped at 64 requests in flight, below EAGLE-3's crossover.
- Step 5 measured each rate once, so its engine comparison has no spread of its own. Step 6's two repeats ran on one server and agree so closely that the spread test flags changes of less than 0.1%.
- Steps 6 and 7 ran on vLLM only (step 6 takes `--engine sglang`; step 7 has no SGLang path). I did not run `vllm bench serve`.
- The cost model still overestimates the cost of long contexts and underestimates FP8 decode time (step 8); I named the likely reasons but did not add the parameters or check the causes.
- I do not know why the FP8 KV cache slowed the unique trace, or what caused the single 3-second stall in one FP8 KV cache run. The server logs that might say were on the deleted machine.
- Tier 1 does not check answer quality with FP8 weights or an FP8 KV cache, only speed.
- SGLang never completed the small dry run on an L4 (out of memory while starting).
- The simulator has no model of the network, tokenisation, sampling, or the engine's CPU work beyond the fixed 0.5 ms.
- Static batching is the plain "pad until the slowest finishes" kind. A more careful baseline would do better.
- The step 3 server is the single-client case only. I did not run llama.cpp.
- The chunked-prefill budget sweep uses one seed.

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
