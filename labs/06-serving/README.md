# Lab 06 · Build a serving cost model, then test it on real agent traffic

Course chapter 11, "Serving: from one request to thousands", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `serving`.

This lab turns the roofline and KV cache numbers from labs 01 and 02 into a serving simulator, with paged KV blocks, continuous batching and chunked prefill, and into a cost model. It measures local serving with prompt caching on and off, then on a rented H100 tests the cost model against vLLM and SGLang on unique prompts and on agent traffic.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 to 4 are written and ran on my Mac (M1 Pro, 16 GB) on 27 December 2026. Their automated checks pass.
- The simulator runs a roofline for Qwen3-8B on an H100, but no H100 was involved: its efficiency numbers are my assumptions, so every simulated number says how the policies compare inside that model and nothing about what vLLM does.
- The agent workload is synthetic. The brief asks for traces recorded from my Harbor runs, and I have none yet.
- The local server runs a 4-bit Qwen3-1.7B, not Qwen3-8B, to fit 16 GB and the two-hour budget.
- The cost model is checked against the Mac (success criterion 9 holds there, with three fitted parameters). Its H100 predictions are written down and not yet compared with a real engine.
- Tier 1 (steps 5 to 8) and Tier 2 need a GPU and wait in `gpu/BACKLOG.md`. They are not written. No step of this lab calls a paid API.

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

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0 and sglang 1.0.1, each in its own environment; Tier 2: llm-d or Dynamo. Their setup scripts are not written yet.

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

#### Step 5 · Two engines, two workloads

Status: not run yet. Needs: one H100. Not written. It waits in `gpu/BACKLOG.md`. The agent trace in `workloads.py` is synthetic; if I have recorded Harbor traces by then, I'll use those.

Check: Run vLLM's `vllm bench serve` (or one script of your own) against both engines so the load generator is identical; only the server changes.

#### Step 6 · Ablations

Status: not run yet. Needs: one H100. Not written.

Check: Change one knob per run and repeat each run at least twice; a knob that moves results less than the run-to-run spread did not matter.

#### Step 7 · Speculative decoding

Status: not run yet. Needs: one H100. Not written.

Check: For EAGLE-3 on Qwen3-8B, a drafter such as RedHatAI/Qwen3-8B-speculator.eagle3 works with vLLM's `--speculative-config '{"method": "eagle3", "model": "...", "num_speculative_tokens": 3}'`. Use `"method": "ngram"` for prompt lookup.

#### Step 8 · Close the loop

Status: not run yet. Needs: one H100. Not written. Compare the H100 predictions in `results/step4_cost_model.json` with what vLLM and SGLang measure, and write down which parameter changed and why. Step 4 above did the same on the Mac.

Check: Write down which parameter you changed in the cost model and why, so the fix is a reason, not a fudge factor.

### Tier 2 · Stretch on one 8×H100 node

#### Tier 2 stretch · Disaggregated prefill and decode with prefix-aware routing

Status: not run yet. Needs: one 8×H100 node. Not written.

## Lab checks

The course's success criteria for the whole lab.

- [ ] Your cost model predicts TPOT within 25% across batch sizes. Holds on the Mac for three interpolated batches (2, 8 and 16) held out of a three-parameter fit. Not checked for the H100.
- [ ] You can say which engine wins on each workload and name the mechanism (prefix reuse, kernels or scheduling). Needs Tier 1.
- [ ] You can show the concurrency at which speculative decoding stops helping. Needs Tier 1.
- [ ] Tier 2: you can describe the TTFT/TPOT trade-off of disaggregation with your own numbers. Needs Tier 2.

## Tests

`./run.sh test` runs the 71 tests marked `cpu`, the same ones CI runs. They check the roofline's sizes against the models' configs and files, the block manager's accounting, every policy's conservation (each request finishes with exactly its tokens, in time order), the brief's equal-length check, preemption, the prefix cache, the cost model's agreement with the simulator, the client's timing against a fake streaming server, and that the committed result files back the claims in this README.

## Results

All in `results/`, each with the date, hardware, OS, Python and package versions.

| File | From |
|---|---|
| `step1_scheduler.json` | step 1: the equal-length check and its control |
| `step2_simulation.json`, `step2_policies.png`, `step2_sweeps.png` | step 2: the policy comparison, sweeps, agent trace |
| `step3_local_serving.json`, `step3_ttft_by_turn.png` | step 3: every request of every repeat, and the summary |
| `step4_cost_model.json`, `step4_cost_model.png` | step 4: the H100 predictions and the Mac check |

The `git_commit` in each file is the last commit before the runs, with `-dirty`, because the code and results of this lab were committed after the runs (see NOTES.md). Here that is `4d5b166`, two commits before the one holding the results.

## What I did not do

- Nothing was measured on an H100, and the simulator and the H100 predictions rest on assumed efficiencies (50% of peak FLOPs, 80% of bandwidth, 0.5 ms per step).
- No recorded agent traces: the agent workload is a made-up shape, and the session turns are spaced by a fixed gap rather than waiting for the last reply.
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
