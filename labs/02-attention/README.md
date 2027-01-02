# Lab 02 · Hit the KV-cache wall, then go around it

Course chapter 05, "Attention and the KV cache", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `attention`.

This lab works out how much memory the KV cache needs for real model configs, and how many long sessions that leaves room for on one GPU. It then builds MHA, GQA, MLA and sliding-window attention from scratch and compares their cache sizes. On a rented H100 it checks the predictions against vLLM and measures how much of a long context each model really uses.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac on 25 December 2026. Every check passed. The results are in `results/` and below.
- One gap in Tier 0: the Llama-3.1-8B row of steps 1 and 2 has not run. Llama is gated, and Meta hasn't yet granted my Hugging Face account access, so both steps skip it and say why. The other four models ran.
- Tier 1 (steps 4 to 7) ran on 31 December 2026 on one rented H100 (spot), after a dry run on the same machine: 1.86 billed hours, $12.26 (`results/gpu_runs.json`). Steps 4 and 6 passed their checks. Step 5's check failed for Kimi-Linear: the calculator lands within 10% of vLLM for Qwen3-8B but 41 to 58% too high for Kimi-Linear, for reasons step 5 below explains. Kimi-Linear ran with a BF16 KV cache only, because vLLM 0.36.0 can't serve it with an FP8 cache on an H100.
- Tier 2 (the stretch task) ran on 2 January 2027 on three rented A100 40GB machines, one model each: 26.68 machine-hours with the timed runs, $57.82 (`results/gpu_runs.json`). Each model trained on 2.0 B tokens, the low end of the brief's 2 to 3 B, to fit a $60 budget without an H100. The recall gap went both ways: full attention found more pass keys inside the training length, and the hybrid scored higher on MQAR and kept working past the training length, where full attention broke down.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. The CPU is enough; step 3 can also run on a Mac's GPU (MPS). | $0, 6–8 h |
| Tier 1 | One rented H100 with 80 GB. | 4–6 h, $10–25 |
| Tier 2 | One NVIDIA GPU. The course says one H100 for 12 to 20 hours; I used three A100 40GB machines for about 5.5 hours each. | 12–20 h, $30–80 |

The time estimates are the course's, for a reader writing the code.

## Setup

```bash
cd labs/02-attention
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, transformers 5.27.1, huggingface-hub 2.8.0, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`. On Linux, `uv sync` takes torch from PyTorch's CPU-only index (`2.16.0+cpu`), so it doesn't download several GB of CUDA libraries that Tier 0 doesn't use. On macOS it takes the normal PyPI wheel, which supports MPS. The main environment keeps the CPU build even on a GPU machine: Tier 1's vLLM server brings its own CUDA build of torch in `tier1/vllm/` (below).

Steps 1 and 2 download small files from the Hugging Face Hub (a few KB of config per model), so they need a network connection. Each model is pinned to the commit I read, in `solution/hub.py`.

Llama-3.1-8B is a gated model. To include it in steps 1 and 2, request access on [its Hugging Face page](https://huggingface.co/meta-llama/Llama-3.1-8B) by filling in the form and accepting the licence. Meta reviews each request. Once it is granted, log in with `uv run hf auth login` and run the steps again. Without access the steps skip Llama and print how to fix it. The course says `huggingface-cli login`, but huggingface-hub 2.8.0 no longer ships that command (see NOTES.md).

Code the course points to as a reference (read or cloned, not installed by `uv sync`): rasbt/LLMs-from-scratch, chapter 4 (GQA, MLA and sliding-window notebooks).

### Tier 1 setup

Tier 1 runs on a Linux machine with one NVIDIA H100 (80 GB). It has two parts:

- The client: steps 4 to 7 themselves. They run in the lab's main environment (the one `uv sync` makes above) and talk to vLLM over HTTP with nothing but Python's standard library.
- The server: vLLM 0.36.0, in its own environment in `tier1/vllm/`, because vLLM pins torch 2.14.0 and Tier 0 uses torch 2.16.0. Steps 4 and 6 install it themselves with `uv sync --locked --project tier1/vllm` (several GB of CUDA libraries the first time) and start the server from it.

The course names vllm 0.35.0. I pinned 0.36.0, which came out a day after the course's list, because its transformers range includes the 5.27.1 that Tier 0 uses; labs 06 and 21 run the same version (see NOTES.md). Tier 2 runs in a third environment, `tier2/`: torch 2.16.0 (the CUDA 13 build on Linux, with Triton 3.9) and flash-linear-attention 0.6.2 with fla-core 0.6.2, the version the course names. `./run.sh tier2` installs it with `uv run --project tier2`. On a Mac the same environment gets the CPU build of torch, which runs the small version of Tier 2 without flash-linear-attention's kernels.

vLLM brings its own attention kernels: its wheel includes its own build of FlashAttention, and on Hopper GPUs it uses version 3 where it can (`get_flash_attn_version` in `vllm/v1/attention/backends/fa_utils.py` at v0.36.0). For MLA layers on Hopper it has FlashMLA among others. So nothing else needs installing. Which kernels vLLM actually chose is in each server's startup log, and steps 4 and 6 record them.

Both models are public, so Tier 1 needs no Hugging Face login. It downloads the weights (16.4 GB of safetensors files on the Hub for Qwen3-8B, 50.0 GB for Kimi-Linear in FP8) and about 6 MB of NoLiMa data into the Hugging Face cache.

On a rented Google Cloud machine (`gpu/README.md` has each command):

```bash
# One H100 (the one-GPU H100 machine is sold as spot only). With STOP, a machine Google takes
# back is stopped, not deleted, so its disk keeps the downloaded weights and the results.
TERMINATION_ACTION=STOP gpu/gcp.sh create lab02 a3-highgpu-1g us-central1-a
gpu/gcp.sh setup lab02
gpu/gcp.sh run lab02 02-attention tier1-smoke    # the dry run, see below
gpu/gcp.sh log lab02 02-attention                # until it says it wrote step7_tradeoff.json
gpu/gcp.sh run lab02 02-attention tier1
gpu/gcp.sh log lab02 02-attention
gpu/gcp.sh fetch lab02 02-attention
gpu/gcp.sh delete lab02
```

`./run.sh tier1` runs steps 4, 6, 5 and 7 in that order (step 5 compares the calculator with the servers of steps 4 and 6). Every measurement is saved as soon as it is done, so if Google takes the machine back, `gpu/gcp.sh start lab02` and the same `run` command carry on where it stopped. A step whose check fails exits with 1, and the next steps still run.

`./run.sh tier1-smoke` is the same with `FLAB_SMALL=1`: step 4 at 8k only, with at most 16 requests in the load test, and step 6 at 2k, 4k and 8k with two items per RULER task and four NoLiMa items. It starts five servers instead of eleven, so it checks that both models load and serve, and that every step runs, before the long run. It writes to `outputs/solution-small/`, which is not committed. Its first run on 31 December 2026 found the two problems described under steps 4 and 5 below, and the missing answer prefix under step 6.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Functions left as TODO in the starter |
|---|---|---|
| `kv_calc.py` | Step 1: KV numbers per token from a config | `full_attention_layers`, `standard_elems_per_layer`, `mla_elems_per_layer`, `linear_state_elems_per_layer` |
| `capacity.py` | Step 2: bytes per session and sessions per GPU | `kv_bytes`, `sessions_per_gpu` |
| `attention.py` | Step 3: MHA, GQA, MLA and sliding window, with a cache | `attention_mask`, `attend`, `mha_reference`, `GQA.forward`, `GQA.mha_weights`, `MLA.absorbed_weights`, `MLA.forward`, `MLA.mha_weights` |
| `hub.py` | Pinned model list, config download, parameter counts | none |
| `step1.py`, `step2.py`, `step3.py` | Run a step: print a table, check it, write the result file | none |
| `tier1.py` | Tier 1's models, context lengths and shared settings | none |
| `serve.py` | Start and stop vLLM, read its startup log | none |
| `client.py` | HTTP client for vLLM's API and metrics | none |
| `loadtest.py` | Step 4: one request alone, and the cache full | `analyze_load` |
| `longctx.py` | Step 6: RULER and NoLiMa items, fitting a prompt to a length, scoring | `ruler_score`, `nolima_score`, `effective_context` |
| `step4.py` to `step7.py` | Run a Tier 1 step | `predict` in `step5.py` |
| `nolima_names.py` | Counts names in NoLiMa's books, for step 6's write-up | none |
| `tier2.py` | Tier 2's model, training and evaluation settings | `layer_types` |
| `lm.py` | Tier 2's three models: RoPE attention with an optional output gate, Gated DeltaNet (flash-linear-attention's, or the same in plain PyTorch) | `apply_rope`, `Attention.forward`, `gated_delta_rule` |
| `fineweb.py` | Tier 2's data: FineWeb-Edu tokenized with GPT-2's tokenizer | none |
| `train.py` | Tier 2's resumable training loop | none |
| `recall.py` | Tier 2's evaluations: loss by position, MQAR, pass key | `mqar_example`, `passkey_prompt` |
| `stretch.py` | Runs Tier 2 (`./run.sh tier2`) | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Runs of the starter write to `outputs/starter/`, which git ignores, so they never overwrite the committed results.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts.

### Tier 0 · Laptop

#### Step 1 · KV calculator

Status: ran on 25 December 2026 on an M1 Pro (CPU). Llama-3.1-8B not run: it needs access to the gated repo. Run: `./run.sh step1`

Check: Standard attention stores K and V for every layer and KV head: 2 × layers × KV heads × head dim × bytes. Qwen3-8B's config (36 layers, 8 KV heads, head dim 128) gives 147,456 bytes, or 144 KiB, per token in BF16. Hybrid and MLA models need their own formula, so read their configs closely. Llama-3.1-8B is gated: accept its licence on Hugging Face and run `hf auth login` before you can read its config.

What it does: downloads each model's `config.json`, works out what one sequence caches, and prints a table. It reads the config as plain JSON, so the custom Python that DeepSeek-V3 and Kimi-Linear ship with their configs never runs. The three formulas:

- **Standard attention** (Qwen3-8B, Llama): 2 × KV heads × head dim numbers per layer per token.
- **MLA** (DeepSeek-V3, and Kimi-Linear's full-attention layers): `kv_lora_rank + qk_rope_head_dim` numbers per layer per token, one copy shared by all heads. That is what a server that caches the latent stores, as vLLM 0.35.0 does; a plain transformers run expands and caches full keys and values per head instead. Kimi-Linear sets `mla_use_nope`, but it still computes the 64 rotary-key numbers and vLLM caches them; they just aren't rotated.
- **Hybrid** (Qwen3-Next, Kimi-Linear): only the full-attention layers cache per token. Qwen3-Next marks them with `full_attention_interval: 4` (layers 4, 8, …, 48). Kimi-Linear lists them in `linear_attn_config.full_attn_layers`, counting from 1. The linear-attention layers keep a fixed state per sequence instead: a recurrent matrix per head and a short convolution buffer. I took the state shapes and dtypes from vLLM 0.35.0 (see NOTES.md). vLLM keeps Kimi's recurrent state in float32 by default, so it counts 4 bytes per number.

Result (`results/step1_kv_per_token.json`):

| Model | Attention | Layers that cache per token | Numbers per layer per token | KV per token, BF16 | KV per token, FP8 | Fixed state per sequence |
|---|---|---|---|---|---|---|
| Qwen3-8B | standard | 36 of 36 | 2,048 | 147,456 B (144.00 KiB) | 72.00 KiB | none |
| DeepSeek-V3 | MLA | 61 of 61 | 576 | 70,272 B (68.62 KiB) | 34.31 KiB | none |
| Qwen3-Next-80B-A3B | hybrid, linear + standard | 12 of 48 | 1,024 | 24,576 B (24.00 KiB) | 12.00 KiB | 37.69 MiB |
| Kimi-Linear-48B-A3B | hybrid, linear + MLA | 7 of 27 | 576 | 8,064 B (7.88 KiB) | 3.94 KiB | 41.41 MiB |
| Llama-3.1-8B | | | | not run yet | | |

The check passed: Qwen3-8B caches 147,456 bytes per token in BF16.

What this shows: MLA is what makes DeepSeek-V3 cheap to cache. If its 128 heads cached full keys and values like MHA, it would need 4,880 KiB per token, 71 times its latent cache. For Kimi-Linear the factor is 18. The hybrids cache least per token, because three in four of their layers cache nothing per token; they pay a fixed 38 to 41 MiB per sequence instead.

What it leaves out: the multi-token-prediction layers of DeepSeek-V3 and Qwen3-Next aren't counted. They are used only for speculative decoding, and only then do they add a cache layer. Qwen3-Next's config doesn't mention its layer, so step 1 doesn't flag it, but its checkpoint has one. The FP8 column counts 1 byte per cached number and ignores any scale factors a server stores alongside; vLLM 0.35.0's `fp8_ds_mla` format, for example, takes 656 bytes per MLA layer per token, not 576 (see NOTES.md).

#### Step 2 · Capacity

Status: ran on 25 December 2026 on an M1 Pro (CPU). Llama-3.1-8B not run: it needs access to the gated repo. Run: `./run.sh step2`

Check: Qwen3-8B at 128k tokens needs about 18 GiB of BF16 cache per session, and its weights take about 16 GB. So expect roughly three sessions on an 80 GB GPU before runtime overhead, and about twice that with an FP8 cache.

What it does: plots KV memory per sequence from 4k to 1M tokens, then works out how many 128k-token sessions fit on one 80 GB GPU after the weights. "128k" here is 131,072 tokens, and I take "80 GB" to mean 80 × 10⁹ bytes. The memory a real GPU makes available differs from that; step 5 compares against what vLLM reports. Parameter counts come from the Hub's safetensors metadata, so they include the multi-token-prediction layers of DeepSeek-V3 and Qwen3-Next. Weights take 2 bytes per parameter in BF16 and 1 in FP8; real FP8 checkpoints often keep some tensors, such as the embeddings, in BF16, so they are a little bigger than that. Each session needs its KV cache plus any fixed linear-attention state. Nothing else a server keeps (activations, CUDA graphs, fragmentation) is counted, so real servers fit fewer.

![KV cache per sequence against context length](results/step2_kv_vs_context.png)

A line turns dotted past the longest context the model's config allows (`max_position_embeddings`, or `model_max_length` for Kimi-Linear). Qwen3-8B's config allows 40,960 tokens. Its [model card](https://huggingface.co/Qwen/Qwen3-8B) says 32,768 natively and 131,072 with YaRN scaling, so a 128k session like the one in the course's check needs YaRN.

Result for 128k-token sessions on one 80 GB GPU (`results/step2_capacity.json`):

| Model | Parameters | Weights, BF16 | KV + state per session, BF16 cache | KV + state per session, FP8 cache | Sessions: BF16 weights, BF16 cache | BF16 weights, FP8 cache | FP8 weights, FP8 cache |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 8.19 B | 16.4 GB | 18.00 GiB | 9.00 GiB | 3 | 6 | 7 |
| DeepSeek-V3 | 684.49 B | 1,369.0 GB | 8.58 GiB | 4.29 GiB | 0 | 0 | 0 |
| Qwen3-Next-80B-A3B | 81.32 B | 162.6 GB | 3.04 GiB | 1.54 GiB | 0 | 0 | 0 |
| Kimi-Linear-48B-A3B | 49.12 B | 98.2 GB | 1.02 GiB | 0.53 GiB | 0 | 0 | 53 |

For the hybrids, the per-session columns include the fixed linear-attention state (it stays in its own dtype with an FP8 cache). 0 means not even one session fits; for these three models, the weights alone are bigger than the GPU. The check passed: 18.00 GiB per session, 16.38 GB of weights, 3 sessions with a BF16 cache and 6 with FP8.

What this shows: for one long session, the small dense model is the expensive one. Qwen3-8B needs 18 GiB of cache per 128k session; Kimi-Linear needs about 1 GiB, cache and state together. Tier 1 serves Qwen3-8B with BF16 weights and Kimi-Linear with FP8 weights (about 49 GB at 1 byte per parameter). With an FP8 cache for both, the calculator predicts 6 sessions for Qwen3-8B and 53 for Kimi-Linear. Tier 1 can test the first against vLLM but not the second: vLLM 0.36.0 can't run Kimi-Linear with an FP8 cache on an H100 (step 4), so Tier 1 compares the two models with a BF16 cache, and step 5 makes its own predictions for every server it checks.

#### Step 3 · Build the variants

Status: ran on 25 December 2026 on an M1 Pro, on the CPU and again on MPS. Run: `./run.sh step3` (add `--device mps` for the Apple GPU)

Check: Each variant's output matches your MHA reference when its weights are set to be equivalent, and the printed cache sizes shrink in the order MHA, GQA, MLA. Sliding window stops growing at the window length.

What it does: `solution/attention.py` builds four attention layers with a KV cache: MHA, GQA, MLA with weight absorption and decoupled RoPE, and sliding-window MHA. Every module can also express itself as plain MHA weights (`mha_weights()`): GQA copies each shared key/value head to the query heads in its group, and MLA multiplies its up- and down-projections together. `mha_reference()` is the simplest possible attention with no cache, and the tests check it against PyTorch's own `scaled_dot_product_attention`.

The shapes are scaled down from real models with the same ratios: d_model 1,024 with 16 heads of 64, 4 KV heads for GQA (four query heads per KV head, like Qwen3-8B's 32 and 8), an MLA latent of 256 with a rotary key of 32 (four times and half the head size, like DeepSeek-V3's 512 and 64 with heads of 128), and a window of 256.

Part 1 runs each variant on 512 tokens twice: once over the whole sequence, and once fed through the cache (chunks of 32 tokens, then the last 32 tokens one at a time). It compares both runs with the reference, and the cached run with the whole run. On the CPU this runs in float64, so any difference is rounding; MPS has no float64, so there it runs in float32. Largest differences (`results/step3_variants_cpu.json`, `results/step3_variants_mps.json`):

| Variant | CPU: whole vs reference | CPU: cached vs reference | CPU: cached vs whole | MPS: whole vs reference | MPS: cached vs reference | MPS: cached vs whole |
|---|---|---|---|---|---|---|
| MHA | 2.6e-15 | 2.6e-15 | 1.2e-16 | 1.1e-6 | 1.1e-6 | 8.8e-8 |
| GQA | 2.8e-15 | 2.8e-15 | 9.4e-17 | 1.4e-6 | 1.4e-6 | 9.3e-8 |
| MLA, absorbed | 5.6e-15 | 5.6e-15 | 0 | 3.0e-6 | 3.0e-6 | 2.1e-7 |
| MLA, keys and values rebuilt from the latent | 2.8e-15 | 2.8e-15 | 1.3e-16 | 1.7e-6 | 1.7e-6 | 8.9e-8 |
| Sliding window (reference with the same window) | 2.7e-15 | 2.7e-15 | 1.5e-16 | 1.5e-6 | 1.5e-6 | 1.1e-7 |

The pass threshold is 1e-9 on the CPU and 1e-4 on MPS.

Part 2 feeds 256, 1,024 and 4,096 tokens through one layer and measures the cache, in float32, batch 1:

| Variant | What it caches | Numbers per token | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|---|---|
| MHA | k and v, 16 heads × 64 | 2,048 | 2.00 MiB | 8.00 MiB | 32.00 MiB |
| GQA | k and v, 4 heads × 64 | 512 | 0.50 MiB | 2.00 MiB | 8.00 MiB |
| MLA | latent (256) and rotary key (32) | 288 | 0.28 MiB | 1.12 MiB | 4.50 MiB |
| Sliding window | k and v, 16 heads × 64, last 256 tokens | 2,048 until 256 tokens | 2.00 MiB | 2.00 MiB | 2.00 MiB |

All four checks passed on both devices: every variant matches the reference, every cache holds exactly the numbers the step 1 formulas predict, the sizes shrink in the order MHA, GQA, MLA, and the sliding-window cache stops at 256 tokens.

What it leaves out: one layer with random weights, not a trained model; no timing; no fused kernels. It skips DeepSeek's query compression (`q_lora_rank`), which saves memory in training but doesn't change the cache, and YaRN's attention scaling.

### Tier 1 · One rented H100

Both models are served with vLLM 0.36.0 on one H100, with the same settings apart from the model, the context limit and the cache dtype: 90% of the GPU's memory (`--gpu-memory-utilization 0.90`), prefix caching off and seed 0. Both run with a BF16 KV cache, and Qwen3-8B also with an FP8 cache; Kimi-Linear can't use FP8 here (step 4 says why). `solution/serve.py` has the command line and the reasons for each flag.

- **Qwen3-8B**, the dense model with standard attention in all 36 layers, in BF16, at the commit Tier 0 read. Its native context is 32,768 tokens; I turn on YaRN with factor 4, as its model card says to for 131,072, and keep it on at every length so the model is the same in every run. vLLM 0.36.0 also needs `max_position_embeddings` raised to 131,072 in the same override, or it refuses `--max-model-len 131072` (see NOTES.md).
- **Kimi-Linear-48B-A3B**, the hybrid, in FP8. Moonshot publishes it in BF16 only (98 GB), which doesn't fit on one 80 GB GPU. I use the FP8 copy that Red Hat's Neural Magic team made with llm-compressor, `nm-testing/Kimi-Linear-48B-A3B-Instruct-FP8-DYNAMIC` (49.97 GB on disk), with the tokenizer from Moonshot's repo, because the copy's own tokenizer code doesn't import under transformers 5. The tokenizer is custom Python, so vLLM runs with `--trust-remote-code` for this model.

Prefix caching is off because with it on, vLLM 0.36.0 keeps two or more copies of a hybrid's recurrent state per request, while the calculator counts one; the test prompts share no prefix, so it would not speed anything up here.

#### Step 4 · Serve two architectures

Status: ran on 31 December 2026 on one H100 80GB HBM3 (Google Cloud a3-highgpu-1g, spot), vLLM 0.36.0, torch 2.14.0. Run: `./run.sh step4` (or `--model qwen3-8b`, `--context 8192`, `--kv-cache-dtype auto` for one model, one length or a BF16 cache)

Check: Confirm the hybrid model is on vLLM's supported-models list for your version before you rent the GPU, and use the same context lengths for both models.

Before renting, I read vLLM 0.36.0's model registry: it lists both `Qwen3ForCausalLM` and `KimiLinearForCausalLM` (`vllm/model_executor/models/registry.py`, NOTES.md). Step 4 asks the installed copy again and records the answer in `results/step4/supported_architectures.json`. Both models run at the same three lengths, 8,192, 32,768 and 131,072 tokens, and the step's summary checks that.

Kimi-Linear runs with a BF16 KV cache only. The dry run started it with an FP8 cache, and vLLM 0.36.0 stopped at its first prefill with "Kimi-K3 fp8 KV cache requires an fp8 prefill query; enable `--attention-config '{"use_prefill_query_quantization": true}'`" (`_forward_prefill_fused` in `vllm/models/kimi_k3/nvidia/mla.py`). That flag would not help on an H100: vLLM quantizes the prefill query only when `backend_supports_prefill_query_quantization()` (`vllm/model_executor/layers/attention/mla_attention.py`) says yes, and it says yes only on compute capability 10 (Blackwell) with a FlashInfer, TRT-LLM ragged or TokenSpeed prefill kernel. An H100 is compute capability 9, and the dry run used the FlashAttention prefill kernel. So Kimi-Linear's plain FP8 cache can't run on this GPU with this vLLM, and I left the flag out rather than pass one that changes nothing. Qwen3-8B runs with both caches: FP8, the cache of step 2's headline prediction, and BF16, so the two models can be compared with the same cache.

What it does: for each model, cache dtype and length L, it starts vLLM with `--max-model-len L`. Then:

1. It records what vLLM's startup log says: the memory the weights took, the memory left for the KV cache, the cache size in tokens and the maximum concurrency for requests of exactly L tokens.
2. It sends one request alone, with a prompt that fills the context up to the last 256 tokens, and times each streamed token: decode tokens per second for one request at that context.
3. It fills the cache: floor(maximum concurrency) requests at once (at most 512), each ending at L - 1 tokens after writing 2,048. A second thread reads vLLM's metrics twice a second. If the startup number is right, every request runs at the same moment and none is preempted (pushed out to make room); the step checks that. Decode speed with the cache full is measured in the window where every request is decoding and none is still in prefill. If the batch's prefill takes longer than one request's 2,048 tokens of decode, that window doesn't exist, the step reports no number for it, and the output rate over the whole run (prefill included) is the only throughput figure.

Prompts are random token ids, so their lengths are exact and no tokenizer is needed. Each (model, L, cache) goes to `results/step4/<model>-<L>-<fp8 or bf16>.json` as soon as it is measured; Qwen3-8B has six files and Kimi-Linear three. The table is in `results/step4_serving.json` and the chart in `results/step4_serving.png`.

Result (`results/step4_serving.json`, one file per server in `results/step4/`). Decode speeds are tokens per second; "one request" is a single request at a context of L tokens, "cache full" the pure-decode rate of all the requests in the load test together:

| Model | KV cache | L | Maximum concurrency (vLLM) | Requests in the load test | Ran at once, preempted | Decode, one request | Decode, cache full | Time to first token, one request |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | BF16 | 8,192 | 46.62 | 46 | 46, 0 | 138.2 | 1,983 | 0.21 s |
| Qwen3-8B | BF16 | 32,768 | 11.66 | 11 | 11, 0 | 117.4 | 449 | 1.23 s |
| Qwen3-8B | BF16 | 131,072 | 2.91 | 2 | 2, 0 | 74.7 | 103 | 11.13 s |
| Qwen3-8B | FP8 | 8,192 | 93.75 | 93 | 93, 0 | 142.5 | 3,940 | 0.21 s |
| Qwen3-8B | FP8 | 32,768 | 23.44 | 23 | 23, 0 | 130.0 | 929 | 1.12 s |
| Qwen3-8B | FP8 | 131,072 | 5.86 | 5 | 5, 0 | 99.5 | 216 | 9.20 s |
| Kimi-Linear | BF16 | 8,192 | 158.38 | 158 | 158, 0 | 234.6 | 7,684 | 0.13 s |
| Kimi-Linear | BF16 | 32,768 | 60.33 | 60 | 60, 0 | 227.0 | 3,593 | 0.60 s |
| Kimi-Linear | BF16 | 131,072 | 17.60 | 17 | 17, 0 | 202.9 | 1,071 | 3.75 s |

![Decode speed and maximum concurrency against context length](results/step4_serving.png)

All three checks passed: vLLM's registry lists `KimiLinearForCausalLM`, both models ran at the same three lengths with a BF16 cache, and in every load test all floor(maximum concurrency) requests ran at the same moment with no preemption, so vLLM's startup number held. Every load test had a pure-decode window (28 to 49 seconds long). vLLM ran Qwen3-8B's attention with FlashAttention (`FLASH_ATTN`, `FLASH_ATTN [kv_cache=fp8]` with the FP8 cache) and Kimi-Linear's with `FLASH_ATTN_MLA` for the 7 MLA layers and `GDN_ATTN` for the 20 KDA layers, as each server's log reports.

What this shows: with the same BF16 cache, the hybrid holds 3.4 times as many 8k sessions as the dense model and 6.0 times as many 128k sessions. Its decode speed for one request barely falls with length (235 to 203 tokens per second from 8k to 128k), while Qwen3-8B's nearly halves (138 to 75). My reading of why, not measured separately: every decode step of Qwen3-8B reads 144 KiB of cache per token of context, and Kimi-Linear's reads only its 7 MLA layers' latents plus a fixed state. With the cache full, the two effects multiply: the hybrid decodes 3.9 times as fast at 8k and 10.4 times as fast at 128k. An FP8 cache doubles Qwen3-8B's concurrency at every length (46.62 to 93.75 at 8k) and about doubles its full-cache decode, and helps its single-request decode most at 128k (75 to 100). The FP8 weights probably also help Kimi-Linear here (not measured; the comparison is uneven, see below), so these ratios are for these two checkpoints as served, not for the two attention designs alone.

What it leaves out: "cache full" is not equally full everywhere, because the load test sends floor(maximum concurrency) requests. With a BF16 cache, Qwen3-8B at 128k ran 2 requests where vLLM had room for 2.91 (69% of the cache), Kimi-Linear 17 of 17.60 (97%); at 32k the fills are 94% and 99%, at 8k 99% and 100% (`results/step4_serving.json`, `load_requests` against `max_concurrency`). So the 128k cache-full ratio of 10.4 is larger than a like-for-like one would be. Per request, in that load test Kimi-Linear decoded 63.0 tokens per second (1,071 over 17) and Qwen3-8B 51.7 (103 over 2). Also one load pattern (everything sent at once, fixed output length), no time-to-first-token targets, and greedy decoding of meaningless text, which is fine for speed but says nothing about quality. Qwen3-8B's FP8 KV cache has no calibrated scales, so vLLM uses a scale of 1.0 (`docs/features/quantization/quantized_kvcache.md` at v0.36.0); step 4 measures speed and capacity, not accuracy, and step 6 measures recall with a BF16 cache. Kimi-Linear's FP8 cache, the setting the brief's FP8 prediction is about, is not measured at all. The FP8 weights also make the comparison uneven: Kimi-Linear's linear layers read half the bytes per parameter that Qwen3-8B's do.

#### Step 5 · Check the calculator

Status: ran on 31 December 2026, on the rented machine, from the servers of steps 4 and 6. The check failed for Kimi-Linear. Run: `./run.sh step5`

Check: vLLM logs the KV cache size and maximum concurrency at startup. Compare with your calculator at the same `--gpu-memory-utilization` and cache dtype.

What it does: for every server of steps 4 and 6, it compares vLLM's maximum concurrency with the calculator of steps 1 and 2, at the same memory share (0.90) and cache dtype. vLLM's budget is 0.90 times the GPU's total memory as CUDA reports it, which each server records before it starts. The predictions:

1. The calculator as step 2 built it: the budget minus the weights at step 2's estimate (parameters times 2 bytes for Qwen3-8B, times 1 for Kimi-Linear in FP8), divided by what one session of L tokens keeps. The lab's check is about this one: it should land within 10% of vLLM's number.
2. The same with the weights' memory vLLM reports, to show how much of any gap comes from the weight estimate.
3. The memory vLLM finally gave the KV cache, after warmup ("Extended KV cache to N blocks (X GiB)"), divided by what one session keeps. This leaves out everything but the per-session formula.
4. For Kimi-Linear, the same with each session laid out the way vLLM lays it out. vLLM gives the attention cache and the recurrent state one page size: it sets the attention block to the number of tokens whose cache fills one layer's recurrent state (thousands of tokens), pads the state's page to match, and puts layers in groups of 7, so the 20 KDA layers take 3 groups with one empty slot. A session holds whole attention blocks plus one block per KDA group. `vllm_layout_session_bytes` in `solution/step5.py` does this arithmetic from the block size in the log.

Each row also splits vLLM's budget into the weights, the KV cache and the rest (activations kept free for serving, CUDA graphs, memory outside PyTorch), and gives the bytes vLLM spends per session next to the calculator's.

Result (`results/step5_calculator_check.json`). Errors are the prediction divided by vLLM's maximum concurrency, minus 1. Step 6's two servers repeat step 4's 128k BF16 servers and gave the same numbers, so they are left out of the table:

| Server | vLLM | Calculator (1) | Error (1) | Error (2), vLLM's weights | Error (3), formula only | Error (4), vLLM's layout |
|---|---|---|---|---|---|---|
| Qwen3-8B, BF16, 8k | 46.62 | 49.78 | +6.8% | +6.7% | +0.0% | |
| Qwen3-8B, BF16, 32k | 11.66 | 12.45 | +6.7% | +6.6% | -0.0% | |
| Qwen3-8B, BF16, 128k | 2.91 | 3.11 | +6.9% | +6.8% | +0.1% | |
| Qwen3-8B, FP8, 8k | 93.75 | 99.56 | +6.2% | +6.1% | -0.0% | |
| Qwen3-8B, FP8, 32k | 23.44 | 24.89 | +6.2% | +6.1% | -0.0% | |
| Qwen3-8B, FP8, 128k | 5.86 | 6.22 | +6.2% | +6.1% | -0.0% | |
| Kimi-Linear, BF16, 8k | 158.38 | 250.22 | +58.0% | +52.3% | +13.2% | +0.1% |
| Kimi-Linear, BF16, 32k | 60.33 | 89.04 | +47.6% | +42.3% | +5.8% | +0.1% |
| Kimi-Linear, BF16, 128k | 17.60 | 24.89 | +41.4% | +36.4% | +1.3% | +0.0% |

Where vLLM's budget of 71.26 GiB (0.90 of the 79.18 GiB CUDA reports) went, in GiB, the same at every length for a given model and cache:

| Model, cache | Weights, step 2's estimate | Weights, vLLM | KV cache, vLLM's final | The rest | of which transient activations | of which CUDA graphs |
|---|---|---|---|---|---|---|
| Qwen3-8B, BF16 | 15.26 | 15.31 | 52.45 | 3.50 | 2.10 | 0.70 |
| Qwen3-8B, FP8 | 15.26 | 15.31 | 52.73 | 3.22 | 2.10 | 0.44 |
| Kimi-Linear, BF16 | 45.75 | 46.66 | 18.28 | 6.32 | 3.11 | 1.79 |

![The calculator's prediction against vLLM's maximum concurrency](results/step5_calculator_vs_vllm.png)

The check failed: 7 of the 11 servers are within 10% (all of Qwen3-8B's, including step 6's), and none of Kimi-Linear's 4.

What this shows: the per-session formula of step 1 is right. With the memory vLLM finally gave the KV cache, it matches vLLM to within 0.1% for Qwen3-8B at every length and dtype, and once vLLM's block layout is added, to within 0.1% for Kimi-Linear too. What the calculator gets wrong is the memory budget. It assumes everything but the weights goes to the cache, but vLLM keeps 3.2 to 3.5 GiB for Qwen3-8B and 6.3 GiB for Kimi-Linear for activations, CUDA graphs and memory outside PyTorch, and Kimi-Linear's weights load 0.91 GiB above step 2's estimate. Most of that is already in the files: the FP8 copy's safetensors are 49.96 GB against step 2's 49.12 GB of one byte per parameter, because it leaves the embeddings, `lm_head`, the router, the norms and the convolutions unquantized and stores a scale per channel. For Qwen3-8B that is 6% of a 56 GiB pool; for Kimi-Linear it is 7.2 GiB of a 25.5 GiB pool, because its weights fill most of the GPU. On top of that, at short contexts the hybrid layout costs Kimi-Linear about 13% more per session at 8k and about 6% at 32k (whole attention blocks of 1,920 tokens, and 20 KDA layers in 21 slots), which shrinks to 1.3% at 128k. The table's 13.2% and 5.8% come from vLLM's KV memory as its log rounds it (18.28 GiB); the exact layout arithmetic of `vllm_layout_session_bytes` gives 13.1% and 5.7%. So the lesson of the check is that a calculator for a big model on a nearly full GPU needs the server's runtime memory, not only the cache formula. I didn't change the calculator to pass the check.

It also prints step 2's prediction for 128k sessions on 80 GB (6 for Qwen3-8B, 53 for Kimi-Linear) next to vLLM's numbers. Results go to `results/step5_calculator_check.json` and `results/step5_calculator_vs_vllm.png`.

What it leaves out: prediction 1, the one the check is about, still knows nothing about activations, CUDA graphs or vLLM's block sizes; this step measures how much that matters and doesn't change the calculator. The layout arithmetic of prediction 4 follows vLLM 0.36.0's rules for this model and was checked against three servers of one model. Kimi-Linear with an FP8 cache, the case of step 2's 53-session prediction, couldn't be served, so it isn't checked.

#### Step 6 · Measure effective context

Status: ran on 31 December 2026 on the same H100. Run: `./run.sh step6` (or `--model kimi-linear` for one model, `--ruler-items N` to use fewer items)

Check: Score the short-context baseline first, on the same items, so the 85% threshold has something to stand on.

What it does: it starts each model once with `--max-model-len 131072` and a BF16 KV cache (an FP8 cache with no calibrated scales could blur the recall comparison), and scores two benchmarks, rebuilt in `solution/longctx.py`:

- A RULER subset: four of its synthetic tasks, 20 items each. `niah_single_1` hides one 7-digit number in a repeated noise paragraph, `niah_multikey_2` hides it among thousands of similar sentences with other keys, `niah_multivalue` hides four values for one key, and `vt` spreads a chain of five variable assignments through the noise. The prompts and needles are RULER's. RULER's answer prefix ("The special magic number for <key> mentioned in the provided text is") opens the assistant's turn, and vLLM continues it (`continue_final_message`), so the model answers at once; without it, in the dry run, Qwen3-8B spent its 128 tokens on `vt` explaining its method and never listed the names. The other changes are listed in `longctx.py` (noise instead of essays for multivalue, my own key words, no few-shot example for `vt`). Scoring is RULER's: the share of expected values found in the answer.
- NoLiMa: all 58 of its needle and question pairs, where the question shares almost no words with the needle. Each item gets one of NoLiMa's five long books, one of its 26 depths and a character, from a fixed seed. An answer counts if it contains the character's name, as in NoLiMa. Its data is downloaded at run time under the Adobe Research License (noncommercial research and teaching), and the result files keep test ids, scores and the models' short answers, not the needles or the books.

Each benchmark is scored at a short baseline first, 4,096 tokens for RULER (its shortest standard length) and 1,024 for NoLiMa (one of its own base lengths), and then at 8k, 32k and 128k, on the same items: an item's needles, depths and question are fixed, and only the filler around them grows. Lengths are counted with each server's own tokenizer and chat template, and a prompt plus the tokens the model may write fits in the length. Decoding is greedy, and Qwen3's thinking is off. The effective context is the longest tested length at which accuracy stays at or above 85% of the baseline. The step checks that each baseline was scored first, on the same items as the longer runs, and that no request failed.

Each (model, benchmark, length) goes to `results/step6/<model>/<benchmark>-<length>.json` with every item's answer and score; the table is in `results/step6_effective_context.json` and the chart in `results/step6_accuracy.png`.

Result (`results/step6_effective_context.json`, every item's answer in `results/step6/`). Accuracy in percent; the first column is each benchmark's baseline (4k for RULER, 1k for NoLiMa):

| Model | Benchmark | Baseline | 8k | 32k | 128k | 85% of the baseline | Effective context |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | RULER subset | 99.7 | 94.4 | 98.1 | 93.4 | 84.7 | at least 131,072 |
| Kimi-Linear | RULER subset | 99.0 | 97.8 | 88.2 | 70.1 | 84.1 | 32,768 |
| Qwen3-8B | NoLiMa | 46.6 | 13.8 | 0.0 | 0.0 | 39.6 | below 8,192 |
| Kimi-Linear | NoLiMa | 72.4 | 50.0 | 17.2 | 6.9 | 61.6 | below 8,192 |

![Accuracy against context length, with each model's 85% line](results/step6_accuracy.png)

The check passed for all four model and benchmark pairs: each baseline was scored first, on the same items as the longer runs, and no request failed. Every prompt fit its length (the server's prompt count matched the fitted count for every item).

By task, Kimi-Linear's RULER drop is in two tasks: at 128k it still finds the single needle and the needle among other keys every time, but finds 57.5% of the four values in `niah_multivalue` and 23% of the five names in `vt` (from 100% and 96% at 4k). Qwen3-8B's losses are mostly in `niah_multikey_2` (85, 95 and 75% at 8k, 32k and 128k, with 20 items each, so the bump at 32k is within noise). On NoLiMa, Qwen3-8B's most common wrong answer at 1k and 8k is that no character has been to the place; at 32k and 128k its most common answers are "Checker" and "Rebecca", and Kimi-Linear's "Lexy" and "Rebecca": names of characters in the haystack books, not NoLiMa's needle characters. Each of the three appears between 113 and 333 times in each of the five books, and none of NoLiMa's ten needle characters appears in any book (`results/nolima_book_names.json`, counted on my Mac with `uv run python -m solution.nolima_names`).

What this shows: on the needle tasks RULER is built on, the dense model keeps its recall to 128k and the hybrid starts losing it after 8k, where it has to track several facts at once. NoLiMa is harder for both: neither holds 85% of its short-context score even at 8k. But the hybrid's NoLiMa scores are higher than the dense model's at every length, including its 1k baseline (72.4 against 46.6), so on this benchmark the effective-context rule says less about which model is better than the raw scores do. Qwen3-8B runs with YaRN at every length, which its model card warns can hurt short texts; I didn't test it without YaRN, so I can't say how much of its low NoLiMa baseline comes from that.

What it leaves out: 80 RULER items and 58 NoLiMa items per length, so a difference of a few points is within noise; four of RULER's 13 tasks; no LongBench Pro (the brief offers NoLiMa or LongBench Pro, and I chose NoLiMa); and lengths between the four tested ones, so the effective context is only known to lie between two of them.

#### Step 7 · Write up

Status: ran on 31 December 2026, from the results of steps 4 to 6. Run: `./run.sh step7`

What it does: at each length it sets Kimi-Linear against Qwen3-8B: the ratio of maximum concurrency and of both decode speeds (step 4, both with a BF16 cache), the accuracy difference on each benchmark and each model's effective context (step 6), and whether the calculator held (step 5). It lists the lengths where the hybrid is ahead on throughput and behind on recall, and writes `results/step7_tradeoff.json` and `results/step7_tradeoff.png`.

Result (`results/step7_tradeoff.json`), Kimi-Linear against Qwen3-8B, both with a BF16 cache:

| L | Maximum concurrency | Decode, one request | Decode, cache full | RULER, points | NoLiMa, points |
|---|---|---|---|---|---|
| 8,192 | 3.40 x | 1.70 x | 3.88 x | +3.4 | +36.2 |
| 32,768 | 5.17 x | 1.93 x | 8.00 x | -9.9 | +17.2 |
| 131,072 | 6.05 x | 2.71 x | 10.36 x | -23.3 | +6.9 |

At the baselines the differences are -0.7 points on RULER (4k) and +25.9 on NoLiMa (1k); step 7 lists RULER at 4k among the lengths where the hybrid is behind, but that is about half an item in 80: Kimi-Linear missed one of the five names in four `vt` items (each scored 0.8, 0.8 of an item lost in all), and Qwen3-8B one of the four values in one `niah_multivalue` item (0.75, 0.25 lost).

![Kimi-Linear against Qwen3-8B: throughput ratios and accuracy differences](results/step7_tradeoff.png)

Where the hybrid wins and where it loses: it wins on throughput everywhere I measured, and by more the longer the context: at 128k it holds 6 times as many sessions as the dense model and decodes 10 times as many tokens per second with the cache full (less like for like than it looks: Qwen3-8B's 128k load test filled 69% of its cache and Kimi-Linear's 97%, see step 4). It loses on recall where a long context holds several things to track: on the RULER subset it falls from about even at 8k to 10 points behind at 32k and 23 points behind at 128k, all of it in the multi-value and variable-tracking tasks, while the dense model stays above 93%. On NoLiMa, where the answer needs a step of inference rather than a matching phrase, the hybrid scores higher at every length, but both models fall to a few percent by 32k to 128k, so neither has a long effective context there. Kimi-Linear is also the bigger model (48B parameters, 3B active, against 8B dense) and runs FP8 weights, so these results compare two checkpoints as served, not attention designs at equal size; Tier 2's stretch task is the equal-compute comparison.

### Tier 2 · Stretch on one GPU

#### Tier 2 stretch · Full attention against a Gated DeltaNet hybrid, trained from scratch

Status: ran on 2 January 2027 on three A100 40GB spot machines (Google Cloud a2-highgpu-1g), one model each, after timed runs on an A100 and an L4, from commit 61aec53 (the timed runs from f21c355). It took 26.68 machine-hours and cost $57.82 (`results/gpu_runs.json`), of which 9.03 hours ($19.91) were the three machines sitting idle after they had finished, while my gcloud login had expired and I could not fetch the results or delete them. Each model trained on 2.0 B tokens, fewer than the brief's 2 to 3 B (see below). Run: `./run.sh tier2` (all of it), or one part with `--phase` (`time`, `data`, `train`, `eval` or `report`) and `--arm` (`full`, `hybrid` or `gated`).

Check: you can show the recall gap between full attention and the hybrid at equal compute, with numbers.

What it does: it trains three language models of about 150 M parameters from scratch on the same FineWeb-Edu tokens, in the same order, with the same optimiser and schedule, and then tests what each one can recall.

| Model (`--arm`) | Layers | Parameters | Training FLOPs per token (estimate) |
|---|---|---|---|
| `full` | 16 attention layers | 151.9 M | 1.06 G |
| `hybrid` | 12 Gated DeltaNet and 4 attention layers, in groups of three and one (3:1) | 159.2 M | 0.99 G |
| `gated` | 16 attention layers with the gated-attention output gate | 161.3 M | 1.12 G |

All three are Llama-style: width 768, 16 layers, RMSNorm before each sublayer, a SwiGLU MLP of 2,048, rotary position embeddings in every attention layer (12 heads of 64), GPT-2's tokenizer (vocabulary padded to 50,304) and the token embedding reused as the output layer (`solution/lm.py`, settings in `solution/tier2.py`). They differ only in the token mixer:

- The hybrid's Gated DeltaNet layer is flash-linear-attention's `fla.layers.GatedDeltaNet` (0.6.2), with 6 heads whose keys and values have 128 dimensions each (`expand_v=1`), so its query, key, value and output projections have the same shapes as an attention layer's. It adds flash-linear-attention's output gate and short convolutions. Each head keeps a 128 x 128 state instead of a cache that grows with the text. Every fourth layer stays full attention, as in Qwen3-Next.
- The gated arm multiplies each attention head's output, element by element, by a sigmoid of a projection of the layer's input, before the output projection: the "G1" gate of Qiu et al. (2025), which Qwen3-Next also uses in its attention layers.

So "equal compute" here means the same tokens, the same number of steps and nearly the same size. The hybrid has 4.8% more parameters than `full` (it adds a 768 x 768 output gate in each of its 12 Gated DeltaNet layers), and the gated arm 6.2% more (a 768 x 768 gate in each of its 16 attention layers). The table's FLOPs estimate gives the hybrid 7% fewer per token, because its Gated DeltaNet layers skip attention's score computation over 2,048 positions, but `flops_per_token` in `solution/lm.py` leaves out the Gated DeltaNet recurrence itself, which a rough hand count puts at about 4% of the hybrid's total; so the real saving is smaller, perhaps 3%. In measured time the hybrid was the slowest of the three: 9% fewer tokens per second than `full` in the timed run (109,621 against 120,172) and 10% longer to train (5.38 against 4.88 hours, below).

`solution/lm.py` also has the same Gated DeltaNet layer in plain PyTorch (`GatedDeltaNetRef`, with the recurrence written one token at a time in `gated_delta_rule`) and the same parameter names as flash-linear-attention's. The CPU tests and the small run use it. The timed run loads the same weights into both and compares them on random input on the GPU: the largest difference in the output was 0.00043 against a mean output size of 0.069 (0.6%) on both GPUs, with the same parameter names on both sides (`gdn_reference_check` in the timing files). flash-linear-attention's kernels work in chunks of 64 tokens and in a different order of operations, so the two are not bit-identical.

Training (`solution/train.py`): AdamW with betas 0.9 and 0.95, weight decay 0.1 on the matrices, peak learning rate 1e-3 with 5% linear warm-up and cosine decay to a tenth, gradient clipping at 1.0, batches of 256 sequences of 2,048 tokens (524,288 tokens a step), bfloat16 autocast and torch.compile, which is kept out of flash-linear-attention's layer (with it, compiling the hybrid took more than ten minutes on the first timed run, and its kernels are fused already). I did not tune the learning rate for each arm; all three use the same one. The data is FineWeb-Edu's 10B-token sample at a pinned commit, tokenized with GPT-2's tokenizer, documents separated by `<|endoftext|>` (`solution/fineweb.py`). Every arm reads the first 2,000,610,816 tokens of the stream, cut into sequences of 2,049 and shuffled with seed 0, so each arm sees the same 976,384 sequences in the same order. The last file of the sample is held out for the evaluations.

Then each model is evaluated as it is after pretraining, with nothing fine-tuned (`solution/recall.py`):

1. Validation loss on 4,194,304 held-out tokens at the training length, 2,048.
2. Loss by position in 200 held-out documents of at least 8,192 tokens, cut to 8,192: four times the training length, to see what happens past it.
3. Multi-query associative recall (MQAR, from Zoology): a list of random word pairs, then every first word again in a random order, each followed by its partner. The score is how often the model's most likely next token after a repeated key is its value. The words are single GPT-2 tokens (" house", " river"); keys and values come from two disjoint halves of 19,383 such words (9,691 keys, 9,692 values). 100 sequences for each of 16, 64, 256, 512 and 1,024 pairs (65 to 4,097 tokens; the last is past the training length).
4. Pass-key retrieval: a five-digit number hidden in repeated filler text ("The grass is green. The sky is blue. ..."), asked for at the end, the prompt of Mohtashami and Jaggi (2023). 20 keys at each of 5 depths, at 1,024 to 16,384 tokens. A key counts only if every one of its tokens is the model's most likely next token, which is what greedy decoding would write.

The check of the step is that the comparison is fair and complete: all three arms trained on the same number of tokens, in the same order, from byte-identical token files (the SHA-256 of the tokens each arm read is in its result file), and were evaluated the same way. `./run.sh tier2 --phase report` checks those and writes the comparison.

How I chose the size. The brief asks for 2 to 3 B tokens on one H100. This lab's budget was $60 of GPU time on an A100 or an L4 (no H100). So I first timed each model for 8 optimiser steps on both (`--phase time`, random tokens):

| GPU (spot price per hour) | Micro-batch | `full`, tokens/s | `hybrid`, tokens/s | `gated`, tokens/s | `full`, million tokens per dollar |
|---|---|---|---|---|---|
| A100 40GB ($2.20) | 16 | 120,172 | 109,621 | 113,767 | 196 |
| L4 ($0.51) | 8 (16 ran out of memory) | 26,783 | 22,114 | 25,406 | 189 |

(`results/tier2/time_a100-sxm4-40gb-39gib.json` and `results/tier2/time_l4-22gib.json`; the last column is my arithmetic from the first and the price.)

Both GPUs cost about the same per token, and the A100 is four to five times faster, so I used A100s. Training all three models on 2 B tokens each was estimated at 14.6 A100-hours, about $32 at the spot price; 3 B tokens, 21.9 hours or about $48, which would have left too little for the data, the evaluations and restarts after a spot machine is taken back. So each model trained on 2.0 B tokens (3,814 steps), the low end of the brief's range. To finish sooner, I trained the three models at once on three A100 40GB spot machines, one model each; each machine downloaded and tokenized the data itself.

How to run it on Google Cloud (`gpu/README.md` has the general steps):

```bash
TERMINATION_ACTION=STOP MAX_RUN=9h gpu/gcp.sh create lab02t2b a2-highgpu-1g us-central1-a
gpu/gcp.sh setup lab02t2b
gpu/gcp.sh run lab02t2b 02-attention tier2 --arm full     # data, training, evaluation (5.3 to 5.9 h)
gpu/gcp.sh log lab02t2b 02-attention
# the same on two more machines with --arm hybrid and --arm gated, or all three in turn on one
gpu/gcp.sh fetch lab02t2b 02-attention
gpu/gcp.sh delete lab02t2b
./run.sh tier2 --phase report                              # on a laptop, from the fetched files
```

The first `uv run --project tier2` installs torch 2.16.0 with its CUDA libraries and flash-linear-attention 0.6.2 (several GB). The data step downloads three of the sample's files (6.5 GB) and tokenizes them in about 21 minutes on the machine's 12 vCPUs; it writes `data/tier2/` (about 4 GB). Checkpoints go to `checkpoints/tier2/` every 2.5% of the steps; if Google takes the machine back, `gpu/gcp.sh start` and the same `run` command carry on from the last one. Neither folder is committed.

On a laptop, `FLAB_SMALL=1 ./run.sh tier2` runs the same code on toy models (3.4 M parameters, 128-token context, 30 steps on two row groups of FineWeb-Edu read over HTTP) with the plain-PyTorch Gated DeltaNet, in under a minute on my Mac. Its numbers mean nothing; it shows the code runs from start to end. It writes to `outputs/solution-small/`.

Result (`results/tier2_comparison.json`, from `results/tier2/train_*.json` and `results/tier2/eval_*.json`; the logs of the three runs are in `results/tier2/logs/`):

| Model | Validation loss at 2,048 (perplexity) | Long documents, loss at positions up to 2,048 | beyond 2,048 (to 8,192) | MQAR accuracy, 16 / 64 / 256 / 512 / 1,024 pairs (%) | Pass key, 1k / 2k / 4k / 8k / 16k tokens (%) |
|---|---|---|---|---|---|
| Full attention | 3.135 (23.0) | 3.14 | 5.45 | 44.9 / 29.4 / 4.6 / 0.6 / 0.0 | 65 / 47 / 0 / 0 / 0 |
| Gated DeltaNet hybrid (3:1) | 3.049 (21.1) | 3.05 | 3.20 | 44.6 / 43.2 / 26.0 / 10.2 / 1.3 | 40 / 34 / 20 / 4 / 0 |
| Full attention + output gate | 3.114 (22.5) | 3.12 | 5.41 | 53.0 / 33.9 / 12.7 / 3.8 / 0.2 | 74 / 51 / 0 / 0 / 0 |

The recall gap, hybrid minus full attention, in points: MQAR -0.3, +13.8, +21.4, +9.6 and +1.3 at 16 to 1,024 pairs; pass key -25 and -13 at 1,024 and 2,048 tokens, then +20, +4 and 0 at 4,096 to 16,384. The hybrid's validation loss is 0.086 nats lower.

![Validation loss, loss by position, MQAR and pass-key accuracy for the three models](results/tier2_comparison.png)

The check passed: all three models trained on the same 1,999,634,432 tokens (3,814 steps), in the same order, from token files with the same SHA-256 on the three machines, and each was evaluated the same way. Training took 4.88 hours for full attention, 5.38 for the hybrid and 5.10 for the gated model, including the validation loss every 2.5% (`seconds_total` in each train file). No machine was taken back.

What this shows. The recall gap at equal compute went both ways, and not the way I expected for MQAR:

- On MQAR the hybrid is ahead, not behind. At 16 pairs the two are even (44.6 and 44.9%), and from 64 pairs on, full attention falls faster: at 256 pairs (1,025 tokens) it recalls 4.6% of the values and the hybrid 26.0%. I expected full attention to win here, since it can look up any earlier key exactly, while each Gated DeltaNet head squeezes the pairs into a 128 x 128 state. The hybrid still has 4 attention layers, so it is not a fixed-state model, and at this size and token count none of the three models has learned to copy well over long distances: even at 16 pairs all are below 55%.
- On the pass key, inside the training length, full attention is ahead: 65% against 40% at 1,024 tokens and 47% against 34% at 2,048. That is the gap the course's brief points at. With 100 prompts per length, only the 25-point gap at 1,024 is clear (about 3.5 standard errors); the 13-point gap at 2,048 (about 1.9 standard errors) could be chance at one seed. By depth (`results/tier2/eval_*.json`), both kinds of model find the key mostly when it is near the end of the prompt; at 2,048 tokens none of the three finds a key placed at depth 0.05 or 0.25, so these models use only part of their context window for retrieval.
- Past the training length, full attention breaks down and the hybrid doesn't. The loss of both full-attention models climbs from about 3.2 at 2,048 to above 5 by about 3,100 and keeps rising to about 6 at 8,192, while the hybrid's stays between 3.07 and 3.31 past 2,048. So full attention finds no pass key at 4,096 tokens or more, and the hybrid still finds 20% at 4,096 (19 of its 20 hits at the depth nearest the end). With rotary embeddings in every attention layer, full attention meets positions it never saw in training; in the hybrid, I think the Gated DeltaNet layers, which have no position embedding, carry it on, but I didn't test that separately (for example with the hybrid's attention layers without RoPE).
- The output gate may help full attention a little inside the training length, but this run can't show it: it has 0.021 nats lower validation loss, and 8 points more MQAR at 16 pairs and 9 and 4 more points of pass key at 1k and 2k, all of which are inside the sampling error of one seed. It does nothing for lengths past training.
- The hybrid also has the lowest validation loss (3.049 against 3.135), with 4.8% more parameters, slightly fewer FLOPs per token by my estimate, and 10% more training time.

What it leaves out: one seed per model and one learning rate (1e-3, untuned for each design), so small differences (the gated model's few points, the 0.3-point MQAR tie at 16 pairs) could change with another seed. 100 pass-key prompts per length: at 50%, a 95% interval is about ±10 points for one model and about ±14 points for the difference between two. MQAR has 100 sequences per size; their queries are not independent of each other, so I count it as 100 samples too, which makes the 21-point MQAR gap at 256 pairs clear and the 14-point one at 64 pairs borderline. 2.0 B tokens is the low end of the brief's range, and about 13 tokens per parameter. The evaluations are zero-shot on pretrained models: the brief's MQAR is usually trained on directly (as in Zoology), which would measure what each design can learn rather than what pretraining on web text taught it; I did not train on MQAR. No document masking in training, so each model also learned to attend across unrelated documents, which may be why none retrieves well from far back. The FLOPs per token are an estimate that leaves out the Gated DeltaNet recurrence (about 4% of the hybrid's total by a rough hand count).

## Lab checks

The course's success criteria for the whole lab.

- [ ] Your KV calculator lands within 10% of vLLM's reported cache capacity. Met for Qwen3-8B (6.2 to 6.9% high on all seven servers), not for Kimi-Linear (41 to 58% high). Step 5 shows the per-session formula is right and the gap is the runtime memory the calculator leaves out.
- [x] You can say which model serves more 128k-token sessions per GPU before you measure it. Step 2 predicted Kimi-Linear, by far (53 sessions against 6 with an FP8 cache). Step 4 measured Kimi-Linear ahead: 17.60 sessions against 2.91 with a BF16 cache for both, and against 5.86 for Qwen3-8B with FP8. The direction was right; the counts were not (step 5), and Kimi-Linear's FP8 cache couldn't be measured on an H100.
- [x] Tier 2: you can show the recall gap between full attention and the hybrid at equal compute, with numbers. On 2.0 B tokens, not 2 to 3 B, and one seed: full attention finds 25 points more pass keys than the hybrid at 1,024 tokens (the 13 points at 2,048 are within the sampling error), while the hybrid recalls 14 to 21 points more MQAR values at 64 to 256 pairs (the 21 at 256 clearly, the 14 at 64 borderline) and, past the training length, still finds 20% of pass keys at 4,096 tokens where full attention finds none (Tier 2 section).

## Tests

`./run.sh test` runs the 111 tests in `tests/`. All are marked `cpu`: they need no network and no GPU, and finish in seconds. CI runs the same tests on Linux.

- `test_kv_calc.py`: the course's Qwen3-8B check (147,456 bytes), and the formulas for MLA, both hybrids and configs without `head_dim`. Its configs hold only the fields the calculator reads, copied from each model's `config.json` at the pinned commit.
- `test_capacity.py`: the course's step 2 check for Qwen3-8B (18 GiB, 3 sessions, 6 with FP8), and that a hybrid's fixed state is counted once per session.
- `test_attention.py`: the reference against PyTorch's `scaled_dot_product_attention`; each variant against the reference, whole, one token at a time, and in uneven chunks on a filled cache (windows of 1, 3, 5 and 8); the absorbed MLA weights give the same scores and outputs as the unabsorbed ones; cache sizes match the formulas and shrink in the order MHA, GQA, MLA; the sliding-window cache stops at the window.
- `test_tier1.py`: Tier 1 without a GPU. Both servers get the same flags apart from the model (YaRN and its length override for Qwen3-8B, Moonshot's tokenizer for Kimi-Linear); the startup log parser reads vLLM 0.36.0's lines as the dry run printed them and takes the final cache size; step 4 counts both models as measured at the same lengths only with a cache dtype both have; the load test finds the pure-decode window, or reports none when prefill outlasts decode, and counts preemptions; the client reads streamed tokens and metrics from a fake server; RULER and NoLiMa items are the same on every run, keep their needles in depth order and open the reply with RULER's answer prefix, which the client sends with `continue_final_message`; the prompt fitter stays under the target; the scores follow RULER and NoLiMa; the effective context follows the 85% rule; step 5's calculator reproduces step 2's 6 and 53 sessions on 80 GB, its error is measured at the same memory share and dtype, and its vLLM layout reproduces the dry run's Kimi-Linear session size; step 7 compares the models only at the same cache dtype; and step 6 runs end to end against a fake server that counts words as tokens, where every item must score and every prompt must fit.
- `test_tier2.py`: Tier 2 without a GPU, on tiny models with the plain-PyTorch Gated DeltaNet. The hybrid is three Gated DeltaNet layers then one attention layer; the full-size models have the parameter counts in the Tier 2 table; RoPE scores depend only on the distance; the output gate at zero halves attention's output; the delta rule recalls the value written for a key (the newer one after a key is written twice) and, with full decay, sees only the current token; every model is causal and starts near a uniform prediction; every model gets the same batches in the same order, each sequence once; the learning rate schedule; an MQAR sequence repeats every key once with its value, and a perfect copier scores 100% on it; a pass-key prompt fits its length and puts the needle at its depth; and the pass-key scorer gives 100% to a model that copies what followed the last "key is" and 0% to one that copies what followed a token's first occurrence.
- `test_results.py`: no committed result file names my home folder, user name or machine, and each records its environment; the Tier 1 claims above hold in the result files (step 4's checks, the 2x of an FP8 cache, step 5's split between formula and budget, step 6's checks and effective contexts); and so do Tier 2's (the comparison's checks, the directions of the recall gap, the loss past the training length, flash-linear-attention against the reference, the cost).
- `test_starter.py`: every starter module imports.

flash-linear-attention's kernels need an NVIDIA GPU, so no test runs them; the timed run (`--phase time`) compares them with the plain-PyTorch layer on the GPU and records the result.

With `FLAB_CODE=starter`, the tests of the functions left as TODO fail with `NotImplementedError` until you fill them in.

## Results

Tier 0 ran on 25 December 2026, on an Apple M1 Pro with 16 GB, macOS 26.7.3, Python 3.12.13, torch 2.16.0. Tier 1 ran on 31 December 2026 on one NVIDIA H100 80GB HBM3 (Google Cloud a3-highgpu-1g, Intel Xeon Platinum 8481C), Linux 7.0 (Ubuntu 24.04, glibc 2.39), Python 3.12.3, from commit c16b895; the client side ran with torch 2.16.0 (CPU), the server with vLLM 0.36.0, torch 2.14.0 and transformers 5.27.1 (recorded in each server's `packages`). Each file records the date, hardware, OS, Python version, every package version and the git commit.

- `results/step1_kv_per_token.json`: step 1 table (four models; Llama-3.1-8B skipped).
- `results/step2_capacity.json` and `results/step2_kv_vs_context.png`: step 2 table and chart.
- `results/step3_variants_cpu.json` and `results/step3_variants_mps.json`: step 3 checks and cache sizes.

- `results/step4_serving.json`, `results/step4_serving.png` and `results/step4/`: step 4's table, chart, one file per server (with its startup numbers, the single request, the load test and its metric samples) and the registry check.
- `results/step5_calculator_check.json` and `results/step5_calculator_vs_vllm.png`: step 5.
- `results/step6_effective_context.json`, `results/step6_accuracy.png` and `results/step6/`: step 6's table, chart, one file per model, benchmark and length with every item's answer and score, and each server's startup numbers.
- `results/step7_tradeoff.json` and `results/step7_tradeoff.png`: step 7.
- `results/nolima_book_names.json`: how often step 6's quoted wrong answers and NoLiMa's needle characters appear in each haystack book (counts only), from `uv run python -m solution.nolima_names` on my Mac on 31 December 2026.
- `results/gpu_runs.json`: the machines, billed hours and cost of Tier 1 and Tier 2, written by hand from the billing times.

Tier 2 ran on 2 January 2027 on NVIDIA A100-SXM4-40GB machines (Google Cloud a2-highgpu-1g, 12 vCPUs), one also timed on an NVIDIA L4 (g2-standard-8), Linux 7.0 (Ubuntu 24.04, glibc 2.39), Python 3.12.3, torch 2.16.0, Triton 3.9.0, flash-linear-attention and fla-core 0.6.2, transformers 5.27.1, from commit 61aec53 (the timed runs from f21c355).

- `results/tier2/time_a100-sxm4-40gb-39gib.json` and `results/tier2/time_l4-22gib.json`: the timed runs and the check of flash-linear-attention against the plain-PyTorch layer.
- `results/tier2/data.json`: what the data step read and wrote, from the full-attention machine (the other two wrote the same token counts and fingerprint; their files are not committed).
- `results/tier2/train_<model>.json` and `results/tier2/eval_<model>.json`: each model's settings, loss curve and evaluations, with every MQAR and pass-key row.
- `results/tier2/logs/`: the three runs' logs, with my home folder replaced by `~`.
- `results/tier2_comparison.json` and `results/tier2_comparison.png`: the comparison, written on my Mac by `./run.sh tier2 --phase report` from the files above (so its environment is my Mac's).

The step 4, step 5 and step 7 charts were redrawn on my Mac from their result files after the run, to move legends and labels that overlapped; the numbers are the run's.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 05
- vLLM: https://github.com/vllm-project/vllm (Tier 1 pins v0.36.0)
- Kimi-Linear in FP8: https://huggingface.co/nm-testing/Kimi-Linear-48B-A3B-Instruct-FP8-DYNAMIC
- NoLiMa data: https://huggingface.co/datasets/amodaresi/NoLiMa
- FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Raschka's notebooks: https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04
- Llama-3.1-8B: https://huggingface.co/meta-llama/Llama-3.1-8B
- DeepSeek-V3: https://huggingface.co/deepseek-ai/DeepSeek-V3
- Qwen3-Next-80B-A3B: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
- Kimi-Linear-48B-A3B: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct
- RULER: https://github.com/NVIDIA/RULER
- NoLiMa: https://github.com/adobe-research/NoLiMa
- flash-linear-attention: https://github.com/fla-org/flash-linear-attention (Tier 2 pins 0.6.2; the layer is [fla/layers/gated_deltanet.py at v0.6.2](https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/fla/layers/gated_deltanet.py))
- Gated DeltaNet: https://arxiv.org/abs/2412.06464
- Gated attention (the output gate): https://arxiv.org/abs/2505.06708
- Zoology (MQAR): https://arxiv.org/abs/2312.04927
- The pass-key prompt (Mohtashami and Jaggi, landmark attention): https://arxiv.org/abs/2305.16300
