# Lab 02 · Hit the KV-cache wall, then go around it

Course chapter 05, "Attention and the KV cache", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `attention`.

This lab works out how much memory the KV cache needs for real model configs, and how many long sessions that leaves room for on one GPU. It then builds MHA, GQA, MLA and sliding-window attention from scratch and compares their cache sizes. On a rented H100 it checks the predictions against vLLM and measures how much of a long context each model really uses.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac on 25 December 2026. Every check passed. The results are in `results/` and below.
- One gap in Tier 0: the Llama-3.1-8B row of steps 1 and 2 has not run. Llama is gated, and Meta hasn't yet granted my Hugging Face account access, so both steps skip it and say why. The other four models ran.
- Tier 1 (steps 4 to 7) and Tier 2 are not written yet. They need a rented H100.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | Any laptop. The CPU is enough; step 3 can also run on a Mac's GPU (MPS). | $0, 6–8 h |
| Tier 1 | One rented H100 with 80 GB. | 4–6 h, $10–25 |
| Tier 2 | One rented H100 for 12 to 20 hours. | 12–20 h, $30–80 |

The time estimates are the course's, for a reader writing the code.

## Setup

```bash
cd labs/02-attention
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, transformers 5.27.1, huggingface-hub 2.8.0, matplotlib 3.11.2. Each lab also installs `flab`, the shared helpers in `common/`. On Linux, `uv sync` takes torch from PyTorch's CPU-only index (`2.16.0+cpu`), so it doesn't download several GB of CUDA libraries that Tier 0 doesn't use. On macOS it takes the normal PyPI wheel, which supports MPS. On a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Steps 1 and 2 download small files from the Hugging Face Hub (a few KB of config per model), so they need a network connection. Each model is pinned to the commit I read, in `solution/hub.py`.

Llama-3.1-8B is a gated model. To include it in steps 1 and 2, request access on [its Hugging Face page](https://huggingface.co/meta-llama/Llama-3.1-8B) by filling in the form and accepting the licence. Meta reviews each request. Once it is granted, log in with `uv run hf auth login` and run the steps again. Without access the steps skip Llama and print how to fix it. The course says `huggingface-cli login`, but huggingface-hub 2.8.0 no longer ships that command (see NOTES.md).

Code the course points to as a reference (read or cloned, not installed by `uv sync`): rasbt/LLMs-from-scratch, chapter 4 (GQA, MLA and sliding-window notebooks).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0; Tier 2: flash-linear-attention 0.6.2. Their setup scripts are not written yet.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Functions left as TODO in the starter |
|---|---|---|
| `kv_calc.py` | Step 1: KV numbers per token from a config | `full_attention_layers`, `standard_elems_per_layer`, `mla_elems_per_layer`, `linear_state_elems_per_layer` |
| `capacity.py` | Step 2: bytes per session and sessions per GPU | `kv_bytes`, `sessions_per_gpu` |
| `attention.py` | Step 3: MHA, GQA, MLA and sliding window, with a cache | `attention_mask`, `attend`, `mha_reference`, `GQA.forward`, `GQA.mha_weights`, `MLA.absorbed_weights`, `MLA.forward`, `MLA.mha_weights` |
| `hub.py` | Pinned model list, config download, parameter counts | none |
| `step1.py`, `step2.py`, `step3.py` | Run a step: print a table, check it, write the result file | none |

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

What this shows: for one long session, the small dense model is the expensive one. Qwen3-8B needs 18 GiB of cache per 128k session; Kimi-Linear needs about 1 GiB, cache and state together. Tier 1 serves Qwen3-8B with BF16 weights and Kimi-Linear with FP8 weights (about 49 GB at 1 byte per parameter). With an FP8 cache for both, the calculator predicts 6 sessions for Qwen3-8B and 53 for Kimi-Linear. That is the prediction Tier 1 will test against vLLM.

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

#### Step 4 · Serve two architectures

Status: not run yet. Needs: one H100 (80 GB). Run: `./run.sh step4`

Check: Confirm the hybrid model is on vLLM's supported-models list for your version before you rent the GPU, and use the same context lengths for both models.

vLLM 0.35.0's model registry lists `KimiLinearForCausalLM` and `Qwen3NextForCausalLM` (see NOTES.md). I have not run either.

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

The course's success criteria for the whole lab. None is met yet, because all three need Tier 1 or Tier 2.

- [ ] Your KV calculator lands within 10% of vLLM's reported cache capacity.
- [ ] You can say which model serves more 128k-token sessions per GPU before you measure it. Step 2 makes the prediction (with an FP8 cache, Kimi-Linear with FP8 weights fits 53 sessions and Qwen3-8B with BF16 weights fits 6); Tier 1 hasn't measured it yet.
- [ ] Tier 2: you can show the recall gap between full attention and the hybrid at equal compute, with numbers.

## Tests

`./run.sh test` runs the 47 tests in `tests/`. All are marked `cpu`: they need no network and finish in seconds. CI runs the same tests on Linux.

- `test_kv_calc.py`: the course's Qwen3-8B check (147,456 bytes), and the formulas for MLA, both hybrids and configs without `head_dim`. Its configs hold only the fields the calculator reads, copied from each model's `config.json` at the pinned commit.
- `test_capacity.py`: the course's step 2 check for Qwen3-8B (18 GiB, 3 sessions, 6 with FP8), and that a hybrid's fixed state is counted once per session.
- `test_attention.py`: the reference against PyTorch's `scaled_dot_product_attention`; each variant against the reference, whole, one token at a time, and in uneven chunks on a filled cache (windows of 1, 3, 5 and 8); the absorbed MLA weights give the same scores and outputs as the unabsorbed ones; cache sizes match the formulas and shrink in the order MHA, GQA, MLA; the sliding-window cache stops at the window.
- `test_starter.py`: every starter module imports.

With `FLAB_CODE=starter`, the first three files test your code. They fail with `NotImplementedError` until you fill in the TODOs.

## Results

All from runs on 25 December 2026, on an Apple M1 Pro with 16 GB, macOS 26.7.3, Python 3.12.13, torch 2.16.0. Each file records the date, hardware, OS, Python version, every package version and the git commit.

- `results/step1_kv_per_token.json`: step 1 table (four models; Llama-3.1-8B skipped).
- `results/step2_capacity.json` and `results/step2_kv_vs_context.png`: step 2 table and chart.
- `results/step3_variants_cpu.json` and `results/step3_variants_mps.json`: step 3 checks and cache sizes.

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
