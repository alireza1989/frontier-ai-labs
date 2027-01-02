# Lab 03 · Build, route and serve an MoE

Course chapter 07, "Mixture of experts", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `moe`.

This lab builds a small mixture-of-experts model with two ways of balancing the experts, records which experts a real MoE picks for each token, and tests claims about what experts specialise in. On rented GPUs it measures when an MoE is really cheaper to serve than a dense model, and what expert offloading and expert parallelism cost.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac (M1 Pro, 16 GB) on 26 December 2026, in about 29 minutes for the three steps, not counting the first download of OLMoE. Every check passed. Steps 2 and 3 used OLMoE-1B-7B-0924 instead of the brief's Qwen3-30B-A3B, which needs a Mac with 32 GB or more.
- Tier 1 (steps 4 to 7) ran on 31 December 2026 on one rented H100 80 GB, in 0.94 machine-hours over three attempts (two stopped on missing build tools), about $6.21. Every check passed. Steps 4 and 5 used the brief's Qwen3 models (in FP8), step 6 Qwen3-30B-A3B in llama.cpp's 4-bit format, and step 7 OLMoE-1B-7B-0924 again.
- Tier 2 ran on 2 January 2027 on one rented node of 8 H100s, in 0.80 machine-hours, about $42.15, after a dry run on two L4s (about $0.34). It serves MiniMax-M2.7 (230 GB in FP8) instead of the brief's MiniMax M3, which has no FP8 checkpoint of that size (see Tier 2). Under expert parallelism with a dispatch and a combine, communication took 18.6% of a decode step at 64 concurrent requests.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon. The brief's model for steps 2 and 3, Qwen3-30B-A3B, needs 32 GB or more; I used OLMoE-1B-7B on 16 GB, as the brief allows. | $0, 8–10 h |
| Tier 1 | One rented GPU with 80 GB: an H100 (Qwen3-30B-A3B and Qwen3-32B need 80 GB even in FP8). Steps 6 and 7 alone fit a 24 GB GPU. I used one H100 for 0.94 hours. | 5–7 h, $15–30 |
| Tier 2 | One node of 8 H100s with NVLink between them (80 GB each: the model's 230 GB of weights and its KV cache). I used one for 0.80 hours, and two L4s for a 0.29-hour dry run. | 2–3 h, about $110–150 |

The time estimates are the course's, for a reader writing the code. How long my runs took, and how much memory they used, is under each step.

Without a Mac, step 1 runs on a CPU or on CUDA (I have run it on neither at full size; see step 1). Steps 2 and 3 need MLX. The brief's path without a Mac records routing with forward hooks in transformers; step 7 does that (in `probe.py`) for its own text, but steps 2 and 3 still use MLX.

## Setup

```bash
cd labs/03-moe
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, numpy 2.5.5, matplotlib 3.11.2, huggingface-hub 2.8.0, pyarrow 27.0.0, safetensors 0.8.0, tokenizers 0.23.3, transformers 5.27.1 (for step 7's smoke run and tests), and mlx-lm 0.32.2 on macOS (which brings in mlx). Each lab also installs `flab`, the shared helpers in `common/`. The brief's setup also installs `datasets`; this lab reads the Parquet files directly instead (NOTES.md says why).

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, Tier 1 uses its own environment with the CUDA build (see Tier 1 below).

What the steps download the first time, each pinned to a commit, into the usual Hugging Face cache (`~/.cache/huggingface`):

- Step 1: two Parquet files of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), 259 MB: a quarter of the training set (249 MB) and the validation set (10 MB). The step keeps its tokenizer and token arrays in `outputs/data/`.
- Step 2: [OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924), 13.8 GB in bfloat16. Step 2 converts it to MLX's 4-bit format once, 3.9 GB, in `outputs/work/`. After that, step 2 needs only the converted model and the router weights it saves next to it, so you can delete the original from the cache with `uv run hf cache rm model/allenai/OLMoE-1B-7B-0924` in this folder (add `--dry-run` first to see what it would delete).
- Steps 2 and 3: the text of four domains, 2.6 MB of Parquet files: [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), the [WMT14](https://huggingface.co/datasets/wmt/wmt14) German-English test set and the test set of [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math).

Code the course points to as a reference: [wolfecameron/nanoMoE](https://github.com/wolfecameron/nanoMoE). The lab doesn't install or import it; step 1 is my own code, in the same style (a nanoGPT-like model with MoE layers), and NOTES.md lists where it differs.

Tier 1 runs on rented hardware in its own environment, `tier1/`, because vLLM pins a different build of torch. The course names vllm 0.35.0 for Tier 1; I pinned 0.36.0, as labs 06 and 21 do (NOTES.md says why). Tier 2 uses the same `tier1/` environment (vLLM 0.36.0), not SGLang, and Nsight Systems 2026.5.2, which lab 01's `tier1/install_nsys.sh` installs.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of each function replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs, and each step stops at the first TODO it reaches.

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `moe.py` | The MoE layer: SwiGLU experts, the sigmoid router and top-k choice, the auxiliary balancing loss, bias balancing, the expert load and MaxVio | `SwiGLU.forward`, `route`, `expert_load`, `max_violation`, `load_balancing_loss`, `update_bias`, `MoELayer.forward` |
| `model.py` | A small GPT whose every MLP is an MoE layer, and its training loss | none |
| `data.py` | TinyStories: download, a 4,096-token BPE tokenizer, token arrays and batches | none |
| `routing.py` | OLMoE in MLX: converting it to 4-bit, the router recorders that stand in for hooks, and running text through the model | `top_experts`, `RouterRecorder.__call__` |
| `corpus.py` | The text of four domains for steps 2 and 3, cut into windows of equal length | `windows` |
| `analysis.py` | Expert usage by domain and layer, how alike two usages are, and the same-token test for claim 1 | `usage`, `overlap` |
| `serving.py` | Tier 1: the three Qwen3 models of step 4, their shapes and parameter counts, the GPU's datasheet peaks, the roofline, throughput and cost, and running vLLM | `expected_experts_hit`, `decode_step_seconds`, `cost_per_million` |
| `profiling.py` | Step 5: reading torch.profiler traces, sorting kernels into attention, experts, routing and other, and the cost of one decode step | `classify`, `per_step` |
| `offload.py` | Step 6: building llama.cpp, the llama-bench command, reading its output | `falls_as_n_rises` |
| `parallel.py` | Tier 2: the model and the three layouts, a streaming benchmark client in plain Python, reading vLLM's log, and splitting a traced decode step into dispatch, combine, other communication and compute | `summarize_batch`, `roles`, `stream_order` |
| `probe.py` | Step 7: forward hooks on OLMoE's routers in transformers, the linear probe, the baselines and top-k recall | `RouterTap` (its hook), `recall_at_k`, `popular_baseline`, `train_probe` |
| `step1.py` to `step7.py`, `tier2.py` | Run a step: train, record or serve, print a table, check it, write the result files | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 1 needs `moe.py`. Steps 2 and 3 need `corpus.py`, `routing.py` and `analysis.py`; both cut their text into windows first, so they stop at `windows` first. Steps 4 and 5 need `serving.py` (and step 5 `profiling.py`), step 6 `offload.py`, and step 7 `probe.py` and `corpus.py`; `./run.sh step7 --smoke` tries step 7's code on the CPU, and `--plan` shows what steps 4 to 6 would run, both without a GPU.

Runs of the starter write their results to `outputs/starter/`, which git ignores, so they never overwrite the committed results. The converted model and the original routers are shared, in `outputs/work/`.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts where they can.

To see that a step runs end to end before a long run, put `FLAB_SMALL=1` in front, for example `FLAB_SMALL=1 ./run.sh step1 --device cpu`. That runs every part of the step at a tiny size, in seconds to a minute. Small runs write to `outputs/solution-small/` (or `outputs/starter-small/`) and don't run the checks that need the full size. In a small run, step 1 trains tiny models on the 10 MB validation file only, and steps 2 and 3 use a tiny OLMoE with random weights (4 layers, 64 experts, 8 per token), so they download only OLMoE's config and tokenizer, not its weights. `scripts/run_all.sh` runs every Tier 0 step this way. In Tier 1, `FLAB_SMALL=1` keeps the real models (and downloads them) but shrinks every sweep, as a dry run on the GPU machine; step 7's `--smoke` is the run with a tiny random model, on a laptop.

### Tier 0 · Laptop

#### Step 1 · Build it

Status: ran on 26 December 2026 on an M1 Pro (MPS) in 25.8 minutes, about 8.5 minutes for each of three models. Run: `./run.sh step1` (it uses MPS when there is one, otherwise the CPU; add `--device cpu` or `mps` to choose)

Check: With the bias switch on, no auxiliary loss enters the gradient; only the per-expert bias moves. With top-k of 2 over 8 experts, a balanced layer gives each expert about a quarter of the tokens.

What it does: `moe.py` has the MoE layer. Its router is a linear map from a token's vector to one score per expert, passed through a sigmoid. The token goes to the 2 experts with the highest scores, and their outputs are added up with weights equal to their two scores divided by the scores' sum. Each expert is a SwiGLU MLP, and one shared expert sees every token. The router follows DeepSeek-V3 rather than nanoMoE, so that both balancing methods share it; NOTES.md says where my layer differs from nanoMoE's. There are two ways to balance the experts, and a third run without either:

- `aux`, the auxiliary loss: each layer computes the sum over its experts of f × P, and 0.01 times the total of this over the 4 layers is added to the training loss, as in nanoMoE. f is the expert's share of the token slots in the batch, scaled so that a balanced layer gives 1, and P is the mean of its scores, normalized per token. The loss is smallest when the load is even, and its gradient lowers the scores of the busy experts.
- `bias`, DeepSeek-style bias balancing: each expert has a bias that is added to its score only to choose the top 2; the weights that mix the experts' outputs don't include it. After every step, the bias of each expert that got more than its share of the batch falls by 0.001, and the bias of each that got less rises by 0.001. Nothing is added to the loss.
- `none`, neither. The course asks for the first two models; I added this one to see what balancing changes.

`model.py` is a small GPT: 4 blocks of width 256 with 4 attention heads, in which every MLP is an MoE layer of 8 experts of hidden size 512, 2 per token, plus the shared expert. It has 16,328,960 parameters, of which 6,891,776 are used for each token. `data.py` trains a byte-level BPE tokenizer of 4,096 tokens on the first 50,000 TinyStories training stories, and tokenizes the first 200,000 (46,092,954 tokens) and 2,000 validation stories (399,129 tokens). Each model trains for 2,000 steps of 32 windows of 256 tokens, 16.4M tokens, with AdamW at 1e-3 after a 100-step warm-up, falling to 1e-4 along a cosine. All three start from the same weights and see the same batches.

How it is checked: the course's check becomes three checks of the bias run, which `results/step1_balance.json` records. On its first step the balancing loss has no gradient and the training loss equals the language-model loss alone (the tests check this more strictly: the gradients stay the same when the weight of the auxiliary loss goes from 0.01 to 100). The biases moved; they move after any step whose load isn't exactly even, so this only shows that the update ran. Every expert of every layer gets between 0.2 and 0.3 of the validation tokens, a quarter give or take a fifth; that range is mine. The course's success criterion 8 then compares bias with aux: their validation losses have to be within 0.02 of each other (my threshold), and bias has to give the lower MaxVio. MaxVio, from the Wang et al. paper, is (the busiest expert's share − the balanced share) / the balanced share: 0 when the load is even, 1 when the busiest expert gets twice its share. Step 1 averages it over the 4 layers. The load and the validation loss are measured on the first 131,072 tokens of the validation stories.

Result (`results/step1_balance.json`, and one file per method):

| Method | Validation loss | MaxVio | Least-used expert's share | Busiest expert's share | Training time |
|---|---|---|---|---|---|
| aux | 2.0587 | 0.073 | 0.226 | 0.281 | 492 s |
| bias | 2.0471 | 0.052 | 0.227 | 0.267 | 506 s |
| none | 2.0565 | 1.428 | 0.000 | 0.802 | 518 s |

All three checks passed, and criterion 8 is met: the bias model's validation loss is 0.0115 below the aux model's, with MaxVio 0.052 against 0.073. The largest bias at the end was 0.101.

![Expert load per layer for each method](results/step1_load_histograms.png)

![Validation loss and load imbalance during training](results/step1_training.png)

What this shows: both methods balance the experts well. With the auxiliary loss every expert of every layer gets between 0.226 and 0.281 of the tokens, and with the bias between 0.227 and 0.267, against a quarter when balanced. Bias balancing ends a little flatter (MaxVio 0.052 against 0.073) at a validation loss 0.0115 lower, but it takes longer to get there. The auxiliary loss acts on the router through the gradient from the first step and brings the imbalance of each batch down within about 100 steps, while a bias moves only 0.001 a step: for roughly the first 900 steps the bias model's batches are less balanced. In layers 1 and 2 of the bias model all eight biases ended above zero, and in layer 3 all eight ended below zero; only their differences change which experts are chosen, so a shared drift does nothing.

Three things surprised me.

- The model without any balancing reached about the same validation loss as the others, 2.0565, between the two, although one expert of its first layer got no validation token at all, two more experts got under 1% of them, and in its last layer one expert got 80%. At this size and after 16M tokens, balance didn't clearly buy any loss: the gaps are about the size of the run-to-run noise in the third point below. What it buys is elsewhere: an expert that gets no tokens is wasted parameters, and when experts sit on different GPUs, the busiest one sets the pace. I can't tell from one short run whether the idle experts would have cost loss later.
- My first full run of this step had no padding of the expert batches, and its model without balancing ran much slower per step than the balanced ones, so I stopped it. Each expert gets a different number of tokens in every batch, and on MPS every new shape seems to cost new kernels; unbalanced routing makes far more different shapes. `moe.run_expert` now pads each expert's batch to a multiple of 128 rows, which changes the results only by rounding (a test checks this), and all three models then ran at about 0.25 seconds a step. NOTES.md has the details; the timings of that first run aren't in `results/`.
- Training on MPS isn't exactly repeatable here. Before a review found that my auxiliary loss averaged the layers instead of adding them up, I had already trained all three models once. Fixing that doesn't change the bias model's computation at all, yet its second run, the one committed here, ended with a different loss and MaxVio. So gaps of about 0.01 in validation loss between the methods may well be noise.

What it leaves out: each method ran with one seed, so I don't know how much of the gaps in loss between the three models is noise. I tried one weight for the auxiliary loss, 0.01 per layer; the Wang et al. paper compares against 0.001, which would balance less. The layer has no capacity limit and drops no tokens, and it computes DeepSeek-V3's balancing loss over the whole batch, where the paper computes it per sequence. Step 1 doesn't save its models. I haven't run the full size on a CPU or on CUDA; `scripts/run_all.sh` runs the small size on the CPU.

#### Step 2 · Log real routing

Status: ran on 26 December 2026 on an M1 Pro (MLX) in 36 seconds, of which converting the model took 8.7. Downloading the original weights the first time comes on top and depends on your connection. Run: `./run.sh step2`

Check: The brief's model, Qwen3-30B-A3B, has 48 layers, 128 experts per layer and 8 active per token, so each token should log 48 × 8 expert ids, and a perfectly balanced layer gives each expert 1/16 of the tokens. For OLMoE-1B-7B, with 16 layers of 64 experts and 8 active, that becomes 16 × 8 = 128 ids per token and 8/64 = 1/8 of the tokens per expert.

What it does: the first run downloads OLMoE-1B-7B-0924 (13.8 GB in bfloat16) and converts it with mlx-lm's own converter to 4 bits per weight, in groups of 64 that share a scale and an offset: 3.9 GB, or 4.50 bits per weight once the scales and offsets are counted. mlx-lm 0.32.2 can't load this checkpoint as published, because its `config.json` leaves out the epsilon of its RMSNorm layers; `routing.py` adds the value transformers uses, 1e-05, in a folder that links to the downloaded files (NOTES.md has the details). MLX has no forward hooks like PyTorch's, so `routing.py` hooks every router by replacing it with a wrapper: `RouterRecorder` returns the router's scores unchanged and keeps the 8 experts they choose, computed exactly as mlx-lm's OLMoE layer computes them. mlx-lm's converter quantizes the routers too, so each recorder also runs its input through the original bfloat16 router, to measure what quantization changes. Step 2 then records the experts of 16,384 tokens: 8 windows of 512 tokens from each of four domains, Python code from MBPP, English and German news from WMT14, and maths problems with their solutions from MATH.

How it is checked: every token has to log 128 expert ids, 8 different ones in each layer, all below 64. The course's second check, that the 64 experts' shares average exactly 1/8 in every layer, holds by construction once the first does, because every token adds 8 to a layer's counts; what it is for is to show how far each expert is from 1/8, which the result below reports. A test also checks that the recorded experts are the ones each layer then runs.

Result (`results/step2_routing.json`, `results/step2_load.png`): both checks passed. Every one of the 1,024 experts was chosen at least once. The load is far from balanced: the busiest expert of a layer got between 33.3% and 56.0% of the tokens, against a balanced 12.5%, and the idlest between 1.4% and 6.4%. MaxVio ranges from 1.66 (layer 3) to 3.48 (layer 2). MLX held at most 5.5 GB while converting and 5.1 GB while recording. The model recorded 1,048 tokens per second; that includes running the bfloat16 reference router in every layer, which step 3 leaves out.

The 4-bit routers against the original bfloat16 ones, on the same inputs: they have 95.9% of the chosen experts in common (between 94.9% and 96.8% per layer), and choose exactly the same 8 for 69.0% of the tokens, averaged over layers (62.1% to 75.1% per layer). Steps 2 and 3 report the experts the 4-bit model really ran.

![Each expert's share of the tokens in each layer, against balanced](results/step2_load.png)

The result file also has the experts of every token of a short example text, `def add(a, b):` and `return a + b`, then "The cat sat on the mat." and "Die Katze saß." A few of them, in the last layer:

| Token | Experts in layer 15 |
|---|---|
| `return` (code) | 17, 30, 58, 8, 44, 60, 3, 34 |
| `(` (code) | 1, 30, 17, 8, 29, 58, 60, 44 |
| ` cat` (English) | 0, 43, 31, 23, 30, 36, 17, 58 |
| ` sat` (English) | 22, 23, 50, 2, 45, 28, 31, 0 |
| ` Die` (German) | 12, 63, 0, 58, 60, 52, 6, 38 |
| `ze` (German) | 12, 63, 60, 58, 41, 24, 52, 0 |

What this shows: the hooks work, and on this text a few experts in every layer do a large part of the work. OLMoE was trained with an auxiliary balancing loss (its config's `router_aux_loss_coef` is 0.01), which evens out the load over its training batches; on these 16,384 tokens of four domains the load is far from even. I haven't measured it on text like its training data. The table already hints at step 3: in the last layer, code tokens share most of their experts (17, 30, 58, 8, 44 and 60 in both), and the two German tokens share 12, 63, 0, 58, 60 and 52.

What surprised me: quantizing the router changed more than I expected. 4.1% of the chosen experts differ from those of the bfloat16 router, and almost a third of token-layers get at least one different expert. mlx-lm's Qwen3-MoE model keeps its router at 8 bits for this reason, I assume; its OLMoE model has no such rule. The speed varied a lot between my runs of this step, with other programs running on the Mac; take 1,048 tokens per second as one measurement, not a benchmark.

What it leaves out: the brief's model is Qwen3-30B-A3B, and OLMoE's routing says nothing about Qwen3's. The routers are 4-bit; I measured how much that changes the choice, but I didn't record the bfloat16 router's own choices through a whole bfloat16 model. The windows ignore document boundaries and don't start with a beginning-of-text token.

#### Step 3 · Probe specialization

Status: ran on 26 December 2026 on an M1 Pro (MLX) in 2.2 minutes; MLX held at most 5.0 GB. Run: `./run.sh step3` after step 2; add `--add-domain NAME=FOLDER` to add the `.txt` and `.md` files of a folder of your own as a fifth domain. Step 3 skips the first 8 windows of every domain, the ones step 2 uses, so such a folder needs at least 72 windows of 512 tokens, 36,864 tokens of OLMoE's tokenizer

Check: Before you make a claim about domains, keep the token counts per domain equal, since a bigger domain will dominate the heatmap.

What it does: step 3 records the experts of 64 windows of 512 tokens from each of the four domains, 32,768 tokens each and 131,072 in all, skipping the windows step 2 used. It draws each domain's share of tokens per expert and layer as a heatmap, and tests the two claims the course names:

- Claim 1, "experts track operations rather than domains". A domain can't be measured apart from its tokens, so I use the token as the closest measurable stand-in for what the model is doing at a position, and ask whether a token routes the same way wherever it appears (`analysis.same_token_test`). For the 33 tokens that occur at least 80 times in at least two domains, it compares the experts of 40 occurrences with those of 40 others: of the same token in the same domain (as alike as two samples get), of the same token in another domain, and of a different token in the same domain. If routing follows the token, the second is close to the first and well above the third. The claim also fails where an expert gets most of its tokens from one domain, so step 3 counts the experts that get more than half of their tokens from a single domain, against a quarter for an expert indifferent to domain. It leaves out experts that get less than a quarter of the balanced share over all four domains, whose shares are too noisy.
- Claim 2, "deep layers route alike across unrelated inputs": per layer, how alike the domains' expert usage is, as the mean over the six pairs of domains, against how alike two halves of the same domain are.

Two usages are compared by their overlap: the sum over experts of the smaller of the two shares, after scaling each to add up to 1. It is 1 for identical usage and 0 when no expert is used by both.

How it is checked: every domain has to have exactly the same number of tokens. That holds by construction: `corpus.build` cuts every domain into the same number of windows, or stops with an error naming the domain that is too short, and a test checks it. The verdicts below are not checks; step 3 prints the numbers for them.

Result (`results/step3_specialization.json`): the check passed, with 32,768 tokens per domain. The model recorded 1,062 tokens per second.

| Layer | Domains alike | Two halves alike | Same token, same domain | Same token, other domain | Other token, same domain | Experts with over half their tokens from one domain |
|---|---|---|---|---|---|---|
| 0 | 0.661 | 0.982 | 0.849 | 0.546 | 0.465 | 8 |
| 1 | 0.692 | 0.981 | 0.881 | 0.602 | 0.411 | 5 |
| 2 | 0.615 | 0.978 | 0.896 | 0.605 | 0.404 | 15 |
| 3 | 0.575 | 0.978 | 0.895 | 0.616 | 0.373 | 22 |
| 4 | 0.569 | 0.972 | 0.888 | 0.557 | 0.516 | 19 |
| 5 | 0.548 | 0.972 | 0.889 | 0.571 | 0.494 | 17 |
| 6 | 0.540 | 0.976 | 0.897 | 0.563 | 0.529 | 22 |
| 7 | 0.511 | 0.976 | 0.895 | 0.582 | 0.518 | 27 |
| 8 | 0.503 | 0.980 | 0.907 | 0.582 | 0.542 | 24 |
| 9 | 0.500 | 0.981 | 0.916 | 0.591 | 0.502 | 32 |
| 10 | 0.540 | 0.981 | 0.919 | 0.608 | 0.441 | 23 |
| 11 | 0.462 | 0.980 | 0.917 | 0.577 | 0.546 | 34 |
| 12 | 0.494 | 0.981 | 0.913 | 0.559 | 0.507 | 29 |
| 13 | 0.453 | 0.976 | 0.903 | 0.501 | 0.507 | 39 |
| 14 | 0.480 | 0.975 | 0.905 | 0.547 | 0.470 | 34 |
| 15 | 0.431 | 0.978 | 0.915 | 0.544 | 0.496 | 43 |

Each layer has 64 experts. The same-token columns are means over 76, 57 and 837 comparisons.

![Expert usage by domain and layer](results/step3_usage.png)

![How alike domains, halves and tokens route, by layer](results/step3_claims.png)

![Experts that get more than half of their tokens from one domain, by layer](results/step3_domain_experts.png)

What this shows, as the verdict the course asks for: in OLMoE, routing depends on the domain, and more so the deeper the layer. That contradicts claim 2 for this model and these domains. Two halves of one domain overlap by 0.97 to 0.98 in every layer, so the measure is stable, but two different domains overlap by 0.66 in layer 0 and only 0.43 in layer 15. The number of experts that take most of their tokens from one domain grows from 8 of 64 in layer 0 to 43 in layer 15. Code in 8 of the 16 layers, and maths and German in 7, have an expert that is among the 8 chosen for at least 15 of every 16 of their tokens (a MaxVio of 6.5 or more, where 7, a share of 1, is the most possible); English's busiest expert never gets more than 61% of its tokens (a MaxVio of 3.85 at most). Code hardly uses (under an eighth of the balanced share) 18.3 of the 64 experts per layer on average, maths 7.3, German 4.4 and English 1.6. Claim 1 holds only in part. The same token in two domains shares more experts than two different tokens in one domain in 15 of 16 layers, so the token matters. But the same token in the same domain shares far more again (0.85 to 0.92 against 0.50 to 0.62), so the domain matters as much as the token, and in layer 13 just as much (0.501 against 0.507). The strongest counterexample to claim 1 is ` for`: in the last layer, its experts in code and in English overlap by 0.03, while two samples of it within each domain overlap by 0.94 and 0.90. The keyword of a loop and the English preposition use different experts. ` an` in English and German (0.06) and ` in` in code and English (0.06) behave the same way.

And a result that runs against that claim: in 15 of 16 layers the token still counts for more than the domain. Even in the last layer, a token shares more experts with itself in another domain (0.544) than with other tokens of its own domain (0.496), and in layers 1 to 3 the gap is wide: 0.60 to 0.62 against 0.37 to 0.41. Domains pull routing apart, but they don't decide it on their own.

What surprised me: most "domain experts" are English ones, 28 of the 43 in the last layer, although English news is the domain whose routing is spread most evenly. These experts aren't English specialists so much as experts the other domains avoid: code, maths and German concentrate on fewer experts, and what they leave is used mostly by English. Counting experts by where their tokens come from depends on how concentrated each domain is, so the heatmaps, which compare each domain with the balanced share, are the better guide.

What it leaves out: I tested one model on four domains, with 32,768 tokens each; the brief's Qwen3-30B-A3B might route differently, and so might other text. The token is only a stand-in for an "operation". I didn't add a domain of my own documents, as the brief suggests; `--add-domain` does that. I haven't compared these numbers with the OLMoE paper's own analysis of its experts.

### Tier 1 · One rented H100

Status: ran on 31 December 2026 on one rented H100 80 GB (Google Cloud `a3-highgpu-1g`, spot, us-central1-a): 0.94 machine-hours over three attempts on the same machine, about $6.21 at $6.59 an hour (`results/gpu_runs.json`). Every check passed. Needs: one NVIDIA GPU with 80 GB (an H100) on Linux, room for about 105 GB of downloads (the 200 GB disk `gpu/gcp.sh` gives a machine is enough), the CUDA toolkit (`nvcc`) and `make`.

Two build tools were missing on Google's Deep Learning VM image, and each stopped one attempt:

- The first attempt stopped while vLLM was starting Qwen3-30B-A3B in step 4, before any measurement. vLLM 0.36.0 picks FlashInfer's FP8 block-scale GEMM for the q, k, v and o projections, and for small batches FlashInfer compiles that kernel with `nvcc` while the engine warms up. It looks for `nvcc` only through `CUDA_HOME` or `PATH`, and the image has the CUDA toolkit in `/usr/local/cuda` with neither pointing there. `run.sh` now sets `CUDA_HOME=/usr/local/cuda` (and puts its `bin` on `PATH`) when that toolkit exists and `CUDA_HOME` is unset, and steps 4 and 5 check, before loading anything, that FlashInfer will find an `nvcc`. I kept vLLM's choice of kernel rather than turning it off, so the measurements use the kernels vLLM picks by default on an H100.
- The second attempt ran steps 4 and 5 and stopped in step 6: CMake found no build program, because the image has no `make`. `make` was installed on the machine, and `gpu/gcp.sh setup` now installs it on every new machine. The third attempt skipped steps 4 and 5 (rewriting their summary files from the saved per-model and per-batch files) and ran steps 6 and 7.

NOTES.md has the details of both.

#### Setup and running

Tier 1 has its own environment in `tier1/` (pinned in `tier1/pyproject.toml` and `tier1/uv.lock`): vllm 0.36.0 with torch 2.14.0 (the CUDA build), transformers 5.27.1, numpy 2.4.6, matplotlib 3.11.2, huggingface-hub 2.8.0, pyarrow 27.0.0 and cmake 4.5.1 for building llama.cpp. `run.sh` installs it the first time a Tier 1 step runs, so there is nothing to do by hand; it only works on Linux.

What Tier 1 downloads, each pinned to a commit, into the Hugging Face cache: Qwen's FP8 checkpoints of [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) (32.5 GB), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-FP8) (5.2 GB) and [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B-FP8) (34.3 GB); Qwen's 4-bit GGUF of [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) (18.6 GB); and OLMoE-1B-7B-0924 in bfloat16 (13.8 GB). None of these repos is gated, so no Hugging Face token is needed. Step 6 also clones llama.cpp at release b13331 into `outputs/work/`.

```bash
./run.sh tier1                  # steps 4, 5, 6 and 7, one after the other
FLAB_SMALL=1 ./run.sh tier1     # the same at small sizes, as a dry run; writes to outputs/
./run.sh step4 --plan           # what a step would run (steps 4 to 7); works on a laptop
```

The first start-up of each model compiles kernels (FlashInfer's GEMMs and DeepGEMM with `nvcc`, and Triton's); the compiled kernels are cached on the machine's disk. Every step saves its results as it goes (step 4 after each batch size, step 5 after each batch size, step 6 and step 7 when they finish) and skips what is already saved, so after a spot machine was taken back, the same command carries on. A dry run first catches a broken setup before the long run; it downloads the same models, so its downloads aren't wasted.

On Google Cloud, with `gpu/gcp.sh` (see [gpu/README.md](../../gpu/README.md)), the order is:

```bash
TERMINATION_ACTION=STOP gpu/gcp.sh create lab03 a3-highgpu-1g us-central1-a   # one H100, spot
gpu/gcp.sh setup lab03
FLAB_SMALL=1 gpu/gcp.sh env lab03 FLAB_SMALL      # dry run first
gpu/gcp.sh run lab03 03-moe tier1
gpu/gcp.sh log lab03 03-moe                       # until it says step 7 wrote its files
FLAB_SMALL=0 gpu/gcp.sh env lab03 FLAB_SMALL      # then the full run
gpu/gcp.sh run lab03 03-moe tier1
gpu/gcp.sh log lab03 03-moe
gpu/gcp.sh fetch lab03 03-moe
gpu/gcp.sh delete lab03
```

`TERMINATION_ACTION=STOP` makes a spot machine stop instead of deleting itself when Google takes it back, so its disk (the downloads and any saved results) survives; `gpu/gcp.sh start lab03` and the same `run` command carry on. The one-GPU H100 machine is sold only as spot. The dry run's results stay in `outputs/` on the machine and are not fetched.

The run on 31 December went straight to the full size, without a dry run. The machine ran for 0.94 hours in all, including setup, the downloads and the two failed attempts; `results/gpu_runs.json` has the times.

#### Step 4 · Fewer FLOPs ≠ cheaper

Status: ran on 31 December 2026 on one H100 80 GB. vLLM took 264, 286 and 413 seconds to start the MoE, Qwen3-4B and Qwen3-32B, and the last model's sweep ended 14.4 minutes after the first one's. Run: `./run.sh step4`

Check: At batch 1, the MoE reads only its active experts, so it should beat the dense model with the same total parameters. As batch grows, more experts are hit per step and the gap narrows.

What it does: `step4.py` serves three models with vLLM, one after another, each in its own process: Qwen3-30B-A3B (the MoE: 48 layers of 128 experts, 8 per token; 30.5B parameters, 3.3B of them used per token), Qwen3-4B (dense, about the MoE's active parameters) and Qwen3-32B (dense, about its total). All three are Qwen's own FP8 checkpoints, not bfloat16: in bfloat16, Qwen3-32B leaves too little memory on an 80 GB GPU for the KV cache of 256 sequences, where the sweep ends (NOTES.md has the numbers). For each batch size B from 1 to 256 (powers of 2), B requests go in at once, each a prompt of 128 random token ids and exactly 160 generated tokens (greedy, end-of-text ignored), three times after a warm-up, and the same with 32 generated tokens. Tokens/s is B × 160 divided by the median time of the long run. The decode step is the difference between the long and short runs' medians divided by 128 tokens, which cancels the prefill. Cost per million tokens is the GPU's price per hour (`FLAB_GPU_PRICE`, default $6.59, the H100 spot price) divided by the tokens it makes in an hour. vLLM runs with its defaults, except no prefix caching, a 1,024-token context limit and seed 0.

How it is checked: the course's check becomes two checks in `results/step4_serving.json`: at batch 1 the MoE's tokens/s is higher than Qwen3-32B's, and the ratio of the two is lower at some larger batch than at batch 1. The step also lists every batch size where the cheaper of the MoE and each dense model changes (criterion 10), and for each model and batch the roofline's least step time: the larger of the bytes it must read at 3.35 TB/s and its FLOPs at 1,979 TFLOP/s (the H100's FP8 peak). For the MoE, the bytes count the experts a batch is expected to hit if every token chose uniformly, which rises from 8 per layer at batch 1 towards all 128. The tests check the parameter counts against the Hub's, the experts-hit formula against a simulation, the step-time and cost arithmetic, and both checks on made-up numbers.

Result (`results/step4_serving.json`, one file per model in `results/step4/`): both checks passed. The KV cache held every batch at its longest: vLLM allocated 495,616 tokens for the MoE, 512,000 for Qwen3-4B and 157,184 for Qwen3-32B, against 73,728 for 256 sequences of 288 tokens.

Decode step times, and in brackets the roofline's least time for the same step on the H100 (bytes at 3.35 TB/s or FLOPs at 1,979 TFLOP/s, whichever is slower; every row is memory-bound by this count), at an average context of 224 tokens:

| Batch | MoE step (roofline) | Qwen3-4B step (roofline) | Qwen3-32B step (roofline) | MoE experts hit per layer, uniform estimate |
|---|---|---|---|---|
| 1 | 4.14 ms (1.01) | 3.46 ms (1.33) | 14.38 ms (9.80) | 8.0 |
| 2 | 4.79 ms (1.52) | 3.49 ms (1.34) | 14.40 ms (9.81) | 15.5 |
| 4 | 5.77 ms (2.46) | 3.53 ms (1.36) | 14.46 ms (9.85) | 29.1 |
| 8 | 7.02 ms (4.01) | 3.61 ms (1.40) | 14.64 ms (9.92) | 51.6 |
| 16 | 8.26 ms (6.14) | 3.72 ms (1.47) | 14.98 ms (10.06) | 82.4 |
| 32 | 10.28 ms (8.23) | 4.04 ms (1.63) | 16.05 ms (10.34) | 111.8 |
| 64 | 11.99 ms (9.40) | 4.57 ms (1.95) | 17.33 ms (10.90) | 125.9 |
| 128 | 13.86 ms (9.96) | 5.85 ms (2.58) | 20.31 ms (12.02) | 128.0 |
| 256 | 16.37 ms (10.80) | 8.56 ms (3.84) | 28.51 ms (14.27) | 128.0 |

Tokens per second (prefill included) and dollars per million generated tokens at $6.59 an hour:

| Batch | MoE tokens/s | Qwen3-4B tokens/s | Qwen3-32B tokens/s | MoE $/M | Qwen3-4B $/M | Qwen3-32B $/M | MoE / Qwen3-32B speed |
|---|---|---|---|---|---|---|---|
| 1 | 238 | 286 | 69 | 7.689 | 6.394 | 26.401 | 3.43 |
| 2 | 413 | 567 | 138 | 4.436 | 3.228 | 13.250 | 2.99 |
| 4 | 678 | 1,106 | 271 | 2.701 | 1.656 | 6.746 | 2.50 |
| 8 | 1,073 | 2,100 | 530 | 1.706 | 0.872 | 3.455 | 2.02 |
| 16 | 1,856 | 4,080 | 1,012 | 0.986 | 0.449 | 1.808 | 1.83 |
| 32 | 3,068 | 7,405 | 1,818 | 0.597 | 0.247 | 1.007 | 1.69 |
| 64 | 5,211 | 12,628 | 3,146 | 0.351 | 0.145 | 0.582 | 1.66 |
| 128 | 8,695 | 18,766 | 4,863 | 0.211 | 0.098 | 0.376 | 1.79 |
| 256 | 13,603 | 24,697 | 6,319 | 0.135 | 0.074 | 0.290 | 2.15 |

![Tokens per second and cost per million tokens for the three models, by batch size](results/step4_serving.png)

What this shows: the course's check holds. At batch 1 the MoE makes 3.43 times the tokens per second of Qwen3-32B, and the gap narrows to 1.66 times at batch 64. The cause is in the first table: the two dense models read the same weights however many sequences share a step, so their step time hardly moves up to batch 16 (3.46 to 3.72 ms for Qwen3-4B, 14.38 to 14.98 ms for Qwen3-32B), while the MoE's grows from 4.14 to 11.99 ms between batch 1 and 64, as the experts a step must read go from 8 per layer towards all 128. So the MoE's bytes per step grow toward Qwen3-32B's: by the uniform estimate, 31.5 GB against 36.5 GB at batch 64. That estimate is an upper bound; step 5's timings allow at most about 94 experts per layer at batch 64, about 24 GB per step. Its step is 69% of Qwen3-32B's there.

Criterion 10, the batch size where the MoE becomes cheaper than the dense model of equal total size: there is none between 1 and 256, because the MoE is cheaper than Qwen3-32B at every batch size, from 29% of its cost per token at batch 1 to 60% at batch 64. Nor does the order change against Qwen3-4B: it is cheaper than the MoE at every batch size, by 1.20 times in tokens per second at batch 1 and 2.42 times at batch 64. `crossovers` in the result file is empty for both. NOTES.md explains why the criterion and the check don't agree.

What surprised me:

- The MoE is slower than Qwen3-4B even at batch 1, where the roofline says it should be faster: it reads 3.39 GB per step against Qwen3-4B's 4.44 GB, but takes 4.14 ms against 3.46. It runs at 24% of its roofline there, against 38% for Qwen3-4B and 68% for Qwen3-32B. Step 5 shows where the rest goes: at batch 1 about half of the MoE's step is small kernels whose time hardly depends on the bytes they read (attention and routing kernels, norms, FP8 quantization).
- The gap to Qwen3-32B widens again after batch 64, to 2.15 times at batch 256. Qwen3-32B's step grows from 17.33 to 28.51 ms between batch 64 and 256, far faster than its roofline (10.90 to 14.27 ms). I see two causes that could each explain part of it, and I haven't measured which. One is its matmuls: the roofline's compute time for Qwen3-32B at batch 256 is 8.34 ms at the FP8 peak, and real matmuls run below the peak, so they may start to be limited by FLOPs, which the MoE's, with about a tenth of the FLOPs per token, aren't yet. The other is attention: Qwen3-32B keeps 2.67 times the MoE's KV cache per token (64 layers of 8 KV heads against 48 of 4, with the same 8 query heads per KV head). Here is a rough estimate, not a measurement: if its attention read KV cache at the rates step 5 measured for the MoE's main attention kernel (1.03 TB/s at batch 64 and 1.46 TB/s at batch 256, at a context of 160), it would take about 3.6 ms at batch 64 and 10.3 ms at batch 256 at step 4's average context of 224, which is about 6.7 of the 11.2 ms that the step grew by. Profiling Qwen3-32B as step 5 profiles the MoE would settle it; I didn't.

What it leaves out: one prompt length and one output length; real traffic has long prompts, whose prefill would take a larger share of the time. Random token ids as prompts, which may route differently from text. FP8 only, on one GPU, with one run of each sweep. The three timed repeats of each point were within 13% of each other (the dense models' within 4%), except the first short run of the MoE at batch 8, which took 1.02 s against 0.28 and 0.29 s; the median leaves it out. Requests arrive all at once, not as a stream; lab 06 measures serving under arrival rates.

#### Step 5 · Profile

Status: ran on 31 December 2026 on one H100 80 GB, with CUDA graphs on. Run: `./run.sh step5`; `./run.sh step5 --reclassify` redoes the split on a laptop from the saved kernel tables, `--eager` turns CUDA graphs off

Check: The three parts plus everything else should add up to the measured step time within a few percent; if not, you are missing a category.

What it does: `step5.py` serves Qwen3-30B-A3B as in step 4, with vLLM's torch.profiler hooks turned on, for batches of 1, 16, 64 and 256. For each batch it first times decode steps without the profiler, the same way as step 4 but over earlier steps (contexts of 144 to 176 tokens rather than 160 to 288). Then it profiles the same batch twice through `LLM.start_profile`, skipping the first 8 engine steps (the prefill) and stopping after 8 and after 40 decode steps. The second trace minus the first, divided by 32, gives each GPU kernel's time in one decode step, with whatever happened once (starting and stopping the profiler) cancelled out. `profiling.py` sorts the kernels by name: experts (vLLM's Triton `fused_moe_kernel` and the activation between the two expert matmuls), routing (the top-k of the router's scores, sorting tokens by expert, adding up the experts' outputs), attention (the attention kernels, writing the KV cache, rotary embeddings) and other (the q, k, v and o projections, the output head, norms, FP8 quantization of activations, sampling). The router's own matmul has no name that says what it does, so it is counted in other. The names come from vLLM's source, read before any run; if they differ on the GPU, the result file keeps every kernel's name and time per step, and `--reclassify` sorts them again.

How it is checked: the brief's check, with "everything else" being the other kernels: all kernels together must come within 5% of the measured step time. If they come short, the GPU sat idle for part of the step, waiting for the CPU; the trace measures that idle time directly, and a second check asks whether kernels plus idle time match the step. The report also prints each part's roofline time (bytes at peak bandwidth, or FLOPs at peak rate) against its measured time, and the calls per step of the busiest kernels, which show whether the steps were counted right: the expert matmuls run twice per layer, 96 times a step. The tests check the classifier on kernel names from vLLM's source, reading a trace, the difference of two traces, and both checks on made-up traces.

Result (`results/step5_profile.json`, one file per batch in `results/step5/` with every kernel's time and calls per step): both checks passed at all four batch sizes. The kernels add up to 95 to 99% of the step measured without the profiler. The time from a step's first kernel to its last in the trace, which is the time some kernel ran plus the time none did, comes within 4% of the measured step (the second check); it is up to 3.2% longer, which I put down to the profiler's own overhead. In the figure, the bars for batches 1, 16 and 64 reach above the measured step (up to 5% at batch 16) for two reasons: kernels that run side by side are counted twice in the sum of kernel times (0.12 to 0.14 ms per step), and the trace's step is up to 3.2% longer than the measured one. The busiest kernels ran the expected number of times per step: `fused_moe_kernel` 96 times (two per layer), the attention kernel 48.

| Batch | Measured step | Attention | Experts | Routing | Other kernels | All kernels | GPU idle |
|---|---|---|---|---|---|---|---|
| 1 | 4.20 ms | 0.87 ms (21%) | 0.99 ms (23%) | 0.29 ms (7%) | 1.86 ms (44%) | 4.01 ms (95%) | 0.38 ms (9%) |
| 16 | 8.17 ms | 1.00 ms (12%) | 4.65 ms (57%) | 0.52 ms (6%) | 1.91 ms (23%) | 8.09 ms (99%) | 0.47 ms (6%) |
| 64 | 10.54 ms | 1.45 ms (14%) | 6.33 ms (60%) | 0.55 ms (5%) | 2.00 ms (19%) | 10.32 ms (98%) | 0.45 ms (4%) |
| 256 | 15.62 ms | 3.47 ms (22%) | 8.65 ms (55%) | 0.67 ms (4%) | 2.36 ms (15%) | 15.15 ms (97%) | 0.45 ms (3%) |

At batch 64 step 5 measured 10.54 ms where step 4 measured 11.99 ms, 14% more. Step 4 averages later steps, at a context of 224 tokens against 160; scaling the main attention kernel's 0.98 ms by that ratio accounts for about 0.4 ms of the 1.45 ms, and I haven't found the cause of the rest (the two steps ran in separate vLLM engines).

Against the roofline (the least time each part could take on the H100):

| Batch | Experts: roofline, uniform routing | Experts: measured | Attention: roofline | Attention: measured | Routing: roofline | Routing: measured |
|---|---|---|---|---|---|---|
| 1 | 541 µs | 987 µs | 4.7 µs | 870 µs | 0.5 µs | 291 µs |
| 16 | 5,573 µs | 4,650 µs | 75.1 µs | 998 µs | 8.5 µs | 524 µs |
| 64 | 8,515 µs | 6,333 µs | 300.5 µs | 1,446 µs | 34.0 µs | 549 µs |
| 256 | 8,654 µs | 8,648 µs | 1,201.9 µs | 3,474 µs | 136.2 µs | 668 µs |

The routing kernels' roofline counts the activations they must move (each token's 128 router scores for the top-k, and its 8 expert outputs read and 1 written when they are added up), since they read no weights. The router's own matmul, counted in "other", has its own floor: reading its bfloat16 weights takes 7.5 µs per step at every batch size, against 236 µs at batch 1 for the 48-call GEMM that is probably that matmul (see below).

![Share of a decode step in each part, by batch size](results/step5_profile.png)

What this shows: from batch 16 on, the expert matmuls are most of a decode step, 55 to 60%, and they take about the time that reading their weights allows (see below). At batch 1 they are only 23%, and about half the step is small kernels that run once or twice per layer and take a few microseconds each whatever they read: the attention kernels (870 µs against a roofline of 4.7 µs: the main attention kernel runs 48 times per step for 9.3 µs each, while reading one sequence's short KV cache would take a fraction of a microsecond), routing (291 µs against 0.5 µs; the top-k kernel alone takes 211 to 217 µs at every batch size, about 4.4 µs per layer), norms and FP8 quantization. "Other" is 44% of the step at batch 1. That is why the MoE reaches only 24% of its roofline at batch 1 in step 4. Routing stays between 4 and 7% of the step at every batch size. Attention grows to 22% at batch 256, when 256 KV caches are read.

What surprised me:

- At batches 16 and 64 the experts took less time than the roofline allows for uniform routing (4,650 against 5,573 µs, and 6,333 against 8,515 µs). Reading the weights of 82 or 126 experts per layer that fast would need more than the H100's 3.35 TB/s; at that rate, 4,650 µs covers at most 69 experts per layer and 6,333 µs at most 94. So the batch hit fewer distinct experts than independent uniform choices would. Whether the router favours some experts or the sequences' tokens are alike (they are random token ids), I can't tell without logging the experts, which step 5 doesn't. At batch 256, `fused_moe_kernel` alone took 8,429 µs, which for all 128 experts in every layer would mean 3.44 TB/s, above the datasheet's peak. Lab 01's attention kernel on an H100 reached about 3.06 TB/s ([labs/01-gpu/README.md](../01-gpu/README.md)); at that rate 8,429 µs covers about 114 experts per layer, so even 256 sequences didn't hit every expert of every layer.
- FP8 itself costs time at small batches. Quantizing activations to FP8 before each matmul (`per_token_group_quant_8bit` and FlashInfer's `scale_1x128_kernel`) took 458 µs of the 4.20 ms step at batch 1, 11%. The q, k, v and o projections took 662 µs (FlashInfer's `fp8_gemm_kernel_swapAB`, the kernel that needed `nvcc`; from batch 64 on, DeepGEMM's `sm90_fp8_gemm_1d2d_impl` runs them instead). A GEMM that runs 48 times per step (`nvjet_sm90_tst_64x8...`, 236 µs) is, by its count and size, probably the router's matmul, and one that runs once (215 µs) probably the output head; their names don't say.

What it leaves out: the profiler adds some overhead to every kernel launch, which is why the step time comes from runs without it. Kernels are sorted by name only; a kernel that does two jobs counts for one. torch.compile fused each layer's q and k norms with the rotary embedding into Triton kernels with "rotary" in their names, so that fused work is counted as attention. It also fused the residual add and RMSNorm with neighbouring ops into kernels named after them (`triton_red_fused_fused_add_rms_norm_moe_forward_0`, `..._flashinfer_deepgemm_blockscale_gemm_fused_add_rms_norm_1`); my first classifier put those in experts and attention by the words "moe" and "flash" in their names, and now puts them in other (the split above is the corrected one, redone with `--reclassify` from the saved kernel tables). One model, one context length (160 tokens on average), and only the MoE: I didn't profile the dense models, so the explanation of Qwen3-32B's slowdown at batch 256 in step 4 is untested.

#### Step 6 · Offloading

Status: ran on 31 December 2026 on one H100 80 GB with 26 vCPUs (an Intel Xeon Platinum 8481C); cloning and building llama.cpp took 273 seconds and the benchmark 56. Needs: one NVIDIA GPU with 24 GB or more, the CUDA toolkit (`nvcc`), `make` and Linux. Run: `./run.sh step6`

Check: `--n-cpu-moe N` keeps the expert weights of the first N layers on the CPU (`--cpu-moe` keeps all of them). Tokens/s should fall as N rises.

What it does: `step6.py` clones llama.cpp at release b13331, builds `llama-bench` with CUDA for the GPU it finds (a few minutes), and downloads Qwen's 4-bit GGUF of Qwen3-30B-A3B (Q4_K_M). One llama-bench run then measures N = 0, 8, 16, 24, 32, 40 and 48 with `-ngl 99 -ncmoe N`: the whole model is on the GPU except the expert weights of the first N of its 48 layers, which stay in CPU memory and run on the CPU. Each N gets a 512-token prompt test and a 128-token generation test, three times each. llama-bench has `-ncmoe` but no `--cpu-moe`; N = 48 is the same thing for this model. I checked how llama-bench applies the option in its source (links in NOTES.md).

How it is checked: generation must not get faster by more than 5% from one N to the next, and N = 48 must be slower than N = 0. The check uses generation, where every token runs the experts of every layer; I expected prompt processing to fall less, because llama.cpp can copy CPU weights to the GPU for a large batch. The tests check reading llama-bench's JSON (without the model's path, which names the home folder), the command and the check.

Result (`results/step6_offload.json`): the check passed. llama-bench used 13 CPU threads and its default flash-attention setting (auto), on the 18.6 GB Q4_K_M model. Each number is the mean of three runs; for generation their standard deviation was at most 0.73 tokens/s:

| Layers with experts on the CPU (N) | Generation, tokens/s | Prompt processing, tokens/s |
|---|---|---|
| 0 | 313.8 | 10,096 |
| 8 | 193.2 | 1,487 |
| 16 | 136.4 | 901 |
| 24 | 107.1 | 634 |
| 32 | 88.5 | 524 |
| 40 | 74.7 | 440 |
| 48 | 64.6 | 379 |

![Generation and prompt processing speed as more layers keep their experts on the CPU](results/step6_offload.png)

What this shows: every layer whose experts move to the CPU costs speed, and the first ones cost the most. Keeping the first 8 of 48 layers' experts on the CPU cuts generation from 313.8 to 193.2 tokens per second, 38% fewer; all 48 (what `--cpu-moe` does) leave 64.6, about a fifth. Each extra 8 layers costs less than the last in tokens per second, because the time per token grows by roughly the same amount each time (from 3.2 ms per token at N = 0 to 5.2, 7.3, 9.3, 11.3, 13.4 and 15.5 ms) and tokens per second is its inverse. So for a model that doesn't fit on a GPU, offloading the experts of all layers still gives about 65 tokens per second here, with the attention and the rest on the GPU.

What surprised me: prompt processing falls far more than generation, not less. With the experts of only 8 layers on the CPU it drops from 10,096 to 1,487 tokens per second, to 15%, while generation keeps 62%. I haven't measured why. My guess is that for a 512-token batch llama.cpp copies those layers' expert weights to the GPU on every pass, and that copy over PCIe takes longer than the matmuls it moves to the GPU. llama.cpp's CUDA backend does take over an op whose batch is at least 32 rows (`GGML_OP_OFFLOAD_MIN_BATCH`, default 32) even when its weights are in CPU memory (`ggml_backend_cuda_device_offload_op` in [ggml/src/ggml-cuda/ggml-cuda.cu at b13331](https://github.com/ggml-org/llama.cpp/blob/b13331/ggml/src/ggml-cuda/ggml-cuda.cu)), so a prompt test would copy the weights and a generation test (one row) would not. A rough check of the size, not a measurement: N = 8 adds 0.29 s per 512-token prompt (0.34 s against 0.05 s), and 8 of 48 layers' experts are about 2.9 GB of the 18.6 GB file if every layer's experts are the same size, which would be a copy at about 10 GB/s. Running llama-bench again with `-nopo 1` (`--no-op-offload`), which keeps those matmuls on the CPU, would test the guess; I haven't. Also, at N = 0 llama.cpp's 4-bit model generates 313.8 tokens per second, more than vLLM's FP8 model at batch 1 in step 4 (238 tokens/s); the two use different formats, engines and contexts, so this is not a fair comparison of the engines.

What it leaves out: one quantization and one machine's CPU; the result depends on the CPU and its memory as much as on the GPU. I didn't measure GPU memory, which is what offloading is for. llama.cpp's other offload knobs (`--override-tensor` patterns, `--moe-cache-mib`) are not tried.

#### Step 7 · Is routing predictable?

Status: ran on 31 December 2026 on one H100 80 GB: 90 seconds to load OLMoE, 11 to record the routing of 65,536 tokens, 23 to train the 31 probes. Needs: an NVIDIA GPU with 24 GB or more on Linux, or a Mac with enough memory for OLMoE in bfloat16 (`./run.sh step7 --device mps`, not tried). Run: `./run.sh step7`; `./run.sh step7 --smoke` runs every part on a tiny random OLMoE on the CPU in a few seconds, writing to `outputs/`

Check: Compare against two baselines: always predicting the most popular experts, and copying layer N's choice. The probe is only interesting if it beats both.

What it does: step 2's logs keep only the chosen experts, not the hidden states a probe learns from, so step 7 records both again for OLMoE-1B-7B-0924, in PyTorch with transformers and in bfloat16. `probe.py` puts a forward hook on every layer's router (`mlp.gate`), which sees the router's input and the 8 experts it returns. The text is step 3's four domains, windows of 512 tokens after the 8 per domain that step 2 used: 24 windows per domain for training and the next 8 for testing, 49,152 and 16,384 tokens. For each pair of layers N and N+1, a linear probe maps layer N's router input (2,048 numbers) to 64 scores and is trained (500 AdamW steps of 1,024 tokens) so that its softmax matches layer N+1's 8 experts. Its top 8 on the test tokens give the top-8 recall. The baselines on the same tokens: the 8 experts layer N+1 chose most often in training, layer N's 8 ids, and one I added, a table from the training tokens of which layer-N+1 experts go with which layer-N experts. Layer N's ids are a weak baseline, since expert 5 of one layer has nothing to do with expert 5 of the next; it is the brief's. The hidden state is layer N's router input because it exists when layer N's experts start, the time a system that prefetches experts (the brief's Edge0) has to fetch the next layer's.

How it is checked: every token must log 16 × 8 expert ids, 8 different ones per layer. A probe of the same kind that predicts layer N's own experts must reach a recall of at least 0.7: the router is a linear map of that same input, so a probe that can't learn it is broken. The bar is not higher because with 64 experts many tokens have a near-tie for 8th place, which a probe estimated from 49,152 tokens gets partly wrong even when the routing is exactly linear (NOTES.md). The course's comparison, whether the probe beats both baselines, is the result, not a check. The tests check that the hooks record what each layer's experts receive and the router's real input, that they leave the model's output unchanged, recall, the baselines, that the probe recovers an exactly linear router, and the whole comparison on a tiny random OLMoE.

Result (`results/step7_probe.json`): both checks passed. Every token logged 16 × 8 expert ids, and the same-layer probes reached a recall between 0.825 and 0.901 (the first is layer 1, and layer 0's is 0.831). Top-8 recall on the 16,384 test tokens, where chance is 8/64 = 0.125:

| Layers | Probe | Probe, training tokens | Co-occurrence (mine) | Most popular | Copy layer N | Same-layer probe at N+1 |
|---|---|---|---|---|---|---|
| 0 → 1 | 0.735 | 0.778 | 0.363 | 0.276 | 0.128 | 0.825 |
| 1 → 2 | 0.786 | 0.842 | 0.416 | 0.296 | 0.137 | 0.834 |
| 2 → 3 | 0.809 | 0.858 | 0.487 | 0.265 | 0.102 | 0.851 |
| 3 → 4 | 0.806 | 0.862 | 0.524 | 0.320 | 0.126 | 0.847 |
| 4 → 5 | 0.818 | 0.873 | 0.544 | 0.302 | 0.149 | 0.851 |
| 5 → 6 | 0.839 | 0.893 | 0.571 | 0.375 | 0.133 | 0.864 |
| 6 → 7 | 0.844 | 0.897 | 0.571 | 0.346 | 0.105 | 0.866 |
| 7 → 8 | 0.860 | 0.907 | 0.616 | 0.346 | 0.088 | 0.879 |
| 8 → 9 | 0.868 | 0.914 | 0.633 | 0.351 | 0.115 | 0.886 |
| 9 → 10 | 0.867 | 0.911 | 0.644 | 0.319 | 0.114 | 0.887 |
| 10 → 11 | 0.876 | 0.920 | 0.659 | 0.365 | 0.183 | 0.894 |
| 11 → 12 | 0.874 | 0.921 | 0.643 | 0.366 | 0.104 | 0.893 |
| 12 → 13 | 0.863 | 0.913 | 0.617 | 0.323 | 0.155 | 0.882 |
| 13 → 14 | 0.868 | 0.920 | 0.630 | 0.357 | 0.121 | 0.883 |
| 14 → 15 | 0.887 | 0.935 | 0.663 | 0.369 | 0.128 | 0.901 |

The last column is the same-layer probe for layer N+1: what a linear probe gets from that layer's own router input, which comes one layer later.

![Top-8 recall of the probe and the three baselines, by layer](results/step7_probe.png)

What this shows: routing is predictable one layer ahead, and the probe is interesting by the brief's test: it beats both baselines in all 15 pairs of layers, by a wide margin. It finds 0.735 of layer 1's experts from layer 0, rising to 0.887 of layer 15's from layer 14, about 7 of the 8. The most popular experts give 0.265 to 0.375, and copying layer N's ids gives 0.088 to 0.183, around chance, as expected for ids that mean nothing across layers. My co-occurrence baseline, which uses only layer N's chosen experts, gets 0.363 to 0.663, so a good part of the next layer's choice follows from this layer's, and the hidden state adds the rest. For a system that fetches experts one layer ahead (the brief's Edge0), this means most fetches would be the right ones, with a linear map of 131,072 weights per layer.

What surprised me: from layer 7 on, predicting the next layer's experts from this layer's router input is almost as good as predicting them from the next layer's own router input, within 0.02 of recall (for example 0.887 against 0.901 at layer 15). The hidden state changes little from one layer's router to the next, so in the deeper layers, waiting one more layer for the real input raises recall by less than 0.02. Early layers differ more (0.735 against 0.825 for layer 1). The probes recall 0.04 to 0.06 more on their own training tokens than on the test tokens, so they overfit a little.

What it leaves out: one model (OLMoE, not the brief's Qwen3-30B-A3B), and routing in bfloat16, close to but not the same as step 2's 4-bit routing. One kind of probe (linear) from one layer back; deeper probes or more layers of context might predict more. Recall counts how many of the 8 experts are found, not how much of a layer's work they carry (the router's weights), and I didn't build a prefetcher to see what a recall of 0.87 saves.

### Tier 2 · One 8×H100 node

#### Stretch · Tensor against expert parallelism

Status: ran on 2 January 2027 on one rented node of 8 H100 80 GB (Google Cloud `a3-highgpu-8g`, spot, us-central1-a, NVLink between every pair of GPUs): 0.80 machine-hours, about $42.15 at $52.70 an hour, after a dry run on two L4s (`g2-standard-24`, 0.29 hours, about $0.34) (`results/gpu_runs.json`). Every check passed. Needs: 8 NVIDIA GPUs of 80 GB on one Linux machine, room for the 230 GB model (in RAM or on disk), the CUDA toolkit (`nvcc`) and Nsight Systems. Run: `./run.sh tier2 --download`, then `./run.sh tier2`; `./run.sh tier2 --plan` and `--reanalyze` work on a laptop

Check: The brief gives no check line for Tier 2; its success criterion is being able to say what fraction of a decode step is communication under expert parallelism. The step checks that the server counted exactly the tokens asked for in every request, that the traced steps were all decode steps and each GPU ran the same batch in every one of them (the whole batch of 64 with tensor parallelism, shares adding up to 64 with data parallelism), that each GPU ran its kernels on one CUDA stream, and that the traced step is within 15% of the time per output token measured without the profiler.

The model is not the brief's. The brief names MiniMax M3 in FP8 at about 230 GB. On the Hub, MiniMax M3 is a 427B-parameter model (854 GB in bfloat16), and its only 8-bit checkpoint is in MXFP8 (444 GB), a format the H100 has no tensor cores for; vLLM 0.36.0's own recipe for it doesn't list the H100 as tested. 230 GB is the size of MiniMax's M2 series, so I used its latest release, [MiniMax-M2.7](https://huggingface.co/MiniMaxAI/MiniMax-M2.7): 229.5B parameters, about 10B of them used per token, 62 layers of 256 experts with 8 per token, in MiniMax's own block-FP8 checkpoint (like Tier 1's Qwen3 models), 230.1 GB. It fits 8 GPUs with 29 GB of weights each. NOTES.md has the details.

#### Setup and running

Tier 2 runs in Tier 1's environment (`tier1/`, vLLM 0.36.0), and `./run.sh tier2` first installs Nsight Systems 2026.5.2 with lab 01's script. On a machine with at least 400 GB free in `/dev/shm` (the a3-highgpu-8g has 1,842.6 GiB of RAM, by `results/tier2/download.json`), `run.sh` keeps the Hugging Face cache there, so no disk limits the download or the loading.

```bash
./run.sh tier2 --download      # MiniMax-M2.7, 230 GB, timed (results/tier2/download.json)
./run.sh tier2                 # the three layouts, one after another, with the trace
FLAB_SMALL=1 ./run.sh tier2    # the same with OLMoE-1B-7B on 2 small GPUs, writing to outputs/
./run.sh tier2 --reanalyze     # split the saved traces again (outputs/work/tier2/*.sqlite)
```

On Google Cloud, with `gpu/gcp.sh`:

```bash
MAX_RUN=3h gpu/gcp.sh create lab03t2 a3-highgpu-8g us-central1-a   # 8 H100s, spot
gpu/gcp.sh setup lab03t2
gpu/gcp.sh run lab03t2 03-moe tier2 --download
gpu/gcp.sh run lab03t2 03-moe tier2              # after the download has finished
gpu/gcp.sh log lab03t2 03-moe                    # until it says it wrote tier2_parallel.png
gpu/gcp.sh fetch lab03t2 03-moe
gpu/gcp.sh delete lab03t2
```

The download took 63 seconds, 3.67 GB/s (`results/tier2/download.json`), so renting a cheaper machine to download first would not have saved anything. Each layout starts its own server, and starting took 601, 1,171 and 280 seconds. vLLM's log (kept in each layout's file under `startup_lines`) says loading the weights took 17.35, 10.24 and 10.10 seconds, and initialising the engine (profiling, the KV cache, warm-up) 506.58, 1,115.82 and 222.86 seconds, of which torch.compile was 22 to 30 seconds. During tp8-ep's long start I saw `nvcc` processes running, which I take to be FlashInfer compiling its MoE kernels; I didn't log them. Start-up was over half of the machine time.

The dry run on two L4s (`FLAB_SMALL=1`, OLMoE as tp2, tp2-ep and dp2-ep) found two bugs in my trace reading before the H100 run, described under "What surprised me".

#### What it does

`tier2.py` serves MiniMax-M2.7 with `vllm serve`, three ways (`parallel.py` says more):

- **tp8**, tensor parallelism: every weight matrix is cut in 8, each expert too. Each layer ends attention and the MoE with an all-reduce that adds up the 8 GPUs' partial results.
- **tp8-ep**, `--tensor-parallel-size 8 --enable-expert-parallel`: attention as in tp8, but each GPU holds 32 of the 256 experts whole. Every GPU already has every token after attention's all-reduce, so nothing is dispatched; an all-reduce adds up the experts' outputs, and that is the combine.
- **dp8-ep**, `--data-parallel-size 8 --enable-expert-parallel`: each GPU runs attention for its own requests with a full copy of the attention weights, and holds 32 experts. Before the experts an all-gather gives every GPU every GPU's tokens (the dispatch); after them a reduce-scatter adds up the outputs and gives each GPU back its own tokens (the combine). On an H100 node vLLM 0.36.0 does dispatch and combine this way by default (its `allgather_reducescatter` backend).

For each layout the server starts under Nsight Systems (`nsys`), which records nothing until vLLM's profiler starts. A client in plain Python (`parallel.stream_completion`) sends C requests at once, for C from 1 to 256, each a prompt of 128 random token ids and exactly 256 generated tokens (greedy, end-of-text ignored), streamed, three times after a warm-up at the same C. Tokens per second is all generated tokens over the time from the first request to the last token. Time per output token (TPOT) is each request's time from its first to its last token over its 255 later tokens; the table gives the median request, and each point the median of three runs. Cost is the node's $52.70 an hour over its tokens per hour.

Then 64 requests go in at once, and when every one has its first token, the client asks the server to profile the next 24 engine steps. Each of the 8 GPU workers calls `cudaProfilerStart`, marks each step with an NVTX range, and calls `cudaProfilerStop`; `nsys` follows the workers and records every kernel, also inside CUDA graphs. After the server stops, `parallel.read_trace` reads the SQLite export: for each GPU its kernels, the CUDA streams they ran on, and which step launched each one. The first traced step is left out, because it holds the profiler's start: on tp8's GPU 0 its communication kernels ran several times longer than in the steps after it. That leaves 22 steps per GPU. `parallel.gpu_steps` then sorts each GPU's kernels by role. In dp8-ep an all-gather is the dispatch and a reduce-scatter the combine. In tp8 and tp8-ep an all-reduce that follows the experts' kernels is the combine. Every other communication is "other": attention's all-reduce, MiniMax's q and k norm (which adds up sums of squares across GPUs), and gathering the logits. A step runs from its first kernel to the next step's.

Every GPU ran all its kernels on one CUDA stream, yet kernels overlap in the trace. That is programmatic dependent launch (PDL) on the H100: vLLM lets a kernel start before the one ahead of it on the stream has finished, and the new kernel then waits on the GPU until its inputs are ready. So a kernel's start-to-end time can include waiting for the kernel before it, and adding those times counts some time twice. The step therefore counts time two ways. "Kernel time" is each kernel's start to end. "Stream order" (`parallel.stream_order`) charges each kernel only from the moment the kernel that finished just before it finished, to its own end; those charges don't overlap, and with the time no kernel ran they add up to the step.

#### Result

`results/tier2_parallel.json`, one file per layout in `results/tier2/` with every run, the kernels vLLM chose (`log_lines`), its start-up and memory lines (`startup_lines`) and each GPU's trace (every kernel of GPU 0 under `all_kernels`). The three servers' KV caches held 1,544,192 tokens (tp8), 1,552,384 (tp8-ep) and 79,360 per GPU (dp8-ep), against 98,304 for 256 requests of 384 tokens.

Throughput of the whole node and TPOT (median request), and dollars per million generated tokens at $52.70 an hour:

| Concurrent requests | tp8 tokens/s | tp8-ep tokens/s | dp8-ep tokens/s | tp8 TPOT | tp8-ep TPOT | dp8-ep TPOT | tp8 $/M | tp8-ep $/M | dp8-ep $/M |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 185 | 160 | 110 | 5.35 ms | 6.20 ms | 8.93 ms | 79.28 | 91.61 | 132.58 |
| 8 | 979 | 897 | 685 | 7.57 ms | 8.52 ms | 11.43 ms | 14.95 | 16.33 | 21.39 |
| 32 | 2,683 | 2,512 | 2,052 | 11.39 ms | 12.26 ms | 14.94 ms | 5.46 | 5.83 | 7.13 |
| 64 | 4,325 | 4,303 | 3,767 | 14.10 ms | 14.20 ms | 16.25 ms | 3.39 | 3.40 | 3.89 |
| 128 | 6,431 | 6,607 | 6,236 | 18.73 ms | 18.35 ms | 19.41 ms | 2.28 | 2.22 | 2.35 |
| 256 | 10,017 | 10,847 | 11,065 | 23.15 ms | 21.38 ms | 21.20 ms | 1.46 | 1.35 | 1.32 |

One decode step at 64 concurrent requests, from the trace. Each number is the median across the 8 GPUs of that column, so a row need not add up. Communication in stream order first, then the communication kernels' own time:

| Layout | Step | Dispatch, stream order | Combine, stream order | Other communication, stream order | All communication, stream order | All communication kernels, start to end | No kernel running |
|---|---|---|---|---|---|---|---|
| tp8 | 13.67 ms | none | 0.55 ms (4.0%) | 0.99 ms (7.2%) | 1.54 ms (11.3%) | 1.99 ms (14.6%) | 0.51 ms (3.8%) |
| tp8-ep | 14.12 ms | none | 1.58 ms (11.2%) | 0.99 ms (7.0%) | 2.56 ms (18.2%) | 4.19 ms (29.7%) | 0.56 ms (4.0%) |
| dp8-ep | 16.08 ms | 1.16 ms (7.2%) | 1.83 ms (11.4%) | none | 2.99 ms (18.6%) | 2.99 ms (18.6%) | 0.89 ms (5.5%) |

Across the 8 GPUs, communication in stream order took 11.1 to 12.3% of the step in tp8, 17.1 to 18.7% in tp8-ep and 17.9 to 19.2% in dp8-ep. The traced steps were 0.97, 0.99 and 0.99 times the TPOT the sweep measured at 64 requests without the profiler, so tracing changed the step little.

![Throughput and TPOT of the three layouts by concurrency, and the communication in one decode step at 64 requests (median across the 8 GPUs; hatched: kernel time, start to end; plain: stream order). tp8's experts run a different kernel from the expert-parallel layouts' (see below).](results/tier2_parallel.png)

What this shows: the answer to criterion 11 is a little under a fifth. With data-parallel attention and expert parallelism, where tokens really are dispatched to the experts' GPUs and combined back, the all-gather and the reduce-scatter took 18.6% of a decode step at 64 requests (2.99 of 16.08 ms), and no other kernel ran while they did, so both ways of counting agree. Each is one small collective per layer: 62 all-gathers of 18.8 µs and 62 reduce-scatters of 29.5 µs per step (medians across the GPUs). At 8 tokens per GPU the data they move is small (a reduce-scatter of 64 tokens of 3,072 bfloat16 values is 393 KB), so I read these times as mostly the fixed cost of a collective and waiting for the slowest GPU, not bandwidth; I didn't measure that split. With tensor-parallel attention and expert parallelism (tp8-ep) there is no dispatch, and communication took 18.2% of the step in stream order, about the same share.

Communication is not the whole difference in speed between the layouts. At 64 requests dp8-ep's step is 2.41 ms longer than tp8's, and on GPU 0 (`all_kernels` in the layout files) about 1.1 ms of that is work that data parallelism does not split: each GPU runs the whole attention projections for its own requests (the q, k, v and o matmuls take 1.42 ms per step, against 0.57 ms for tp8's eighths) and the whole output head (0.43 ms, against 0.17 ms for tp8's slice and its gather). At one request tensor parallelism is fastest (5.35 ms per token against 6.20 for tp8-ep and 8.93 for dp8-ep); with data parallelism one GPU then does the request's whole attention while the other seven wait at each layer's dispatch, which I think is most of the gap, though I traced only 64 requests. As the batch grows the three come together, and at 256 requests the expert-parallel layouts are ahead: dp8-ep makes 11,065 tokens per second and tp8-ep 10,847, against 10,017 for tp8, 10% and 8% more, and the cheapest is $1.32 per million tokens. Part of that lead may be the expert kernel rather than the layout: tp8's experts run a different, untuned kernel (next section).

What surprised me:

- Pure tensor parallelism ran. vLLM's own recipe for MiniMax-M2.7 says TP8 fails, because each GPU's slice of an expert (1,536 / 8 = 192 rows) is not a whole number of the checkpoint's 128 x 128 FP8 blocks. vLLM 0.36.0 cuts the scales into 64 x 64 blocks instead and runs the experts with its Triton kernel (its log: "FP8 MoE block scales refined from [128, 128] to [64, 64]"), without tuned settings for that shape (its log warns of it). The expert-parallel layouts use FlashInfer's kernels with whole experts (`log_lines`). On GPU 0 at 64 requests, tp8's expert kernel took 7.81 ms per step, and tp8-ep's two expert matmul kernels (by their shapes) 6.75 ms. So some of the differences in the first table come from the kernels, not the layouts.
- Start-to-end kernel times overstate the tensor-parallel layouts' communication. In tp8-ep the combine's kernels run 3.02 ms per step from start to end, but only 1.58 ms in stream order. The combine runs in FlashInfer's fused all-reduce kernels (`twoshotAllreduceKernel`, then `rmsNormLamport`), and under PDL the kernels after it start while it is still running and wait for it. On GPU 0 most of the overlap is with kernels that started after the all-reduce did, not before it, so the all-reduce doesn't start early and wait; its successors do. Those kernels' own start-to-end times count that waiting too, which is why kernel times add up to more than the step. In dp8-ep, NCCL's kernels overlap nothing.
- `rmsNormLamport` does more than communicate. In tp8 and tp8-ep vLLM fuses each all-reduce with the RMSNorm after it (its log: "Enabled custom fusions: norm_quant, act_quant, allreduce_rms"), and I count that whole kernel as communication; dp8-ep has no such fusion (its log lists only norm_quant and act_quant) and runs its norms as separate compute kernels. So the tensor-parallel layouts' communication includes their norms, a small amount of compute.
- Two bugs in my first trace reading, found on the L4 dry run. nsys numbers the calls that launch kernels per process, so matching kernels to launches by that number alone mixes up the workers and counted too many steps, until `read_trace` also matched the process. And MiniMax's q and k norm adds up sums of squares across GPUs at the start of attention; by position it looked like the previous layer's combine until I counted it as attention's.
- The dp8-ep servers kept far less KV cache: 79,360 tokens per GPU, 634,880 in all, against about 1.55 million for the tensor-parallel layouts. It is memory, not where the heads sit. vLLM's log (`startup_lines`) shows about 50 GB available for the KV cache on each GPU with tp8 and tp8-ep (49.98 and 50.26 GiB) and 39.07 GiB with dp8-ep, whose GPUs reserved 8.29 GiB for peak activations (against 0.72 for tp8) and 4.23 GiB for CUDA graphs (against 0.78), and hold their own copy of the attention weights. It was plenty here, but for long contexts it matters.

What it leaves out: one model and one engine (vLLM, not SGLang), one prompt length and one output length, random token ids as prompts (which may route differently from text), and one trace at one concurrency. The sweep's server ran under `nsys` with nothing recorded; I didn't measure the same layout without it, but the traced step matches the measured TPOT within 3%. Stream order is one way to split overlapping kernels: a kernel waiting for the all-reduce is charged as compute for the part of its wait after the all-reduce ended, and the all-reduce itself as communication while it waits for the slowest GPU; I didn't separate waiting from moving data. I didn't try vLLM's other dispatch backends (DeepEP is not installed; `alltoall_batched` sends each token only to the GPUs that hold its experts), expert load balancing, or dp8-ep with two tensor-parallel GPUs per data-parallel rank.

## Lab checks

The course's success criteria for the whole lab.

- [x] 8. Bias balancing reaches similar loss with a flatter expert load than the auxiliary loss, or you can explain why it does not. Step 1: validation loss 2.0471 against 2.0587, with MaxVio 0.052 against 0.073.
- [x] 9. Your heatmaps support a claim about specialization and include at least one result that contradicts it. Step 3: OLMoE routes by domain, more so in deeper layers; but in 15 of 16 layers the token still counts for more than the domain.
- [x] 10. You can name the batch size where the MoE becomes cheaper per token than the dense model of equal total size, and explain it with the roofline. Step 4: there is no such batch size between 1 and 256, because the MoE is cheaper than Qwen3-32B at every one, 29% of its cost per token at batch 1 and 60% at batch 64, where the gap is narrowest. The roofline explains the narrowing: as the batch grows, a step hits more of each layer's 128 experts (by the uniform estimate, 126 at batch 64; step 5's timings allow at most about 94), so the MoE's bytes per step grow toward Qwen3-32B's. Qwen3-4B is cheaper than the MoE at every batch size. NOTES.md explains why the criterion and step 4's check don't agree.
- [x] 11. Tier 2: you can say what fraction of a decode step is communication under expert parallelism. With MiniMax-M2.7 on 8 H100s and vLLM's data-parallel attention with expert parallelism (dp8-ep), the dispatch (an all-gather) and the combine (a reduce-scatter) took 18.6% of a decode step at 64 concurrent requests: 1.16 and 1.83 ms of 16.08 ms (medians across the 8 GPUs), with no other kernel running beside them. With tensor-parallel attention and expert parallelism (tp8-ep) there is no dispatch, and communication took 18.2% of the step when each kernel is charged in stream order (17.1 to 18.7% across GPUs); its kernels' start-to-end times add up to 29.7%, because under programmatic dependent launch they overlap the kernels after them.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 156, and they take about 5 seconds. They download nothing and need no trained model and no GPU. Against the starter, the 80 that test the TODO functions fail until you write them. They check:

- The MoE layer (`moe.py`): SwiGLU against its formula; that top-k picks on score plus bias while the gate weights use the scores alone and add up to 1; that a balanced layer gives each expert k/E of the tokens, 2 of 8 giving a quarter; MaxVio; the balancing loss and its gradient worked out by hand, that its gradient is zero when the load is even, and that it is 1 for uniform scores and larger for skewed ones; that the bias update moves towards balance; that the layer gives the same output as one token at a time through its chosen experts, for each balancing method, with padding of 1, 4 and 128 rows and with no shared expert.
- The course's check for step 1: with bias balancing the gradients are the same at an auxiliary-loss weight of 0.01 and of 100, and equal to those of the language-model loss alone, so no balancing loss enters them; with the auxiliary loss it does; the bias is a buffer, not a parameter, so no optimizer step touches it, and the balancing update changes the bias and nothing else; the other methods leave the bias at zero; and bias balancing flattens a router that sends most tokens to one expert, to a MaxVio below 0.3 in 300 steps. Also the model's shapes and parameter counts.
- Data (`data.py`, `corpus.py`): that the tokenizer round-trips text and ends each story with its end token; that batch targets are the inputs shifted by one and repeat with the same seed; that validation batches are consecutive windows and refuse too few tokens; that windows hold exactly the tokens asked for, refuse a domain that is too short, and give every domain the same number of tokens (the course's check for step 3); and how each domain's documents are read.
- The analysis (`analysis.py`): usage shares, the overlap of two usages, domain similarity, split halves, and the same-token test on made-up routing that follows the token, and on routing that follows the domain.
- Tier 1 (`tests/test_tier1.py`): that the three Qwen3 shapes give the Hub's parameter counts and the roles the brief gives them; the expected number of experts hit against a simulation; the decode-step and cost arithmetic, the roofline and the crossovers; that the nvcc lookup follows FlashInfer's order (the cause of the first GPU run's failure); step 4's check on made-up numbers, passing and failing; the kernel classifier on names from vLLM's source and on torch.compile's fused kernels from the H100 run, reading a trace, the difference of two traces and step 5's check; reading llama-bench's output without its paths, its command and step 6's check; and for step 7, on a tiny random OLMoE from transformers, that the router hooks record the experts each layer really runs and its router's real input and leave the output unchanged, plus top-k recall, the baselines, that the probe recovers an exactly linear router, and the whole comparison.
- Tier 2 (`tests/test_tier2.py`): the layouts' flags and the server and nsys commands; that the model fits the node; the request fields (exactly the tokens asked for, greedy, counted); the benchmark client against a fake streaming server on localhost, including events cut across two chunks, a batch sent at once and the hook that starts the profiler once every request is decoding; the TPOT, throughput and cost arithmetic; reading the KV cache sizes, the chosen kernels and the first rank's start-up and memory lines from a vLLM log without paths; which kernels are communication and their roles in each layout (including MiniMax's q/k norm all-reduce, and a step's first all-reduce); stream-order charging, including a kernel launched early that waits for a combine; a decode step split into roles; reading a made-up nsys export with two processes whose correlation ids overlap; and that a re-analysis keeps the environment the numbers were measured in.
- The committed results: that the bias run of step 1 recorded no balancing loss in its gradient, that every layer's load adds up to k, that step 2 logged 128 expert ids per token with shares averaging 1/8 in every layer, that step 3 used the same number of tokens per domain, that every result file records its environment, and that Tier 1's files cover every model, batch size and setting and record the checks passing (step 4's two checks with no batch waiting for KV cache, step 5's two checks with CUDA graphs on, step 6's check with no file path kept, step 7's probe check), and that Tier 2's files cover all three layouts and six concurrencies with every trace check passing (including one CUDA stream per GPU and the same batch in every traced step), three runs per point with a median of at least 255 text events per request (the token counts themselves were checked during the run), stream-order times and idle time that fill each GPU's step, dispatch only under dp8-ep, and the H100 node recorded as the machine.
- That no result file, in `results/` or its subfolders, contains a home folder path, or the user or machine name of the computer running the tests (names of five letters or more, as whole words), and that every starter module imports.

On a Mac with Apple silicon, `uv run pytest -m mac` runs 7 more tests of the router recorders in `routing.py`, on a tiny OLMoE with random weights: that the recorders leave the model's output unchanged, that the experts they record are the ones each layer then runs (the course's "hook every router"), that they are ordered by probability and in token order, that a reference router equal to the model's agrees on every expert, and that installing them twice doesn't wrap a router twice. `scripts/run_all.sh` runs these on a Mac.

Nothing in the tests runs vLLM, llama.cpp, Nsight Systems or the real OLMoE; the GPU runs did, and the tests check their result files.

## Results

| File | From |
|---|---|
| `step1_aux.json`, `step1_bias.json`, `step1_none.json` | Step 1, one file per balancing method |
| `step1_balance.json`, `step1_load_histograms.png`, `step1_training.png` | Step 1, comparing the methods |
| `step2_routing.json`, `step2_load.png` | Step 2 |
| `step3_specialization.json`, `step3_usage.png`, `step3_claims.png`, `step3_domain_experts.png` | Step 3 |
| `step4/<model>.json`, `step4_serving.json`, `step4_serving.png` | Step 4 (Tier 1) |
| `step5/batch-<B>.json`, `step5_profile.json`, `step5_profile.png` | Step 5 (Tier 1) |
| `step6_offload.json`, `step6_offload.png` | Step 6 (Tier 1) |
| `step7_probe.json`, `step7_probe.png` | Step 7 (Tier 1) |
| `tier2/<layout>.json`, `tier2/download.json`, `tier2_parallel.json`, `tier2_parallel.png` | Tier 2 |
| `gpu_runs.json` | The machines, hours and cost of the Tier 1 and Tier 2 runs, written by hand from the run notes (it has no `environment` part) |

The trained models of step 1 and the converted OLMoE are not in `results/`. Step 1 doesn't save its models; step 2 saves the 4-bit OLMoE and the original routers in `outputs/work/`, which git ignores. Step 5's profiler traces (large, and full of local paths), step 6's llama.cpp build and Tier 2's Nsight Systems reports, their SQLite exports (about 200 MB each) and the server logs stay in `outputs/work/` too.

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 07
- nanoMoE: https://github.com/wolfecameron/nanoMoE
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- OLMoE-1B-7B-0924: https://huggingface.co/allenai/OLMoE-1B-7B-0924, and the OLMoE paper: https://arxiv.org/abs/2409.02060
- Qwen3-30B-A3B, the brief's model for steps 2 and 3: https://huggingface.co/Qwen/Qwen3-30B-A3B
- MiniMax-M2.7, Tier 2's model: https://huggingface.co/MiniMaxAI/MiniMax-M2.7, and MiniMax M3, the brief's: https://huggingface.co/MiniMaxAI/MiniMax-M3
- vLLM's guide to profiling with Nsight Systems, at v0.36.0: https://github.com/vllm-project/vllm/blob/v0.36.0/docs/contributing/profiling.md
- DeepSeek-V3 technical report (the router and both balancing methods, section 2.1.2): https://arxiv.org/abs/2412.19437
- Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (bias balancing and MaxVio): https://arxiv.org/abs/2408.15664
- mlx-lm: https://github.com/ml-explore/mlx-lm
- vLLM: https://github.com/vllm-project/vllm (v0.36.0), and its profiling guide: https://github.com/vllm-project/vllm/blob/v0.36.0/docs/contributing/profiling.md
- llama.cpp: https://github.com/ggml-org/llama.cpp (release b13331)
- Qwen3-4B and Qwen3-32B, step 4's dense models: https://huggingface.co/Qwen/Qwen3-4B, https://huggingface.co/Qwen/Qwen3-32B (served from their `-FP8` repos)
- MBPP: https://huggingface.co/datasets/google-research-datasets/mbpp
- WMT14: https://huggingface.co/datasets/wmt/wmt14
- MATH: https://huggingface.co/datasets/EleutherAI/hendrycks_math
