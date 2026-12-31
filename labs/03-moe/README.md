# Lab 03 · Build, route and serve an MoE

Course chapter 07, "Mixture of experts", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `moe`.

This lab builds a small mixture-of-experts model with two ways of balancing the experts, records which experts a real MoE picks for each token, and tests claims about what experts specialise in. On rented GPUs it measures when an MoE is really cheaper to serve than a dense model, and what expert offloading and expert parallelism cost.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac (M1 Pro, 16 GB) on 26 December 2026, in about 29 minutes for the three steps, not counting the first download of OLMoE. Every check passed. Steps 2 and 3 used OLMoE-1B-7B-0924 instead of the brief's Qwen3-30B-A3B, which needs a Mac with 32 GB or more.
- Tier 1 (steps 4 to 7) is written and has not run yet. It needs one rented GPU with 80 GB (an H100); the code's parts that need no GPU are tested on the CPU, and step 7 also has a `--smoke` run on a tiny random model. Tier 1 below says how to run it.
- Tier 2 is not written yet. It needs an 8×H100 node.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon. The brief's model for steps 2 and 3, Qwen3-30B-A3B, needs 32 GB or more; I used OLMoE-1B-7B on 16 GB, as the brief allows. | $0, 8–10 h |
| Tier 1 | One rented GPU with 80 GB: an H100 (Qwen3-30B-A3B and Qwen3-32B need 80 GB even in FP8). Steps 6 and 7 alone fit a 24 GB GPU. | 5–7 h, $15–30 |
| Tier 2 | One 8×H100 node. | 2–3 h, about $110–150 |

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

Tier 1 runs on rented hardware in its own environment, `tier1/`, because vLLM pins a different build of torch. The course names vllm 0.35.0 for Tier 1; I pinned 0.36.0, as labs 06 and 21 do (NOTES.md says why). Tier 2 (sglang 1.0.1 or vllm) is not written yet; [gpu/BACKLOG.md](../../gpu/BACKLOG.md) lists it.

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
| `probe.py` | Step 7: forward hooks on OLMoE's routers in transformers, the linear probe, the baselines and top-k recall | `RouterTap` (its hook), `recall_at_k`, `popular_baseline`, `train_probe` |
| `step1.py` to `step7.py` | Run a step: train, record or serve, print a table, check it, write the result files | none |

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

Status: not run yet, for all four steps. Needs: one NVIDIA GPU with 80 GB (an H100) on Linux, room for about 105 GB of downloads (the 200 GB disk `gpu/gcp.sh` gives a machine is enough), and the CUDA toolkit (`nvcc`) for steps 4, 5 and 6.

A first attempt on 31 December 2026, on one H100, stopped while vLLM was starting Qwen3-30B-A3B in step 4, before any measurement. vLLM 0.36.0 picks FlashInfer's FP8 block-scale GEMM for the models' q, k, v and o projections, and for small batches FlashInfer compiles that kernel with `nvcc` while the engine warms up. It looks for `nvcc` only through `CUDA_HOME` or `PATH`, and Google's Deep Learning VM image has the CUDA toolkit in `/usr/local/cuda` without either pointing there, so the compile found no `nvcc` and the engine stopped. `run.sh` now sets `CUDA_HOME=/usr/local/cuda` (and puts its `bin` on `PATH`) when that toolkit exists and `CUDA_HOME` is unset, and steps 4 and 5 check, before loading anything, that FlashInfer will find an `nvcc`, so a machine without one stops in seconds. I kept vLLM's choice of kernel rather than turning it off, so the measurement uses the kernels vLLM picks by default on an H100. NOTES.md has the details.

#### Setup and running

Tier 1 has its own environment in `tier1/` (pinned in `tier1/pyproject.toml` and `tier1/uv.lock`): vllm 0.36.0 with torch 2.14.0 (the CUDA build), transformers 5.27.1, numpy 2.4.6, matplotlib 3.11.2, huggingface-hub 2.8.0, pyarrow 27.0.0 and cmake 4.5.1 for building llama.cpp. `run.sh` installs it the first time a Tier 1 step runs, so there is nothing to do by hand; it only works on Linux.

What Tier 1 downloads, each pinned to a commit, into the Hugging Face cache: Qwen's FP8 checkpoints of [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) (32.5 GB), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-FP8) (5.2 GB) and [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B-FP8) (34.3 GB); Qwen's 4-bit GGUF of [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) (18.6 GB); and OLMoE-1B-7B-0924 in bfloat16 (13.8 GB). None of these repos is gated, so no Hugging Face token is needed. Step 6 also clones llama.cpp at release b13331 into `outputs/work/`.

```bash
./run.sh tier1                  # steps 4, 5, 6 and 7, one after the other
FLAB_SMALL=1 ./run.sh tier1     # the same at small sizes, as a dry run; writes to outputs/
./run.sh step4 --plan           # what a step would run (steps 4 to 7); works on a laptop
```

The first start-up of each model compiles kernels with `nvcc` (FlashInfer's GEMMs, DeepGEMM, Triton) and so takes several minutes longer than later ones; the compiled kernels are cached on the machine's disk. Every step saves its results as it goes (step 4 after each batch size, step 5 after each batch size, step 6 and step 7 when they finish) and skips what is already saved, so after a spot machine was taken back, the same command carries on. A dry run first catches a broken setup before the long run; it downloads the same models, so its downloads aren't wasted.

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

How long and how much: I haven't run it, so this is my estimate, not a measurement. Setup and the environment take a few minutes, the downloads about 105 GB, step 4 three vLLM start-ups and 27 timed batch sizes, step 5 one start-up and four profiled batch sizes, step 6 a CUDA build of llama.cpp and seven settings, step 7 a few minutes. I expect about 2 hours of machine time with the dry run, about $13 at the H100 spot price of $6.59 an hour in [gpu/README.md](../../gpu/README.md).

#### Step 4 · Fewer FLOPs ≠ cheaper

Status: not run yet. Needs: one NVIDIA GPU with 80 GB (an H100), Linux. Run: `./run.sh step4`

Check: At batch 1, the MoE reads only its active experts, so it should beat the dense model with the same total parameters. As batch grows, more experts are hit per step and the gap narrows.

What it does: `step4.py` serves three models with vLLM, one after another, each in its own process: Qwen3-30B-A3B (the MoE: 48 layers of 128 experts, 8 per token; 30.5B parameters, 3.3B of them used per token), Qwen3-4B (dense, about the MoE's active parameters) and Qwen3-32B (dense, about its total). All three are Qwen's own FP8 checkpoints, not bfloat16: in bfloat16, Qwen3-32B leaves too little memory on an 80 GB GPU for the KV cache of 256 sequences, where the sweep ends (NOTES.md has the numbers). For each batch size B from 1 to 256 (powers of 2), B requests go in at once, each a prompt of 128 random token ids and exactly 160 generated tokens (greedy, end-of-text ignored), three times after a warm-up, and the same with 32 generated tokens. Tokens/s is B × 160 divided by the median time of the long run. The decode step is the difference between the long and short runs' medians divided by 128 tokens, which cancels the prefill. Cost per million tokens is the GPU's price per hour (`FLAB_GPU_PRICE`, default $6.59, the H100 spot price) divided by the tokens it makes in an hour. vLLM runs with its defaults, except no prefix caching, a 1,024-token context limit and seed 0.

How it is checked: the course's check becomes two checks in `results/step4_serving.json`: at batch 1 the MoE's tokens/s is higher than Qwen3-32B's, and the ratio of the two is lower at some larger batch than at batch 1. The step also lists every batch size where the cheaper of the MoE and each dense model changes (criterion 10), and for each model and batch the roofline's least step time: the larger of the bytes it must read at 3.35 TB/s and its FLOPs at 1,979 TFLOP/s (the H100's FP8 peak). For the MoE, the bytes count the experts a batch is expected to hit if every token chose uniformly, which rises from 8 per layer at batch 1 towards all 128. The tests check the parameter counts against the Hub's, the experts-hit formula against a simulation, the step-time and cost arithmetic, and both checks on made-up numbers.

What it leaves out: one prompt length and one output length; real traffic has long prompts, whose prefill would take a larger share of the time. FP8 only, on one GPU. Requests arrive all at once, not as a stream; lab 06 measures serving under arrival rates.

#### Step 5 · Profile

Status: not run yet. Needs: one NVIDIA GPU with 80 GB (an H100), Linux. Run: `./run.sh step5`; `./run.sh step5 --reclassify` redoes the split on a laptop from the saved kernel tables, `--eager` turns CUDA graphs off

Check: The three parts plus everything else should add up to the measured step time within a few percent; if not, you are missing a category.

What it does: `step5.py` serves Qwen3-30B-A3B as in step 4, with vLLM's torch.profiler hooks turned on, for batches of 1, 16, 64 and 256. For each batch it first times decode steps without the profiler, the same way as step 4. Then it profiles the same batch twice through `LLM.start_profile`, skipping the first 8 engine steps (the prefill) and stopping after 8 and after 40 decode steps. The second trace minus the first, divided by 32, gives each GPU kernel's time in one decode step, with whatever happened once (starting and stopping the profiler) cancelled out. `profiling.py` sorts the kernels by name: experts (vLLM's Triton `fused_moe_kernel` and the activation between the two expert matmuls), routing (the top-k of the router's scores, sorting tokens by expert, adding up the experts' outputs), attention (the attention kernels, writing the KV cache, rotary embeddings) and other (the q, k, v and o projections, the output head, norms, FP8 quantization of activations, sampling). The router's own matmul has no name that says what it does, so it is counted in other. The names come from vLLM's source, read before any run; if they differ on the GPU, the result file keeps every kernel's name and time per step, and `--reclassify` sorts them again.

How it is checked: the brief's check, with "everything else" being the other kernels: all kernels together must come within 5% of the measured step time. If they come short, the GPU sat idle for part of the step, waiting for the CPU; the trace measures that idle time directly, and a second check asks whether kernels plus idle time match the step. The report also prints each part's roofline time (bytes at peak bandwidth, or FLOPs at peak rate) against its measured time, and the calls per step of the busiest kernels, which show whether the steps were counted right: the expert matmuls run twice per layer, 96 times a step. The tests check the classifier on kernel names from vLLM's source, reading a trace, the difference of two traces, and both checks on made-up traces.

What it leaves out: the profiler adds some overhead to every kernel launch, which is why the step time comes from runs without it. Kernels are sorted by name only; a kernel that does two jobs counts for one. One model, one context length.

#### Step 6 · Offloading

Status: not run yet. Needs: one NVIDIA GPU with 24 GB or more, the CUDA toolkit (`nvcc`) and Linux. Run: `./run.sh step6`

Check: `--n-cpu-moe N` keeps the expert weights of the first N layers on the CPU (`--cpu-moe` keeps all of them). Tokens/s should fall as N rises.

What it does: `step6.py` clones llama.cpp at release b13331, builds `llama-bench` with CUDA for the GPU it finds (a few minutes), and downloads Qwen's 4-bit GGUF of Qwen3-30B-A3B (Q4_K_M). One llama-bench run then measures N = 0, 8, 16, 24, 32, 40 and 48 with `-ngl 99 -ncmoe N`: the whole model is on the GPU except the expert weights of the first N of its 48 layers, which stay in CPU memory and run on the CPU. Each N gets a 512-token prompt test and a 128-token generation test, three times each. llama-bench has `-ncmoe` but no `--cpu-moe`; N = 48 is the same thing for this model. I checked how llama-bench applies the option in its source (links in NOTES.md).

How it is checked: generation must not get faster by more than 5% from one N to the next, and N = 48 must be slower than N = 0. Generation is the test that shows it, since every generated token runs the experts of every layer; prompt processing may not show it, because llama.cpp can copy CPU weights to the GPU for a large batch. The tests check reading llama-bench's JSON (without the model's path, which names the home folder), the command and the check.

What it leaves out: one quantization and one machine's CPU; the result depends on the CPU and its memory as much as on the GPU. llama.cpp's other offload knobs (`--override-tensor` patterns, `--moe-cache-mib`) are not tried.

#### Step 7 · Is routing predictable?

Status: not run yet. Needs: an NVIDIA GPU with 24 GB or more on Linux, or a Mac with enough memory for OLMoE in bfloat16 (`./run.sh step7 --device mps`, not tried). Run: `./run.sh step7`; `./run.sh step7 --smoke` runs every part on a tiny random OLMoE on the CPU in a few seconds, writing to `outputs/`

Check: Compare against two baselines: always predicting the most popular experts, and copying layer N's choice. The probe is only interesting if it beats both.

What it does: step 2's logs keep only the chosen experts, not the hidden states a probe learns from, so step 7 records both again for OLMoE-1B-7B-0924, in PyTorch with transformers and in bfloat16. `probe.py` puts a forward hook on every layer's router (`mlp.gate`), which sees the router's input and the 8 experts it returns. The text is step 3's four domains, windows of 512 tokens after the 8 per domain that step 2 used: 24 windows per domain for training and the next 8 for testing, 49,152 and 16,384 tokens. For each pair of layers N and N+1, a linear probe maps layer N's router input (2,048 numbers) to 64 scores and is trained (500 AdamW steps of 1,024 tokens) so that its softmax matches layer N+1's 8 experts. Its top 8 on the test tokens give the top-8 recall. The baselines on the same tokens: the 8 experts layer N+1 chose most often in training, layer N's 8 ids, and one I added, a table from the training tokens of which layer-N+1 experts go with which layer-N experts. Layer N's ids are a weak baseline, since expert 5 of one layer has nothing to do with expert 5 of the next; it is the brief's. The hidden state is layer N's router input because it exists when layer N's experts start, the time a system that prefetches experts (the brief's Edge0) has to fetch the next layer's.

How it is checked: every token must log 16 × 8 expert ids, 8 different ones per layer. A probe of the same kind that predicts layer N's own experts must reach a recall of at least 0.7: the router is a linear map of that same input, so a probe that can't learn it is broken. The bar is not higher because with 64 experts many tokens have a near-tie for 8th place, which a probe estimated from 49,152 tokens gets partly wrong even when the routing is exactly linear (NOTES.md). The course's comparison, whether the probe beats both baselines, is the result, not a check. The tests check that the hooks record what each layer's experts receive and the router's real input, that they leave the model's output unchanged, recall, the baselines, that the probe recovers an exactly linear router, and the whole comparison on a tiny random OLMoE.

What it leaves out: one model (OLMoE, not the brief's Qwen3-30B-A3B), and routing in bfloat16, close to but not the same as step 2's 4-bit routing. One kind of probe (linear) from one layer back; deeper probes or more layers of context might predict more.

### Tier 2 · One 8×H100 node

#### Stretch · Tensor against expert parallelism

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh tier2`

## Lab checks

The course's success criteria for the whole lab.

- [x] 8. Bias balancing reaches similar loss with a flatter expert load than the auxiliary loss, or you can explain why it does not. Step 1: validation loss 2.0471 against 2.0587, with MaxVio 0.052 against 0.073.
- [x] 9. Your heatmaps support a claim about specialization and include at least one result that contradicts it. Step 3: OLMoE routes by domain, more so in deeper layers; but in 15 of 16 layers the token still counts for more than the domain.
- [ ] 10. You can name the batch size where the MoE becomes cheaper per token than the dense model of equal total size, and explain it with the roofline. Tier 1, written, not run. Step 4 prints every batch size where the cheaper model changes, against both dense models, with the roofline's step times; NOTES.md explains why this criterion and step 4's check don't quite agree.
- [ ] 11. Tier 2: you can say what fraction of a decode step is communication under expert parallelism. Not run.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 117, and they take about 5 seconds. They download nothing and need no trained model and no GPU. Four of them check Tier 1's result files and skip until those are committed. Against the starter, the 64 that test the TODO functions fail until you write them. They check:

- The MoE layer (`moe.py`): SwiGLU against its formula; that top-k picks on score plus bias while the gate weights use the scores alone and add up to 1; that a balanced layer gives each expert k/E of the tokens, 2 of 8 giving a quarter; MaxVio; the balancing loss and its gradient worked out by hand, that its gradient is zero when the load is even, and that it is 1 for uniform scores and larger for skewed ones; that the bias update moves towards balance; that the layer gives the same output as one token at a time through its chosen experts, for each balancing method, with padding of 1, 4 and 128 rows and with no shared expert.
- The course's check for step 1: with bias balancing the gradients are the same at an auxiliary-loss weight of 0.01 and of 100, and equal to those of the language-model loss alone, so no balancing loss enters them; with the auxiliary loss it does; the bias is a buffer, not a parameter, so no optimizer step touches it, and the balancing update changes the bias and nothing else; the other methods leave the bias at zero; and bias balancing flattens a router that sends most tokens to one expert, to a MaxVio below 0.3 in 300 steps. Also the model's shapes and parameter counts.
- Data (`data.py`, `corpus.py`): that the tokenizer round-trips text and ends each story with its end token; that batch targets are the inputs shifted by one and repeat with the same seed; that validation batches are consecutive windows and refuse too few tokens; that windows hold exactly the tokens asked for, refuse a domain that is too short, and give every domain the same number of tokens (the course's check for step 3); and how each domain's documents are read.
- The analysis (`analysis.py`): usage shares, the overlap of two usages, domain similarity, split halves, and the same-token test on made-up routing that follows the token, and on routing that follows the domain.
- Tier 1 (`tests/test_tier1.py`): that the three Qwen3 shapes give the Hub's parameter counts and the roles the brief gives them; the expected number of experts hit against a simulation; the decode-step and cost arithmetic, the roofline and the crossovers; that the nvcc lookup follows FlashInfer's order (the cause of the first GPU run's failure); step 4's check on made-up numbers, passing and failing; the kernel classifier on names from vLLM's source, reading a trace, the difference of two traces and step 5's check; reading llama-bench's output without its paths, its command and step 6's check; and for step 7, on a tiny random OLMoE from transformers, that the router hooks record the experts each layer really runs and its router's real input and leave the output unchanged, plus top-k recall, the baselines, that the probe recovers an exactly linear router, and the whole comparison.
- The committed results: that the bias run of step 1 recorded no balancing loss in its gradient, that every layer's load adds up to k, that step 2 logged 128 expert ids per token with shares averaging 1/8 in every layer, that step 3 used the same number of tokens per domain, that every result file records its environment, and, once Tier 1 has run, that its files cover every model, batch size and setting.
- That no result file, in `results/` or its subfolders, contains a home folder path, or the user or machine name of the computer running the tests (names of five letters or more, as whole words), and that every starter module imports.

On a Mac with Apple silicon, `uv run pytest -m mac` runs 7 more tests of the router recorders in `routing.py`, on a tiny OLMoE with random weights: that the recorders leave the model's output unchanged, that the experts they record are the ones each layer then runs (the course's "hook every router"), that they are ordered by probability and in token order, that a reference router equal to the model's agrees on every expert, and that installing them twice doesn't wrap a router twice. `scripts/run_all.sh` runs these on a Mac.

Nothing in the tests runs vLLM, llama.cpp or the real OLMoE; that waits for the GPU run.

## Results

| File | From |
|---|---|
| `step1_aux.json`, `step1_bias.json`, `step1_none.json` | Step 1, one file per balancing method |
| `step1_balance.json`, `step1_load_histograms.png`, `step1_training.png` | Step 1, comparing the methods |
| `step2_routing.json`, `step2_load.png` | Step 2 |
| `step3_specialization.json`, `step3_usage.png`, `step3_claims.png`, `step3_domain_experts.png` | Step 3 |
| `step4/<model>.json`, `step4_serving.json`, `step4_serving.png` | Step 4, once Tier 1 has run |
| `step5/batch-<B>.json`, `step5_profile.json`, `step5_profile.png` | Step 5, once Tier 1 has run |
| `step6_offload.json`, `step6_offload.png` | Step 6, once Tier 1 has run |
| `step7_probe.json`, `step7_probe.png` | Step 7, once Tier 1 has run |
| `gpu_runs.json` | The machine, hours and cost of the Tier 1 run, written by hand afterwards |

The trained models of step 1 and the converted OLMoE are not in `results/`. Step 1 doesn't save its models; step 2 saves the 4-bit OLMoE and the original routers in `outputs/work/`, which git ignores. Step 5's profiler traces (large, and full of local paths) and step 6's llama.cpp build stay in `outputs/work/` too.

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 07
- nanoMoE: https://github.com/wolfecameron/nanoMoE
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- OLMoE-1B-7B-0924: https://huggingface.co/allenai/OLMoE-1B-7B-0924, and the OLMoE paper: https://arxiv.org/abs/2409.02060
- Qwen3-30B-A3B, the brief's model for steps 2 and 3: https://huggingface.co/Qwen/Qwen3-30B-A3B
- DeepSeek-V3 technical report (the router and both balancing methods, section 2.1.2): https://arxiv.org/abs/2412.19437
- Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (bias balancing and MaxVio): https://arxiv.org/abs/2408.15664
- mlx-lm: https://github.com/ml-explore/mlx-lm
- vLLM: https://github.com/vllm-project/vllm (v0.36.0), and its profiling guide: https://github.com/vllm-project/vllm/blob/v0.36.0/docs/contributing/profiling.md
- llama.cpp: https://github.com/ggml-org/llama.cpp (release b13331)
- Qwen3-4B and Qwen3-32B, step 4's dense models: https://huggingface.co/Qwen/Qwen3-4B, https://huggingface.co/Qwen/Qwen3-32B (served from their `-FP8` repos)
- MBPP: https://huggingface.co/datasets/google-research-datasets/mbpp
- WMT14: https://huggingface.co/datasets/wmt/wmt14
- MATH: https://huggingface.co/datasets/EleutherAI/hendrycks_math
