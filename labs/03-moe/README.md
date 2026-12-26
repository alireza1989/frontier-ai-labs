# Lab 03 · Build, route and serve an MoE

Course chapter 07, "Mixture of experts", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `moe`.

This lab builds a small mixture-of-experts model with two ways of balancing the experts, records which experts a real MoE picks for each token, and tests claims about what experts specialise in. On rented GPUs it measures when an MoE is really cheaper to serve than a dense model, and what expert offloading and expert parallelism cost.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 (steps 1 to 3) is written and ran on my Mac (M1 Pro, 16 GB) on 26 December 2026, in about 29 minutes for the three steps, not counting the first download of OLMoE. Every check passed. Steps 2 and 3 used OLMoE-1B-7B-0924 instead of the brief's Qwen3-30B-A3B, which needs a Mac with 32 GB or more.
- Tier 1 (steps 4 to 7) and Tier 2 are not written yet. They need rented H100s; step 7 might run on a Mac (see step 7).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A Mac with Apple silicon. The brief's model for steps 2 and 3, Qwen3-30B-A3B, needs 32 GB or more; I used OLMoE-1B-7B on 16 GB, as the brief allows. | $0, 8–10 h |
| Tier 1 | One rented H100. | 5–7 h, $15–30 |
| Tier 2 | One 8×H100 node. | 2–3 h, about $110–150 |

The time estimates are the course's, for a reader writing the code. How long my runs took, and how much memory they used, is under each step.

Without a Mac, step 1 runs on a CPU or on CUDA (I have run it on neither at full size; see step 1). Steps 2 and 3 need MLX. The brief's path without a Mac records routing with forward hooks in transformers; I haven't written it.

## Setup

```bash
cd labs/03-moe
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: torch 2.16.0, numpy 2.5.5, matplotlib 3.11.2, huggingface-hub 2.8.0, pyarrow 27.0.0, safetensors 0.8.0, tokenizers 0.23.3, and mlx-lm 0.32.2 on macOS (which brings in mlx and transformers 5.27.1). Each lab also installs `flab`, the shared helpers in `common/`. The brief's setup also installs `datasets`; this lab reads the Parquet files directly instead (NOTES.md says why).

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

What the steps download the first time, each pinned to a commit, into the usual Hugging Face cache (`~/.cache/huggingface`):

- Step 1: two Parquet files of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), 259 MB: a quarter of the training set (249 MB) and the validation set (10 MB). The step keeps its tokenizer and token arrays in `outputs/data/`.
- Step 2: [OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924), 13.8 GB in bfloat16. Step 2 converts it to MLX's 4-bit format once, 3.9 GB, in `outputs/work/`. After that, step 2 needs only the converted model and the router weights it saves next to it, so you can delete the original from the cache with `uv run hf cache rm model/allenai/OLMoE-1B-7B-0924` in this folder (add `--dry-run` first to see what it would delete).
- Steps 2 and 3: the text of four domains, 2.6 MB of Parquet files: [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), the [WMT14](https://huggingface.co/datasets/wmt/wmt14) German-English test set and the test set of [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math).

Code the course points to as a reference: [wolfecameron/nanoMoE](https://github.com/wolfecameron/nanoMoE). The lab doesn't install or import it; step 1 is my own code, in the same style (a nanoGPT-like model with MoE layers), and NOTES.md lists where it differs.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: vllm 0.35.0; llama.cpp built from source for the offload step; Tier 2: sglang 1.0.1 or vllm 0.35.0. Their setup scripts are not written yet; [gpu/BACKLOG.md](../../gpu/BACKLOG.md) lists them.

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
| `step1.py` to `step3.py` | Run a step: train or record, print a table, check it, write the result files | none |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 1 needs `moe.py`. Steps 2 and 3 need `corpus.py`, `routing.py` and `analysis.py`; both cut their text into windows first, so they stop at `windows` first.

Runs of the starter write their results to `outputs/starter/`, which git ignores, so they never overwrite the committed results. The converted model and the original routers are shared, in `outputs/work/`.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own; the tests in `tests/` turn them into asserts where they can.

To see that a step runs end to end before a long run, put `FLAB_SMALL=1` in front, for example `FLAB_SMALL=1 ./run.sh step1 --device cpu`. That runs every part of the step at a tiny size, in seconds to a minute. Small runs write to `outputs/solution-small/` (or `outputs/starter-small/`) and don't run the checks that need the full size. In a small run, step 1 trains tiny models on the 10 MB validation file only, and steps 2 and 3 use a tiny OLMoE with random weights (4 layers, 64 experts, 8 per token), so they download only OLMoE's config and tokenizer, not its weights. `scripts/run_all.sh` runs every step this way.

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

#### Step 4 · Fewer FLOPs ≠ cheaper

Status: not run yet. Needs: one rented H100. Run: `./run.sh step4`

Check: At batch 1, the MoE reads only its active experts, so it should beat the dense model with the same total parameters. As batch grows, more experts are hit per step and the gap narrows.

#### Step 5 · Profile

Status: not run yet. Needs: one rented H100. Run: `./run.sh step5`

Check: The three parts plus everything else should add up to the measured step time within a few percent; if not, you are missing a category.

#### Step 6 · Offloading

Status: not run yet. Needs: one rented H100 and llama.cpp built from source. Run: `./run.sh step6`

Check: `--n-cpu-moe N` keeps the expert weights of the first N layers on the CPU (`--cpu-moe` keeps all of them). Tokens/s should fall as N rises.

#### Step 7 · Is routing predictable?

Status: not run yet. The course puts it in Tier 1, but it trains only a small linear probe on the routing logs of Tier 0, so it may well run on a Mac. Step 2 would first have to save the hidden states as well as the experts; it doesn't yet. Run: `./run.sh step7`

Check: Compare against two baselines: always predicting the most popular experts, and copying layer N's choice. The probe is only interesting if it beats both.

### Tier 2 · One 8×H100 node

#### Stretch · Tensor against expert parallelism

Status: not run yet. Needs: one 8×H100 node. Run: `./run.sh tier2`

## Lab checks

The course's success criteria for the whole lab.

- [x] 8. Bias balancing reaches similar loss with a flatter expert load than the auxiliary loss, or you can explain why it does not. Step 1: validation loss 2.0471 against 2.0587, with MaxVio 0.052 against 0.073.
- [x] 9. Your heatmaps support a claim about specialization and include at least one result that contradicts it. Step 3: OLMoE routes by domain, more so in deeper layers; but in 15 of 16 layers the token still counts for more than the domain.
- [ ] 10. You can name the batch size where the MoE becomes cheaper per token than the dense model of equal total size, and explain it with the roofline. Tier 1, not run.
- [ ] 11. Tier 2: you can say what fraction of a decode step is communication under expert parallelism. Not run.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are 60, and they take about 5 seconds. They download nothing and need no trained model. Against the starter, the 34 that test the TODO functions fail until you write them. They check:

- The MoE layer (`moe.py`): SwiGLU against its formula; that top-k picks on score plus bias while the gate weights use the scores alone and add up to 1; that a balanced layer gives each expert k/E of the tokens, 2 of 8 giving a quarter; MaxVio; the balancing loss and its gradient worked out by hand, that its gradient is zero when the load is even, and that it is 1 for uniform scores and larger for skewed ones; that the bias update moves towards balance; that the layer gives the same output as one token at a time through its chosen experts, for each balancing method, with padding of 1, 4 and 128 rows and with no shared expert.
- The course's check for step 1: with bias balancing the gradients are the same at an auxiliary-loss weight of 0.01 and of 100, and equal to those of the language-model loss alone, so no balancing loss enters them; with the auxiliary loss it does; the bias is a buffer, not a parameter, so no optimizer step touches it, and the balancing update changes the bias and nothing else; the other methods leave the bias at zero; and bias balancing flattens a router that sends most tokens to one expert, to a MaxVio below 0.3 in 300 steps. Also the model's shapes and parameter counts.
- Data (`data.py`, `corpus.py`): that the tokenizer round-trips text and ends each story with its end token; that batch targets are the inputs shifted by one and repeat with the same seed; that validation batches are consecutive windows and refuse too few tokens; that windows hold exactly the tokens asked for, refuse a domain that is too short, and give every domain the same number of tokens (the course's check for step 3); and how each domain's documents are read.
- The analysis (`analysis.py`): usage shares, the overlap of two usages, domain similarity, split halves, and the same-token test on made-up routing that follows the token, and on routing that follows the domain.
- The committed results: that the bias run of step 1 recorded no balancing loss in its gradient, that every layer's load adds up to k, that step 2 logged 128 expert ids per token with shares averaging 1/8 in every layer, and that step 3 used the same number of tokens per domain.
- That no result file contains a home folder path, or the user or machine name of the computer running the tests (names of five letters or more, as whole words), and that every starter module imports.

On a Mac with Apple silicon, `uv run pytest -m mac` runs 7 more tests of the router recorders in `routing.py`, on a tiny OLMoE with random weights: that the recorders leave the model's output unchanged, that the experts they record are the ones each layer then runs (the course's "hook every router"), that they are ordered by probability and in token order, that a reference router equal to the model's agrees on every expert, and that installing them twice doesn't wrap a router twice. `scripts/run_all.sh` runs these on a Mac.

## Results

| File | From |
|---|---|
| `step1_aux.json`, `step1_bias.json`, `step1_none.json` | Step 1, one file per balancing method |
| `step1_balance.json`, `step1_load_histograms.png`, `step1_training.png` | Step 1, comparing the methods |
| `step2_routing.json`, `step2_load.png` | Step 2 |
| `step3_specialization.json`, `step3_usage.png`, `step3_claims.png`, `step3_domain_experts.png` | Step 3 |

The trained models of step 1 and the converted OLMoE are not in `results/`. Step 1 doesn't save its models; step 2 saves the 4-bit OLMoE and the original routers in `outputs/work/`, which git ignores.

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
- MBPP: https://huggingface.co/datasets/google-research-datasets/mbpp
- WMT14: https://huggingface.co/datasets/wmt/wmt14
- MATH: https://huggingface.co/datasets/EleutherAI/hendrycks_math
