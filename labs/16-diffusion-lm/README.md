# Lab 16 · Train a tiny diffusion LM, then race a real one against autoregression

Course chapter 32, "Diffusion language models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `diffusion-lm`.

This lab trains a small masked diffusion language model and an autoregressive twin of the same size, and compares them on quality against sampling steps, on infilling and on the reversal problem. On a rented GPU it races open diffusion LLMs against an autoregressive model at several batch sizes, and tries a diffusion drafter for speculative decoding.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 to 4 are written and ran on my Mac (M1 Pro, 16 GB, PyTorch on MPS) on 27 December 2026. Their automated checks pass. The twins are 23.3 M parameters each (the brief says about 25 M), and I trained each on 40.6 M tokens, one seed.
- The brief's paid judge is not used (see step 2). The Tier 0 numbers come from GPT-2 small and from the twins' own held-out loss.
- Tier 1 steps 5 to 8 ran on 31 December 2026 on one rented NVIDIA A100 with 40 GB (Google Cloud spot, us-central1). The machine ran for 4.22 hours, including setup and downloads, which cost about $9.30 at the list price (`results/gpu_runs.json`). Each step ran once. On the real models, my batched decoder gave exactly the same tokens as Fast-dLLM's own functions in all five comparisons (step 5).
- The main results: Qwen2.5-7B-Instruct in vLLM had more throughput than both diffusion models at every batch size from 1 to 32, so there is no crossover to name on this GPU (step 7). Fast-dLLM's parallel decoding made LLaDA and Dream about twice as fast as one token a pass (step 5). DFlash sped Qwen3-8B up 4.6 times at one request and 1.9 times at 32, against 2.3 and 1.9 for EAGLE-3 (step 8). Qwen2.5's GSM8K accuracy in steps 6 and 7 is held down by the 256-token cap, which cut off 72 of its 200 answers (step 6).
- Step 9 needs no GPU but costs a few dollars and an Inception Labs key; it is not written and I have not checked that API. It is in `gpu/BACKLOG.md`.
- Tier 2 steps 10 and 11 ran on 2 January 2027 on rented A100s with 40 GB (Google Cloud spot, us-central1-a): step 10 on one machine with 4 of them for 5.82 hours, step 11 on two machines with one each for 6.09 and 2.12 hours, about $69.40 in all (`results/gpu_runs.json`). Both are scaled down from the papers and say how: step 10 ran d1's own training at half its batch for 29% of its steps, step 11 used 1.3% of Fast-dLLM v2's training tokens. Step 10's RL moved LLaDA's training a little (the share of sampled answers that are right went from 0.148 to 0.193, the mean reward from 0.228 to 0.272) and its Countdown test score not measurably (43 to 49 of 256). Step 11's conversion of Qwen2.5-1.5B-Instruct kept 46.0% on 200 GSM8K problems against the AR model's 73.5%, of which 13 points are lost by the AR model too when fine-tuned on the same data source; parallel decoding made it 1.5 times as fast as the AR model at batch 1 and about as fast at batch 32.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, ideally with Apple silicon or a GPU. About 1 GB of disk. | $0, about 10 h |
| Tier 1 | The course says one H100. It ran on one A100 with 40 GB (below): 4.22 machine-hours, about $9.30. | about 6 GPU-hours, $15 to 30 |
| Tier 2 | The course says 2 to 8 GPUs. It ran on A100s with 40 GB: 4 for step 10 (5.82 machine-hours), 1 for step 11 plus 1 for its control (6.09 and 2.12), about $69.40. | not given |

On my M1 Pro, the two twins trained for 1,906 s and 2,044 s (those are in the result file). The other times are my rough readings of the clock, not logged: step 1 about 70 minutes with the data, step 2 about 15 minutes, step 3 about 8 and step 4 about 30. The course's estimates are its own. Other programs (a virtual machine and several GB of swap) were using the machine the whole time. The code takes `--device cpu`, `mps` or `cuda`. I ran `mps` for the committed results and `cpu` only for the small runs that `scripts/run_all.sh` does. I have not run it on CUDA.

For Tier 1 I recommend one NVIDIA A100 with 40 GB (Google Cloud's `a2-highgpu-1g`, $2.20 an hour on spot and $3.67 on demand in us-central1, from the price table in `gpu/README.md`), not the H100 the course names. The largest model is 8 B parameters in bfloat16, about 16 GB. My estimate of the most memory a step needs is LLaDA at batch 32 in steps 6 and 7: 16 GB of weights, about 7 GB of key/value cache (32 layers, 4,096 wide, about 450 tokens per row), about 3.6 GB of logits on a block's first pass (LLaDA's vocabulary is 126,464 tokens), about 1 GB for the float64 softmax over a block and about 1 GB of other activations, so 29 to 30 GB, which is too much for a 24 GB L4 and fits in 40 GB. These are calculations, not measurements. An A100 with 80 GB ($3.04 spot) would also allow batch 64 in step 7 (`--batches=1,2,4,8,16,32,64`). The one-GPU H100 machines are spot only, at $6.59 an hour. What changes on an A100 is speed, not the method: the throughputs and the crossover batch size in steps 6 and 7 are for the GPU they ran on, and an H100 would give other numbers.

On the A100 40 GB, all of Tier 1 took 4.22 hours of machine time, about $9.30 on spot (`results/gpu_runs.json`). That includes installing the two environments and downloading about 67 GB of weights (16.0 GB for LLaDA, 15.2 for Dream, 15.2 for Qwen2.5, 16.4 for Qwen3-8B and about 2 for each drafter). From the dates in the result files: step 5's files were written over 15 minutes, step 6 took 2.5 hours (more than my estimate of 1 to 1.5 hours; LLaDA at threshold 1.0 is the slowest setting), step 7 about 40 minutes and step 8 about 25 minutes including its three server starts. No step ran out of memory at batch 32, so the 40 GB machine was enough; I did not record the peak memory.

Steps that call a model API read the key from the provider's environment variable. Never put a key in a file in this repo. Steps 1 to 4 call no API.

## Setup

```bash
cd labs/16-diffusion-lm
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps and the hardware each one needs
```

`uv sync` uses Python 3.12 and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Pinned packages (Tier 0 and the tests): torch 2.16.0, transformers 5.27.1, datasets 5.2.0, tokenizers 0.23.3, numpy 2.5.5 and matplotlib 3.11.2. On Linux, `uv sync` installs the CPU-only build of torch.

Step 1 downloads one TinyStories training file (249 MB) and the validation file (10 MB), pinned to a dataset commit, and builds the tokenizer and token files in `outputs/data/` (ignored by git, about 450 MB with the downloads). Step 2 downloads GPT-2 small (about 550 MB), also pinned. The trained twins go in `outputs/work/` and are not committed.

### Tier 1 setup

Tier 1 runs on Linux with an NVIDIA GPU, in two environments of its own, because the two halves need different versions of transformers:

- `tier1/` runs LLaDA and Dream with Fast-dLLM's code: torch 2.16.0 (the CUDA build, from PyPI on Linux), transformers 4.49.0, pyarrow 27.0.0 and matplotlib 3.11.2. Fast-dLLM pins transformers 4.49.0, and its model code fails to load with transformers 5 (I tried 5.27.1; `NOTES.md` has the error).
- `tier1-vllm/` runs Qwen2.5-7B-Instruct and Qwen3-8B with vLLM 0.36.0, which pins torch 2.14.0 and needs transformers 5.18 or newer (here 5.27.1), with openai 3.76.1 for the client.

`./run.sh step5` to `step7` run each model in its environment (`uv run --project tier1` or `--project tier1-vllm`), and step 8 runs in `tier1-vllm/`. The first run of each installs its environment. Fast-dLLM is not a package: the first dLLM step downloads its repository from GitHub at commit `a9b81e4` (main on 30 May 2026) into `outputs/Fast-dLLM/` and loads its LLaDA and Dream model files from there. Nothing from it is committed here. The models and GSM8K download from the Hugging Face Hub at pinned revisions; none of them is gated, so no login is needed. To rent the machine, copy the repo there, run the steps and copy the results back, see `gpu/README.md` and `gpu/gcp.sh`.

`./run.sh smoke` checks the dLLM half on any CPU, Mac or Linux, once it has downloaded about 15 MB of tokenizers, Fast-dLLM's code and GSM8K's test file (the first run also installs `tier1/`); after that it took roughly 5 seconds on my Mac (my reading of the clock, not logged). It builds 2-layer LLaDA and Dream models with random weights and the real tokenizers and checks that my batched decoder gives the same tokens as Fast-dLLM's own functions on one prompt for each cache setting, that a batch of three prompts of different lengths gives each the same tokens as running it alone, and that parallel decoding fills more than one token in some passes. On 31 December 2026 all of these held on my Mac, and on the A100 before the steps ran; that run's log is not kept in the repo. Random weights say nothing about quality or speed. It writes `outputs/solution-small/smoke.json`, which is not committed.

### Tier 2 setup

Tier 2 runs in two more environments, because d1 and Fast-dLLM v2 pin different versions again:

- `tier2-d1/` for step 10 has the versions d1's `env.yml` pins: torch 2.6.0, transformers 4.49.0, accelerate 1.4.0, PEFT 0.15.1, bitsandbytes 0.45.3, DeepSpeed 0.16.4, datasets 3.3.2 and TRL at the commit d1 names (`0f88c17`, a 0.16 development version). Two pins had to change for Python 3.12: wandb 0.19.8 instead of 0.15.3 (which needs Python's removed `imp` module to build; d1 only imports it, and the run reports to nothing) and pyarrow 19.0.1 (newer ones need NumPy 2, which d1's pins exclude). d1 itself (Apache-2.0) is downloaded from GitHub at commit `faf85d6` into `outputs/d1/`.
- `tier2-fdv2/` for step 11 has torch 2.7.1 and transformers 4.53.1, the version Fast-dLLM v2's model code was written for. The model code comes with NVIDIA's checkpoint on the Hub (`Efficient-Large-Model/Fast_dLLM_v2_1.5B`, Apache-2.0, pinned), and Fast-dLLM's decoding function is downloaded from GitHub at the same commit as Tier 1.

Both are Linux only. `./run.sh step10 report` and `./run.sh step11 report` need no GPU and run in the main environment, also on a Mac.

## Starter and solution

There are two copies of the code. `solution/` is complete. `starter/` is the same code with the core logic of some functions replaced by `raise NotImplementedError("TODO: ...")`; each function's docstring says what to write. The starter imports and runs up to the first TODO.

| File | What it holds | Left as TODO in the starter |
|---|---|---|
| `model.py` | One transformer that runs causally (AR) or with every token seeing every other (diffusion), with a key/value cache | `Attention.forward` (the causal flag and the cache) |
| `diffusion.py` | Masked diffusion: hiding tokens, the loss, the reverse step | `forward_mask`, `diffusion_loss`, `unmask_step` |
| `train.py` | The learning-rate schedule, one training function for both twins, held-out evaluation | `lr_at` |
| `sampling.py` | AR generation with a cache, diffusion generation, float64 sampling | none |
| `scoring.py` | GPT-2 scoring, token entropy, distinct trigrams | none |
| `data.py` | TinyStories, the tokenizer, the token stream | none |
| `facts.py` | Step 4's made-up names and facts | none |
| `shared.py`, `step1.py` to `step4.py` | Settings, loading the twins, and the steps | none |
| `decode.py` | Tier 1: batched block decoding for LLaDA and Dream with Fast-dLLM's confidence threshold and its prefix and dual caches | `choose_tokens`, `block_logits`, `cached_pass` |
| `fastdllm.py` | Tier 1: downloads Fast-dLLM, loads its LLaDA and Dream models, answers a batch of problems and times it, and calls Fast-dLLM's own functions for comparison | none |
| `gsm8k.py` | Tier 1: the GSM8K problems, the one prompt every model gets, and the answer check | none |
| `serve.py` | Tier 1: vLLM's server and the clients that time it | none |
| `measure.py`, `bench.py` | Tier 1: settings, throughput, the crossover, and one unit of work per result file | none |
| `smoke.py`, `step5.py` to `step8.py` | Tier 1: the CPU check and the steps | none |
| `d1.py`, `d1_train.py`, `step10.py` | Tier 2: downloads d1, starts its diffu-GRPO training with a reward log, runs its evaluation, and reads the log into rollouts | `rollouts`, `true_micro_steps` |
| `blockdiff.py`, `step11.py` | Tier 2: Fast-dLLM v2's recipe: the training data, packing with mask padding, the training loop, and the GSM8K evaluation of every model | `pack` |

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 1 needs every TODO in the first three files. Steps 5 to 7 and `./run.sh smoke` need the three in `decode.py` (step 5's comparison with Fast-dLLM's own functions tells you whether yours behave the same; `./run.sh smoke` does it on a CPU). Step 8 has no TODO. Step 10's report needs `rollouts` and `true_micro_steps`, and step 11's data needs `pack`. Starter runs write to `outputs/starter/`, which git ignores, so they never overwrite the committed results. `FLAB_SMALL=1` runs any Tier 0 step at a tiny size (600 stories, 20 training steps, a 2-layer model) in under a minute; `scripts/run_all.sh` does this, and the small runs write to `outputs/solution-small/`, not to `results/`.

## Steps

Each step runs with `./run.sh <step>`. The checks are the course's own; where one can be automated it is a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Train two twins

Status: run on 27 December 2026. Needs: an Apple silicon Mac or a GPU, about 70 minutes. Run: `./run.sh step1`

Both twins are the same transformer: 6 layers, width 512, 8 heads, 128 tokens of context, learned positions, tied embeddings, 23,278,592 parameters (8,448 vocabulary: my 8,192-token byte-level BPE, trained on TinyStories, plus 256 ids kept for step 4). They train on the same 5,000 batches of 64 windows (40.6 M tokens, one pass over 320,000 stories' openings), in the same order, with the same optimiser (AdamW, peak rate 1e-3, 200 steps of warm-up, cosine to 10%, clip 1.0) and the same seed. What differs is the attention mask and the loss. The AR twin is causal and learns the next token. The diffusion twin sees every token, hides each one with probability t (t drawn per sequence), and learns to put the original token back, with each hidden token's loss weighted by 1/t. That weighting makes the loss an upper bound on the true negative log-likelihood (the MDLM paper's bound). I wrote the code from scratch; see `NOTES.md`.

Matching the twins: the parameter counts are equal (a test and the result file say so), and so are the tokens. Training FLOPs are 6 × parameters × tokens for both, 5.7 × 10^15. A diffusion batch gets a loss on only the hidden tokens, about half of them, which does not change the FLOPs a step costs. I did not test whether that is why the diffusion twin needs more training for the same loss.

| Held-out loss, nats per token (1,000 stories) | AR twin | Diffusion twin |
|---|---|---|
| Final | 1.622 (exact) | 2.745 (an upper bound, averaged over 16 evenly spread times per story) |
| As a perplexity | 5.06 | 15.6 |

![Held-out loss of the two twins while training](results/step1_twins.png)

The two numbers are not the same kind: the AR number is the true loss of the model, and the diffusion number is a bound on it, so some of the 1.12 nat gap is the bound being loose. I did not estimate how much. The curve in the figure uses the first 256 held-out stories, which are easier than the next 744 for both twins (the AR twin gets 1.324 on them and 1.724 on the rest), so the curve ends lower than the table; I did not find out why. The trained twins take 1,906 s (AR) and 2,044 s (diffusion).

Check: match parameter count and training FLOPs, evaluate on the same held-out text. Done as above. Not done: a second seed, tuning the learning rate for either twin, or training until the diffusion loss stops improving (its curve is still falling at the end).

#### Step 2 · Turn the step dial

Status: run on 27 December 2026. Needs: the twins from step 1, about 15 minutes. Run: `./run.sh step2`

This samples 256 sequences of 127 tokens (and a BOS) from the diffusion twin with 8, 16, 32, 64 and 128 steps, and from the AR twin, and scores the text. Quality is the perplexity of the text under GPT-2 small. The brief also allows an LLM judge; that costs money and I have not run one. Perplexity under a model can be gamed by repetition, so the table also gives the entropy of the tokens within a sample and the share of distinct trigrams, and a row for real held-out text, scored the same way. Time is the seconds to generate a batch of 64 sequences. "Model" is the part of that inside the twin's forward passes. The rest is sampling on the CPU in float64: Zheng et al. (2024) found that sampling masked diffusion in float32 lowers the diversity of the text, so I sample both twins in float64, and MPS has no float64.

| | steps | GPT-2 perplexity | entropy | distinct trigrams | seconds per 64 | of which model |
|---|---|---|---|---|---|---|
| real text | | 10.5 | 3.99 | 0.964 | | |
| AR twin | 127 forward passes, cached | 25.6 | 4.02 | 0.969 | 1.9 | 0.8 |
| diffusion | 8 | 209.7 | 4.19 | 0.994 | 5.2 | 0.9 |
| diffusion | 16 | 148.9 | 4.15 | 0.990 | 9.8 | 1.8 |
| diffusion | 32 | 127.4 | 4.14 | 0.989 | 18.9 | 3.6 |
| diffusion | 64 | 117.6 | 4.14 | 0.988 | 36.2 | 7.2 |
| diffusion | 128 | 117.3 | 4.13 | 0.988 | 72.6 | 14.5 |

![Perplexity against time, and entropy against steps](results/step2_step_dial.png)

What it shows. Quality improves with steps and flattens: from 8 to 64 steps the perplexity falls from 210 to 118 and from 64 to 128 it does not move. Wall-clock time is linear in the number of steps, as the brief says it should be. But this diffusion twin is far behind the AR twin: its best perplexity is 117, against 26 for the AR twin, and the entropy of its samples is above real text's, so it is not repeating itself more than real text does (its low score comes from the words, not from repetition). Its samples read like grammatical fragments with the wrong words in them ("Once upon a time there was a little girl girl. She was only three years old. She asked her Lily would have to fill the best favorite model."); the AR twin's read as plausible stories with some oddities. The AR twin is also faster here. At 8 steps the two spend about the same time inside the model (0.9 s each), so the whole difference there is the CPU sampling; at 64 and 128 steps the cache matters as well, since my diffusion sampler recomputes everything at every step. I did not give the diffusion twin MDLM's caching, so these times say nothing about how fast a good diffusion sampler is. A 23 M model trained for 40 M tokens is very small, and I do not know what scale does to this gap.

Check: quality improves and flattens before 128 steps (yes, by 64), and time grows roughly linearly (yes).

#### Step 3 · Test infilling

Status: run on 27 December 2026. Needs: the twins and GPT-2 small, about 8 minutes. Run: `./run.sh step3`

This takes the first 128 tokens of 200 held-out stories that are one story all the way, hides tokens 41 to 88 (48 tokens, about the middle) and asks each twin to fill them given the 40 tokens before and the 39 after. Methods: `diffusion` (64 steps, sees both sides), `ar_prefix` (continues from the prefix, cannot see the end) and `ar_rerank` (the AR twin draws 16 gaps from the prefix and keeps the one that makes the true ending most likely under the AR twin itself; this is how an AR model can be "prompted around the gap" without being trained for it, and it spends 16 times the generation). `truth` is the story's own middle. Scores come from GPT-2: `gap_nll` is its loss on the gap and `suffix_nll` its loss on the ending given the filled gap (low means the gap leads into the ending). `same_token` is the share of gap tokens equal to the true ones, a weak score because many gaps are fine. The last column is the share of stories where a method's ending loss beat `ar_prefix`'s.

| Method | gap loss | ending loss | same token | beats ar_prefix on the ending |
|---|---|---|---|---|
| truth | 2.26 | 2.13 | 100% | 99.5% |
| diffusion | 4.82 | 2.65 | 3.9% | 77.5% |
| ar_prefix | 2.93 | 2.89 | 5.6% | |
| ar_rerank | 2.87 | 2.67 | 6.3% | 85.0% |

What it shows. The diffusion twin's gaps connect to the ending better than the AR twin's that cannot see it (2.65 against 2.89, and in 77.5% of the stories), but they are worse text: GPT-2 finds them much less likely (4.82 against 2.93). The AR twin with reranking matches the diffusion twin on the ending (2.67) while keeping much better gap text, so for these two small models, one seed and no error bars, "see both sides" did not beat "sample many and pick". That compares these two twins, which are not equally good (bound 2.74 against 1.62), and the rerank scores the gaps with the AR twin's own likelihood of the true ending; it says little about the two methods in general. The cost of the AR rerank is 16 times the generation. One example, where the true gap ends with "Every" and the ending starts " day, Max would come": the diffusion twin's gap ends with "One", so it flows into " day"; the AR twin's gaps end elsewhere.

Not done: the blind judge the brief asks for (an LLM judge costs money, and I have not run one), so I read only a few examples. The `examples` in `results/step3_infilling.json` hold three per method.

Check: same stories for both twins. Done.

#### Step 4 · Probe reversal

Status: run on 27 December 2026. Needs: the twins, about 30 minutes. Run: `./run.sh step4`

Each twin is fine-tuned for 3,000 steps on runs of facts "A is B's mentor" (and "A mentors B", "A is the mentor of B") about 100 pairs of invented names, with the mentor always first, mixed half and half with ordinary stories. Each name is a new token the twins never saw. The tests give 100 pairs the other way round, and the model must pick the right name among the 100 that can be a mentor (guessing gets 1%). `reverse_1` is "B's mentor is" and `reverse_2` is "The mentor of B is", word orders the training never used. `forward` is the direction the training showed ("A is"), as a control. `masked_mentor` (diffusion only) is the training sentence with the mentor hidden. The diffusion twin answers all of these with one pass; "short" is the sentence alone and "padded" fills the rest of 128 tokens with facts about other pairs, which is closer to how it was fine-tuned.

| Accuracy on 100 pairs after 3,000 steps | AR twin | diffusion, short | diffusion, padded |
|---|---|---|---|
| forward (seen direction) | 100% | 100% | 100% |
| reverse_1 | 2% | 2% | 1% |
| reverse_2 | 4% | 2% | 0% |
| masked_mentor | not possible | 100% | 100% |

What it shows. Both twins learn the seen direction perfectly and neither learns the reverse: at 0 to 4% they are at chance. At every checkpoint after the seen direction was learned, the reverse accuracies stayed between 0% and 9% for both (`results/step4_reversal.json`). So two-sided attention did not help with the reversal in the sense the brief tests, a new word order. What the diffusion twin can do, and the AR twin cannot, is answer in the trained sentence with the mentor hidden ("[hidden] is B's mentor"), and gets 100%. Its fine-tuning also trained exactly that, hiding a token with the rest of the same sentence visible, so this is not evidence that two-sided attention generalises to new word orders. It is a real thing the AR twin cannot do, but it is not knowing the fact in both directions. The diffusion twin learned the forward direction more slowly (64% at 1,000 steps and 100% at 1,500; the AR twin was at 100% at 1,000), and at 1,000 steps it scored 9% on `reverse_1` before settling back to chance, which I take as noise from 100 pairs, one seed. I did not try other fact formats, larger models or more training.

Check: test only the direction the models never saw. Done; the table shows the seen direction only as a control.

### Tier 1 · One rented GPU

What the four steps share. Every model answers the same GSM8K problems (the first ones in the test split, pinned to a Hub commit) with the same user message, which asks it to reason step by step and end with "The answer is N", and every reply is scored by the same function: the number after the last "answer is", or the last number in the reply (`solution/gsm8k.py`). Each model wraps that message in its own chat template. Decoding is greedy for all of them (vLLM runs with `--generation-config vllm`, so it does not apply the repetition penalty of 1.05 in Qwen2.5's `generation_config.json`), and every answer is at most 256 tokens in steps 5 to 7 (the dLLMs' answer length, the AR model's `max_tokens`) and 512 in step 8 (Qwen3-8B). Each result file stores a hash of the prompt template, the answer patterns and the problems it ran. The reports recompute that hash with the current code for the same number of problems and check that every file matches (`measure.check_formats`).

How the dLLMs decode (`solution/decode.py`). The answer starts as 256 [MASK] tokens, cut into blocks that are filled left to right. On each forward pass, every masked position in the current block whose most likely token has probability at least the threshold is filled, and always the most confident one, so a pass fills one token or many (Fast-dLLM's parallel decoding). The dual cache keeps the keys and values of everything outside the block from the block's first pass, so the next passes run only the block's 32 tokens (Fast-dLLM's KV cache). Fast-dLLM's own functions take one prompt at a time (its LLaDA attention has no padding mask, and its Dream sampler uses only the first row of a batch), so `decode.py` is my batched version of the same rules: prompts are padded on the left, the padding is hidden from attention with a key mask, and I patch Fast-dLLM's LLaDA attention at run time to take that mask. I also stop after the first block in which every answer has its stop token; blocks are never revisited, so this changes no text and only skips blocks of padding. "No cache, one token a pass" is the same loop with a fixed count of one token per pass, in blocks of 32. For LLaDA that is its original sampler (the default of Fast-dLLM's chat.py); for Dream it is not Dream's own sampler, which decodes the whole answer at once without blocks.

How throughput is measured, the same for every model (the brief's check for step 7): a batch of B problems goes in at once, the clock runs from the prompt text going in to the last answer text coming out (with the GPU synchronised for the dLLMs), and the next batch starts after that. Throughput is the tokens generated, summed over every answer up to and including its stop token (how vLLM counts `completion_tokens`), divided by the seconds. For Qwen2.5 the B problems go to vLLM's server as B requests at once. This is a closed batch, which suits the dLLMs (Fast-dLLM has no server and no continuous batching); a server that receives a steady stream of requests would do better for the AR model than these numbers show.

What these numbers measure, and what they do not. The dLLM side is Fast-dLLM's research code in PyTorch: no CUDA graphs, no custom kernels, and its LLaDA dual cache writes each row of the cache in a Python loop with a GPU-to-CPU sync per row and layer. vLLM is a production engine. So the comparison is between Fast-dLLM as published and vLLM as shipped, on one GPU, and not between the two ideas at their best.

Steps 6 and 7 write one result file per model, setting and batch size (under `results/step6/` and `results/step7/`; step 8 under `results/step8/`) and skip the ones that already exist, so a run that loses its spot machine can carry on: fetch what finished, commit it, set up a new machine and run the step again. `FLAB_FORCE=1` runs them again. `./run.sh tier1` runs steps 5 to 8 one after another. `./run.sh step6 report` (or `step7`, `step8`) rebuilds a step's summary and plot from the files in `results/`, with no GPU; that is how the committed summaries were made (see Results).

#### Step 5 · Run open dLLMs fast

Status: ran on 31 December 2026 on one A100 40 GB; its result files were written over 15 minutes. Run: `./run.sh step5` (or `./run.sh step5 llada`, `dream` or `qwen` for one model)

Check: Fast-dLLM's README shows `python llada/chat.py --gen_length 128 --steps 128 --block_size 32` for a first LLaDA run. The script is in `v1/llada/` now (Fast-dLLM moved its code into `v1/` when it added v2), and it reads questions from the keyboard, so step 5 runs the same functions without it. On the first GSM8K problem it runs Fast-dLLM's own functions from `v1/llada/generate.py` with chat.py's settings (no cache, 128 tokens, blocks of 32, one token a pass) and with the prefix and dual caches at threshold 0.9, and Fast-dLLM's Dream sampler (`v1/dream/model/generation_utils_block.py`) with both caches, and then my `decode.py` with the same settings. To run chat.py yourself on the GPU machine: `cd outputs/Fast-dLLM/a9b81e4caa24/v1/llada && uv run --project ../../../../../tier1 python chat.py --gen_length 128 --steps 128 --block_size 32` (it downloads LLaDA from the Hub's main branch, not the pinned revision; I did not run it this way).

Result: all five comparisons gave identical tokens (`same_as_fastdllm` in `results/step5/llada.json` and `dream.json`): LLaDA without a cache, with the prefix cache and with the dual cache, and Dream with the prefix and the dual cache. Both models answered the problem correctly (18).

Then each dLLM answered the first 8 problems one at a time in three ways, and Qwen2.5-7B-Instruct answered the same 8 through vLLM:

| | tokens per second | forward passes per answer | correct of 8 | same answer as with no cache, one token a pass |
|---|---|---|---|---|
| LLaDA, no cache, one token a pass (blocks of 32; LLaDA's original sampler) | 19.6 | 248.0 | 6 | 8 |
| LLaDA, dual cache, one token a pass | 16.3 | 232.0 | 6 | 6 |
| LLaDA, dual cache + parallel, threshold 0.9 | 44.3 | 85.5 | 6 | 6 |
| Dream, no cache, one token a pass (blocks of 32) | 24.5 | 168.0 | 5 | 8 |
| Dream, dual cache, one token a pass | 22.5 | 152.0 | 8 | 5 |
| Dream, dual cache + parallel, threshold 0.9 | 44.8 | 76.9 | 8 | 5 |
| Qwen2.5-7B-Instruct in vLLM | 82.1 | | 5 | |

What it shows. Parallel decoding is where the speed comes from: at threshold 0.9 a pass fills about 2.6 tokens for LLaDA (226 tokens in 85.5 passes) and about 1.9 for Dream, and both run at about 44 tokens per second, 2.3 and 1.8 times the same model with no cache and one token a pass. What surprised me is that the dual cache alone made both models slower, not faster (16.3 against 19.6 tokens per second for LLaDA), although each pass after a block's first runs only 32 tokens. Per forward pass, from the seconds and passes in `results/step5/` (seconds over 8 answers over passes per answer): LLaDA took about 49 ms with no cache and 60 ms with the dual cache, Dream 38 and 42 ms. Reading 16 GB of weights at the A100's memory bandwidth takes about 10 ms, so neither is close to that floor. My guess, which I did not profile: the cached passes stop for GPU-to-CPU syncs in every layer. Fast-dLLM's LLaDA attention calls `nonzero()` on the cache positions once per row and again for the rotary embedding ([modeling_llada.py, lines 742 to 750 and 763](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/v1/llada/model/modeling_llada.py#L742-L763)), and its Dream attention calls `nonzero()` and `.max()` on them ([modeling_dream.py, lines 405 and 433](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/v1/dream/model/modeling_dream.py#L405-L433)); each of these makes the CPU wait for the GPU. The cache does change answers (2 of 8 for LLaDA, 3 of 8 for Dream), as an approximation should; 8 problems say nothing about accuracy. Qwen2.5 in vLLM at batch 1 is already about twice as fast as either dLLM.

#### Step 6 · Map the frontier

Status: ran on 31 December 2026 on one A100 40 GB, in about 2.5 hours. Run: `./run.sh step6` (add `--batch1-n=200` to run all 200 problems at batch 1 as well; `./run.sh step6 report` rebuilds the summary)

Check: Keep the prompt format and answer extraction identical across all three models, so accuracy differences come from decoding. Done by construction (one prompt function and one answer function for all three) and checked by the report: every one of the 34 result files matches the hash the current code gives for its problems (17 files of 50 problems at batch 1, 17 of 200 at batch 32; `results/step6_frontier.json`). On the machine, the step's first check wrongly required one hash for all files, although batch 1 runs 50 problems and batch 32 runs 200, so it stopped with an error after writing its summary. The fix compares each file with the hash for its own number of problems; nothing had to run again.

The dLLMs swept Fast-dLLM's two settings with the dual cache: the threshold (0.5, 0.7, 0.9, 0.95, 1.0) at blocks of 32, and the block size (8, 16, 64) at threshold 0.9. Accuracy is on the first 200 test problems (the batch-32 run). Tokens per second are at batch 1 (the first 50 problems) and batch 32 (all 200):

| Model | Setting | Accuracy, 200 problems | Tokens/s, batch 1 | Tokens/s, batch 32 | Mean tokens per answer | Batch-1 replies identical at batch 32 |
|---|---|---|---|---|---|---|
| LLaDA | threshold 0.5 | 73.5% | 107.2 | 165.9 | 236 | 6 of 50 |
| LLaDA | threshold 0.7 | 80.5% | 74.6 | 137.7 | 239 | 16 of 50 |
| LLaDA | threshold 0.9 | 82.0% | 46.5 | 105.3 | 239 | 23 of 50 |
| LLaDA | threshold 0.95 | 80.5% | 39.2 | 96.3 | 239 | 24 of 50 |
| LLaDA | threshold 1.0 | 81.0% | 16.5 | 74.8 | 238 | 24 of 50 |
| LLaDA | block 8, threshold 0.9 | 81.0% | 43.2 | 80.5 | 236 | 24 of 50 |
| LLaDA | block 16, threshold 0.9 | 79.5% | 47.4 | 102.0 | 239 | 20 of 50 |
| LLaDA | block 64, threshold 0.9 | 82.5% | 47.5 | 102.3 | 233 | 26 of 50 |
| Dream | threshold 0.5 | 67.0% | 96.0 | 283.7 | 155 | 10 of 50 |
| Dream | threshold 0.7 | 83.5% | 69.1 | 231.3 | 159 | 12 of 50 |
| Dream | threshold 0.9 | 84.0% | 47.8 | 188.1 | 157 | 15 of 50 |
| Dream | threshold 0.95 | 84.0% | 41.2 | 176.5 | 158 | 16 of 50 |
| Dream | threshold 1.0 | 84.0% | 27.2 | 148.9 | 158 | 16 of 50 |
| Dream | block 8, threshold 0.9 | 84.0% | 40.6 | 124.3 | 164 | 22 of 50 |
| Dream | block 16, threshold 0.9 | 84.5% | 45.4 | 179.0 | 164 | 20 of 50 |
| Dream | block 64, threshold 0.9 | 80.5% | 45.7 | 143.4 | 151 | 22 of 50 |
| Qwen2.5-7B-Instruct | vLLM, greedy | 66.5% | 82.1 | 1,737.8 | 212 | 25 of 50 |

![Accuracy against throughput at batch 1 and batch 32](results/step6_frontier.png)

What it shows. For both dLLMs the threshold trades speed for accuracy in the way Fast-dLLM describes: from 1.0 down to 0.7 accuracy stays within about 1.5 points while throughput at batch 1 rises 4.5 times for LLaDA (16.5 to 74.6) and 2.5 times for Dream; at 0.5 accuracy falls 8.5 points for LLaDA and 17 for Dream, compared with threshold 0.9. Block size mattered less than the threshold here: blocks of 8 were the slowest at batch 32 (more blocks, each with a full pass), and for Dream blocks of 64 lost 3.5 points. Batch 32 helps the dLLMs much less than the AR server: 1.5 to 5.5 times the batch-1 throughput for the dLLMs, 21 times for Qwen2.5.

Qwen2.5's accuracy is not comparable with the dLLMs' at this length. The 256-token cap cut off 72 of its 200 answers at batch 32 (21 of 50 at batch 1). On the 128 problems it finished, it got 125 right, against 118 for LLaDA and 120 for Dream (threshold 0.9) on the same problems; on the 72 it did not finish, it got 8 right, against 46 and 48. LLaDA ends its answers right at the limit: none of its 200 answers at threshold 0.9 was cut off, but 130 of them used at least 250 of the 256 tokens (its median is 255). Dream's are shorter (median 150). A fair accuracy comparison needs a longer limit for Qwen2.5; I did not run one (see "What I did not do").

What surprised me: fewer than half of the batch-1 replies are identical to the same setting's batch-32 replies, for the dLLMs (6 to 26 of 50; 296 of 800, or 37%, over all sixteen dLLM settings) and for Qwen2.5 in vLLM (25 of 50). The padding does not look like the cause: in the batch-32 runs, the rows with the longest prompt of their batch, which have no padding, matched their batch-1 reply in 11 of 32 cases, and the padded rows in 285 of 768, about the same share (from the `prompt_tokens` of each record). On small random models in float32 a padded batch gave exactly the same tokens (`./run.sh smoke`). My guess is that bfloat16 rounding differs between the two runs, a token flips somewhere, and greedy decoding follows a different path from there; one difference is that batch 1 runs with no key mask and batch 32 passes one, so PyTorch's attention may choose a different kernel. I have not tested this. On the same 50 problems, accuracy moves by 0 to 6 points between the two batch sizes for fifteen of the sixteen dLLM settings, and by 16 points for LLaDA at threshold 0.5 (60% at batch 1, 76% at batch 32; `accuracy_32_on_these` in the summary).

#### Step 7 · Find the crossover

Status: ran on 31 December 2026 on one A100 40 GB, in about 40 minutes. Run: `./run.sh step7` (on an 80 GB GPU, add `--batches=1,2,4,8,16,32,64`)

Check: Measure throughput as generated tokens per second across the whole batch, the same way for both servers. Done: the report computes every model's throughput with one function (`measure.throughput`) from the batches' tokens and seconds, and all 18 result files hold the same 64 problems with the same prompt (`results/step7_crossover.json`).

Each model answered the first 64 problems at each batch size; the dLLMs used Fast-dLLM's main setting (dual cache, blocks of 32, threshold 0.9). Generated tokens per second over the whole batch:

| Batch size | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| LLaDA-8B-Instruct | 47.1 | 62.5 | 88.4 | 104.2 | 103.4 | 97.4 |
| Dream-v0-Instruct-7B | 49.4 | 66.4 | 97.3 | 135.6 | 170.3 | 188.9 |
| Qwen2.5-7B-Instruct (vLLM) | 82.1 | 150.3 | 287.6 | 544.2 | 1,056.3 | 1,978.0 |

![Throughput against batch size](results/step7_crossover.png)

What it shows. There is no crossover on this GPU: the AR server had the higher throughput at every batch size, already at batch 1 (82 against 47 and 49 tokens per second), and the gap grows from 1.7 times at batch 1 to 10 times (Dream) and 20 times (LLaDA) at batch 32. The brief's question, where AR overtakes, assumes the dLLM is ahead at small batches; with Fast-dLLM's code against vLLM it was not. Qwen2.5's throughput roughly doubles with each doubling of the batch, as a memory-bound AR decoder should. LLaDA stops gaining at batch 8 and falls slightly after it; Dream keeps gaining but slowly. At batch 32 a LLaDA batch took on average 193 forward passes in 78 s (two batches: 210 passes in 83.3 s and 176 in 73.0 s) and a Dream batch 189 passes in 27 s, so a LLaDA pass cost about three times a Dream pass. LLaDA's cache is about 9 times larger per token than Dream's (32 layers of 4,096-wide keys and values, against 28 layers of 512, since Dream shares 4 key/value heads among 28), and Fast-dLLM's LLaDA cache is written row by row; I did not measure which of these costs more. A batch also waits for its slowest row: the batch needs as many passes as its most uncertain answer.

What it does not show: what a dLLM could do in an engine as optimised as vLLM, or on an H100. It compares Fast-dLLM as published with vLLM as shipped, with closed batches, on one A100.

#### Step 8 · Draft with diffusion

Status: ran on 31 December 2026 on one A100 40 GB, in about 25 minutes. Run: `./run.sh step8` (or `./run.sh step8 --variants=dflash` for one server; `./run.sh step8 report` rebuilds the summary)

Check: z-lab/Qwen3-8B-DFlash-b16 is the DFlash drafter for Qwen3-8B; for EAGLE-3, RedHatAI/Qwen3-8B-speculator.eagle3. Compare at the same concurrency. Done: before the servers started, the step read the config files at their pinned revisions; the EAGLE-3 drafter names Qwen/Qwen3-8B as its verifier, and the DFlash drafter reads a 36-layer model with Qwen3-8B's vocabulary and width and drafts blocks of 16 (`drafter_checks` in each result file). All three servers ran at 1, 8 and 32 requests in flight (`same_concurrency_for_every_variant` in `results/step8_speculative.json`).

The brief runs this in SGLang. I ran it in vLLM 0.36.0, because SGLang 1.0.1 has no loader for EAGLE-3 checkpoints in the `speculators` format, which is the RedHatAI drafter's format (`NOTES.md` has the files I checked). Three servers ran in turn, each Qwen3-8B with thinking off (both drafters were trained without it): plain decoding, EAGLE-3 with 3 draft tokens and DFlash with 15 (each model card's setting). Each answered the first 128 GSM8K problems, greedy, at most 512 tokens.

| Requests in flight | Server | Tokens/s | Speedup over plain | Mean latency of a request, s | Mean acceptance length | Accuracy | Replies identical to plain |
|---|---|---|---|---|---|---|---|
| 1 | plain | 76.3 | 1.00 | 3.58 | | 94.5% | |
| 1 | EAGLE-3 | 174.5 | 2.29 | 1.58 | 2.63 | 93.8% | 59 of 128 |
| 1 | DFlash | 354.8 | 4.65 | 0.78 | 5.88 | 93.8% | 59 of 128 |
| 8 | plain | 587.3 | 1.00 | 3.67 | | 96.1% | |
| 8 | EAGLE-3 | 1,235.6 | 2.10 | 1.73 | 2.62 | 95.3% | 64 of 128 |
| 8 | DFlash | 2,157.0 | 3.67 | 1.00 | 5.84 | 94.5% | 61 of 128 |
| 32 | plain | 1,734.3 | 1.00 | 4.04 | | 94.5% | |
| 32 | EAGLE-3 | 3,260.3 | 1.88 | 2.18 | 2.63 | 94.5% | 67 of 128 |
| 32 | DFlash | 3,297.2 | 1.90 | 2.38 | 5.81 | 94.5% | 60 of 128 |

The mean acceptance length is the tokens a verification step produces: one from the target model plus the accepted draft tokens, that is 1 + accepted tokens / drafts, from vLLM's counters `vllm:spec_decode_num_drafts` and `vllm:spec_decode_num_accepted_tokens` ([vllm/v1/spec_decode/metrics.py at v0.36.0, lines 200 to 208 and 251 to 253](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/spec_decode/metrics.py#L200-L253)).

![Speculative decoding throughput and speedup](results/step8_speculative.png)

What it shows. The diffusion drafter is the better drafter at low load: it proposes 15 tokens in one pass and the target accepts on average 4.9 of them (an acceptance length of 5.9), against 1.6 of EAGLE-3's 3, so one request finished in 0.78 s instead of 3.58 s. As the server fills up, the spare compute that speculation uses runs out, and at 32 requests both drafters give the same speedup of about 1.9. Speculation changed accuracy by at most 1.6 points, but it did change the text: only 59 to 67 of 128 replies were identical to plain decoding's. That is not evidence that greedy speculative decoding loses quality: plain decoding's own replies differed between its runs at 1, 8 and 32 requests (55 to 58 of 128 identical, from the result files), so my guess is that batch shape changes this many replies in bfloat16. Qwen3-8B's replies are also long (median 255 tokens at 32 requests), and 2 to 5 of 128 hit the 512-token limit in every server.

#### Step 9 · Try the commercial edge
Status: not run yet. Not written. Needs: an Inception Labs key for Mercury 2 and a few dollars. I have not checked its API or prices, and I will ask before spending.

### Tier 2 · Stretch

#### Step 10 · RL a dLLM

Status: ran on 2 January 2027 on one rented machine with 4 NVIDIA A100s with 40 GB each (Google Cloud `a2-highgpu-4g`, spot, us-central1-a). Run: `./run.sh step10 train --max-steps=1472`, then `./run.sh step10 eval` and `./run.sh step10 report` (the report also runs on a Mac). The run I report was a 16-step probe (`--max-steps=16`) that `./run.sh step10 train --max-steps=1472` then resumed from its checkpoint, so its 1,472 steps include the probe's 16.

The brief gives no check for this step. What I compare: the share of sampled answers that are right, per rollout, against the Countdown GRPO run of lab 08 (`labs/08-thinking/results/step7_countdown.json`), and d1's own evaluation of LLaDA before and after training.

What runs. The training is d1's own code at commit `faf85d6` (`diffu-grpo/diffu_grpo_train.py` and its `DiffuGRPOTrainer`), with d1's config (`slurm_scripts/train.yaml`) and its Countdown settings (`countdown_base.sbatch`): LLaDA-8B-Instruct loaded in 4 bits with LoRA of rank 128 on every linear layer, 6 answers per prompt of 256 tokens each, sampled with 128 denoising steps in blocks of 32 at temperature 0.9, 8 policy updates per batch of answers (d1's μ), learning rate 3e-6, KL weight 0.04, clipping at 0.5, and 15% of the prompt masked at random for each log-probability estimate (d1's estimator: one forward pass with the whole answer masked). The reward is d1's: 1 for a right equation, 0.1 for an answer block with a wrong one, 0 with no answer block. The prompts are TinyZero's Countdown problems with 3 numbers, the data lab 08 used (pinned to the same revision; lab 08 also had problems with 4 numbers). `solution/d1_train.py` starts d1's script and adds six things, none of which changes a training step: a log of every reward call with its answers, a copy of the trainer's log, the pinned data revision, resuming from a checkpoint, running d1's sampler under `torch.no_grad()` (d1's [`generate`](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_trainer.py#L151) has no `no_grad` and is [called](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_trainer.py#L410-L432) outside one, which ran out of memory on a 40 GB A100; d1 trained on 80 GB ones), and passing d1's mask seed to `set_seed` as an int (d1's [`forward_process`](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_trainer.py#L242-L243) passes an element of a [tensor of seeds](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_trainer.py#L456), which Python 3.10, d1's version, accepted in `random.seed` by hashing the object and Python 3.12 refuses; only `torch.rand` draws the masks, and `torch.manual_seed` reads the same value either way). Resuming is needed because d1's script [calls `trainer.train()` with no argument](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_train.py#L119), and the data revision because its [loader](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/data_utils.py#L80) takes the Hub's latest.

Scale. d1 trained on 8 A100s with 80 GB for 5,000 steps (paper, appendix D.1). Here: 4 A100s with 40 GB, so half d1's batch (48 answers a step instead of 96: 6 answers of one prompt per GPU, two micro-batches a step), for 1,472 steps. That is 29% of d1's steps and about 15% of the answers d1 sampled (8,832 against 60,000), chosen to fit about $50 of GPU time. d1's own reward curve for this run (`media/rl_curves_train.png` in its repository) rises from about 0.25 to about 0.30 over the first 1,000 steps and to about 0.35 by 5,000.

The run resumed once, from the probe's checkpoint at step 16. d1's trainer does not save its micro-step counter (`self._step`) in checkpoints, so after the resume it counted from 0 again, and the `trainer_step` in the reward log is 32 too low (16 steps of 2 micro-batches) for every call after it: the last rollout is logged as 2896 and 2897 but belongs to optimizer step 1464. This does no harm here, because d1 uses that counter only modulo its μ (8) to pick the mask seed and modulo the gradient accumulation (2) to pick the buffered batch, and the resume point, 16 (like any checkpoint, a multiple of `SAVE_STEPS`, 64), is a multiple of 8, so both indices are the same as without the restart; when to sample new answers is decided by the saved optimizer step. `results/step10_samples.json` shows the logged `trainer_step` and, next to it, the corrected `micro_step` and the optimizer step `global_step` (`d1.true_micro_steps`).

The machine ran from 03:51 to 09:51 UTC with one stop: Google took the spot machine back 10 minutes after I created it, while I was still fixing the first starts' errors, and I started it again 11 minutes later. Training ran 1,472 steps in 5.14 hours (20.6 GPU-hours, from the reward log's clock, which includes loading the model); d1's evaluation of the two models took about 15 minutes. Each GPU held about 10.5 GB early in training (my reading of nvidia-smi, not logged).

Result (`results/step10_diffu_grpo.json`; each number is over the first or the last 25 rollouts, 600 answers each; a rollout is one micro-batch on every GPU, 4 prompts with 6 answers each):

| | First 25 rollouts | Last 25 rollouts |
|---|---|---|
| Mean reward (d1's: 1, 0.1 or 0) | 0.228 | 0.272 |
| Share of answers with a right equation | 0.148 | 0.193 |
| Share of answers with an answer block | 0.945 | 0.978 |

d1's own evaluation (`results/step10/eval_base.json`, `eval_final.json`; 256 problems with 3 numbers, 256 tokens, 128 steps, greedy, with d1's [prompt](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/eval/countdown.py#L7-L18), which asks for the expression in `\boxed{}`, and d1's [parser](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/eval/parse_and_get_acc.py#L221-L227), which falls back to the `<answer>` block when there is no `\boxed{}`):

| Model | Right of 256 | Accuracy | d1's paper, same setting |
|---|---|---|---|
| LLaDA-8B-Instruct | 43 | 16.8% | 19.5% |
| after 1,472 steps of diffu-GRPO | 49 | 19.1% | 31.3% (best checkpoint of 5,000 steps) |

The two files contain d1's 256 Countdown test problems (`dataset/countdown_cd3_test.jsonl` in d1's repository, Apache-2.0, Copyright the d1 authors), one per item with the model's extracted answer.

On the same problems, 15 were right both times, 28 only before training, 34 only after, and 179 neither (`eval_paired`). 34 against 28 is well within chance: a two-sided sign test on the 62 problems that changed gives p = 0.53 (my arithmetic, not in the file).

![Share of answers correct per rollout, d1 against lab 08](results/step10_curves.png)

What it shows. At 29% of d1's steps and half its batch, diffu-GRPO moved LLaDA a little during training and not measurably on d1's test set. The share of sampled answers that are right rose from 0.148 to 0.193 over 368 rollouts, flat at first and rising slowly later: between 0.142 and 0.163 in each of the first seven windows of 25 rollouts (600 answers each, the first 4,200 answers), then between 0.173 and 0.215, with 0.185 in the last, shorter window (`rollouts` in the summary); that matches the shape of d1's own curve, which gains about 0.05 of reward in its first 1,000 steps. The answers did not get longer (about 223 tokens, `completion_length`), and the share of prompts whose 6 answers all scored the same, which give GRPO nothing to learn from, went from 0.31 to 0.39. My LLaDA baseline is 2.7 points below d1's reported 19.5%; I did not find the cause (d1 also reports its RL models at their best checkpoint, evaluated every 100 steps from step 600, while I evaluated only the last one).

Against lab 08's autoregressive run the difference is large in both directions. Lab 08's Qwen3-1.7B-Base started near zero (0.007) and reached 0.495 of its answers right after 12,800 answers; LLaDA starts at 0.15 (it is an instruction-tuned 8B model, and 95% of its answers already have an answer block) and gains 0.045 in 8,832 answers. The two tasks differ too: lab 08's problems have 3 or 4 numbers, its reward is correctness only (its format reward was almost never earned), and its answers could be 1,024 tokens long (635 on average). Per answer, d1's loop cost 8.4 GPU-seconds against lab 08's 0.24 (20.6 GPU-hours for 8,832 answers, against 0.85 for 12,800), about 35 times as much, for three reasons I can name: LLaDA needs 128 full forward passes over prompt and answer to write 256 tokens with no KV cache, the model is about five times larger and runs in 4 bits, and each batch of answers is trained on 8 times (d1's μ). Lab 08 generated with vLLM. So with one GPU-hour the AR model learned the task from scratch, and with 20 the dLLM barely moved; this run says little about what diffu-GRPO does at d1's full length.

A sampled answer from the last rollout (`results/step10_samples.json`, numbers [49, 98, 90], target 88; reward 0.1): the reasoning ends "7. Subtracting 49 from 90 gives us 89, which is just one unit away from our target." and the answer block says `98-90-49`, which is -41. The arithmetic in the reasoning is often wrong in this way.

#### Step 11 · Convert an AR model

Status: ran on 2 January 2027 on rented NVIDIA A100s with 40 GB (Google Cloud `a2-highgpu-1g`, spot, us-central1-a): the block-diffusion fine-tune and every evaluation on one machine, the AR control's fine-tune and its evaluation on a second machine of the same type at the same time. Run: `./run.sh step11 data`, `./run.sh step11 train`, `./run.sh step11 train --objective=ar` (the control), `./run.sh step11 eval` and `./run.sh step11 report`.

The brief gives no check for this step. What I measure: GSM8K accuracy and tokens per second for the AR model, for my conversion of it, and for NVIDIA's own conversion of the same model, with the same prompt and answer check as steps 5 to 8.

The recipe. Fast-dLLM v2's training code is in the model file NVIDIA published with its checkpoints (`modeling.py` in `Efficient-Large-Model/Fast_dLLM_v2_1.5B`, Apache-2.0); `solution/blockdiff.py` explains it. In short, the answer is cut into blocks of 32 tokens, a random share of each block is replaced by a mask token, and the model learns to fill the masks while it sees its own block both ways and the clean blocks before it ([`block_diff_mask`](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B/blob/25093b6f63300adfd57f72145083c8a528fe4f16/modeling.py#L44-L87)); every sequence is trained twice in the same batch with [complementary masks](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B/blob/25093b6f63300adfd57f72145083c8a528fe4f16/modeling.py#L600-L613), so every answer token is predicted once; and the hidden state at position i - 1 predicts token i, as in the AR model the weights come from (the paper calls this the token shift): the model's [loss](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B/blob/25093b6f63300adfd57f72145083c8a528fe4f16/modeling.py#L641) is transformers' [`ForCausalLMLoss`](https://github.com/huggingface/transformers/blob/v4.53.1/src/transformers/loss/loss_utils.py#L45-L67), which shifts the labels by one. The conversion is therefore: load Qwen2.5-1.5B-Instruct's weights into that model class (every name matches), add the mask token (id 151665, a spare row of Qwen2.5's embedding), and fine-tune on chat data with every sample padded with mask tokens to a whole number of blocks. Decoding is Fast-dLLM's own [`batch_sample`](https://github.com/NVlabs/Fast-dLLM/blob/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b/v2/generation_functions.py#L17) (`v2/generation_functions.py`): blocks left to right, each in sub-blocks of 8, filling every masked position whose probability is above a threshold.

What I chose. The AR model is Qwen2.5-1.5B-Instruct, the smaller of the paper's two, so NVIDIA's `Fast_dLLM_v2_1.5B` is a reference made from the same weights with the full recipe. The data is the paper's source, NVIDIA's Llama-Nemotron post-training dataset (CC-BY-4.0, pinned), which the paper only calls "a subset"; I took the first rows with thinking off from its math file (70% of the tokens) and its chat file (30%), about 40 million tokens in rows of 2,048 (`results/step11_data_bd.json`). Full fine-tuning in bf16 with fp32 master weights and AdamW, learning rate 2e-5 (the paper's for 1.5B), warm-up over the first 8.3% of steps (the paper's 500 of 6,000), then constant, 32 rows of 2,048 tokens a step. The control trains the AR model on the same data source, the same number of rows and steps and the same settings with the ordinary next-token loss (its rows are the start of the same stream without the mask padding, so it read 29,212 math and 11,659 chat samples against 28,774 and 11,482, `results/step11_data_ar.json`), as the paper's "Nemo-FT" baseline does, so that a change in accuracy can be split into what the data did and what the conversion did.

Scale. The paper trained the 1.5B model for 6,000 steps of 256 rows of 2,048 tokens, 3.15 billion tokens, on 64 A100s for about 8 hours (paper, section 4.1 and appendix A.1; its abstract says about 1 billion tokens, which matches the 7B run, 1.31 billion). Here: about 40 million tokens, 1.3% of that, on one A100 with 40 GB.

Machines and times (`results/step11_train_bd.json`, `step11_train_ar.json`): the block-diffusion fine-tune took 4.31 hours (610 steps, 40.0 million tokens, 2,575 tokens a second, at most 30.7 GB of GPU memory), the AR control 1.35 hours (8,246 tokens a second; it runs each row once, not as two views of twice the length). The data (`results/step11_data_bd.json`) holds 19,530 rows, 34.4 million answer tokens that are trained on and 0.62 million mask tokens of padding (1.6%), from the first 28,774 math rows and 11,482 chat rows with thinking off. Twelve of the 610 steps (fifteen for the control) logged a NaN loss: a row with no answer token in it, such as a piece of a long question, gives a mean over no tokens. PyTorch returns NaN for that loss and a zero gradient (I checked this on a CPU), the gradient norm stayed finite at those steps, and the loss after them was normal.

Result on the first 200 GSM8K test problems at batch 32, and on the first 50 at batch 1 (`results/step11_convert.json`, built from the files in `results/step11/`). Every row ran on lab16t2b except the AR control's, which ran on lab16t2c, a second machine of the same type (`a2-highgpu-1g`, one A100 40 GB), so its speeds come from a different GPU of the same model:

| Model | Decoding | Accuracy, 200 problems | Tokens/s, batch 32 | Accuracy, first 50, batch 1 | Tokens/s, batch 1 | Answers cut off at 512 tokens, of 200 |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (AR) | greedy, KV cache | 73.5% | 388.1 | 70% | 31.3 | 4 |
| AR control: the same, fine-tuned on my 40 M tokens with next-token loss | greedy, KV cache | 60.5% | 389.9 | 52% | 29.1 | 27 |
| NVIDIA's Fast_dLLM_v2_1.5B (about 3.15 B tokens) | threshold 1.0 | 61.5% | 334.6 | 60% | 27.5 | 9 |
| | threshold 0.9 | 60.5% | 426.4 | 56% | 53.8 | 8 |
| | threshold 0.9, sub-block cache | 60.0% | 414.3 | 60% | 53.5 | 10 |
| Mine: Qwen2.5-1.5B-Instruct after 40 M tokens of the recipe | threshold 1.0 | 46.0% | 357.6 | 54% | 27.6 | 23 |
| | threshold 0.9 | 40.0% | 423.0 | 50% | 45.6 | 28 |
| | threshold 0.9, sub-block cache | 42.5% | 405.4 | 48% | 43.9 | 23 |

And along the way (batch 32, 200 problems; the checkpoints kept at 1/8, 1/4, 1/2 and all of the tokens):

| Training tokens | 0 | 5.0 M | 10.0 M | 20.0 M | 40.0 M |
|---|---|---|---|---|---|
| Mine, threshold 1.0 | 0.0% | 26.5% | 37.5% | 44.0% | 46.0% |
| Mine, threshold 0.9 | 0.0% | 27.5% | 35.5% | 40.0% | 40.0% |
| AR control | (73.5%, the model before fine-tuning) | 64.0% | 64.0% | 61.0% | 60.5% |

![Training loss, accuracy against training tokens, and accuracy against speed](results/step11_convert.png)

What it shows.

- Quality. After 1.3% of the paper's tokens my conversion keeps 46.0% of 200 problems right, against 73.5% for the AR model it came from, and it was still improving (26.5, 37.5, 44.0, 46.0 as the tokens doubled), though the last doubling added only 2 points. The AR weights loaded as they are into the block-diffusion model answer nothing: they end their replies after about 7 tokens, so the conversion is learned, not free. Most of the AR model's loss is not the conversion at all: the AR control, trained on the same data source, rows and steps with the ordinary loss, fell from 73.5% to 60.5%. My reading is that the Llama-Nemotron math answers (written by Llama-3.3-70B, with the answer in `\boxed{}`) pull the model away from the prompt's "The answer is N" format and from its own style; I did not check this beyond noting that the control's answers got longer (294 tokens on average against 249) and were cut off more often (27 against 4). Against the control, my conversion loses another 14.5 points. NVIDIA's conversion, with about 80 times my tokens, scores 61.5%, level with my AR control. The paper's own table points the same way at full scale: 62.0% on GSM8K for its block-diffusion 1.5B model against 58.5% for Qwen2.5-1.5B fine-tuned on the same data with the ordinary loss, and 57.0% for the original (with lm-evaluation-harness's prompt, not mine, so these numbers are not comparable with my table, only their order is). So at full scale the conversion costs nothing against the same data; at 1.3% of the tokens it still costs 14.5 points.
- Speed. Both decoders are plain PyTorch in transformers, so this compares the two decoding schemes in the same framework, not against a serving engine (vLLM ran a 7B model at 1,978 tokens a second at batch 32 in step 7). At batch 1, parallel decoding at threshold 0.9 made NVIDIA's model 1.7 times as fast as the AR model (53.8 against 31.3 tokens a second) and mine 1.5 times (45.6); at threshold 1.0, one token a pass, both are slightly slower than AR. At batch 32 the tokens per second mostly measure the longest reply in each wave of 32, because a wave ends with its slowest reply (`wave_seconds_with_a_512_token_reply` and `wave_seconds_without` in the summary): the AR model's waves that held a reply cut off at 512 tokens took 20.1 to 20.9 s, the others 12.8 to 17.2 s, and every wave of the AR control held one (21.1 to 21.7 s). Comparing only waves that held a 512-token reply, the AR model took 20.1 to 20.9 s, NVIDIA's model at threshold 0.9 15.8 to 18.5 s, mine at 0.9 13.6 to 19.6 s (the 13.6 s wave is the last one, with 8 rows), and both at threshold 1.0 about 20 to 21.7 s. So at batch 32 parallel decoding gains much less than at batch 1 (426 against 388 tokens a second overall, 1.1 times). My guess, which I did not test, is that with 32 rows a forward pass already keeps the GPU busy, so filling several tokens per pass saves less. The sub-block cache did not speed anything up here. Threshold 0.9 (with or without the sub-block cache) cost NVIDIA's model 1 to 1.5 points on the 200 problems and 0 to 4 on the 50 at batch 1, and mine 3.5 to 6 points on the 200 and 4 to 6 at batch 1; it also sped mine up less (1.5 against 1.7 times at batch 1). My guess is that a model trained less is less sure of its tokens, so fewer pass the threshold together and those that do are more often wrong; I did not count passes per token to check.
- Batch 1 against batch 32. On the same 50 problems, accuracy differs by up to 8 points between the two batch sizes for my model and by 2 to 4 for the others (`accuracy_first_50` in the summary). Fast-dLLM's `batch_sample` pads shorter prompts on the right with mask tokens, which are then filled as part of the answer, and bf16 results change with the batch shape, as steps 6 and 8 found; I did not separate the two.

## Lab checks

The course's success criteria for the whole lab.

- [x] A quality-versus-time curve across step counts for your tiny diffusion model, with the AR twin marked. Step 2 (quality is GPT-2 perplexity, not an LLM judge).
- [x] Infilling and reversal comparisons with concrete examples. Steps 3 and 4; the infilling examples are in `results/step3_infilling.json` and the reversal tables above.
- [x] An accuracy-versus-throughput plot for LLaDA and Dream against the AR baseline at batch 1 and 32, with the crossover batch size named. Steps 6 and 7. There is no crossover to name: the AR server was ahead at every batch size from 1 to 32 on one A100. The AR model's accuracy is held down by the 256-token cap (step 6).
- [x] A speculative-decoding comparison of DFlash and EAGLE-3 on the same model. Step 8, in vLLM rather than SGLang.

## Tests

`./run.sh test` runs the tests in `tests/`, the same ones CI runs. There are 116, and they take about 2 seconds. They download nothing and need no trained model or GPU. Against the starter, the ones that test the TODO functions fail until you write them (40 do). They check:

- Masked diffusion (`diffusion.py`): position 0 is never hidden, a share t of tokens is hidden at time t, each sequence has its own t, hidden tokens are replaced by MASK and the others are untouched, the loss with uniform logits is log(vocabulary) over t, it ignores positions that are not hidden and doubles when t halves, MASK and the reserved ids cannot be predicted, a reverse step reveals a share (t minus s) over t of the hidden tokens and never changes a revealed one, and the last step reveals everything.
- The model (`model.py`): causal logits do not depend on later tokens and bidirectional ones do, decoding with the key/value cache gives the same logits as one full pass, one optimiser step lowers the loss for both kinds, the untrained loss is near log of the vocabulary, and the default twin has about 23 M parameters.
- Sampling (`sampling.py`): AR generation keeps the prompt and has the right length and is repeatable, and diffusion sampling fills every MASK, keeps the tokens that were given and leaves a gap's two sides untouched.
- Data and training: windows, story starts and the "one story" test, special token ids, decoding, the learning-rate schedule, and that both twins see batches in the same order.
- Steps 3 and 4: the AR log-probability of the ending against a hand calculation, how the gap and the ending are split in GPT-2's tokens, the made-up names and pairs, that training facts always put the mentor first, and that each test has one MASK and the right answer.
- Tier 1's answer check (`gsm8k.py`): the answer after "The answer is" in several forms, the last number when that phrase is missing, GSM8K's reference answers, and that the hash changes when the prompt or the problems change.
- Tier 1's decoding rules (`decode.py`): the threshold picks every confident masked position and always at least one per row, never a position that is not masked; without a threshold, the k most confident; LLaDA's split of a block's tokens over its passes; and Dream's shift of the logits by one position.
- Tier 1's batched decoder, with a fake model whose prediction depends only on the position: the three cache settings give the same answer, a confident model fills a block in one pass and an unsure one a token per pass, the padding is masked and the prompts kept, and stopping early changes no text.
- Tier 1's throughput, the crossover (including no crossover, and the AR model ahead from batch 1), skipping finished result files (plain or gzipped), the prompt-hash check for files with different numbers of problems, reading vLLM's metrics, step 6's grid, the vLLM command line with its pinned revision, and that every model, the data and Fast-dLLM are pinned to a commit.
- Tier 2: how step 10 groups d1's logged reward calls into rollouts, undoes the restart of d1's micro-step counter after a resume, and reads lab 08's run, that d1's accelerate config keeps its settings with the GPU count changed, how step 11 marks the trained tokens of a sample and pads each sample with mask tokens to whole blocks (no block holds two samples), its cut of a reply at the stop token and 512 tokens, and that the models, data and code are pinned to commits.
- That no result file, including the gzipped ones in subfolders, contains a home folder path, or the user or machine name of the computer running the tests, and that every starter module imports.

Not tested here: the steps end to end (I ran them), GPT-2 scoring against a reference, and the numbers in the README (they come from the result files). The agreement of `decode.py` with Fast-dLLM's own code needs Fast-dLLM's model files and transformers 4.49.0, so it is checked by `./run.sh smoke` on small random models and by step 5 on the real ones, not by these tests.

## Results

| File | From |
|---|---|
| `step1_twins.json`, `step1_twins.png` | Step 1: both curves, the final held-out losses, FLOPs and parameter counts |
| `step2_step_dial.json`, `.png` | Step 2: the table above, with three sample texts per row |
| `step3_infilling.json` | Step 3: the table above, with three examples per method |
| `step4_reversal.json` | Step 4: accuracy at each checkpoint, for every test |
| `step5/llada.json`, `dream.json`, `qwen.json` | Step 5: the comparisons with Fast-dLLM's own functions, and the three ways of decoding, with every reply |
| `step6/*.json.gz`, `step6_frontier.json`, `.png` | Step 6: one file per model, setting and batch size, with every reply; the summary and the plot |
| `step7/*.json.gz`, `step7_crossover.json`, `.png` | Step 7: one file per model and batch size; the throughputs and the crossover |
| `step8/*.json.gz`, `step8_speculative.json`, `.png` | Step 8: one file per server and concurrency, with every reply and vLLM's speculative counters; the summary |
| `step10/eval_base.json`, `eval_final.json`, `step10_diffu_grpo.json`, `step10_curves.png`, `step10_samples.json` | Step 10: d1's evaluation of each model with every problem's result; the summary with every rollout of d1 and of lab 08; the plot; the first and last rollouts' answers in full |
| `step11/*.json.gz`, `step11_convert.json`, `.png`, `step11_data_*.json`, `step11_train_*.json` | Step 11: one file per model, setting and batch size, with every reply; the summary and the plot; the training data's counts; each fine-tune's settings, time and loss per step |
| `gpu_runs.json` | The rented machines, their hours and their cost |

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run. The `git_commit` field is the last commit before the run, marked dirty if the code was not committed yet. The trained twins are not saved in the repo. Steps 1 to 4 cost nothing; steps 5 to 8 cost about $9.30 of GPU time, steps 10 and 11 about $69.40.

The per-unit files of steps 6 to 8 are gzipped (`gzip -9 -n`), which takes them from 6 MB to about 1.5 MB; nothing was removed from them. `solution/measure.py` reads a `.json.gz` wherever the `.json` is missing. The per-unit files were written on the A100 from commit `71d99a0`. The three summaries (`step6_frontier`, `step7_crossover`, `step8_speculative`) were rebuilt from them on my Mac with `./run.sh step6 report` (and `step7`, `step8`) after I fixed step 6's check, so their `environment` names the Mac, not the A100; the numbers in them come only from the per-unit files.

Step 10's and step 11's summaries (`step10_diffu_grpo.json`, `step11_convert.json` and their plots) were also rebuilt on my Mac with `./run.sh step10 report` and `./run.sh step11 report`, from the files written on the GPU machines (step 10's from its reward log, which stays in `outputs/` because it holds every answer, 5.7 MB). Step 11's AR control ran on a second machine; its `step11_train_ar.json` names Fast-dLLM v2's model code in `model_code`, which is wrong (it trained transformers' own Qwen2 model); the code now writes the right name.

## What I did not do

- An LLM judge for steps 2 and 3, and a blind comparison of the infills.
- A second seed, a learning-rate search, or a longer run for the diffusion twin, which is still improving when it stops.
- MDLM's sampling cache, so the diffusion times are not what a good sampler gives.
- A fair accuracy comparison with the AR model: Qwen2.5 needs a longer limit than 256 tokens (step 6). Rerunning only its two step 6 units with 512 tokens would take a few minutes on a new GPU machine (the Tier 1 machine is deleted); it needs a `--max-tokens` option that I have not added.
- More than one run of each Tier 1 setting, error bars, or the peak GPU memory.
- Profiling why the dual cache alone made both dLLMs slower at batch 1 (step 5), or why a LLaDA pass costs three times a Dream pass at batch 32 (step 7).
- An LLM judge or a second dataset for Tier 1: accuracy is GSM8K's exact answer only, on 200 problems for step 6, 64 for step 7 and 128 for step 8.
- SGLang. Step 8 runs in vLLM (see step 8), and the brief's `pip install sglang dflash` is not used.
- Speeding up Fast-dLLM's code (CUDA graphs, a vectorised cache write).
- Step 9 (Mercury 2's API), which needs an Inception Labs key and a few dollars; I have not checked its API.
- Step 10 at d1's scale (8 A100s with 80 GB, 5,000 steps, about 7 times this run's answers), d1's SFT stage before RL, an evaluation of intermediate checkpoints (d1 reports its best one), or more than one seed. A run this short cannot say whether diffu-GRPO works; it shows what it costs per answer next to an AR run.
- Step 11 at the paper's scale (3.15 billion tokens on 64 A100s), the paper's other benchmarks, the 7B model, a second seed, or a count of forward passes per token. The AR baselines ran in transformers, not vLLM, so the speed comparison is between decoding schemes in one framework and says nothing about a served AR model. I did not look into why the AR control lost 13 points on GSM8K beyond its longer answers.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 32
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- DFlash drafter for Qwen3-8B: https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16
- EAGLE-3 drafter for Qwen3-8B: https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3
- Fast-dLLM paper (Wu et al., 2025): https://arxiv.org/abs/2505.22618
- MDLM code: https://github.com/kuleshov-group/mdlm
- MDLM paper (Sahoo et al., 2024): https://arxiv.org/abs/2406.07524
- Zheng et al., 2024, on sampling in float32: https://arxiv.org/abs/2409.02908
- GPT-2 small, the scorer: https://huggingface.co/openai-community/gpt2
- LLaDA-8B-Instruct: https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct
- Dream-7B: https://huggingface.co/Dream-org/Dream-v0-Instruct-7B
- Fast-dLLM: https://github.com/NVlabs/Fast-dLLM
- Qwen2.5-7B-Instruct: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
- DFlash: https://github.com/z-lab/dflash
- d1: https://github.com/dllm-reasoning/d1
- d1 paper (Zhao et al., 2025): https://arxiv.org/abs/2504.12216
- Fast-dLLM v2 paper (Wu et al., 2025): https://arxiv.org/abs/2509.26328
- Fast-dLLM v2 1.5B, NVIDIA's checkpoint and model code: https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_1.5B
- Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Llama-Nemotron post-training dataset: https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset
- Countdown data (TinyZero): https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
- Mercury 2: https://www.inceptionlabs.ai/
