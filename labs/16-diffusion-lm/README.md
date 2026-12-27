# Lab 16 · Train a tiny diffusion LM, then race a real one against autoregression

Course chapter 32, "Diffusion language models", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `diffusion-lm`.

This lab trains a small masked diffusion language model and an autoregressive twin of the same size, and compares them on quality against sampling steps, on infilling and on the reversal problem. On a rented H100 it races open diffusion LLMs against an autoregressive model at several batch sizes, and tries a diffusion drafter for speculative decoding.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

- Tier 0 steps 1 to 4 are written and ran on my Mac (M1 Pro, 16 GB, PyTorch on MPS) on 27 December 2026. Their automated checks pass. The twins are 23.3 M parameters each (the brief says about 25 M), and I trained each on 40.6 M tokens, one seed.
- The brief's paid judge is not used (see step 2). The Tier 0 numbers come from GPT-2 small and from the twins' own held-out loss.
- Tier 1 (steps 5 to 9) and Tier 2 (steps 10 and 11) are not written. Steps 5 to 8, 10 and 11 need a GPU, and every GPU step waits until I have one. Step 9 needs no GPU but costs a few dollars and an Inception Labs key; I have not checked that API yet. All are in `gpu/BACKLOG.md`.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop, ideally with Apple silicon or a GPU. About 1 GB of disk. | $0, about 10 h |
| Tier 1 | One H100. | about 6 GPU-hours, $15 to 30 |
| Tier 2 | 2 to 8 GPUs. | not given |

On my M1 Pro, the two twins trained for 1,906 s and 2,044 s (those are in the result file). The other times are my rough readings of the clock, not logged: step 1 about 70 minutes with the data, step 2 about 15 minutes, step 3 about 8 and step 4 about 30. The course's estimates are its own. Other programs (a virtual machine and several GB of swap) were using the machine the whole time. The code takes `--device cpu`, `mps` or `cuda`. I ran `mps` for the committed results and `cpu` only for the small runs that `scripts/run_all.sh` does. I have not run it on CUDA.

Steps that call a model API read the key from the provider's environment variable. Never put a key in a file in this repo. Steps 1 to 4 call no API.

## Setup

```bash
cd labs/16-diffusion-lm
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps and the hardware each one needs
```

`uv sync` uses Python 3.12 and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Pinned packages: torch 2.16.0, transformers 5.27.1, datasets 5.2.0, tokenizers 0.23.3, numpy 2.5.5 and matplotlib 3.11.2. On Linux, `uv sync` installs the CPU-only build of torch.

Step 1 downloads one TinyStories training file (249 MB) and the validation file (10 MB), pinned to a dataset commit, and builds the tokenizer and token files in `outputs/data/` (ignored by git, about 450 MB with the downloads). Step 2 downloads GPT-2 small (about 550 MB), also pinned. The trained twins go in `outputs/work/` and are not committed.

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

`./run.sh <step>` and `./run.sh test` use `solution/`. Put `FLAB_CODE=starter` in front to use your code in `starter/` instead:

```bash
FLAB_CODE=starter ./run.sh step1   # runs starter/step1.py until it reaches a TODO
FLAB_CODE=starter ./run.sh test    # runs the same tests against your code
```

Step 1 needs every TODO. Starter runs write to `outputs/starter/`, which git ignores, so they never overwrite the committed results. `FLAB_SMALL=1` runs any step at a tiny size (600 stories, 20 training steps, a 2-layer model) in under a minute; `scripts/run_all.sh` does this, and the small runs write to `outputs/solution-small/`, not to `results/`.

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

### Tier 1 · One rented H100

#### Step 5 · Run open dLLMs fast
Status: not run yet. Not written. Needs: one H100. It is in `gpu/BACKLOG.md`.

#### Step 6 · Map the frontier
Status: not run yet. Not written. Needs: one H100.

#### Step 7 · Find the crossover
Status: not run yet. Not written. Needs: one H100.

#### Step 8 · Draft with diffusion
Status: not run yet. Not written. Needs: one H100.

#### Step 9 · Try the commercial edge
Status: not run yet. Not written. Needs: an Inception Labs key for Mercury 2 and a few dollars. I have not checked its API or prices, and I will ask before spending.

### Tier 2 · Stretch

#### Step 10 · RL a dLLM
Status: not run yet. Not written. Needs: 2 to 8 GPUs.

#### Step 11 · Convert an AR model
Status: not run yet. Not written. Needs: 2 to 8 GPUs.

## Lab checks

The course's success criteria for the whole lab.

- [x] A quality-versus-time curve across step counts for your tiny diffusion model, with the AR twin marked. Step 2 (quality is GPT-2 perplexity, not an LLM judge).
- [x] Infilling and reversal comparisons with concrete examples. Steps 3 and 4; the infilling examples are in `results/step3_infilling.json` and the reversal tables above.
- [ ] An accuracy-versus-throughput plot for LLaDA and Dream against the AR baseline at batch 1 and 32, with the crossover batch size named. Not written, needs an H100.
- [ ] A speculative-decoding comparison of DFlash and EAGLE-3 on the same model. Not written, needs an H100.

## Tests

`./run.sh test` runs the tests in `tests/`, the same ones CI runs. There are 50, and they take about 2 seconds. They download nothing and need no trained model or GPU. Against the starter, the ones that test the TODO functions fail until you write them (19 do). They check:

- Masked diffusion (`diffusion.py`): position 0 is never hidden, a share t of tokens is hidden at time t, each sequence has its own t, hidden tokens are replaced by MASK and the others are untouched, the loss with uniform logits is log(vocabulary) over t, it ignores positions that are not hidden and doubles when t halves, MASK and the reserved ids cannot be predicted, a reverse step reveals a share (t minus s) over t of the hidden tokens and never changes a revealed one, and the last step reveals everything.
- The model (`model.py`): causal logits do not depend on later tokens and bidirectional ones do, decoding with the key/value cache gives the same logits as one full pass, one optimiser step lowers the loss for both kinds, the untrained loss is near log of the vocabulary, and the default twin has about 23 M parameters.
- Sampling (`sampling.py`): AR generation keeps the prompt and has the right length and is repeatable, and diffusion sampling fills every MASK, keeps the tokens that were given and leaves a gap's two sides untouched.
- Data and training: windows, story starts and the "one story" test, special token ids, decoding, the learning-rate schedule, and that both twins see batches in the same order.
- Steps 3 and 4: the AR log-probability of the ending against a hand calculation, how the gap and the ending are split in GPT-2's tokens, the made-up names and pairs, that training facts always put the mentor first, and that each test has one MASK and the right answer.
- That no result file contains a home folder path, or the user or machine name of the computer running the tests, and that every starter module imports.

Not tested: the steps end to end (I ran them), GPT-2 scoring against a reference, and the numbers in the README (they come from the result files).

## Results

| File | From |
|---|---|
| `step1_twins.json`, `step1_twins.png` | Step 1: both curves, the final held-out losses, FLOPs and parameter counts |
| `step2_step_dial.json`, `.png` | Step 2: the table above, with three sample texts per row |
| `step3_infilling.json` | Step 3: the table above, with three examples per method |
| `step4_reversal.json` | Step 4: accuracy at each checkpoint, for every test |

Each JSON file has two parts: `result`, the numbers the step measured and its settings, and `environment`, the date, hardware, OS, Python version and package versions of the run. The `git_commit` field is the last commit before the run, marked dirty if the code was not committed yet. The trained twins are not saved in the repo. No money was spent.

## What I did not do

- An LLM judge for steps 2 and 3, and a blind comparison of the infills.
- A second seed, a learning-rate search, or a longer run for the diffusion twin, which is still improving when it stops.
- MDLM's sampling cache, so the diffusion times are not what a good sampler gives.
- Steps 5 to 11.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 32
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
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
- Mercury 2: https://www.inceptionlabs.ai/
