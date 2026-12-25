# Lab 20 · Look inside the models you already use

Course chapter 36, "Interpretability: looking inside", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `interpretability`.

This lab traces circuits in Gemma-2-2B on Neuronpedia and tests one with an intervention, learns TransformerLens hooks on GPT-2 small, races an activation probe against an LLM judge at catching prompt injections, and steers a model with a vector. On a rented GPU it uses Gemma Scope sparse autoencoders and diffs a model before and after a fine-tune.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Not started. No step has been written or run yet, so this lab has no results.

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop and a browser. The circuit-tracer notebooks also run on a free Colab GPU. The judge in step 4 needs a little API credit. | $0, about 12 hours |
| Tier 1 | One rented GPU. | about 8 GPU-hours, $10–40 |
| Tier 2 | Not stated in the course. | not given |

Tier 0 runs on a laptop. Tier 1 needs one rented GPU (or, for some labs, only API credit). Tier 2 is a stretch on more hardware. The estimates are the course's, not measurements of mine.

## Setup

Status: not tested yet. `uv lock` resolves the pinned packages below for macOS and Linux, but I have not installed them or run any step.

```bash
cd labs/20-interpretability
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: circuit-tracer 0.5.5, transformer-lens 3.9.0, transformers 5.27.1, scikit-learn 1.10.0, torch 2.16.0, matplotlib 3.11.2, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

On Linux, `uv sync` installs the CPU-only build of torch from PyTorch's own index, so Tier 0 doesn't download several GB of CUDA libraries; on a Linux machine with an NVIDIA GPU, the GPU-tier setup (not written yet) installs the CUDA build of torch.

Code the course points to as a reference (read or cloned, not installed by `uv sync`): the circuit-tracer tutorial notebook (safety-research on GitHub).

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 1: sae-lens 6.59.1, transformers 5.27.1. Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

The course pins transformer-lens 4.5.0, but circuit-tracer 0.5.5 requires transformer-lens below 4, so this lab pins 3.9.0, the newest 3.x release (see NOTES.md).

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Trace three behaviours

Status: not run yet. Needs: a browser (Neuronpedia). Run: `./run.sh step1`

Check: On Neuronpedia, click "+ New Graph" to build your own graph; no installation is needed.

#### Step 2 · Test one graph causally

Status: not run yet. Needs: laptop or a free Colab GPU. Run: `./run.sh step2`

Check: The tutorial notebook replicates the paper's two-hop example on Gemma-2-2B; get its intervention working unchanged before you try your own.

#### Step 3 · Learn the hooks

Status: not run yet. Needs: laptop CPU. Run: `./run.sh step3`

Check: Induction heads show up as attention from a token to the token after its earlier occurrence, on a repeated random sequence.

#### Step 4 · Race a probe against a judge

Status: not run yet. Needs: laptop and an API key for the judge. Run: `./run.sh step4`

Check: Test the probe on the held-out injection style only after you have finished choosing its layer and settings.

#### Step 5 · Steer

Status: not run yet. Needs: laptop (MPS helps). Run: `./run.sh step5`

Check: Sweep the steering strength; too much breaks fluency, so report the setting that changes length without hurting accuracy.

### Tier 1 · One rented GPU

#### Step 6 · Use real dictionaries

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step6`

Check: A real feature should fire on new examples of the concept you did not use to find it.

#### Step 7 · Replicate the reality check

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step7`

#### Step 8 · Diff your own fine-tune

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step8`

Check: Run the same fixed prompt set through both models and compare feature activations on identical tokens.

#### Step 9 · Read an agent's mind

Status: not run yet. Needs: one rented GPU. Run: `./run.sh step9`

### Tier 2 · Stretch

#### Step 10 · Interpret experts

Status: not run yet. Needs: not stated. Run: `./run.sh step10`

#### Step 11 · Train your own dictionary

Status: not run yet. Needs: not stated. Run: `./run.sh step11`

## Lab checks

The course's success criteria for the whole lab. None is met yet.

- [ ] Three labelled attribution graphs, with at least one intervention that changes the output as predicted.
- [ ] A probe-versus-judge table: in- and out-of-distribution accuracy, latency and cost per 1,000 checks.
- [ ] A steering result with effect size and side effects measured.
- [ ] A model-diff report naming the features your fine-tune changed, and an evaluation-awareness count for real-feeling versus benchmark transcripts.

## Tests

`./run.sh test` runs the tests in `tests/` that are marked `cpu`, the same ones CI runs. There are none yet.

## Results

None yet. Result files from real runs will go in `results/`, each with the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 36
- Harbor: https://github.com/laude-institute/harbor
- Qwen3-30B-A3B: https://huggingface.co/Qwen/Qwen3-30B-A3B
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- Neuronpedia: https://www.neuronpedia.org/
- circuit-tracer notebook: https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb
- TransformerLens: https://github.com/TransformerLensOrg/TransformerLens
- Gemma Scope 2: https://huggingface.co/google/gemma-scope-2
- SAELens: https://github.com/decoderesearch/SAELens
