# Frontier AI labs

Code, solutions and checks for the 21 labs in my free course [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/).

There is one folder per lab. Each has, or will have, a starter with the core logic left as `TODO`s, a full solution, a `run.sh` that runs one step at a time, tests that turn the course's checks into asserts, and the results of the runs I have actually done.

The course chapters and the full lab briefs are on my site and need a free subscription. The README in each lab folder summarises the lab in a few sentences, lists the steps and the course's checks, and links to the course for the rest.

## Status

The laptop steps of labs 01, 02, 03, 05, 07 and 15 are written and have run on my Mac; every other lab is scaffolded but not written yet. I rent GPUs for the GPU steps one lab at a time ([gpu/README.md](gpu/README.md)); the Tier 1 of several labs has run so far. [gpu/BACKLOG.md](gpu/BACKLOG.md) lists every GPU step and its status. Every number in a lab README comes from a run whose result file is committed under that lab's `results/` folder.

| # | Lab | Course chapter | Tier 0 | Tier 1 | Tier 2 | Status |
|---|---|---|---|---|---|---|
| 01 | [Roofline your own kernels](labs/01-gpu/) | 03 · How a GPU spends its time | Mac, Linux CPU | 1×H100 | 1×B200 | Tier 0 and Tier 1 run (Tier 1 on one rented H100, $2.03) |
| 02 | [Hit the KV-cache wall, then go around it](labs/02-attention/) | 05 · Attention and the KV cache | Laptop | 1×H100 | 1×H100 | Tier 0 and Tier 1 run (Tier 1 on one rented H100, $12.26; Llama-3.1-8B row needs a login) |
| 03 | [Build, route and serve an MoE](labs/03-moe/) | 07 · Mixture of experts | Mac (32 GB+; 16 GB with OLMoE) | 1×H100 | 8×H100 | Tier 0 and Tier 1 run (Tier 0 with OLMoE-1B-7B; Tier 1 on one rented H100) |
| 04 | [Build a small corpus, then train on it twice](labs/04-pretraining/) | 08 · Pretraining: data and scaling laws | Laptop, API | 1 GPU | none | Tier 0 steps 1 to 5 run (smaller twins, free and LLM labels); Tier 1 run on rented A100s (three machines, one at a time) at smaller sizes (prediction within 2%; rewritten text did not help, after a flawed first attempt at step 8) |
| 05 | [Scale one run from 1 GPU to 8 and account for every millisecond](labs/05-training/) | 09 · Splitting one model across many GPUs | Laptop | 2–4 GPUs | 8×H100 | Tier 0 and Tier 1 run (Tier 1 on one rented node with 2 H100s, $4.91) |
| 06 | [Build a serving cost model, then test it on real agent traffic](labs/06-serving/) | 11 · Serving: from one request to thousands | Laptop | 1×H100 | 8×H100 | Tier 0 and Tier 1 run (Tier 1 on one rented H100) |
| 07 | [One base model, four post-training methods, one scoreboard](labs/07-posttraining/) | 14 · Post-training: from text predictor to assistant | Mac (16 GB+) | 1×H100 | Tinker or 8×H100 | Tier 0 and Tier 1 run (Tier 1 on 1×H100) |
| 08 | [Make a non-reasoning model think, then train it to](labs/08-thinking/) | 17 · Thinking loops without training | Laptop, API | 1×H100 | 1×H100 | Tier 0 run on Qwen3-0.6B with MLX, recursive loop with an API model; Tier 1 run on one A100 40 GB (LoRA GRPO and distillation on Qwen3-1.7B-Base; its format reward was almost never earned) |
| 09 | [Build an environment, then scale the loop around it](labs/09-rl/) | 20 · Environments and reward hacking | Laptop, Docker, API | 1–2×H100 | 8×H100 | Tier 0 steps 1 to 5 run (step 3 with Qwen3-1.7B and two API models); Tier 1 steps 6 to 11 run on two L4s, Harbor replay pending |
| 10 | [One loop, two agents, one overnight run](labs/10-loops/) | 21 · The agent loop | Laptop, Docker, API | 1×H100 | not stated | Tier 0 steps 1 to 5 run (step 1 with a scripted model, steps 2 to 5 with `claude-haiku-5-5`; step 5's questions and blind grading by a language model); Tier 1 steps 6 to 9 run on one H100 (7.95 h, $52.40), with steps 7 and 9 cut to 3 hours |
| 11 | [Tune a harness, then prove the gains are real](labs/11-harness/) | 23 · Context engineering: what the model sees | Laptop, Docker, API | API | 1 GPU | Steps 1 to 8 run with `claude-haiku-5-5` (about $10); no change beat the noise band; step 9 and Tier 2 not written (GPU) |
| 12 | [Measure your own noise band, then audit a benchmark](labs/12-evaluation/) | 28 · Evaluation: is the gain real? | Laptop, Docker, API | API | none | All eight steps run (steps 1 to 4 and 8 with `claude-haiku-5-5`); step 8's labels were made by a language model, not by hand |
| 13 | [Build retrieval up one part at a time](labs/13-retrieval/) | 25 · Retrieval and memory | Laptop, API | API | none | Tier 0 steps 1 to 4 run |
| 14 | [Automate one workflow three ways, then attack it](labs/14-computer-use/) | 26 · Computer use and documents | Laptop, Docker, API | 1×H100 | not stated | Tier 0 run except the QuarantineReader: site, tasks, Harbor oracle, the three agents, attacks and defences with `claude-haiku-5-5`, and the document track |
| 15 | [Train a tiny flow model, then distil it](labs/15-images/) | 31 · Generating images and video | Laptop | 1 GPU | none | Tier 0 and Tier 1 run (Tier 1 on one rented L4) |
| 16 | [Train a tiny diffusion LM, then race a real one against autoregression](labs/16-diffusion-lm/) | 32 · Diffusion language models | Laptop (Mac or GPU) | 1×H100 (ran on 1×A100 40 GB) | 2–8 GPUs | Tier 0 steps 1 to 4 run; Tier 1 steps 5 to 8 run on one A100 40 GB ($9.30) |
| 17 | [Train in imagination, simulate a tool, then play a real world model](labs/17-world-models/) | 33 · World models | Laptop, API | 1×A100/H100 | 8 GPUs | Tier 0 and Tier 1 run (Tier 1 on one rented A100 40 GB and one L4) |
| 18 | [Train a policy in simulation, then fight latency](labs/18-robots/) | 34 · Robots: vision-language-action models | Laptop | 1 GPU | none | Tier 0 steps 1 to 4 run; Tier 1 steps 5 and 6 run on one rented L4 (step 7 needs an arm, not written) |
| 19 | [Teach a model new things without breaking it](labs/19-continual/) | 35 · Continual learning | Mac (16 GB+) | 1×H100 | not stated | Tier 0 and Tier 1 run (Tier 1 on one rented L4) |
| 20 | [Look inside the models you already use](labs/20-interpretability/) | 36 · Interpretability: looking inside | Laptop, API | 1 GPU | not stated | Tier 0 steps 2 to 5 and Tier 1 run (Tier 1 on rented L4s, $1.00) |
| 21 | [Red-team, monitor and break a small model](labs/21-safety/) | 37 · Alignment and safety | Laptop, Docker, API | 1 GPU | none | Tier 0 steps 1 to 4 run (labels made by a language model); Tier 1 steps 5 to 7 run on L4s, two machines (no emergent misalignment detected at 1.7B; the probe had too few misaligned answers to train) |

Tier 0 runs on a laptop. "API" means it also needs credit with a model provider, and "Docker" means Docker must be running. Tier 1 needs one rented GPU, or only API credit where the table says "API". Tier 2 is a stretch on more hardware. "none" means the lab has no Tier 2, and "not stated" means the course gives no hardware for it. The [capstone](capstone/) has its four stage commands (train, serve, run, inspect) written; their `--small` mode ran end to end on my Mac with a tiny random model, and the full run on one H100 has not run yet.

## How to run a lab

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Each lab is its own uv project with exact package versions, because labs need packages that conflict with each other (vLLM, SGLang and MLX, for example).

```bash
git clone https://github.com/alireza1989/frontier-ai-labs.git
cd frontier-ai-labs/labs/02-attention
uv sync          # creates .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh         # lists the steps, with the tier and hardware each one needs
./run.sh step1   # runs step 1; a step that is not written yet says so and exits with code 3
./run.sh test    # runs this lab's quick CPU tests
```

Steps and tests run the code in `solution/`. To work through a lab yourself, fill in the `TODO`s in `starter/` and put `FLAB_CODE=starter` in front of the same commands, for example `FLAB_CODE=starter ./run.sh test`. Runs of the starter write to the lab's `outputs/` folder, which git ignores.

The labs use Python 3.12. `uv sync` downloads it if your machine doesn't have it.

`scripts/run_all.sh` runs every lab step that works on a laptop CPU, at small sizes, then every CPU test. On an Apple silicon Mac it also runs the steps that need MLX or MPS; anywhere else it lists them as skipped. Today that is lab 02's steps 1 to 3, lab 03's step 1 (also on MPS), lab 05's steps 1 to 3 (each step 3 also on MPS), lab 07's steps 2 and 3 (step 2 also on MPS), lab 15's steps 1 to 4 (steps 2 to 4 also on MPS) and, on a Mac only, lab 03's steps 2 and 3 and lab 07's step 1, which need mlx-lm; then the tests of `common/`, lab 02, lab 03, lab 05, lab 07 and lab 15, and on a Mac the tests marked `mac`, which need MLX or MPS. It needs a network connection, and it writes to each lab's `outputs/`, never to `results/`. The first run also downloads about 3 GB on a Mac (1.7 GB elsewhere): for lab 03 the TinyStories validation file (10 MB), OLMoE's config and tokenizer (2 MB) and the text of four small datasets (3 MB), for lab 05 a model checkpoint and a TinyStories file, for lab 07 two small models and two small datasets, and for lab 15 MNIST (18 MB); later runs reuse them.

## What is in the repo

| Path | What it holds |
|---|---|
| `common/` | `flab`, a small package every lab installs: timing with warm-up and device sync, a result writer that records the environment, a seed helper and one plot style. |
| `labs/NN-<id>/` | One lab: `README.md`, `pyproject.toml` and `uv.lock`, `run.sh`, `starter/`, `solution/`, `tests/` and `results/`. |
| `scripts/` | `run_all.sh`; `lab.sh`, the helpers each `run.sh` uses; and `make_starter.py`, which makes each `starter/` from its `solution/` by replacing the code between `# BEGIN SOLUTION` and `# END SOLUTION` with a `TODO`. |
| `NOTES.md` | Where the course briefs were wrong or out of date and what I did instead, decisions, open questions and known gaps. |
| `.github/workflows/ci.yml` | CI on Ubuntu: ruff, a check that every `starter/` matches its `solution/`, the `flab` tests, and every lab test marked `cpu`. |

## How results are reported

- Every number in a README comes from a run whose result file is committed under that lab's `results/`. Each file records the date, hardware, OS, Python version and package versions; `flab.results.write_result` writes them.
- A step that has not run says `Status: not run yet` at the top of its section, with the hardware it needs.
- If I can't run a step here (it needs a GPU, Docker or a paid API), the code is still written, the step stays marked as not run, and the README says what is missing.
- Runs that call a paid API record the model id and what the run cost.

## My machine

Laptop runs happen on an Apple M1 Pro with 16 GB of memory, on macOS 26.7. CI runs on GitHub's Ubuntu runners.

## License

MIT. See [LICENSE](LICENSE).
