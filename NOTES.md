# Notes

This file covers where the course briefs were wrong or out of date and what I did instead, decisions that differ from my original plan for the repo, what I checked against the pinned tool versions, and open questions. Dates are when the note was written.

## Fixes to the course briefs

### Lab 02: `huggingface-cli login` no longer exists (2026-12-24)

The brief says to run `huggingface-cli login` before reading Llama-3.1-8B's config. huggingface-hub 2.8.0, the newest on PyPI that day, ships only two commands, `hf` and `tiny-agents`. The login command is `hf auth login`, defined in [src/huggingface_hub/cli/auth.py at v2.8.0](https://github.com/huggingface/huggingface_hub/blob/v2.8.0/src/huggingface_hub/cli/auth.py). The lab 02 README uses `uv run hf auth login`.

### Lab 20: circuit-tracer 0.5.5 and transformer-lens 4.5.0 can't be installed together (2026-12-24)

The brief installs both and gives 4.5.0 as the newest transformer-lens. But circuit-tracer 0.5.5 requires `transformer-lens>=2.16.0,<4`, so `uv lock` fails. Lab 20 pins transformer-lens 3.9.0, the newest 3.x, which accepts transformers 5.27.1. When steps 2 and 3 are written, they need checking against 3.9.0.

### Lab 09: verifiers 0.5.2 and harbor 0.31.0 can't share an environment (2026-12-24)

verifiers 0.5.2 pins `mcp==2.2.0`. harbor 0.31.0 requires `fastmcp>=4.1.6`, and every fastmcp from 4.1.6 on needs `mcp>=2.3.0`. Lab 09 puts verifiers in a dependency group `train` and harbor in a group `bench`, and declares the two groups as conflicting in `pyproject.toml`, so uv resolves each one separately. The brief already runs verifiers from its own checkout, so the course's setup keeps them apart too.

### Lab 14: the web agents and the document track can't share an environment (2026-12-24)

Two clashes. browser-use 1.0.12 requires openai 3.31 or newer (through pydantic-ai-slim 2.66.0), while mineru 4.5.0 requires openai below 3. paddleocr 3.8.0 (through paddlex 3.8.0) pins pyyaml 6.0.2, while litellm 1.115.0 requires pyyaml 6.0.3 or newer. Lab 14 has a dependency group `web` for steps 1 to 6 and a group `documents` for steps 7 to 9, declared as conflicting. The document track calls the frontier vision model through the openai SDK (2.54.0, the newest 2.x) instead of LiteLLM.

mineru 4.5.1 came out after the briefs were exported. Lab 14 pins 4.5.0, the version the brief names.

### Lab 18: lerobot 0.7.1 requires torch below 2.16 (2026-12-24)

lerobot 0.7.1 requires `torch>=2.7,<2.16.0`, so the brief's torch 2.16.0 can't be used with it. Lab 18 doesn't pin torch; uv resolved torch 2.15.0.

## Decisions that differ from my plan

### Labs require Python 3.12 or 3.13 (2026-12-24)

My plan was Python 3.11 or newer. Several pinned versions need 3.12 or newer: numpy 2.5.5, scikit-learn 1.10.0, harbor 0.31.0 and lerobot 0.7.1. At the other end, lab 09's dependencies don't resolve on Python 3.15 (fastmcp), and the prime CLI 0.36.1 that the RL brief installs requires a version below 3.14. So every lab has `requires-python = ">=3.12,<3.14"`. `flab` in `common/` still supports 3.11 and newer.

uv reads `.python-version` from the project folder and stops there; it didn't pick up one at the repo root and used Python 3.14 instead. So `common/` and each lab have their own `.python-version` with 3.12.

### Lab 15 loads MNIST from Hugging Face datasets, not torchvision (2026-12-24)

The newest torchvision on PyPI (0.29.2) was released alongside torch 2.14. Its metadata allows torch 2.14 or newer, but I have not checked that its compiled ops work with torch 2.16.0. Lab 15 loads MNIST and Fashion-MNIST with `datasets` (the brief links their Hugging Face pages) and doesn't depend on torchvision.

### GPU-tier packages are not in the lab `pyproject.toml` files (2026-12-24)

vLLM, SGLang and the other Tier 1 and Tier 2 packages pin their own torch builds and often conflict with the Tier 0 pins. Each lab README lists the versions the course pins for those tiers. The GPU setup scripts come in Phase 3.

## Checked against the pinned versions (2026-12-24)

- All 52 package versions that the briefs pin exist on PyPI.
- `uv lock` resolves every lab's `pyproject.toml` for macOS and Linux. Nothing has been installed with `uv sync` yet except `common/`.
- `flab.timing.sync()` uses `torch.cuda.synchronize`, `torch.mps.synchronize` and `mlx.core.synchronize`. `flab.seed.seed_everything()` relies on `torch.manual_seed` also seeding CUDA and MPS. I checked both in the installed torch 2.16.0 and mlx 0.33.0 wheels: `_manual_seed_impl` in [torch/random.py at v2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/random.py) seeds CUDA, MPS and XPU, and mlx 0.33.0 documents `mlx.core.synchronize(stream=None)` as waiting on the default stream of the default device ([docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.synchronize.html)).
- Commands in the pinned wheels' entry points: verifiers 0.5.2 has `vf-run` and `vf-validate`; mineru 4.5.0 has `mineru-kit`; lerobot 0.7.1 has `lerobot-train`, `lerobot-eval` and `lerobot-info`; mlx-lm 0.32.2 has `mlx_lm.lora`; harbor 0.31.0 has `harbor`; inspect-ai 0.3.298 has `inspect`. I have not checked their subcommands or flags yet.
- numba 0.68.1 still contains the CUDA simulator (`numba/cuda/simulator`), so lab 01's GPU Puzzles can run on a CPU without numba-cuda.
- fasttext-wheel 0.9.2 (lab 04) has wheels for Python 3.12 but none newer, so lab 04 would need a source build on 3.13.

## Open questions and known gaps

- No lab step is written or run. Every step is `Status: not run yet`.
- My Mac has 16 GB of memory. Lab 03 steps 2 and 3 will use OLMoE or gpt-oss-20b instead of Qwen3-30B-A3B, as the course allows.
- On Ubuntu, `uv sync` installs the CUDA build of torch from PyPI, which is large. When the first lab test that needs torch is added, CI may need the CPU-only PyTorch index on Linux to stay under five minutes.
- `scripts/run_all.sh` runs every step that works on a laptop CPU, and it should also pass on my Mac. Steps that need MLX or MPS aren't CPU steps. I'll decide whether `run_all.sh` runs them on macOS when the first one is written.
- How `run.sh` chooses between `starter/` and `solution/` is decided in Phase 1, with the first lab.
- picotron (lab 05) is not on PyPI. Phase 1 decides whether to pin a git commit or clone it in a setup step.
- The course page is behind the subscription wall and has no public per-chapter URLs, so lab READMEs link to the course page and name the chapter.
