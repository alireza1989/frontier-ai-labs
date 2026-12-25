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

### How starters are made, and how to run them (2026-12-25)

Each solution file marks its core logic with a `# BEGIN SOLUTION` line before it and an `# END SOLUTION` line after it. `scripts/make_starter.py` copies `solution/` to `starter/` and replaces each marked block with `raise NotImplementedError("TODO: write <function>, see its docstring")`, so the docstrings carry the instructions and the starter imports and runs up to the first TODO. Files without markers (the step drivers, for example) are copied as they are. CI runs `python3 scripts/make_starter.py --check`, so a starter can't drift from its solution. The lab tests don't run that check, because a reader's filled-in starter is supposed to differ.

`./run.sh <step>` runs `python -m solution.<step>`; `FLAB_CODE=starter ./run.sh <step>` runs `starter.<step>` instead. `./run.sh test` passes `FLAB_CODE` on, and each lab's `tests/conftest.py` imports the code under test from that package, so the same tests check a reader's starter. This settles the open question from the scaffold; I confirmed it on 25 December 2026, before any lab other than 02 builds on it. Why an environment variable rather than a `--starter` flag or a `starter` subcommand: one switch covers both steps and tests, run.sh passes every other argument straight to the step or to pytest without having to filter anything out, and it works in the bash 3.2 that ships with macOS.

### scripts/run_all.sh runs MLX and MPS steps on an Apple silicon Mac (2026-12-25)

`scripts/run_all.sh` has two lists. `STEPS` run on any laptop CPU. `MAC_STEPS` need MLX or MPS: they run when the script is on an arm64 Mac, and anywhere else the script prints each one as skipped. Why: Phase 1 is about the laptop labs on my Mac, and several of them (LoRA SFT with mlx-lm in lab 07, lab 19, the MPS runs) only work there. If `run_all.sh` left them out, nothing would re-run them, and "run_all.sh passes on my Mac" would say nothing about them. The cost is a few extra minutes and some small model downloads, kept down by `FLAB_SMALL=1`. CI on Linux doesn't run `run_all.sh`. The first entry is lab 02's step 3 on MPS. Tests marked `mac` are not run by `run_all.sh` yet; there are none so far.

### Only a full-size run of the solution writes to results/ (2026-12-25)

`scripts/run_all.sh` sets `FLAB_SMALL=1`, and a small run must not overwrite a committed result. `flab.results_dir(__package__)` returns `results/` only for the solution without `FLAB_SMALL`; starter runs and small runs go to `outputs/`, which git ignores.

### Result files name the commit before the one that holds them (2026-12-25)

A lab's code and its results go into one commit, so the runs happen before that commit exists. Their `git_commit` field is the previous commit with `-dirty`, which marks that tracked files differed from that commit when the step ran: the new code, and result files written by earlier steps of the same run. The code that produced a result is in the commit that adds the result file.

### Torch labs take torch from PyTorch's CPU index on Linux (2026-12-25)

Why: on Linux, torch 2.16.0 from PyPI is the CUDA build, and it pulls in 15 `nvidia-*` packages, CUDA bindings and triton, several GB of wheels. Tier 0 runs on a CPU, and CI's lab-test jobs have a five-minute limit. So every lab whose Tier 0 needs torch on Linux takes it from https://download.pytorch.org/whl/cpu there, and from PyPI on macOS, whose wheels include MPS. Lab 02 did this first: its CI job, which installs `torch==2.16.0+cpu` and runs the lab's 47 tests, took 14 seconds ([CI run on the lab 02 pull request](https://github.com/alireza1989/frontier-ai-labs/actions/runs/51806327442)).

How: an explicit `[[tool.uv.index]]` named `pytorch-cpu`, plus `torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]` in `[tool.uv.sources]`, as in uv's PyTorch guide ([docs/guides/integration/pytorch.md at uv 0.11.8](https://github.com/astral-sh/uv/blob/0.11.8/docs/guides/integration/pytorch.md), the uv installed here). `explicit = true` means nothing else comes from that index. On 25 December 2026 the CPU index had `torch-2.16.0+cpu` wheels for cp312 and cp313 on both manylinux x86_64 and aarch64, and the same for 2.15.0.

Indirect dependencies: uv ignores a source for a package the project doesn't list. The uv 0.11.8 docs don't say so, but I tested it on a copy of lab 18, where torch comes in through lerobot: with only the source added, the lock still had PyPI's torch 2.15.0 and its 15 `nvidia-*` packages. So a lab that gets torch indirectly lists `"torch"` as a direct dependency, with no version, so the version still comes from the package that needs it.

Labs changed: 01, 02, 03, 04, 05, 07, 08, 13 (torch comes through sentence-transformers, so it is now listed), 15, 16, 17, 19 and 20. After `uv lock`, each resolves `torch 2.16.0+cpu` on Linux with no `nvidia-*` packages, and `uv lock --check` passes. Lab 01 still installs triton on Linux, because it lists triton directly for the Triton Puzzles. Not changed: lab 14, where torch comes only with the optional `documents` group (through mineru) and only on Apple silicon Macs, so Linux never installs it; and lab 18 (see open questions). Labs 06, 09, 10, 11, 12 and 21 don't use torch.

Each changed lab's README says that the GPU-tier setup (not written yet) installs the CUDA build of torch on a Linux machine with an NVIDIA GPU. Lab 13's Tier 1 needs API credit, not a GPU, so its README says it always uses the CPU build.

### Lab 02 pins each model to a Hub commit (2026-12-25)

`labs/02-attention/solution/hub.py` reads each config at the commit that was `main` on 25 December 2026, so a later change to a model's repo can't change the results.

## Checked against the pinned versions (2026-12-24)

- All 52 package versions that the briefs pin exist on PyPI.
- `uv lock` resolves every lab's `pyproject.toml` for macOS and Linux. Nothing has been installed with `uv sync` yet except `common/`.
- `flab.timing.sync()` uses `torch.cuda.synchronize`, `torch.mps.synchronize` and `mlx.core.synchronize`. `flab.seed.seed_everything()` relies on `torch.manual_seed` also seeding CUDA and MPS. I checked both in the installed torch 2.16.0 and mlx 0.33.0 wheels: `_manual_seed_impl` in [torch/random.py at v2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/random.py) seeds CUDA, MPS and XPU, and mlx 0.33.0 documents `mlx.core.synchronize(stream=None)` as waiting on the default stream of the default device ([docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.synchronize.html)).
- Commands in the pinned wheels' entry points: verifiers 0.5.2 has `vf-run` and `vf-validate`; mineru 4.5.0 has `mineru-kit`; lerobot 0.7.1 has `lerobot-train`, `lerobot-eval` and `lerobot-info`; mlx-lm 0.32.2 has `mlx_lm.lora`; harbor 0.31.0 has `harbor`; inspect-ai 0.3.298 has `inspect`. I have not checked their subcommands or flags yet.
- numba 0.68.1 still contains the CUDA simulator (`numba/cuda/simulator`), so lab 01's GPU Puzzles can run on a CPU without numba-cuda.
- fasttext-wheel 0.9.2 (lab 04) has wheels for Python 3.12 but none newer, so lab 04 would need a source build on 3.13.

## Checked for lab 02 (2026-12-25)

- Qwen3-Next marks its full-attention layers with `full_attention_interval`. transformers 5.27.1 turns that into layer i being full attention when (i + 1) % interval == 0, in [configuration_qwen3_next.py at v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_next/configuration_qwen3_next.py). With an interval of 4 that is 12 of 48 layers.
- Kimi-Linear numbers its layers from 1: `is_kda_layer` checks `(layer_idx + 1) in kda_layers` in [configuration_kimi.py](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/configuration_kimi.py). Its config sets `mla_use_nope`, but `kv_a_proj_with_mqa` in [modeling_kimi.py](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/modeling_kimi.py) still outputs `kv_lora_rank + qk_rope_head_dim` numbers per token. That file caches full per-head keys and values; vLLM caches the latent. vLLM 0.35.0 serves `KimiLinearForCausalLM` from `vllm.models.kimi_k3`, and its MLA layer ([vllm/models/kimi_k3/nvidia/mla.py at v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/kimi_k3/nvidia/mla.py)) declares a cache of one KV head with `head_size = kv_lora_rank + qk_rope_head_dim`, which is 576 numbers per layer per token. The same file defines an FP8 format, `fp8_ds_mla`, with a 656-byte layout per token per layer, which lab 02's FP8 column (1 byte per number) doesn't model.
- Linear-attention state shapes and dtypes come from [vllm/model_executor/layers/mamba/mamba_utils.py at v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/mamba/mamba_utils.py). Gated DeltaNet (`gated_delta_net_state_shape`): a conv state of (2 x key heads x key dim + value heads x value dim) x (kernel - 1) and a recurrent state of value heads x value dim x key dim. KDA (`kda_state_shape`): a conv state of 3 x heads x head dim x (kernel - 1) and a recurrent state of heads x head dim x head dim. With the default settings, `mamba_cache_dtype` and `mamba_ssm_cache_dtype` both "auto" ([vllm/config/cache.py at v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py)), both Gated DeltaNet states use the model dtype, and `kda_state_dtype` keeps the KDA recurrent state in float32.
- vLLM 0.35.0's [model registry](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py) lists `KimiLinearForCausalLM`, `Qwen3NextForCausalLM` and `DeepseekV3ForCausalLM`. That is the check step 4 asks for before renting a GPU; it still needs confirming on the GPU box.
- transformers 5.27.1's LlamaConfig sets `head_dim = hidden_size // num_attention_heads` when the config leaves it out, which is what lab 02's calculator does.
- huggingface-hub 2.8.0 raises `GatedRepoError` when a gated config is downloaded without a login (seen in lab 02's runs). `HfApi.model_info(..., expand=["safetensors"])` returns parameter counts without a login, even for Llama-3.1-8B.
- Qwen3-Next-80B-A3B-Instruct has a multi-token-prediction layer: its `model.safetensors.index.json` at the pinned commit has `mtp.*` tensors, attention weights included. Its config has no `num_nextn_predict_layers`, so lab 02 doesn't count it in the cache, and the Hub's parameter count includes it.
- Qwen3-8B's config allows 40,960 positions. Its [model card](https://huggingface.co/Qwen/Qwen3-8B) says 32,768 tokens natively and 131,072 with YaRN. The brief's 128k check for Qwen3-8B is right about the memory, but serving 128k sessions needs YaRN turned on, which the brief doesn't mention.

## Open questions and known gaps

- Lab 02's Tier 0 (steps 1 to 3) is written and has run on my Mac. Every other lab step is `Status: not run yet`.
- Lab 02 steps 1 and 2 skip Llama-3.1-8B, because my machine has no Hugging Face login. Accepting the licence, running `uv run hf auth login` and running both steps again fills in the missing row.
- My Mac has 16 GB of memory. Lab 03 steps 2 and 3 will use OLMoE or gpt-oss-20b instead of Qwen3-30B-A3B, as the course allows.
- Lab 18 still installs PyPI's CUDA torch on Linux. torch comes in through lerobot 0.7.1, which needs torch below 2.16 (uv picks 2.15.0) and torchvision below 0.30 (uv picks 0.29.2). Moving torch to the CPU index is easy, but torchvision would have to follow it, and the CPU index's newest torchvision is 0.29.1, with no 0.29.2. torchvision 0.29.x was built alongside torch 2.14, and both builds only ask for `torch>=2.14.0`, so the lab already pairs it with a newer torch on every platform. Lab 18 has no tests yet, so CI doesn't install it. To decide before lab 18's tests are written.
- `scripts/run_all.sh` needs a network connection, because lab 02 downloads model configs.
- picotron (lab 05) is not on PyPI. Phase 1 decides whether to pin a git commit or clone it in a setup step.
- The course page is behind the subscription wall and has no public per-chapter URLs, so lab READMEs link to the course page and name the chapter.
