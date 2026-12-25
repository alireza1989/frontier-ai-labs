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

### Lab 05: `pip install -e picotron` fails on a Mac, and picotron's CPU example needs six fixes (2026-12-25)

The brief clones picotron and installs it with `pip install -e picotron`. picotron's `setup.py` installs everything in its [requirements.txt](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/requirements.txt), which pins torch 2.1.0 (no wheels for Python 3.12), triton 2.1.0 (no macOS wheels) and flash-attn 2.5.0 (source only, and the build needs CUDA). So the install fails on a Mac, and on any machine with Python 3.12.

Lab 05 doesn't install picotron. Step 2 downloads its source at commit 59714b1 (the newest, from 26 August 2025) into `labs/05-training/vendor/`, which git ignores, and runs its `train.py` with the lab's own torch 2.16.0 and transformers 5.27.1. Running picotron's CPU example that way needed six fixes, all in `solution/picotron_launch.py` and `solution/shims/`, none in picotron's code:

- `picotron/model.py` imports flash_attn at the top even when `FLASH_ATTEN=0` picks the plain PyTorch path, and `train.py` imports wandb. `solution/shims/` has stand-ins with the names picotron imports. They raise an error if they are ever called, and the CPU path never calls them.
- `train.py` stops if `HF_TOKEN` is unset, even for a public model. Step 2 downloads the model beforehand and runs picotron with the Hub offline, so a placeholder token satisfies the check and nothing is sent.
- transformers 5 removed `batch_encode_plus`, which `picotron/data.py` calls. The launcher adds it back as a call to the tokenizer.
- transformers 5 moved `rope_theta` from the model config into `config.rope_parameters`, and `picotron/model.py` reads `config.rope_theta`. The launcher copies it back onto configs loaded with `AutoConfig`; the value is the one in the model's `config.json` (10,000 for SmolLM-360M).
- `picotron/pipeline_parallel/pp_communications.py` calls `torch.cuda.synchronize()` after every send and receive. A torch built without CUDA (every Mac, and the CPU wheels on Linux) raises an error there, so the README's CPU example, which uses `--pp 2`, stops at its first pipeline send. Without CUDA the launcher makes that call do nothing; on the CPU the transfer has already finished when `req.wait()` returns.
- `get_num_params` in `picotron/utils.py` puts the parameter count on `device='cuda'` even on the CPU path, so `train.py` stops just before training starts. The launcher replaces it with a copy that puts the count on the model's own device and makes the same all-reduce.

The last two mean that, as far as I can tell from the code, picotron's CPU example only runs where torch has CUDA, for example on a GPU machine with `--use_cpu`. I haven't tried it on one.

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

### Lab 05 runs picotron's CPU example on SmolLM-360M with 4 layers (2026-12-25)

picotron's README runs its CPU example on SmolLM-1.7B cut to 5 layers, with 8 processes. Every process tokenizes the dataset itself and holds its own share of the model with its gradients and AdamW state, and the 1.7B checkpoint is 6.8 GB to download (two files at [commit d7449ff](https://huggingface.co/HuggingFaceTB/SmolLM-1.7B/tree/d7449ff7241c863f3e8accc475155f0f97afa011)). That is a lot for a 16 GB Mac. Step 2 uses SmolLM-360M-Instruct, the model in picotron's own config template, cut to 4 layers so that pipeline parallelism splits it into two stages of 2 layers. picotron loads the checkpoint but then initialises every weight again at random (`init_model_with_materialized_weights` in [picotron/checkpoint.py](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/checkpoint.py)), so only the model's shape matters for what the step shows, not its trained weights.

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

## Checked for lab 05 (2026-12-25)

- Llama shapes come from Meta's [models/sku_list.py in llama-models at commit a059b09](https://github.com/meta-llama/llama-models/blob/a059b09c423d05633c039e1874581da5f855b044/models/sku_list.py); the MLP size follows from its `ffn_dim_multiplier` and `multiple_of`. The parameter counts `solution/memory.py` derives from them equal the counts in the Hub's safetensors metadata: 1,235,814,400 for [Llama-3.2-1B at 4e20de3](https://huggingface.co/meta-llama/Llama-3.2-1B/tree/4e20de362430cd3b72f300e6b0f18e50e7166e08), 8,030,261,248 for [Llama-3.1-8B at d04e592](https://huggingface.co/meta-llama/Llama-3.1-8B/tree/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b) and 70,553,706,496 for [Llama-3.1-70B at 349b2dd](https://huggingface.co/meta-llama/Llama-3.1-70B/tree/349b2ddb53ce8f2849a6c168a81980ab25258dac). A test asserts all three.
- The Ultra-Scale Playbook's static memory charts (`dp_ourjourney_memoryusage.html`, `zero3_memoryusage.html`, `tp_memoryusage.html` and `tp_sp_memoryusage.html` in [src/fragments at commit c93890d](https://huggingface.co/spaces/nanotron/ultrascale-playbook/tree/c93890dd4b22356ee18ed9b863e6f2d0909729bc/src/fragments)) count 12 bytes per parameter: 2 for weights, 2 for gradients and 8 for AdamW's moments, with no FP32 master copy. The playbook's interactive widget, [src/memory.js](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/c93890dd4b22356ee18ed9b863e6f2d0909729bc/src/memory.js), adds 4 bytes for the master copy when mixed precision is on, which gives the course's 16. Step 1 uses 16 for its own numbers and 12 only to check against the charts.
- `solution/muon.py` matches Keller Jordan's reference at [commit f98f1ca](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py) exactly: `newton_schulz` gives the same tensor as `zeropower_via_newtonschulz5`, and five steps of `Muon` leave the same weights as `SingleDeviceMuon`. Getting equality needed one detail of the reference: it scales the bfloat16 update and adds it to the float32 weights without converting it to float32 first.
- transformers 5.27.1's `PreTrainedTokenizerBase` has no `batch_encode_plus`, which picotron calls; datasets 5.2.0 still has `Sequence`, which picotron also uses. Checked in the installed packages.
- In torch 2.16.0 built without CUDA, `torch.cuda.memory_reserved()` returns 0 but `torch.cuda.synchronize()` raises `AssertionError: Torch not compiled with CUDA enabled`. Checked in the lab's environment on my Mac.
- My Mac's hostname doesn't resolve (`nodename nor servname provided, or not known`), and while I was getting step 2 to run, lookups through the system resolver sometimes stalled for many seconds before they failed or answered. Two settings keep step 2 away from the hostname. torchrun reaches its rendezvous store through the hostname unless `--local-addr` is given ([torch/distributed/run.py at v2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/run.py); the fallback is `socket.getfqdn()` in `torch/distributed/elastic/rendezvous/api.py`); without it, my first attempt never got past the rendezvous. Step 2 passes `--local-addr=127.0.0.1`. gloo binds to the interfaces named in `GLOO_SOCKET_IFNAME`, and only when that is unset looks up the hostname, falling back to the loopback address if it doesn't resolve (`Options::create_default` and `createDefaultDevice` in [torch/csrc/distributed/c10d/ProcessGroupGloo.cpp at v2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp)). Step 2 sets it to the loopback interface, so no process waits on that lookup. With both, each layout in the final run took between 10 and 35 seconds from launch to exit (`seconds` in `results/step2_communication.json`).

## Open questions and known gaps

- The Tier 0 steps of labs 02 and 05 (steps 1 to 3 in each) are written and have run on my Mac. Every other lab step is `Status: not run yet`.
- Lab 02 steps 1 and 2 skip Llama-3.1-8B, because my machine has no Hugging Face login. Accepting the licence, running `uv run hf auth login` and running both steps again fills in the missing row.
- My Mac has 16 GB of memory. Lab 03 steps 2 and 3 will use OLMoE or gpt-oss-20b instead of Qwen3-30B-A3B, as the course allows.
- Lab 18 still installs PyPI's CUDA torch on Linux. torch comes in through lerobot 0.7.1, which needs torch below 2.16 (uv picks 2.15.0) and torchvision below 0.30 (uv picks 0.29.2). Moving torch to the CPU index is easy, but torchvision would have to follow it, and the CPU index's newest torchvision is 0.29.1, with no 0.29.2. torchvision 0.29.x was built alongside torch 2.14, and both builds only ask for `torch>=2.14.0`, so the lab already pairs it with a newer torch on every platform. Lab 18 has no tests yet, so CI doesn't install it. To decide before lab 18's tests are written.
- `scripts/run_all.sh` needs a network connection, because lab 02 downloads model configs.
- Lab 05 step 2: on my Mac the 8-process layout sometimes aborts in its first training step, with `gloo/transport/uv/pair.cc:262 Unexpected opcode`. torch 2.16 on macOS has only gloo's libuv transport. It happened on the first attempt of the final run, which `results/step2_communication.json` records under `failed_attempts`, and in an earlier run whose log I didn't keep; other runs of the same layout passed with identical losses. I haven't found the cause; my guess is a race between picotron's asynchronous gradient all-reduce and the other transfers in flight. Step 2 runs a layout once more if this error appears.
- Lab 05 step 3 accepts `--device cuda`, but I haven't run it on CUDA, and on Linux it needs a CUDA build of torch in place of the CPU-only one `uv sync` installs. I haven't timed the full-size run on a CPU either; on MPS it took 64 minutes.
- The course page is behind the subscription wall and has no public per-chapter URLs, so lab READMEs link to the course page and name the chapter.
