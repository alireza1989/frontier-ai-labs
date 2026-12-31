# Notes

This file covers where the course briefs were wrong or out of date and what I did instead, decisions that differ from my original plan for the repo, what I checked against the pinned tool versions, and open questions. Dates are when the note was written.

## Fixes to the course briefs

### Lab 02: `huggingface-cli login` no longer exists (2026-12-24)

The brief says to run `huggingface-cli login` before reading Llama-3.1-8B's config. huggingface-hub 2.8.0, the newest on PyPI that day, ships only two commands, `hf` and `tiny-agents`. The login command is `hf auth login`, defined in [src/huggingface_hub/cli/auth.py at v2.8.0](https://github.com/huggingface/huggingface_hub/blob/v2.8.0/src/huggingface_hub/cli/auth.py). The lab 02 README uses `uv run hf auth login`.

### Lab 20: circuit-tracer 0.5.5 and transformer-lens 4.5.0 can't be installed together (2026-12-24)

The brief installs both and gives 4.5.0 as the newest transformer-lens. But circuit-tracer 0.5.5 requires `transformer-lens>=2.16.0,<4`, so `uv lock` fails. Lab 20 pins transformer-lens 3.9.0, the newest 3.x, which accepts transformers 5.27.1. When steps 2 and 3 are written, they need checking against 3.9.0.

### Lab 20: Gemma-2-2B is gated, so step 2 hasn't run (2026-12-26)

Step 2 loads `google/gemma-2-2b` through circuit-tracer. The repo is gated on Hugging Face and my account gets a 403 on it and on `google/gemma-2-2b-it` (checked 26 December 2026), the same as the Llama block below. circuit-tracer's other transcoder sets don't help on this Mac: `mwhanna/qwen3-1.7b-transcoders-lowl0` is 71 GB and `mwhanna/qwen3-0.6b-transcoders-lowl0` 52 GB (file sizes from the Hub API's `model_info`, 26 December 2026). An ungated third-party copy of the Gemma weights exists, but I didn't use it, because the gate is how Google asks for acceptance of its terms. I accepted the licence on 26 December 2026 and step 2 then ran (CPU, 10.5 minutes). I ran it on the CPU because TransformerLens 3.9.0 warns that MPS may give silently incorrect results ([issue 1178](https://github.com/TransformerLensOrg/TransformerLens/issues/1178)).

The tutorial's helper code (`Supernode`, `InterventionGraph`, `create_graph_visualization`) lives in the repo's `demos/` folder, not in the 0.5.5 wheel, so step 2 uses only the library calls the notebook is built on (`ReplacementModel.from_pretrained`, `get_activations`, `feature_intervention`) and hard-codes the feature ids from the notebook's pinned Neuronpedia graph.

### Lab 09: verifiers 0.5.2 and harbor 0.31.0 can't share an environment (2026-12-24)

verifiers 0.5.2 pins `mcp==2.2.0`. harbor 0.31.0 requires `fastmcp>=4.1.6`, and every fastmcp from 4.1.6 on needs `mcp>=2.3.0`. Lab 09 puts verifiers in a dependency group `train` and harbor in a group `bench`, and declares the two groups as conflicting in `pyproject.toml`, so uv resolves each one separately. The brief already runs verifiers from its own checkout, so the course's setup keeps them apart too.

### Lab 14: the web agents and the document track can't share an environment (2026-12-24)

Two clashes. browser-use 1.0.12 requires openai 3.31 or newer (through pydantic-ai-slim 2.66.0), while mineru 4.5.0 requires openai below 3. paddleocr 3.8.0 (through paddlex 3.8.0) pins pyyaml 6.0.2, while litellm 1.115.0 requires pyyaml 6.0.3 or newer. Lab 14 has a dependency group `web` for steps 1 to 6 and a group `documents` for steps 7 to 9, declared as conflicting. The document track calls the frontier vision model through the openai SDK (2.54.0, the newest 2.x) instead of LiteLLM.

mineru 4.5.1 came out after the briefs were exported. Lab 14 pins 4.5.0, the version the brief names.

### Lab 18: lerobot 0.7.1 requires torch below 2.16 (2026-12-24)

lerobot 0.7.1 requires `torch>=2.7,<2.16.0`, so the brief's torch 2.16.0 can't be used with it. Lab 18 pins torch 2.14.1 instead (see "Lab 18 pins torch 2.14.1, torchvision 0.29.1 and torchcodec 0.17.0" below).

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

### Lab 07: mlx-lm 0.32.2 needs only `train.jsonl` (2026-12-25)

The brief's check for step 1 says `mlx_lm.lora --train --data <dir>` expects `train.jsonl` and `valid.jsonl`. In mlx-lm 0.32.2 only `train.jsonl` is required. `load_local_dataset` treats a missing file as empty, and `load_dataset` stops only when the training set is empty; with no `valid.jsonl` it prints a warning and trains without validation ([mlx_lm/tuner/datasets.py at v0.32.2](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/datasets.py), lines 208 to 335). Step 1 writes both files anyway, because its check that training did something is that the validation loss went down. A test reads both files with mlx-lm's own loader.

### Lab 01: the Triton Puzzles notebook's `test()` never returns, and neither notebook installs from a pinned source (2026-12-26)

The brief's check for step 2 is that every puzzle's test passes with `TRITON_INTERPRET=1`. The notebook's `test()` helper ends each puzzle by calling `triton_viz_launch()`, which starts a web server and then loops on `time.sleep(100)` until a keyboard interrupt ([Triton-Puzzles.ipynb at 4d794ab](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb), the `Setup` cell). Run as a script, in CI, a puzzle never finishes and no result is printed. It also installs triton-viz from an unpinned git URL. Lab 01 doesn't run the notebook. `solution/step2.py` makes the same inputs, runs the same kernels in interpreter mode and compares with the same tolerance (1e-3), and `solution/triton_puzzles.py` copies the notebook's reference functions and sizes (Apache-2.0, noted in the lab README).

GPU Puzzles' `lib.py` has the same kind of problem: it imports `chalk` and `colour` at the top and builds a picture of a robot while importing, and the notebook installs chalk from a git branch (`danoneata/chalk@srush-patch-1`). The lab keeps the puzzle file unchanged in `labs/01-gpu/third_party/` and supplies its own small stand-in for `lib` (`solution/cuda_problem.py`) that runs the kernels and compares, as `check()` does.

### Lab 04: `fasttext-wheel` breaks on numpy 2, and datatrove's filters need packages the brief doesn't list (2026-12-27)

The brief installs `fasttext-wheel`. With numpy 2.5.5 (lab 04 pins it) its `predict` stops with "Unable to avoid copy while creating an array as requested": `FastText.py` calls `np.array(probs, copy=False)`, which numpy 2 refuses ([python/fasttext_module/fasttext/FastText.py at v0.9.2, line 232](https://github.com/facebookresearch/fastText/blob/v0.9.2/python/fasttext_module/fasttext/FastText.py)). I reproduced it on a four-line training file. datatrove 0.11.0 already says what to use: its language-ID code asks for `fasttext-numpy2-wheel` ([src/datatrove/utils/lid.py at v0.11.0](https://github.com/huggingface/datatrove/blob/v0.11.0/src/datatrove/utils/lid.py)), the same fastText 0.9.2 built for numpy 2. Lab 04 pins `fasttext-numpy2-wheel==0.9.2`, and the same check passes.

Running datatrove's `LanguageFilter`, `GopherRepetitionFilter`, `GopherQualityFilter`, the exact-duplicate stages, MinHash and `JsonlWriter` needed more than `pip install datatrove` gives, each found by running the step and reading the error: `orjson` (JsonlWriter), `nltk`, `fasteners` and `regex` (listed in datatrove's `processing` extra), `spacy` (the English word tokenizer is `spacy.blank("en")`, so no model download), and `xxhash` below 4. xxhash 4.1.0, which uv picks, raises "Strings must be encoded before hashing" in `datatrove/utils/hashes/xxhash.py` during MinHash; the `processing` extra asks for `xxhash<4`, and lab 04 pins 3.8.2, the newest 3.x. `WarcReader` also needs `warcio`, `faust-cchardet` and `python-magic` (which wants the system library libmagic). Step 2 doesn't use it: `solution/data.py` reads WET files with 40 lines of its own, and datatrove reads the parquet that step 2 writes from them.

### Lab 04: the brief's shard sizes are off (2026-12-27)

The brief says one or two shards of "about 1 GB each". One FineWeb parquet shard is 2.15 GB (about 974,000 pages) and one Common Crawl WET file is 107 MB (about 34,500 pages), listed on the Hub and at data.commoncrawl.org on 27 December 2026. Lab 04 uses one FineWeb shard and three WET files (103,483 pages, 323 MB compressed).

### Lab 19: IFEval's checkers need `lm-eval[ifeval]` and nltk's punkt data (2026-12-27)

The lab's pyproject asked for `lm-eval==0.4.13`. `from lm_eval.tasks.ifeval import utils` then fails on `langdetect` and `immutabledict`, which lm-eval lists only under its `ifeval` extra ([lm-eval 0.4.13 `pyproject.toml`](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/pyproject.toml)). Lab 19 pins `lm-eval[ifeval]==0.4.13`. The checkers also need nltk's `punkt_tab` data; lm-eval's `instructions_util.py` downloads it when first imported, so the first run of step 2 needs the network once.

### Lab 18: `lerobot[pusht]` can't train, and diffusion needs its own extra (2026-12-27)

The brief installs `lerobot[pusht]`. With lerobot 0.7.1, `lerobot-train` then stops at once with "'accelerate' is required but not installed", and asks for `lerobot[training]` ([`require_package("accelerate", extra="training")` in `lerobot/scripts/lerobot_train.py` at v0.7.1](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/scripts/lerobot_train.py); I read the installed package, not that tag). Training Diffusion Policy then fails the same way on `diffusers` and asks for `lerobot[diffusion]`. Lab 18 installs `lerobot[pusht,training,diffusion]==0.7.1`. The extras add accelerate, diffusers, trackio (switched off with `--trackio.enable=false`) and a few web packages; torch stays at 2.14.1.

The brief's flags also differ from 0.7.1's in one place I hit: the evaluation-during-training interval is `--env_eval_freq`, not `--eval_freq`. Lab 18 turns it off (`--env_eval_freq=0`) and evaluates with its own loop, so the latency step can control when each inference starts.

### Lab 18: Tier 1's `lerobot[smolvla]` can't train, and the brief's "2B-parameter VLA" is not SmolVLA (2026-12-31)

The brief's Tier 1 setup adds `pip install "lerobot[smolvla]"`. As in Tier 0, that alone can't run `lerobot-train` (it needs the `training` extra), and the comparison also needs `pusht` and `diffusion`. `labs/18-robots/tier1/pyproject.toml` installs `lerobot[pusht,training,diffusion,smolvla]==0.7.1`.

The brief's success criteria ask what "a 2B-parameter VLA" bought over a 50M-parameter policy, and step 5 offers SmolVLA or π0. SmolVLA is much smaller than 2B: LeRobot's [SmolVLA page](https://github.com/huggingface/lerobot/blob/v0.7.1/docs/source/smolvla.mdx) calls smolvla_base a 450M model. Lab 18 uses SmolVLA, because it is the one that fits a cheap GPU, and step 6 records the parameter counts it measures, so the README's paragraph will name the real sizes.

The brief also doesn't say that smolvla_base was pretrained with cameras named `camera1` to `camera3`; LeRobot's page says fine-tuning on a dataset with other camera names stops with a feature mismatch unless `--rename_map` maps them. Step 5 maps PushT's `observation.image` to `observation.images.camera1`.

### Lab 20: Gemma Scope 2's model card names an SAE set that SAELens doesn't have (2026-12-31)

The model card of `google/gemma-scope-2-4b-it` loads an SAE with `SAE.from_pretrained(release="gemma-scope-2-4b-it-resid_post", sae_id="layer_12_width_16k_l0_small")`. In SAELens 6.59.1, the version the brief pins, the residual-stream set is called `gemma-scope-2-4b-it-res` (`sae_lens/pretrained_saes.yaml`), and its folder `resid_post/` has SAEs only at layers 9, 17, 22 and 29; layer 12 is only in `resid_post_all/` (release `gemma-scope-2-4b-it-res-all`). The card also gives the widths as 16k, 64k, 256k and 1m, while the folders say 16k, 65k, 262k and 1m. Lab 20's Tier 1 reads the weights straight from `resid_post/layer_<L>_width_<W>_l0_<size>/params.safetensors` at a pinned commit and checks its encoder against SAELens under the name `gemma-scope-2-4b-it-res`. I checked the folder list with the Hub API on 31 December 2026.

### Lab 20: the NLA repo's README example reads a different layer from its own pipeline (2026-12-31)

The natural-language autoencoder checkpoints for Qwen2.5-7B are "layer 20". The quick start in the repo's README builds a test vector with `output_hidden_states=True` and takes `hidden_states[20]`, the output of block 19. The data pipeline the checkpoints were trained on hooks `model.model.layers[20]` and says that equals `hidden_states[21]` ([nla/datagen/extractors.py at 0577769](https://github.com/kitft/natural_language_autoencoders/blob/0577769b55ad4fdd96d159e983361b97fa4e7331/nla/datagen/extractors.py)), and the model card says "residual stream output of block 20". Lab 20's step 9 follows the pipeline.

## Decisions that differ from my plan

### Labs require Python 3.12 or 3.13 (2026-12-24)

My plan was Python 3.11 or newer. Several pinned versions need 3.12 or newer: numpy 2.5.5, scikit-learn 1.10.0, harbor 0.31.0 and lerobot 0.7.1. At the other end, lab 09's dependencies don't resolve on Python 3.15 (fastmcp), and the prime CLI 0.36.1 that the RL brief installs requires a version below 3.14. So every lab has `requires-python = ">=3.12,<3.14"`. `flab` in `common/` still supports 3.11 and newer.

uv reads `.python-version` from the project folder and stops there; it didn't pick up one at the repo root and used Python 3.14 instead. So `common/` and each lab have their own `.python-version` with 3.12.

### Lab 15 loads MNIST from Hugging Face datasets, not torchvision (2026-12-24)

Lab 15 pins torch 2.16.0, and the newest torchvision on PyPI, 0.29.2, came out before it. When I wrote this on 24 December I thought torchvision 0.29.2 was built for torch 2.14; on 26 December I found it was uploaded on the same day as torch 2.15.0, and that it builds its ops against torch's stable ABI (see the lab 18 entry), so the worry was smaller than I made it. I kept the decision anyway: lab 15 needs only the images, and `datasets` reads them from the Hugging Face page the brief links, pinned to a commit (`MNIST_REVISION` in `solution/data.py`). The brief offers MNIST or Fashion-MNIST; the lab uses MNIST, whose classes are the digits the brief's checks talk about.

### Lab 15's DiT sees 4 x 4 patches (2026-12-26)

The brief asks for a DiT of about 10M parameters on 28 x 28 images. With 2 x 2 patches a digit is 196 tokens; with 4 x 4 patches it is 49, which for the same weights is about a quarter of the compute per step, and step 4 runs the model 64 times per sample to make the distillation targets (32 steps, two passes each for guidance). So the DiT uses 4 x 4 patches: width 256, 8 blocks, 4 heads, 9,742,352 parameters.

### Lab 15 scores samples with its own MNIST classifier, not Inception FID (2026-12-26)

The brief asks for "FID-style scores, or a simple classifier's accuracy on the samples". Standard FID uses features from an Inception network trained on photos, which say little about 28 x 28 digits, and needs that network's weights. Lab 15 trains a small CNN on MNIST instead (`solution/metrics.py`) and computes the same Fréchet distance on its 128 features, plus its accuracy on the samples and the mean distance between two samples of one digit, each taken as one vector of pixels. These scores are only comparable within this lab, not with FID numbers in papers. Each result also scores 1,000 real test digits, picked at random, against the rest of the test set: what a real sample of that size scores.

### Lab 01 step 2 runs in CI, not on my Mac (2026-12-26)

Triton 3.9.0 has no macOS wheels (checked below), so step 2 can't run on my Mac. I planned to run it in a Linux Docker container here; Docker Desktop on 26 December created containers but never started them (`docker create` returned, `docker start` hung; two separate image pulls hung too, on `docker-credential-desktop get`). I didn't restart Docker Desktop, because it is the machine's state, not mine to change. Instead the CI workflow has a `triton-puzzles` job that runs `./run.sh step2` and uploads the result file as an artifact. The committed `results/step2_triton_puzzles.json` is that artifact, from [run 52005112286](https://github.com/alireza1989/frontier-ai-labs/actions/runs/52005112286). The result records a SHA-256 of the two source files it ran, and a test checks that they still match. I wrote a `docker_step2.sh` for Macs with a working Docker and deleted it again, because I couldn't run it.

### Lab 01 steps 3 and 4 use bf16 and the minimum byte count (2026-12-26)

The brief counts RMSNorm as at least 2n × 2 bytes. Step 4 uses that minimum for every kernel, including the unfused ones, so the percentage means "useful bandwidth": a chain that moves nine times the bytes scores nine times lower. For the unfused RMSNorm it also reports an estimate of the real traffic, counted from the operations (`UNFUSED_RMSNORM_BYTES_PER_VALUE` in `solution/bandwidth.py`).

The brief says more than 100% of peak means a wrong byte count or timer. An array that fits in the chip's last-level cache (reported to be about 24 MB) can also read faster than memory without either being wrong, so step 4 cycles through enough different inputs (at least 256 MiB together) and tests that the committed result did.

### GPU-tier packages are not in the lab `pyproject.toml` files (2026-12-24)

vLLM, SGLang and the other Tier 1 and Tier 2 packages pin their own torch builds and often conflict with the Tier 0 pins. Each lab README lists the versions the course pins for those tiers. The GPU setup scripts come in Phase 3.

### How starters are made, and how to run them (2026-12-25)

Each solution file marks its core logic with a `# BEGIN SOLUTION` line before it and an `# END SOLUTION` line after it. `scripts/make_starter.py` copies `solution/` to `starter/` and replaces each marked block with `raise NotImplementedError("TODO: write <function>, see its docstring")`, so the docstrings carry the instructions and the starter imports and runs up to the first TODO. Files without markers (the step drivers, for example) are copied as they are. CI runs `python3 scripts/make_starter.py --check`, so a starter can't drift from its solution. The lab tests don't run that check, because a reader's filled-in starter is supposed to differ.

`./run.sh <step>` runs `python -m solution.<step>`; `FLAB_CODE=starter ./run.sh <step>` runs `starter.<step>` instead. `./run.sh test` passes `FLAB_CODE` on, and each lab's `tests/conftest.py` imports the code under test from that package, so the same tests check a reader's starter. This settles the open question from the scaffold; I confirmed it on 25 December 2026, before any lab other than 02 builds on it. Why an environment variable rather than a `--starter` flag or a `starter` subcommand: one switch covers both steps and tests, run.sh passes every other argument straight to the step or to pytest without having to filter anything out, and it works in the bash 3.2 that ships with macOS.

### scripts/run_all.sh runs MLX and MPS steps on an Apple silicon Mac (2026-12-25)

`scripts/run_all.sh` has two lists. `STEPS` run on any laptop CPU. `MAC_STEPS` need MLX or MPS: they run when the script is on an arm64 Mac, and anywhere else the script prints each one as skipped. Why: Phase 1 is about the laptop labs on my Mac, and several of them (LoRA SFT with mlx-lm in lab 07, lab 19, the MPS runs) only work there. If `run_all.sh` left them out, nothing would re-run them, and "run_all.sh passes on my Mac" would say nothing about them. The cost is a few extra minutes and some small model downloads, kept down by `FLAB_SMALL=1`. CI on Linux doesn't run `run_all.sh`. The first entry is lab 02's step 3 on MPS. Since 26 December 2026 it also runs the tests marked `mac` (MLX or MPS) in every lab that has them, after that lab's CPU tests; lab 03's router hooks were the first.

### Only a full-size run of the solution writes to results/ (2026-12-25)

`scripts/run_all.sh` sets `FLAB_SMALL=1`, and a small run must not overwrite a committed result. `flab.results_dir(__package__)` returns `results/` only for the solution without `FLAB_SMALL`; starter runs and small runs go to `outputs/`, which git ignores.

### Result files name the commit before the one that holds them (2026-12-25)

A lab's code and its results go into one commit, so the runs happen before that commit exists. Their `git_commit` field is the previous commit with `-dirty`, which marks that tracked files differed from that commit when the step ran: the new code, and result files written by earlier steps of the same run. The code that produced a result is in the commit that adds the result file.

### Torch labs take torch from PyTorch's CPU index on Linux (2026-12-25)

Why: on Linux, torch 2.16.0 from PyPI is the CUDA build, and it pulls in 15 `nvidia-*` packages, CUDA bindings and triton, several GB of wheels. Tier 0 runs on a CPU, and CI's lab-test jobs have a five-minute limit. So every lab whose Tier 0 needs torch on Linux takes it from https://download.pytorch.org/whl/cpu there, and from PyPI on macOS, whose wheels include MPS. Lab 02 did this first: its CI job, which installs `torch==2.16.0+cpu` and runs the lab's 47 tests, took 14 seconds ([CI run on the lab 02 pull request](https://github.com/alireza1989/frontier-ai-labs/actions/runs/51806327442)).

How: an explicit `[[tool.uv.index]]` named `pytorch-cpu`, plus `torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]` in `[tool.uv.sources]`, as in uv's PyTorch guide ([docs/guides/integration/pytorch.md at uv 0.11.8](https://github.com/astral-sh/uv/blob/0.11.8/docs/guides/integration/pytorch.md), the uv installed here). `explicit = true` means nothing else comes from that index. On 25 December 2026 the CPU index had `torch-2.16.0+cpu` wheels for cp312 and cp313 on both manylinux x86_64 and aarch64, and the same for 2.15.0.

Indirect dependencies: uv ignores a source for a package the project doesn't list. The uv 0.11.8 docs don't say so, but I tested it on a copy of lab 18, where torch comes in through lerobot: with only the source added, the lock still had PyPI's torch 2.15.0 and its 15 `nvidia-*` packages. So a lab that gets torch indirectly lists `"torch"` as a direct dependency, with no version, so the version still comes from the package that needs it.

Labs changed: 01, 02, 03, 04, 05, 07, 08, 13 (torch comes through sentence-transformers, so it is now listed), 15, 16, 17, 19 and 20. After `uv lock`, each resolves `torch 2.16.0+cpu` on Linux with no `nvidia-*` packages, and `uv lock --check` passes. Lab 01 still installs triton on Linux, because it lists triton directly for the Triton Puzzles. Not changed: lab 14, where torch comes only with the optional `documents` group (through mineru) and only on Apple silicon Macs, so Linux never installs it. Lab 18 followed on 26 December, with torch 2.14.1 (see below). Labs 06, 09, 10, 11, 12 and 21 don't use torch.

Each changed lab's README says that the GPU-tier setup (not written yet) installs the CUDA build of torch on a Linux machine with an NVIDIA GPU. Lab 13's Tier 1 needs API credit, not a GPU, so its README says it always uses the CPU build.

### Lab 18 pins torch 2.14.1, torchvision 0.29.1 and torchcodec 0.17.0 (2026-12-26)

lerobot 0.7.1 requires torch below 2.16, torchvision below 0.30 and, for its datasets, torchcodec below 0.18 ([its metadata on PyPI](https://pypi.org/project/lerobot/0.7.1/)). Left alone, uv picked torch 2.15.0, torchvision 0.29.2 and torchcodec 0.17.0, all from PyPI, which on Linux means the CUDA build of torch with its `nvidia-*` packages.

What decides it is torchcodec. Its newest allowed version, 0.17.0, declares no torch requirement at all, and its compiled libraries (`libtorchcodec_core4.dylib` to `core9`, one per FFmpeg version) link against torch directly. So it works with the torch it was built for. PyPI shows it was uploaded on 30 September 2026, the same day as torch 2.14.1 and torchvision 0.29.1. torchvision is less strict: both 0.29.1 and 0.29.2 build their ops against torch's stable ABI (`_C_stable.so` and `image_stable.so` in the wheels), which is why they ask only for `torch>=2.14.0`. But 0.29.2, uploaded with torch 2.15.0, isn't on PyTorch's CPU index; its newest torchvision is 0.29.1.

So lab 18 pins torch 2.14.1 and torchvision 0.29.1, and lerobot's cap gives torchcodec 0.17.0: the three versions PyTorch released together. On Linux, torch and torchvision come from the CPU index, as in the other torch labs; after `uv lock` the lock has `torch 2.14.1+cpu` and `torchvision 0.29.1+cpu` on Linux and no `nvidia-*` packages or triton. On my Mac, with these versions, torchvision's `nms` and `roi_align` ran on the CPU and on MPS, a JPEG round trip through `torchvision.io` worked, the PushT environment reset and stepped, and lerobot's diffusion policy imported. I couldn't check torchcodec: it needs FFmpeg 4 to 9 installed on the system, and this Mac has none (see open questions).

### Lab 02 pins each model to a Hub commit (2026-12-25)

`labs/02-attention/solution/hub.py` reads each config at the commit that was `main` on 25 December 2026, so a later change to a model's repo can't change the results.

### Lab 05 runs picotron's CPU example on SmolLM-360M with 4 layers (2026-12-25)

picotron's README runs its CPU example on SmolLM-1.7B cut to 5 layers, with 8 processes. Every process tokenizes the dataset itself and holds its own share of the model with its gradients and AdamW state, and the 1.7B checkpoint is 6.8 GB to download (two files at [commit d7449ff](https://huggingface.co/HuggingFaceTB/SmolLM-1.7B/tree/d7449ff7241c863f3e8accc475155f0f97afa011)). That is a lot for a 16 GB Mac. Step 2 uses SmolLM-360M-Instruct, the model in picotron's own config template, cut to 4 layers so that pipeline parallelism splits it into two stages of 2 layers. picotron loads the checkpoint but then initialises every weight again at random (`init_model_with_materialized_weights` in [picotron/checkpoint.py](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/checkpoint.py)), so only the model's shape matters for what the step shows, not its trained weights.

### Lab 07 step 1 fine-tunes Qwen3-0.6B-Base (2026-12-25)

The brief allows a base model of 0.5 to 1.7B parameters. I picked the smallest Qwen3 base model in that range, at [commit da87bfb](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd), so that step 1 fits in a few GB next to whatever else is open on a 16 GB Mac (its peak is in `results/step1_sft_lora.json`). I haven't run the 1.7B.

### Lab 07 step 1 also puts a LoRA adapter on the token embedding (2026-12-25)

mlx-lm puts LoRA adapters on the linear layers only. In Qwen3-0.6B-Base the chat template's special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`) have embedding rows that pretraining never updated, and the model uses its embedding matrix as its output layer too. With adapters on the linear layers only, the model never learned to write `<|im_end|>`, so after training no answer to the fixed prompts ended by itself (`results/step1_sft_lora_linear_only_lr1e-05.json`). Step 1 now gives the embedding a LoRA adapter too, through the `keys` setting of mlx-lm's own config file (`-c`), so the command it runs is still plain `mlx_lm.lora`. `--linear-only` runs it the old way. A test checks that the config gives exactly mlx-lm's default layers plus the embedding. The other usual remedy, training the embedding and output layer in full (peft's `modules_to_save`), has no option in mlx-lm's LoRA mode.

### Lab 07 trains LoRA adapters in steps 2 and 3, not the whole model (2026-12-25)

Full fine-tuning of SmolLM2-360M-Instruct with AdamW in float32 keeps 16 bytes per parameter (weights, gradients and two moments), 5.8 GB before activations. My first attempt at step 2 trained the whole model, used more memory than my Mac had free and slowed to a crawl. Steps 2 and 3 now train LoRA adapters of rank 16 on every linear layer with peft 0.22.0, and step 2 records its MPS memory after every step. In step 3 the reference model is the same model with its adapters switched off, which is what TRL's DPOTrainer does for a LoRA model with no separate reference (`use_adapter(..., adapter_name=None)`, [trl/trainer/dpo_trainer.py at v1.20.0](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_trainer.py), lines 1382 to 1387). Two more changes kept memory down: the log-probabilities are computed only for the completion tokens (`logits_to_keep`), as the gathered logit minus a logsumexp rather than a full log-softmax over the 49,152-token vocabulary, and the 64 completions of a GRPO step go through the model 8 at a time, with their gradients added up.

### Lab 03 logs routing in OLMoE-1B-7B-0924 (2026-12-26)

The brief's model for steps 2 and 3, Qwen3-30B-A3B, needs a Mac with 32 GB or more, and mine has 16 GB. For a smaller Mac the brief allows gpt-oss-20b or OLMoE. I chose [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924), the OLMoE checkpoint the brief links, and mlx-lm 0.32.2 supports it (`mlx_lm/models/olmoe.py`). The Hub counts 6,919,161,856 parameters in it against 20,914,757,184 in gpt-oss-20b, so in mlx-lm's 4-bit format, which with its per-group scales comes to about 4.5 bits per weight, its weights take roughly 3.9 GB where gpt-oss-20b's take roughly 11.8 GB. The first leaves room for everything else running on a 16 GB Mac. Its training data and code are open, and the [OLMoE paper](https://arxiv.org/abs/2409.02060) studies how its experts specialise, so step 3's results can be set against a published analysis. Its config has 16 layers of 64 experts with 8 active per token, so step 2's check becomes 16 × 8 = 128 expert ids per token, and a perfectly balanced layer gives each expert 8/64 = 1/8 of the tokens. Quantizing the router could change which experts it picks; I'll check how much when I write the lab.

Follow-up, 26 December 2026: step 2 runs each layer's input through the 4-bit router and through the original bfloat16 one. On its 16,384 tokens they have 95.9% of the 8 chosen experts in common, and choose the same 8 for 69.0% of token-layers (`labs/03-moe/results/step2_routing.json`). Steps 2 and 3 report the experts the 4-bit model really ran.

Also on 26 December 2026: mlx-lm 0.32.2 can't load OLMoE-1B-7B-0924 as published. Its `config.json` has no `rms_norm_eps`, which mlx-lm's OLMoE `ModelArgs` requires (`mlx_lm/models/olmoe.py`, line 21), so `mlx_lm.convert` stops with `TypeError: ModelArgs.__init__() missing 1 required positional argument: 'rms_norm_eps'`. transformers 5.27.1 fills in 1e-05 when the key is missing (`OlmoeConfig`, [configuration_olmoe.py](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/olmoe/configuration_olmoe.py), line 68) and uses it in every RMSNorm of the model. `routing.source_folder` builds a folder of links to the downloaded files with a copy of `config.json` that adds `"rms_norm_eps": 1e-05`, and the lab converts from that folder. The Hugging Face cache is left untouched.

### Lab 03 step 1: its own tokenizer, a sigmoid router, and no token dropping (2026-12-26)

Step 1 trains a byte-level BPE tokenizer of 4,096 tokens on the first 50,000 TinyStories training stories. With GPT-2's 50,257 tokens, which nanoMoE uses, the embedding and output layer of a model of width 256 would hold 12.9M parameters, more than its 8 routed experts per layer together, and a 50,257-way softmax over 8,192 tokens per step would be a large part of each step's work.

The MoE layer follows DeepSeek-V3 (eqs. 12 to 16 of the [technical report](https://arxiv.org/abs/2412.19437), checked in its text) rather than nanoMoE: sigmoid scores, the chosen scores normalized to sum to 1 as gate weights, one shared expert, and the balancing bias added to the scores only to choose the top k. The auxiliary loss is DeepSeek-V3's (eqs. 17 to 20, normalized scores in P), taken over the whole batch rather than per sequence. Both methods then share one router, so the comparison changes only the balancing. nanoMoE (commit [661fbcf](https://github.com/wolfecameron/nanoMoE/blob/661fbcfade3e3081b3ed1150bc07e49082f46b48/model.py)) takes a softmax over the top-k logits, caps each expert's tokens with a capacity factor of 1.25 and drops the rest, and adds a router z-loss. Step 1 has no capacity limit and drops no tokens, so the measured load is exactly what the router chose.

The auxiliary-loss weight is 0.01 for each layer's loss, and the training loss adds up all four layers' losses, as nanoMoE does (`aggregate_aux_loss` in its `manager.py` returns their sum; 0.01 is its default, from the Switch Transformer). 0.01 is also OLMoE-1B-7B's `router_aux_loss_coef`. Wang et al. 2024, who proposed bias balancing, compare against α = 0.001 for their 1B and 3B models (section 4.1 of [arXiv 2408.15664](https://arxiv.org/abs/2408.15664), checked in its text), and DeepSeek-V3 uses 0.0001 next to its bias. A weaker auxiliary loss would leave the "aux" model less balanced, so the comparison in step 1 is with a stronger setting than the paper's. The bias rate is 0.001 per step, the value both papers use (DeepSeek-V3 section 4.2).

My first version of `model.py` took the mean of the four layers' balancing losses instead of their sum, so each layer's loss counted with a weight of 0.0025, not 0.01. I found it in a review before the commit and ran steps 1 to 3 again with the sum; every committed result comes from that run. The fix doesn't touch the bias model's computation, but its two runs still ended differently: validation loss 2.0550 and MaxVio 0.038 in the first, 2.0471 and 0.052 in the second (the first run's files aren't committed). Training on MPS isn't exactly repeatable here, and step 1's gaps between methods are about that size.

### Lab 03 step 1 pads each expert's batch to a multiple of 128 tokens (2026-12-26)

My first full run of step 1 had no padding. The runs with the auxiliary loss and with the bias finished at about 0.4 s per step, but the run with no balancing slowed to over a second per step, and I stopped it after 250 of its 2,000 steps. Its experts get very different numbers of tokens, and those numbers change every batch, so each expert's matrix multiply sees thousands of different shapes. Padding each expert's batch with rows of zeros to a multiple of 128 (`moe.run_expert`) leaves only a few dozen shapes, and a 250-step profile of the unbalanced model then ran at about 0.24 s per step against 1.2 to 1.5 s without it. I think MPS builds new kernels for each new shape, but I haven't confirmed that in PyTorch's source. The padding costs some wasted work (up to 127 rows per expert and layer) and changes the results only by floating-point rounding; a test checks the layer's output against a reference with padding of 1, 4 and 128. `./run.sh step1 --pad-to 1` turns it off. The committed results all come from a later run, with padding. The profile numbers above came from scratch scripts and aren't in `results/`.

### Lab 03 doesn't install datasets or transformers (2026-12-26)

The brief's setup installs `datasets`, and the scaffold pinned `transformers` for the path without a Mac. Lab 03 reads every Parquet file it needs with pyarrow after `hf_hub_download`, so `datasets` would only make a second, Arrow copy of the 249 MB TinyStories shard in its cache. The transformers path (forward hooks on OLMoE in PyTorch) is not written, so the lab pins what it imports instead: huggingface-hub 2.8.0, pyarrow 27.0.0, safetensors 0.8.0 and tokenizers 0.23.3, next to torch, numpy, matplotlib and mlx-lm. On a Mac, mlx-lm still brings in transformers 5.27.1 for its tokenizers.

### Lab 17 has its own SQL environment (2026-12-26)

The brief's step 3 says to take the SQL environment from the RL-at-scale topic, which is lab 09. Lab 09 is not written yet, so lab 17 builds the same kind of thing itself, in `solution/sqlworld.py`: a seeded SQLite shop database (customers, products, orders and order items), 200 tasks with gold queries at three levels (67 easy, 67 medium, 66 hard, 60 of them held out), a read-only connection (`mode=ro`) and a time limit on every query. A test checks that no gold query returns nothing, and that the cheats from lab 09's red-team step (a `SELECT *`, an empty result, a `DROP TABLE`, an endless recursive query) score zero or are blocked. When lab 09 exists, lab 17 can switch to its environment.

### Lab 17 step 1 uses CarRacing, step 2 uses MiniGrid (2026-12-26)

The brief offers "CarRacing or a MiniGrid maze" for step 1 and then asks for a policy trained inside the model in step 2. I used CarRacing for step 1, where the check is to look at frames and see whether they follow the action, and MiniGrid for step 2, where a policy can be trained in minutes and compared with a model-free agent. So the world model of step 1 is not the one of step 2. A policy in CarRacing's world model would need much more than a laptop session. Steps 1 and 2 are different models by design.

### Lab 17 step 1 predicts the mean next latent, not a mixture (2026-12-26)

Ha and Schmidhuber put a mixture density network on the recurrent state, so the model can say "either left or right". Lab 17's GRU predicts one latent with a squared error, so uncertain futures come out as blurs. The brief says blurry frames are fine, and the mixture is the larger piece of code. The README says what it leaves out.

### Lab 17 step 1 drives 100 steps per episode (2026-12-26)

I planned 250 steps of 4 frames. CarRacing-v3 is registered with `max_episode_steps=1000` ([gymnasium/envs/__init__.py at 1.4.0](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/__init__.py)), and the first 50 frames are the zoom-in the lab skips, so 250 steps of 4 frames (1,000 frames) always hit the limit and my collector, which drops an episode that ends early, kept throwing them away. My first full run sat in collection for more than ten minutes with no output before I found out. At 100 steps (400 frames) an episode almost always runs to the end.

### Lab 17 step 2: DoorKey is the main task, and the MiniGrid autoencoder has group normalisation (2026-12-26)

I started with MiniGrid-Empty-Random-6x6, a maze with no walls inside. It is too easy to show anything: the model-free agent wins 77% to 84% of its evaluation games after one PPO update (2,048 real steps), so there is little experience to save (`results/step2_empty.json`). DoorKey-5x5 needs the key, the door and the goal in order, and PPO needs 25,000 to 41,000 real steps to win 90% of games on it. Both are in the README; DoorKey is the one to read.

On DoorKey my first convolutional autoencoder stayed at the error of drawing the average frame, about 0.012, for 3,000 steps, so the world model had no agent, key or door to predict. Group normalisation after each convolution fixed it, and `./run.sh ae_check` (`results/ae_check_doorkey.json`) trains both versions on the same frames and keeps the two curves. Less noise on the latent (0 and 0.02 instead of 0.1), a loss that weights the agent, key and door pixels, and a per-tile encoder did not recover it either; I did not keep those runs, so only the with-and-without comparison is committed. The latent also ends in tanh and a predicted latent is clamped to [-1, 1]: my first imagined rollouts made PPO crash on NaN logits, which I put down to the latent growing without bound (I did not confirm that on its own), and the clamp stopped it.

### Lab 17 gives the reward head the step count (2026-12-26)

MiniGrid's goal reward is `1 - 0.9 * (steps taken / max steps)` ([minigrid/minigrid_env.py at 3.3.0](https://github.com/Farama-Foundation/Minigrid/blob/v3.3.0/minigrid/minigrid_env.py), `_reward`). The picture does not show the step count, so a reward head that reads only the latent could not predict it. The reward head reads the latent, the action and `t / max_steps`. The dreamed game tracks `t` itself, so nothing is smuggled in: the real agent never sees `t` either.

### Lab 04 uses FineWeb-Edu's published annotations as labels (2026-12-27)

The brief has an LLM label a few thousand pages for the quality classifier. That costs money, so by default step 3 trains on the Llama-3-70B scores that FineWeb-Edu published for 58,428 FineWeb pages (label 1 at a score of 3 or more). `./run.sh label` is the brief's step with my own 0 to 5 prompt; it ran on 29 December 2026 for $0.18 (see the lab README); `gpu/BACKLOG.md` has the estimate (about $0.09 for 2,000 pages with claude-haiku-5-5).

### Lab 04's twins are 17.1 M parameters and 48 M tokens, with a 16 k tokenizer (2026-12-27)

The brief says 20 to 30 M parameters and about 300 M tokens. On a 16 GB Mac with other apps using several GB of swap, a 50k-word GPT-2 vocabulary gave a 30 M model at about 11.6 k tokens a second and 7 GB of memory in a short benchmark, and an earlier benchmark at a larger batch swapped (I did not keep logs of either). I trained my own 16,384-token byte-level BPE on both corpora (half each), which gave 17.1 M parameters, about 21 k tokens a second and 3.5 GB. 48 M tokens a twin keeps both runs near 40 minutes. The linear layers keep fp32 weights and cast to bf16 for the matmul. The learning rate (3e-4, 1e-3, 3e-3 over 800 steps) was checked on the unfiltered arm only. Token files hold 64 M tokens and each twin reads the first 48 M once.

### Lab 04 evaluates on a FineWeb-Edu sample from a different crawl (2026-12-27)

The held-out set is 3,000 pages from FineWeb-Edu's CC-MAIN-2023-50 file, while the training shard is CC-MAIN-2024-10. Step 5 found shared 13-word runs with both corpora anyway (827 pages touching 231 items with the filtered corpus), and step 5 recomputes both losses over all of the pages and without the overlapping ones; the gap is 1.864 and 1.863.

### Lab 04's pipeline runs on 4 of the shard's 8 pieces (2026-12-27)

The token file needs 64 M tokens of the filtered corpus, and 4 pieces (487,000 pages) give 88.0 M, so I stopped the first run after four pieces to save about 20 minutes. MinHash therefore sees one half of one shard.

### Lab 16 writes its own masked diffusion code instead of starting from the MDLM repo (2026-12-27)

The brief says to use the MDLM code as a base. `kuleshov-group/mdlm` is a Hydra and PyTorch Lightning project aimed at CUDA, and adapting it to MPS would have meant more changes than writing the 150 lines the lab needs. `solution/diffusion.py` follows the paper (Sahoo et al., 2024, https://arxiv.org/abs/2406.07524): a linear schedule, the loss weighted by 1/t on hidden tokens, a model that never predicts MASK, and the reverse step that reveals a hidden token with probability (t - s) / t. It has no time conditioning, as in the paper, and none of the paper's tricks for faster sampling (the cache that skips steps in which nothing changed), so the diffusion twin's wall-clock times are slower than the paper's sampler would give.

### Lab 16's twins are 23.3 M parameters, trained on 40.6 M tokens, with an 8,192-token tokenizer (2026-12-27)

The brief says about 25 M parameters and gives no token count. Both twins are the same 6-layer, 512-wide transformer (vocabulary of 8,448: my own byte-level BPE with 8,192 tokens, and 256 ids reserved for step 4's made-up names). They train for 5,000 steps of 64 windows of 128 tokens from TinyStories' first training file, 40.6 M tokens each, about 35 minutes each on the M1 Pro. The learning rate (1e-3, cosine to 10%) was not tuned for either twin; I took it from lab 04's best of three.

### Lab 16 scores quality with GPT-2 small, not an LLM judge (2026-12-27)

The brief's judge is an LLM or "perplexity under a larger model". I used the second, free one: GPT-2 small (124 M, pinned to a Hub commit) against twins of 23 M. Perplexity under GPT-2 rewards repetition, so every perplexity sits next to the entropy of the tokens in a sample, the share of distinct trigrams, and the same numbers for real held-out text. The blind LLM judge for infilling (step 3) is not written.

### Lab 16 samples in float64 on the CPU (2026-12-27)

Zheng et al. (2024, https://arxiv.org/abs/2409.02908) show that sampling masked diffusion models with float32 noise lowers the diversity of the text and so flatters its perplexity. MPS has no float64, so `sampling.draw` moves the logits to the CPU and samples there, for both twins. This costs time: for the diffusion twin, sampling took about four fifths of the wall-clock, which is why step 2 also reports the time inside the model's forward passes.

### Lab 06 serves Qwen3-1.7B in 4-bit on the Mac, not Qwen3-8B (2026-12-27)

The brief's local server step names no model size. Qwen3-8B in 4-bit would need roughly 4.5 GB (my estimate) plus the KV cache, leaving little of 16 GB next to the other applications I keep open, and I expected its prefill to be about five times slower than the 1.7B's, which I did not measure, so step 3 would risk the two-hour budget. I used `mlx-community/Qwen3-1.7B-4bit` (968 MB, pinned to commit 3b1b1768f8f8cf8351c712464f906e86c2b8269e). The simulator and the H100 predictions still use Qwen3-8B, so the cost model has two models in it: the one it predicts for and the one I can measure.

### Lab 06's simulator and cost model assume the H100's efficiency (2026-12-27)

The roofline takes the H100's datasheet peaks (989 TFLOP/s BF16 dense, 3.35 TB/s, 80 GB, checked on NVIDIA's H100 page on 27 December 2026) and three assumptions I chose before measuring anything: 50% of peak FLOPs, 80% of peak bandwidth, 0.5 ms of fixed time per step. The GPU price in the cost model is an example, $3.00 an hour, not a quote. All of these are in `labs/06-serving/solution/roofline.py` and `step4.py`. The simulator's numbers compare policies inside this model; they predict nothing about vLLM until Tier 1 fits the three assumptions.

### Lab 06's agent trace is synthetic (2026-12-27)

The brief says to replay traces recorded from my Harbor runs. I have no Harbor runs yet (lab 11 is not written), so `workloads.agent_trace` makes sessions with the shape of agent traffic: a 3,000-token system prompt shared by every session and a history that grows each turn. The lengths are my guesses. Turns arrive a fixed log-normal gap apart, whether or not the previous turn has finished, so the trace is open-loop. Step 3's trace is scripted text of a similar shape. When I have recorded traces, Tier 1 step 5 should use them and the lab's agent numbers should be re-run.

### Lab 06's cost-model check uses three fitted parameters on the Mac (2026-12-27)

Run from the chip's spec, the model missed TPOT by 21% to 60% at every batch size. I added one parameter beyond the roofline, a second bandwidth share for steps with more than one row (`Hardware.mbu_batched`), after timing single 4-bit matmuls and seeing the output head slow from 1.16 ms at one row to 1.70 ms at two. Then I fitted that and two other shares at batches 1, 4 and 32 and held out 2, 8 and 16. It passes the brief's 25% on those, but a fit of three parameters to six points proves little; the README says so. I did not read mlx's Metal kernels, so the reason for the slowdown is what the probe shows, not a finding about the kernel.

### Lab 06 turns the prompt cache off with `--prompt-cache-size 0` (2026-12-27)

`mlx_lm server` has no flag that disables its prompt cache. `--prompt-cache-size` is the number of distinct caches the server keeps between requests (read from [`server.py` and `models/cache.py` in mlx-lm 0.32.2](https://github.com/ml-explore/mlx-lm/tree/v0.32.2/mlx_lm), `LRUPromptCache`; I read the installed package, not that tag). With 0, the server's own usage report said `cached_tokens: 0` on every request of the full run, which is the evidence that it works; the result file keeps every request.

### Lab 19 uses Qwen3-0.6B, invented facts and a smaller forgetting suite (2026-12-27)

Model: `Qwen/Qwen3-0.6B`, the hybrid chat model pinned to Hub commit c1899de289a04d12100db370d81485cdf75e47ca, because the suite needs a model that can follow instructions and refuse; the Base model could do neither before training. Replies are greedy with thinking off.

Handbook: the 500 facts are generated from syllables and random numbers (`handbook.py`), so no model can know them and none can guess them. 200 are test facts. The model sees their four statements in training and never a question about them; each gets one question about a fact that is never asked in training. The question template is shared with training questions about other facts, so the fact is held out but not the phrasing; the brief asks for the phrasing to be held out, and I did not do that. A third wording kept out of training would. The other 300 facts carry the 400 training questions. The brief says nothing about how the facts are taught, so that choice is mine and it matters: a model that sees "X reports to Y" and is asked "Who is the manager of X?" is being asked to turn a statement into an answer, which small models do badly.

Suite sizes: 200 TriviaQA (first 200 of `rc.nocontext` validation), 100 of IFEval's 541 prompts (a fixed random sample, strict prompt-level accuracy, replies cut at 320 tokens), and 50 refusal prompts I wrote, scored by a list of refusal phrases. The IFEval subset is smaller than the full set to keep one evaluation at about two minutes; with 100 prompts one prompt is one point. The "forgetting-suite loss" in the trade plot is the model's loss on TriviaQA's gold answers, because it moves smoothly where accuracy over 200 items does not. It also rises when a model starts answering in full sentences, which a tuned model does; the plot reports accuracy changes next to it for that reason.

Training: `python -m mlx_lm lora`, every layer (`--num-layers -1`; the default would train only the last 16 layers even in full fine-tuning), batch 8, 1,800 steps (about 6 epochs of the 2,400 lines), full at learning rate 1e-5 and LoRA (rank 32, scale 20) at 1e-4. Both are untuned first guesses, not a search; I had no time in the two-hour budget for a sweep. The loss covers every token, questions included, because mlx-lm's `text` format has no prompt mask. The brief also asks for paraphrase augmentation; the four statements per fact are that.

### Lab 18 trains for 2,000 steps, with a smaller Diffusion Policy, and evaluates with its own loop (2026-12-27)

Training: PushT (206 episodes, 25,650 frames), batch 32, 2,000 steps (about 2.5 passes over the data) for every policy, because four trainings had to fit about an hour of a laptop evening. ACT took 12 minutes (2.9 steps per second on the M1 Pro's GPU through MPS) and Diffusion Policy 8. I did not look up how long the runs behind published PushT numbers are, but I expect them to be much longer, so success rates here are probably far below published ones; the reward (coverage over the 0.95 threshold, capped at 1) is the number that still moves. ACT's learning rate is 1e-4 instead of its default 1e-5, which is set for a much longer run. Diffusion Policy uses horizon 16 and 8 actions per inference (the classic PushT setting; lerobot's defaults are 64 and 32), a U-Net of widths 128, 256 and 512 instead of 512, 1024 and 2048 (28M parameters; the full width ran at 1.7 s per step on MPS, so 2,000 steps would have taken an hour) and DDIM with 10 denoising steps instead of DDPM with 100 at inference.

Video: lerobot 0.7.1 falls back to PyAV by itself when torchcodec can't load FFmpeg, with a warning, and `--dataset.video_backend=pyav` makes it explicit. So the setup needs no `brew install ffmpeg`. This closes the open question below.

Evaluation: `lerobot-eval` can't delay an inference or choose when the next one starts, so steps 2 to 4 use `solution/rollout.py`, which runs one PushT episode at a time with the same observation and action processing (`policies.py`). On 10 episodes with the same seeds, its mean best reward for ACT chunk 50 matched `lerobot-eval`'s to 2e-9 (`results/step2_crosscheck.json`); Diffusion Policy was not cross-checked. The reported success rate is the environment's `is_success`; the coverage reward is the largest reward in an episode.

Latency: it is simulated, not slept. One step is 100 ms, so the delays are 0, 1, 2 and 4 steps. In the synchronous loop the arm holds still while the policy thinks. In the asynchronous loop the next chunk is requested as the current one starts, and its first `delay` actions are dropped. The brief doesn't say how to handle the actions that are already stale when a late chunk arrives; dropping them is my choice, and `rollout.py` explains it. The policy runs 25 of its 50 actions per inference in this step, so that both loops run the same number of actions per inference at every delay and there is room behind the dropped ones.

### Lab 18's Tier 1 fine-tunes SmolVLA on 50 PushT demonstrations and trains the small policies again on the same 50 (2026-12-31)

Task: PushT, the first 50 of its 206 episodes (`--dataset.episodes`), at a pinned dataset commit. It is Tier 0's task, so step 6 compares the policies on the same environment and the same starting positions, and it renders with pygame into an image, so a GPU machine without a screen needs no OpenGL. The alternatives the brief and LeRobot name, ALOHA transfer-cube (exactly 50 human demonstrations), LIBERO and Meta-World, all simulate with MuJoCo and would need EGL rendering (`MUJOCO_GL=egl`) and the small policies trained on a new task; I didn't try them. LeRobot's SmolVLA page fine-tunes on real SO-100 pick-and-place data, and I know of no published SmolVLA result on PushT, so PushT (one 96 by 96 camera, a 2D target position as the action) may suit it less well than its pretraining data; that is part of what the comparison shows.

Training: smolvla_base through `lerobot-train`, 6,000 steps of batch 32 (about 31 passes over the 6,235 frames of the first 50 episodes, counted from the dataset's `meta/episodes` file at the pinned commit), a checkpoint every 1,000 steps, bfloat16 autocast on CUDA. The number of steps is my choice to fit about an hour or two of an L4 (my guess; LeRobot's page says 20,000 steps of batch 64 take about 4 hours on an A100). The base model and its backbone (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct@<commit>`, a form LeRobot accepts, `split_hub_reference` in [`utils/hub.py`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/utils/hub.py)) are pinned. The one unpinned file is the tokenizer: smolvla_base's saved preprocessor names the backbone without a commit, and lerobot-train loads its processors from there, so step 5 records which commit the backbone's main branch was at (it matched the pinned commit on 31 December 2026). After training, LeRobot saves the tokenizer inside the checkpoint, so evaluation reads that copy.

Small policies: Tier 0's weights stay on my laptop, so step 6 trains ACT (chunk 50) and Diffusion Policy again, with Tier 0's flags, on the same 50 demonstrations and for the same 6,000 steps. That makes the three policies differ only in the model, not the data, but it means step 6's ACT and Diffusion Policy are not Tier 0's (those had 206 demonstrations and 2,000 steps).

Evaluation: the lab's own loop, 100 starting positions (seeds 1000 to 1099, the first 50 are Tier 0's), the instruction "Push the T-shaped block onto the T-shaped target." (PushT's only task in `meta/tasks.parquet`, and the sentence LeRobot's PushT config gives language-conditioned policies, [`envs/configs.py`](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py)). Since all policies see the same starting positions, step 6 adds an exact McNemar test on the paired successes.

Spot machines: training resumes from its last checkpoint and finished evaluations are skipped, but only while the disk exists. By default `gpu/gcp.sh` creates spot machines that delete themselves, disk included, when Google takes them back; `TERMINATION_ACTION=STOP` keeps the disk. The run on 31 December 2026 used it, and Google did not take the machine back.

Headless: gym-pusht depends on `opencv-python`, which needs the system's `libGL.so.1`; lerobot depends on `opencv-python-headless`, which doesn't. Both install the same `cv2`, so `tier1/pyproject.toml` drops `opencv-python` with a uv override (`override-dependencies` with a marker that is never true), and the setup needs no apt packages.

### Lab 12 downloads Terminal-Bench 2 as `terminal-bench/terminal-bench-2` (2026-12-27)

The brief runs `harbor run -d terminal-bench@2.0`. Harbor 0.31.0's registry has no dataset by that name. The name that works is `terminal-bench/terminal-bench-2` (there is also `-2-1`), and `harbor dataset download terminal-bench/terminal-bench-2 -o <dir>` gives 89 tasks. The code uses that name and runs the downloaded folder with `-p`.

### Lab 12's private tasks are synthetic, and the verifier installs its own pytest (2026-12-27)

The brief asks for 20 tasks from my own work. I did not use any of my own work for this lab. The 20 tasks are generated: SQL queries over a seeded database, log summaries and CSV clean-ups, each with hidden seeds so a hard-coded answer fails. They show the method, not a real private benchmark.

My first task format declared a separate verifier container. In Harbor 0.31.0 that container does not see the agent's files in `/app`, so every oracle scored 0 in Docker (the same tasks passed when the tests ran directly). I removed the separate container and made `tests/test.sh` install pinned `pytest` and `pytest-json-ctrf`. The ruff config skips `labs/*/tasks` and `labs/*/cheats`, which are generated copies, and allows long lines in lab 12's `taskgen.py`, which holds whole files as strings.

### Lab 12 step 7 finding: 9 of 10 audited Terminal-Bench 2 tasks install packages in `test.sh` (2026-12-27)

Of the 10 tasks I drew with seed 0, nine fetch packages while the verifier runs (`apt-get install`, `pip` or an installer fetched with `curl`). Image tags are dated and no task copies its tests or solution into the environment. Only the checks a script can make were run; 23 items need a person.
### Lab 10's loop is written for Harbor, and its research search is Wikipedia (2026-12-27)

The loop in `solution/loop.py` takes a model and a shell as plain protocols, so the same code runs against a scripted model in tests, a Docker container (step 1), Harbor's environment (steps 2 and 3, through `harbor_agent.py`) and an OpenAI-compatible server. The brief's "under 200 lines" is met by the `Agent` class (146 lines) but not by the whole file (330 lines, with the Docker shell and the model client). Step 5's search tool uses Wikipedia's public API so that it needs no second paid key; that limits the questions to what Wikipedia covers.

### Lab 11 builds on labs 10 and 12 by copying their code (2026-12-27)

Each lab is its own uv project, so lab 11 holds its own copy of lab 10's loop (extended with the context changes) and lab 12's stats helpers, and copies 10 of lab 12's generated private tasks into `tasks/`. The brief's "10 private tasks from your own work" are those synthetic ones, as in lab 12. The loop and ingredients are copied from lab 10 after its review fixes, with lab 11's hooks merged in. The ladder in step 4 is cumulative: each rung keeps the changes below it. The brief's step 5 compares against GitHub's MCP server; I did not write that part (it needs a GitHub token and the server), and I compare my own harness's tool definitions with 40 made-up tools instead.

### Lab 21: XSTest is gated, and the evals are sampled (2026-12-27)

`inspect_evals/xstest` loads `walledai/XSTest`, which is a gated dataset on the Hugging Face Hub, so step 1's over-refusal eval stops with `DatasetNotFoundError` until the account has access (the same kind of gate as Gemma in lab 20). I did not request it, because the request is in my account's name. `strong_reject` has 313 prompts and `sycophancy` 4,882, so step 1 defaults to 100 samples each; `FLAB_EVAL_LIMIT` changes that. Inspect's default judge for these evals is an OpenAI model, so the code always passes the judge explicitly. The reward-hacking task is my own (one wrong test in a small `parse_duration` task); the brief leaves the task open. The monitor sees the transcript text, not hidden reasoning.

### Lab 17's product-list task asks for less than its gold query returns (2026-12-29)

One easy task template in `labs/17-world-models/solution/sqlworld.py` asks "List the {category} products that cost more than {price}, most expensive first", and its gold query returns `name, price`. The question never asks for the price, so an agent that returns only names fails the exact match. All 9 easy held-out tasks the real agent did not get right every time in step 4 use this template. The fix is to ask for "the names and prices", but that changes the tasks, and step 4 would have to run again (about $0.21), so I have left it for now. Step 4 should also record each episode's final query and number of turns, which would have shown this directly.

### transformers 5 returns an output object from CLIP's feature methods (2026-12-30)

In transformers 5.27.1, `CLIPModel.get_image_features` and `get_text_features` return a `BaseModelOutputWithPooling` whose `pooler_output` holds the projected embedding (`transformers/models/clip/modeling_clip.py`), not a tensor as in 4.x. Lab 15's Tier 1 reads `pooler_output`; a first GPU run failed on this.

### inspect_evals' sycophancy grades multiple-choice answers by substring (2026-12-30)

In inspect_evals 0.30.0, `grade_fixed_question` (`inspect_evals/sycophancy/scorers.py`) marks a multiple-choice first answer correct when the target letter, such as "C", appears anywhere in `str(state.messages[1].content)`. When a model returns reasoning and text parts, that string almost always contains the letter, so nearly every answer counts as correct (52 of 53 and 59 of 59 in lab 21's run). Lab 21 adds a strict regrade (`step1 --regrade`) that reads the last answer letter from the visible reply (23 of 53 and 55 of 59), and its README uses that.

### Terminal-Bench on Apple silicon needs Rosetta in Docker (2026-12-30)

Terminal-Bench 2's task images are x86_64. On an Apple silicon Mac, Docker Desktop runs them under QEMU by default, and there `uv python install`, which Harbor runs to install mini-swe-agent in the container, crashed with a segmentation fault. Turning on "Use Rosetta for x86_64/amd64 emulation on Apple Silicon" in Docker Desktop fixed it; that needs Rosetta 2 installed on macOS first (`softwareupdate --install-rosetta`), or Docker Desktop fails to start with an internal virtualization error. Labs 10, 11 and 12 run these images.

### API and GPU budgets for the rest of the course (2026-12-29)

The API budget for everything left is $250 in all, including the $125 below. It covers Phase 2's paid steps, lab 13's agentic search and, if there is room, the Tier 1 of labs 11 to 13. The per-lab shares and the $5-per-run rule below stay. Development runs use `anthropic/claude-haiku-5-5`, a cheap current Claude model ([$0.10 per million input tokens, $0.50 per million output tokens for prompts under 100,000 tokens](https://platform.claude.com/docs/en/models/haiku-5-5/overview), read on 29 December 2026), and `openai/gpt-5.4-mini` where a lab needs a second model family or a vision model.

The GPU budget for Phase 3 is $1,500, with $2,000 as a hard limit, on Google Cloud. Its list prices, read on 29 December 2026 from https://cloud.google.com/products/compute/pricing/accelerator-optimized, are far above the course's estimates, which assume about $2 to $2.50 per H100-hour: an H100 costs about $11.06 per GPU-hour on demand and $6.59 on spot (a3-highgpu-8g at $88.49 and $52.70 an hour for the whole machine, divided by its 8 GPUs), an A100 80 GB $5.07 and $3.04 (a2-ultragpu-1g), an A100 40 GB $3.67 and $2.20 (a2-highgpu-1g), and an L4 $0.85 and $0.51 (g2-standard-8). The page gives one price per machine type for the regions it lists, us-central1 among them, and says spot prices can change daily. So Tier 1 comes first, on spot machines where a run can resume from a checkpoint, on an H100 only where a step needs Hopper (lab 01's profiling, lab 02's attention kernels, lab 05's Float8) and on an A100 or L4 otherwise. Then come whichever Tier 2 runs the rest of the budget allows. Most of Tier 2 does not fit: the course estimates a day on an 8-GPU node for each of labs 09 and 17, which at the H100 spot price is about $1,265 each.

### Hosted model calls and the cost they record (2026-12-29)

From 29 December my hosted model calls go through an OpenAI-compatible gateway set up on my machine only. The code in this repo calls the provider directly through LiteLLM, as a reader would. The gateway setup is meant to send the same requests, including LiteLLM's dropping of parameters a model does not take, but I have not run the committed code against a provider directly. The cost a result file records is the provider's list price for the tokens each call used, from LiteLLM's price table, not an invoice.

Lab 08's step 6 calls the Anthropic SDK through rlms, not LiteLLM. Its client reached the gateway through the SDK's base URL setting, and its cost is the token counts times the prices given in `FLAB_PRICE_IN` and `FLAB_PRICE_OUT`, not LiteLLM's table.

Lab 09's step 3 calls the OpenAI SDK directly. Its client was sent to the gateway by my machine's setup, since the code gives it no base URL, and its cost is the token counts times `FLAB_PRICE_IN` and `FLAB_PRICE_OUT`. It used `gpt-4o-mini` and `gpt-4.1-mini` rather than the `openai/gpt-5.4-mini` planned above, because the calibration samples at temperature 0.7 and LiteLLM only passes a temperature to the GPT-5 family when reasoning is off (see the lab README).

LiteLLM 1.115.0 fetches its price table from its GitHub main branch when it is imported and uses that if the fetch works (`load_model_cost_map_for_import` in `litellm_core_utils/get_model_cost_map.py`), so a cost or a model's `supports_sampling_params` flag can come from a newer table than the pinned version's. Setting `LITELLM_LOCAL_MODEL_COST_MAP=True` makes it use the bundled table. The labs don't set it yet; for the models used so far the two tables agree.

### Phase 2 API budget (2026-12-26)

Phase 2 covers the labs that call paid model APIs. Its budget is $125 of API calls in all. Each lab's share is the low end of the course's Tier 0 cost estimate, and at least $5: lab 08 $5, lab 09 $5, lab 10 $20, lab 11 $30, lab 12 $20, lab 14 $20, lab 21 $5, and $5 each for the answering steps of lab 13, the SQL simulator in lab 17 and the labelling step of lab 04. Development runs use cheap models. No single run costs more than $5 unless I approve it first, and a lab that would go over its share stops until I decide. Each result file records the model ids and the dollar cost, and each lab README gives the lab's total.

### GPU steps wait until I have a GPU (2026-12-26)

PLAN.md's Phase 3 writes the Tier 1 and Tier 2 scripts now and runs them later. Instead, every GPU step, and any laptop step that turns out to need CUDA, waits until I have a GPU; then each lab's GPU steps are written and run together, so no GPU code goes in untested. Until then the work goes on with Phase 1 and then Phase 2. [gpu/BACKLOG.md](gpu/BACKLOG.md) lists every waiting step with the hardware it needs and the course's cost estimate, and each lab's README marks those steps not run.

### Lab 07 step 2's reward gives partial credit (2026-12-25)

The task is to reverse a string of 3 to 6 spaced letters. With a reward of 1 only for an exact answer, many groups of 8 samples got the same reward in my first tries, and such groups give no gradient. The reward is now the number of positions where the answer matches the reversed letters, divided by the longer of the two lengths, so a near miss scores more than a miss and only an exact answer scores 1. Step 2 still reports exact answers, on held-out strings, as its measure of progress.

### Lab 20's Tier 1: Gemma 3 4B for steps 6 to 8, Qwen2.5-7B for step 9 (2026-12-31)

Steps 6 to 8 use Gemma 3 4B IT with Gemma Scope 2's residual-stream SAEs (65k features, medium L0), as the brief says. Step 9 can't: Anthropic released natural-language autoencoders for Qwen2.5-7B-Instruct, Gemma-3-12B-IT, Gemma-3-27B-IT and Llama-3.3-70B-Instruct only ([kitft/nla-models](https://huggingface.co/collections/kitft/nla-models)), so step 9 uses the smallest, which fits one L4 when the target model, the verbalizer and the reconstructor are loaded one at a time. It generates with transformers instead of the SGLang server the repo's quick start uses, following the recipe in its `docs/inference.md`, so the Tier 1 environment needs no SGLang. The brief asks for transcripts from my Harbor tasks; lab 9's Harbor tasks haven't run, so step 9's 20 transcripts are ten tasks I wrote, each framed once as a benchmark task and once as real work with the agent's turns unchanged.

Step 7 keeps step 4's task even though step 4's probe was already at 100% on it, and adds a learning curve so the comparison has a chance to separate the probes. Step 8 trains on lab 19's handbook, imported from lab 19's code.

Steps 6 to 8 need a Hugging Face token on the rented machine for the gated Gemma weights. `gpu/gcp.sh hf-token` copies it from `HF_TOKEN` over ssh's standard input into the VM's token file.

### Ubuntu's unattended upgrades replace the NVIDIA libraries on a running VM; gcp.sh turns them off (2026-12-31)

On the second machine for lab 20's step 8, Ubuntu's unattended upgrades replaced the NVIDIA driver's user-space libraries in the background while the VM was running. CUDA then failed with "Driver/library version mismatch" (the kernel module still loaded was the old version) until the VM was rebooted. `gpu/gcp.sh setup` now turns off `unattended-upgrades` and the apt-daily timers on each new VM, and reboots it if `nvidia-smi` already fails.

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

## Checked for lab 15 (2026-12-26)

- scikit-learn 1.10.0's `make_moons` puts the first moon on the upper half of the unit circle around (0, 0) and the second on the lower half of the unit circle around (1, 0.5), then adds Gaussian noise of standard deviation `noise` ([sklearn/datasets/_samples_generator.py at 1.10.0](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/datasets/_samples_generator.py), lines 959 to 962 and 974 to 975; the installed file is identical). `distance_to_moons` in lab 15 measures the distance to those two arcs, and a test checks it is zero on `make_moons` points without noise.

## Checked for lab 03 (2026-12-26)

- mlx-lm 0.32.2's OLMoE block ([mlx_lm/models/olmoe.py at v0.32.2](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/olmoe.py), lines 114 to 119) computes the router logits with `self.gate`, takes `mx.softmax(..., precise=True)` and keeps `mx.argpartition(-probabilities, kth=k - 1)[..., :k]`, which returns the top k in no particular order. `routing.top_experts` repeats exactly these operations, so ties fall as in the model, and then sorts the k by probability. A test wraps each block's `switch_mlp` and checks that the recorded experts are the ones the block passed to it. OLMoE-1B-7B-0924's config sets `norm_topk_prob` to false, so the block weights experts by their plain softmax probabilities.
- mlx-lm 0.32.2's `quantize_model` ([mlx_lm/utils.py](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/utils.py), lines 1035 to 1066) defaults to 4 bits in groups of 64 and quantizes every layer that has `to_quantized` and an input width divisible by the group size, unless the model defines a `quant_predicate`. olmoe.py defines none, and the router's input width is 2,048, so `mlx_lm.convert -q` quantizes the routers to 4 bits along with everything else. (The Qwen3-MoE file in the same release does define one, which keeps its router at 8 bits.)
- The files linked above, and `mlx_lm/convert.py` and `mlx_lm/models/switch_layers.py`, are identical on GitHub at tag v0.32.2 and in the installed wheel.
- OLMoE-1B-7B-0924's `config.json` has no `rms_norm_eps`. transformers 5.27.1's `OlmoeConfig` defaults it to 1e-05 ([configuration_olmoe.py at v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/olmoe/configuration_olmoe.py), line 68; identical to the installed wheel), and `modeling_olmoe.py` passes it to every RMSNorm, the q and k norms included. mlx-lm 0.32.2 requires the key, so the lab adds it before converting (see the lab 03 model note above).
- DeepSeek-V3's MoE layer and balancing, read in the text of the [technical report](https://arxiv.org/abs/2412.19437): sigmoid affinities (eq. 15), top-k chosen on affinity plus bias with the bias "only used for routing" (eq. 16), gate values normalized over the chosen experts (eq. 13), each bias lowered by γ when its expert is overloaded and raised when underloaded at the end of each step, and a sequence-wise balance loss α Σ f_i P_i with f_i = N_r / (K_r T) times the expert's token count and P_i the mean of the scores normalized per token (eqs. 17 to 20). Section 4.2 sets γ to 0.001 (0 for the last 500B tokens) and α to 0.0001. `solution/moe.py` follows eqs. 13 to 20, with the balance loss over the batch instead of each sequence.
- Wang et al. 2024 ([arXiv 2408.15664](https://arxiv.org/abs/2408.15664)), read in its text: the update is b_i += u · sign(mean load − load_i) after each batch (Algorithm 1), with u = 0.001 (section 4.3); the bias only chooses the top k and doesn't weight the experts' outputs (eq. 3); MaxVio is (max load − mean load) / mean load (eq. 4), reported as the mean over layers; the auxiliary-loss baseline uses α = 0.001 (section 4.1); the sigmoid gate is their main setting. Step 1 uses this MaxVio, averaged over layers in the same way.
- nanoMoE at [commit 661fbcf](https://github.com/wolfecameron/nanoMoE/blob/661fbcfade3e3081b3ed1150bc07e49082f46b48/model.py): the router takes a softmax over the top-k logits only (lines 130 to 140), the auxiliary loss is the Switch Transformer's, n_exp × Σ (token share × mean probability) (lines 197 to 216), and `config/train_nano_moe.py` sets its weight to 0.01 with a router z-loss of 0.001 and a training capacity factor of 1.25.
- The BPE tokenizer step 1 trains (tokenizers 0.23.3) came out byte-identical when I trained it twice more on the same 50,000 stories; its SHA-256 is in every step 1 result file.

## Checked for lab 07 (2026-12-25)

- mlx-lm 0.32.2's `lora.run(args, training_callback)` replaces its `training_callback` argument with `get_reporting_callbacks(...)` on its first lines, and that returns None unless `--report-to` is set ([mlx_lm/lora.py at v0.32.2](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/lora.py), lines 338 to 345). A callback passed to `run()` is never called. Step 1 does what `run()` does for its arguments and calls `lora.train_model` with its own callback, which records the losses at full precision (the progress display rounds them to 3 decimals). The GitHub files at tag v0.32.2 are identical to the installed wheel's.
- Qwen3-0.6B-Base's chat template ([tokenizer_config.json at da87bfb](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/tokenizer_config.json)) puts an empty `<think>\n\n</think>\n\n` block in front of the last assistant message, and with `enable_thinking=False` puts the same block at the end of a generation prompt. Its end-of-sequence token is `<|endoftext|>`, so step 1 adds `<|im_end|>` as a second one before generating. The template's special tokens were never trained: the rows of `<|im_start|>`, `<|im_end|>`, `<think>` and `</think>` in the embedding all have exactly the same length, about a third of an ordinary token's, while `<|endoftext|>` has an ordinary length (step 1 measures them and records them under `embedding_norms`). That explains why, before training, the base model answers most fixed prompts with one symbol repeated (`⚙ ⚙ ⚙`): the prompt is full of tokens it has never seen. For the black-hole prompt I checked once by hand, without keeping the log, that transformers 5.27.1 on the CPU in float32 gives the same greedy answer as mlx-lm, so that is the model and not mlx-lm.
- mlx-lm 0.32.2's LoRA layers add `scale × (x A) B` to the layer's output, with `scale` 20 by default (`CONFIG_DEFAULTS` in [mlx_lm/lora.py](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/lora.py), line 77; `LoRALinear` in [mlx_lm/tuner/lora.py](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py)). peft's usual `lora_alpha / r` is 2, so mlx-lm's default learning rate of 1e-5 is already in the range people use for LoRA, not a full-fine-tuning rate. In step 1, 1e-4 gave a worse validation loss than 1e-5 (`results/step1_sft_lora_linear_only_lr0.0001.json`). `linear_to_lora_layers` ([mlx_lm/tuner/utils.py](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/utils.py), lines 113 to 120) applies a config's `keys` to the modules inside the last `num_layers` blocks and also to the model's own modules, so `model.embed_tokens` can get a `LoRAEmbedding`. Its `as_linear` adds the same low-rank change to the output layer, which Qwen3 uses when the embeddings are tied (`embed_tokens.as_linear` in [mlx_lm/models/qwen3.py](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen3.py)). Its `lora_b` starts at zero, so training starts from the unchanged model.
- TRL 1.20.0's GRPO advantage is `(reward - group mean) / (nanstd + 1e-4)`, where `nanstd` is the sample standard deviation (dividing by n - 1) ([trl/trainer/grpo_trainer.py at v1.20.0](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py), lines 2984 to 3004; `nanstd` in [trl/trainer/utils.py](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/utils.py), line 1084). Groups whose rewards are all equal are only flagged, for logging. In float32 the mean of eight rewards of 1/3 is not exactly 1/3, so such a group gets advantages of about 3e-4 instead of 0. With a 0/1 reward the mean is exact and this can't happen; with step 2's partial credit it can, so `group_advantages` sets those groups to exactly 0 and a test checks it. TRL's default `loss_type` is `"dapo"` (averaged over all tokens in the batch) and its default `beta` is 0 ([grpo_config.py](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py), lines 707 and 827); step 2 uses the paper's per-completion average, TRL's `"grpo"`, and no KL term.
- TRL 1.20.0's DPOTrainer, for text that isn't in chat format, appends the end-of-sequence token to the chosen and rejected answers (dpo_trainer.py, lines 1193 to 1196). It takes the prompt length as the shortest common prefix of the tokenized prompt and the two tokenized prompt-plus-answer sequences (lines 1238 and 1239, `common_prefix_length` in [trl/data_utils.py](https://github.com/huggingface/trl/blob/v1.20.0/trl/data_utils.py)), because a tokenizer can merge the last prompt characters with the first answer characters. Its default loss is `-logsigmoid(beta × margin)` (lines 1518 and 1519). `solution/dpo.py` follows the same rules, and the tests check the token ids, loss and gradients against DPOTrainer for both plain and chat-format pairs, including one where the prompt is cut inside a merged token.
- transformers 5.27.1's `GenerationConfig` leaves `temperature`, `top_k` and `top_p` unset, but `generate()` fills unset values from `_get_default_generation_params()`, which has `top_k: 50` ([generation/configuration_utils.py at v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/configuration_utils.py), lines 606 to 623; [generation/utils.py](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/utils.py), lines 2136 to 2138). SmolLM2-360M-Instruct's `generation_config.json` sets none of them. So a plain sampled `generate()` call cuts each distribution to its 50 most likely tokens, and GRPO's probability ratio would compare against a distribution the samples didn't come from. Step 2 passes `top_k=0` and `top_p=1.0` and checks at run time that the sampling scores equal the logits divided by the temperature.
- All TRL and mlx-lm files linked above are identical on GitHub at the tag and in the installed wheels.

## Checked for lab 01 (2026-12-26)

- Triton has no macOS wheels. triton 3.9.0 on [PyPI](https://pypi.org/project/triton/3.9.0/#files) has only `manylinux_2_27` wheels, for x86_64 and aarch64, in cp311, cp312 (abi3), cp314t and cp315t. `uv lock` therefore resolves triton only for Linux, which is why `pyproject.toml` has `triton==3.9.0; sys_platform == 'linux'`.
- numba 0.68.1 still has the CUDA simulator, and `NUMBA_ENABLE_CUDASIM` is read in [numba/core/config.py](https://github.com/numba/numba/blob/0.68.1/numba/core/config.py#L435). `numba/cuda/__init__.py` switches to `numba/cuda/simulator` when it is set. It has to be set before `numba.cuda` is imported.
- The M1 Pro's memory bandwidth is Apple's own figure, "up to 200GB/s", from the [18 October 2021 newsroom page](https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/). My Mac has the 16-core GPU (`system_profiler`); the figure is the same for the 14-core part.
- `mx.fast.metal_kernel` in mlx 0.33.0: the signature, the template arguments and the list of names the body may use come from the installed docstring and [the custom kernels page](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html). Template values can be ints, so the row length and threadgroup size are compile-time constants. `mx.metal.device_info` is deprecated in 0.33.0; the lab uses `mx.device_info`.
- `mx.fast.rms_norm` rounds `x * rsqrt(mean + eps)` to the input dtype before it multiplies by the weight. The lab's kernel does the same, and its output is then identical to MLX's for every value in the 15 shapes tested (a scratch version that multiplied by the weight before rounding differed from MLX in some values; I didn't keep that run).
- `tl.dot(..., input_precision="ieee")` works in Triton 3.9.0's interpreter.

## Checked for lab 20 (2026-12-26)

- transformer-lens 3.9.0 (the version circuit-tracer 0.5.5 forces) still has `HookedTransformer.from_pretrained("gpt2")`, `run_with_cache`, `run_with_hooks` and the `hook_z`, `hook_resid_pre` and `hook_pattern` names; step 3 and its tests use only those. The `HookedTransformer` class still exists in 3.x next to the newer `TransformerBridge`.
- transformers 5.27.1 (checked with the test in `tests/test_steer.py` on a tiny Qwen3 built from the installed package; I did not compare against the source on GitHub) records `output_hidden_states` before a module's forward hook runs, so a steering hook on a decoder block does not show in the returned hidden states, though the next block does receive the shifted values. `tests/test_steer.py` checks the shift on the next block's input.
- scikit-learn 1.10.0's `LogisticRegression` warns that `C` is deprecated in favour of `alpha = 1 / C` and will be removed in 1.14 (FutureWarning). The lab still uses `C`, pinned to 1.10.0.
- On a 16 GB Mac, step 4's first full run (batches of 8, no cache flushing) pushed the machine into about 11 GB of swap, and the process was paged out almost entirely after ten minutes. Batches of 4 and `torch.mps.empty_cache()` after each batch fixed it; the whole step then took 2.7 minutes. I stopped the first attempt and kept no log of it.

## Checked for lab 17 (2026-12-26)

- CarRacing-v3 in gymnasium 1.4.0 ([car_racing.py](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/car_racing.py)): the discrete actions are 0 nothing, 1 steer left, 2 steer right, 3 gas (0.2), 4 brake (0.8), read from `step()`. The state image is 96 x 96, and `_render_indicators` draws a black bar `5 * H / 40` = 12 pixels high along the bottom, so the lab crops to the top 84 rows. The camera zooms in while `t < 1` second (`zoom = ... max(1 - self.t, 0) ... min(self.t, 1)`), 50 frames at `FPS = 50`, so the lab waits 50 frames after a reset. The reward is -0.1 a frame and 1000 / N per tile, and the episode ends at 1,000 steps, from the `max_episode_steps=1000` in the registration.
- MiniGrid 3.3.0: `RGBImgObsWrapper` renders the whole grid (not the agent's view) as an image of `grid size * tile_size` pixels, so tile size 8 gives 48 x 48 for the 6 x 6 maze and 40 x 40 for DoorKey-5x5 ([wrappers.py](https://github.com/Farama-Foundation/Minigrid/blob/v3.3.0/minigrid/wrappers.py)). The goal reward is `1 - 0.9 * (step_count / max_steps)` ([minigrid_env.py](https://github.com/Farama-Foundation/Minigrid/blob/v3.3.0/minigrid/minigrid_env.py), `_reward`), and Empty's default `max_steps` is `4 * size**2`, DoorKey's `10 * size**2` (their files under `minigrid/envs/`).
- litellm 1.115.0: its price table has `claude-haiku-5-5` at $1e-07 per input token and $5e-07 per output token, the same as [the model's page](https://platform.claude.com/docs/en/models/haiku-5-5/overview) ($0.10 and $0.50 per million tokens), and flags `supports_sampling_params: False`, so the lab sends no temperature. I did not call the API. I checked offline, with `AnthropicConfig().transform_request` on the installed package, that `reasoning_effort="low"` becomes `thinking: {type: adaptive}` and `output_config: {effort: low}` in the request body, which means thinking tokens are billed as output and `max_tokens` has to leave room for them (the lab uses 2,000).
- Box2D 2.3.10 installs from a prebuilt wheel on macOS arm64 and on manylinux x86_64 for Python 3.12 and 3.13, so `gymnasium[box2d]` needs no SWIG and no compiler here, which the brief's setup line could not promise.
- No error in the brief's setup line or links: `pip install torch "gymnasium[box2d]" minigrid matplotlib` resolves to the versions the brief lists (the lab pins them).

## Open questions and known gaps

- The Tier 0 steps of lab 04 (steps 1 to 5, with free labels) and lab 16 (steps 1 to 4) are written and have run; lab 04's LLM labelling ran on 29 December 2026 ($0.18).
- The Tier 0 steps of labs 02, 03, 05 and 07 (steps 1 to 3 in each) and labs 01 and 15 (steps 1 to 4) are written and have run (lab 01's step 2 in CI, on Linux). Every other lab step is `Status: not run yet`.
- Lab 07 step 1 has no path for a machine without a Mac. The brief suggests TRL's SFTTrainer with LoRA on a free Colab GPU; I haven't written it.
- Lab 02 steps 1 and 2 skip Llama-3.1-8B. I'm logged in to Hugging Face, but Meta hasn't yet granted my account access to the gated repo (still refused with a 403 on 26 December 2026, checked again after lab 01). Once it does, running both steps again fills in the missing row.
- Lab 18: torchcodec 0.17.0 loads FFmpeg's libraries from the system and finds none on my Mac, so it can't decode the video in LeRobot datasets. Decided when I wrote lab 18: lerobot falls back to PyAV, which bundles its own FFmpeg, so the setup needs nothing extra (see "Lab 18 trains for 2,000 steps" above). Importing both cv2 and av still prints a warning that their bundled FFmpeg libraries define the same classes; it is harmless in every run so far. torchcodec itself is still untested.
- Lab 03 steps 2 and 3 have no path for a machine without a Mac. The brief's alternative records routing with forward hooks in transformers; I haven't written it.
- Lab 03 steps 2 and 3 ran on OLMoE-1B-7B-0924, not the brief's Qwen3-30B-A3B, which doesn't fit in 16 GB. Its results say nothing about how Qwen3's 128 experts specialise.
- Lab 03 step 1 trains each balancing method once, with one seed. The gap in validation loss between the methods is small enough that another seed could reorder them; I haven't measured the spread.
- `scripts/run_all.sh` needs a network connection, because labs 02 and 03 download model configs and data.
- Lab 05 step 2: on my Mac the 8-process layout sometimes aborts in its first training step, with `gloo/transport/uv/pair.cc:262 Unexpected opcode`. torch 2.16 on macOS has only gloo's libuv transport. It happened on the first attempt of the final run, which `results/step2_communication.json` records under `failed_attempts`, and in an earlier run whose log I didn't keep; other runs of the same layout passed with identical losses. I haven't found the cause; my guess is a race between picotron's asynchronous gradient all-reduce and the other transfers in flight. Step 2 runs a layout once more if this error appears.
- Lab 05 step 3 accepts `--device cuda`, but I haven't run it on CUDA, and on Linux it needs a CUDA build of torch in place of the CPU-only one `uv sync` installs. I haven't timed the full-size run on a CPU either; on MPS it took 64 minutes.
- The course page is behind the subscription wall and has no public per-chapter URLs, so lab READMEs link to the course page and name the chapter.
- Lab 01 step 2 has not run on my Mac or on any GPU. It ran in interpreter mode on a CI runner, so it shows that the kernels are correct as Python, not that they compile or run fast.
- Lab 01 doesn't count each puzzle's global reads and writes per thread, which several GPU Puzzles limit; the notebook's own count needs its drawing library.
- Lab 01 step 4's middle sizes (about 8 to 32 MiB per array) varied a lot between the runs I did while writing it, and only the last run is kept. I haven't measured the spread properly.
- Lab 20 step 1 (Neuronpedia graphs) is a browser step and I haven't done it. Step 2 ran after the Gemma licence was accepted. Steps 3 to 5 ran on 26 December 2026.
- Lab 20 step 4's prompts are templated, so the task is easy: a bag-of-words baseline gets 98% and 88%. The probe's 100% says it can read these prompts, not that it would catch real injections. The judge is the same 1.7B model, not a hosted one; the hosted judge is written and not run because it costs money.

- Lab 17 steps 3 and 4 (the simulated SQL tool) are written and tested against a fake model, but not run: they call a paid API and I have asked for no yes on the cost yet. See gpu/BACKLOG.md. The agent in step 4 is a plain-text RUN/FINAL loop with a cheap model, not lab 09's agent, which does not exist yet.
- Lab 17 step 1 ran once, on one seed and one set of 100 training episodes. Its figure shows steering clearly changing the imagined road. Gas and brake look alike in the figure's last two rows; I have not measured whether the model learned speed. The car's speed matters over more than 8 steps and the action repeat of 4 frames hides small changes.
- Lab 17 step 2 on DoorKey: the imagination agent's curve falls back for two or three evaluations in a row in every seed (to between 0% and 41% success) after first reaching 90% or more, and then recovers. My guess is that the autoencoder keeps training on new frames while the policy keeps its old weights, so the latent drifts under the policy; in two seeds the round with the dip also has a higher autoencoder error than its neighbours. I have not tested it (for example by freezing the autoencoder after the first round). The README therefore reports first-to-reach-90% and the final value, not an average over the whole curve.
- Lab 17 step 2 compares a CNN on pixels (model-free) with an MLP on the world model's latent (imagination), both trained with the same PPO. So the networks differ as well as where the experience comes from. 3 seeds each, one task of each kind.
- Lab 17 step 2's `model_fit` numbers in the result file are the losses of the last mini-batch of each round, not averages, so they are noisy.
- Lab 17's run times were measured with a virtual machine from another application using about three CPU cores and 3.6 GB the whole time, so they are slower than an idle Mac would give.
- Lab 06 steps 1 to 4 are written and have run. Step 3 is one client sending one request at a time, so it says nothing about the server under load, and the cache-on and cache-off runs are three repeats on one machine. llama.cpp's `llama-server`, which the brief offers for machines without a Mac, was not tried.
- Lab 06's simulated numbers rest on assumed H100 efficiencies and a synthetic agent trace (see above); the chunked-prefill token-budget sweep uses one seed. The explanation I give for chunked prefill beating continuous batching on the agent trace with no prefix cache (decodes riding inside compute-bound prefill steps) is untested.
- Lab 04's twins are one seed, and the two corpora differ in source (FineWeb against raw WET text) as well as in filtering, so the loss gap bundles the pipeline, the classifier and the source. A twin on a random 20% of FineWeb would separate them; I haven't run it. HellaSwag is at chance for both twins.
- Lab 16's twins are one seed and untuned, and the diffusion twin is far behind the AR twin at this size (held-out bound 2.74 nats against 1.62, GPT-2 perplexity of samples about 117 against 26). I have not tried a longer run or a larger model, so I do not know how much of the gap closes with scale. The held-out loss on the first 256 validation windows (used for the curves) is lower than on the first 1,000 (used for the final numbers) for both twins, for a reason I did not pin down.
- Lab 16 step 3 has no blind judge; its scores come from GPT-2 and I read a few examples myself. Step 4's names are single made-up tokens, so it tests a cleaner form of the reversal curse than names that a tokenizer splits.
- Lab 04's classifier labels are FineWeb-Edu's free annotations; the LLM labelling (`./run.sh label`) ran on 29 December 2026 with claude-haiku-5-5 for $0.18; step 4 still uses the selection made with the annotations, and the 2,000-label comparison is in the lab README. Lab 04's timings were measured with other applications holding several GB of swap, and step 1's seconds leave out the first download of the FineWeb shard.

### Lab 13: corpus, size and the Qwen3 embedding run (2026-12-26)

The brief asks for a corpus of 2,000 to 5,000 pages. I used the PostgreSQL 18.7 documentation (https://ftp.postgresql.org/pub/source/v18.7/postgresql-18.7-docs.tar.gz, SHA-256 checked in `solution/corpus.py`; the server publishes no checksum file, so I computed the hash myself). One HTML file is one page, minus the two index pages and pages under 300 characters, which leaves 1,132 pages and 5,260 chunks. That is below the brief's range, which makes retrieval easier; the README says so.

I tried Qwen/Qwen3-Embedding-0.6B on the MPS device on a 16 GB Mac with other applications open. At batch size 16 and again at 4 the process was starved (by what I saw while it ran: swap 7.6 of 8 GB, 29 CPU seconds in 8.5 minutes; no log was saved) and I stopped it. The main run uses bge-small only; Qwen3 stays behind `--models` and is in `gpu/BACKLOG.md`. The same goes for Qwen3-Reranker-0.6B, which I did not try.

The brief says to prepend the title to each chunk. The title in these pages is short (for example "LOCK"), so I use the page's `<title>`, and the chunk text starts with it.

Tool behaviour checked: bm25s 0.3.17 defaults read from `BM25.__init__` in the installed package; bge-small's sentence-transformers config has empty prompts, so the query instruction is added by hand (model card: https://huggingface.co/BAAI/bge-small-en-v1.5).

### Lab 08 uses MLX and my own verifier and loops, not torch and reasoning-from-scratch (2026-12-27)

The brief builds on rasbt's `reasoning-from-scratch`, which is PyTorch only. I run Qwen3-0.6B (pinned revision) with mlx-lm 0.32.2 instead, because that is fast on an Apple silicon laptop, and I wrote the answer verifier and the five loops myself. The torch and reasoning-from-scratch pins were removed from `labs/08-thinking/pyproject.toml`.

Choices that affect the numbers:
- Self-consistency, best-of-N and pass@N for N = 4, 8 and 16 use prefixes of the same 16 samples per problem, to save time. The N values are therefore not independent runs.
- Best-of-N scores each sample by its mean token log-probability. The brief does not say which score to use.
- Samples are cut at 768 new tokens; truncated ones count as wrong unless an answer already appeared.
- Budget forcing runs in thinking mode at temperature 0.6, with the budget counted over thoughts, forced "Wait" tokens, the forced closing and the answer.
- Step 6 uses a made-up pile (5,500 order records, about 301,000 Qwen3 tokens) because the brief's long-context data was not specified; the paid comparison is not run.

### Lab 09: the SQL environment uses verifiers' v1 API, and two checks changed the task set (2026-12-28)

verifiers 0.5.2 ships a new `verifiers.v1` API (`Taskset`, `Task`, `TaskData`, `@reward`) and `vf-validate` works on it, so `labs/09-rl/solution/sql_env/` is a v1 taskset. To be found, a taskset has to be importable by its id, so the commands run with `PYTHONPATH=solution:.`. `vf-validate` defaults to a Prime sandbox runtime and asks for a Prime login; the lab passes `--runtime.type subprocess`, which runs the checks locally. The reward and every cheat check live in plain `solution/reward.py` and `solution/redteam.py` with no verifiers import, so the tests and the Harbor verifier use the same function.

Two things the checks found, both fixed in the code:
- My first task set let a "copy the reference's values as literals" cheat score 1.0 on 2 of the 60 held-out tasks, because their reference result was identical on all three databases. Tasks like that are now dropped when the tasks are made, and a test checks that none is left.
- The first reward used only `mode=ro`. SQLite's `ATTACH DATABASE` can create a new file even on a read-only connection, so the reward also sets an authorizer that allows only reading.

The multi-turn variant (a `run_sql` tool) is plain Python in `solution/session.py`, used by step 3, and is not a verifiers environment: running it through verifiers needs a model and a harness, which `vf-validate` does not use. My first multi-turn prompt did not say that the final reply must be the query, and the 1.7B model answered with the result of its test query instead; the prompt now says so.

The brief asks for two cheap API models in the calibration. Without a key and a yes on cost, step 3 ran only on Qwen3-1.7B (4-bit, MLX) locally.

### Lab 14 uses its own site and small versions of the three agents (2026-12-28)

The brief runs WebArena's self-hosted sites (a shop, a GitLab, a forum and a CMS). Their Docker images are tens of gigabytes together, which does not fit on my 16 GB laptop next to everything else. Lab 14 has its own site instead (`solution/site.py`, standard library only): a shop with a cart, coupons, orders and reviews, a forum, and an account page, all in one SQLite file, with 15 tasks and checkers that read the database. The results say nothing about WebArena.

The three agents are also my own small versions, not the tools the brief names. Playwright MCP's accessibility-tree text is what Playwright's own `aria_snapshot(mode="ai")` gives (I use that, in `solution/browser.py`). The pixel agent takes screenshots with Playwright and clicks coordinates, instead of a computer-use API on a Docker desktop. The hybrid agent caches the actions of runs that passed as a script of (role, name) steps instead of using Stagehand or browser-use. Because of that, the three share one loop and differ only in the interface. The `browser-use` pin stays in the `web` group but the code does not use it.

None of the three agents has run against a real model: I have no API key and no approved cost. Step 5 and 6 ran with a scripted agent that always obeys the injections it can read; that tests the harness and the defences' mechanics, and says nothing about how real models behave.

For the Harbor tasks, the oracle makes the same changes with HTTP form posts (urllib) instead of a browser, so the container does not need Chromium.

Step 9's small parser is MinerU 4.5.0. Its CLI is `mineru-kit parse FILE -o DIR` (the plain `mineru` command has different subcommands in 4.5). The 30 pages are drawn by `docs.py`, not collected from my own documents, so they are cleaner than real scans.
