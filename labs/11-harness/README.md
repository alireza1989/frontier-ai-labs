# Lab 11 · Tune a harness, then prove the gains are real

Course chapter 23, "Context engineering: what the model sees", in [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/). Lab id in the course: `harness`.

This lab measures the noise floor of an agent benchmark first, then applies context and tool changes to the agent from lab 10 one at a time and keeps only those that beat the noise. An agent then searches for a better harness, and a sealed split of tasks decides which gains were real.

The full brief, with the reasoning behind each step, is in the course. The course is free; it needs a subscription on my site.

## Status

Tier 0 and Tier 1 steps 1 to 8 are written. Step 1 has run. Steps 5 and 6 have run their offline parts (no model call). Steps 2, 3, 4, 7 and 8 need a paid model, and no API key is set on this machine, so they are not run and this lab has no pass rates. Steps 9 to 11 need a GPU, are not written, and wait in [gpu/BACKLOG.md](../../gpu/BACKLOG.md).

The lab depends on lab 10 (the loop is copied here and extended in `solution/loop.py`, `context.py` and `tools.py`) and on lab 12 (its stats code, and its 20 private tasks, of which step 1 copies 10 into `tasks/`).

## Hardware

| Tier | What it needs | Course estimate |
|---|---|---|
| Tier 0 | A laptop with Docker and $30 to $80 of API credit. | $30–80 in API calls, about 14 hours |
| Tier 1 | $50 to $150 more of API credit for the automated search. | $50–150 in API calls |
| Tier 2 | One GPU. | one GPU |

Tiers 0 and 1 run on a laptop and need only API credit (Docker for the tasks). Tier 2 needs a GPU. The estimates are the course's, not measurements of mine.

## Setup

`uv sync` and steps 1, 5 and 6 worked on my M1 Pro. I have not tried Linux.

```bash
cd labs/11-harness
uv sync      # makes .venv/ with the exact versions in pyproject.toml and uv.lock
./run.sh     # lists the steps, the tier of each, and the hardware it needs
```

`uv sync` uses Python 3.12 (from `.python-version`) and downloads it if needed. Install uv first if you don't have it: https://docs.astral.sh/uv/getting-started/installation/

Tier 0 packages, pinned in `pyproject.toml`: harbor 0.31.0, openai 3.76.1, litellm 1.115.0. Each lab also installs `flab`, the shared helpers in `common/`.

Tier 1 and Tier 2 run on rented hardware in their own environment, because their packages pin different builds of torch. The course pins Tier 2: the Context Language Models code (facebookresearch on GitHub). Their setup scripts are not written yet.

Steps that call a model API read the key from the provider's environment variable, such as `OPENAI_API_KEY`. Never put a key in a file in this repo. Each result file will record the model id and what the run cost.

Docker must be installed and running for the steps that use it.

## Steps

Each step runs with `./run.sh <step>`. A step that is not written yet prints a message saying so and exits with code 3. The checks are the course's own. Where a check can be automated, it will become a test in `tests/`.

### Tier 0 · Laptop

#### Step 1 · Split the tasks before touching anything

Status: run (free). Needs: Docker is not needed. Run: `./run.sh step1`

It downloads Terminal-Bench 2 (89 tasks), draws 60 with seed 0 from the tasks with 1 CPU and 2,048 MB (so one memory override fits them all), and writes `splits.json`: 30 dev and 30 sealed names, with no overlap (`results/step1_splits.json`). It copies 10 of lab 12's private tasks into `tasks/` (4 SQL, 3 log, 3 CSV). The sealed names are fixed now and nothing runs on them until step 8. They sit in `splits.json` next to the dev names, so a coding agent in step 7 could read them. I tell the proposer not to and cannot enforce it; for a strict split, run the proposer in a copy of the lab without that file. Do not regenerate `splits.json` after a run. The 10 private tasks are copied but no step runs them yet; they are for you to add as a third check.

Check: Write the 30 sealed task names to a file now and don't run them until you open the sealed split.

#### Step 2 · Measure the noise floor

Status: not run yet. Needs: Docker and an API key; 6 runs of 30 tasks. Run: `./run.sh step2 --yes`

The unmodified agent (variant `naive`) three times at the tasks' own memory limit and three times at half of it (`--override-memory-mb 1024`). The spread of each set of three is the noise band, written to `results/step2_noise.json` before any change is tried. The brief's noise band is the 95% interval of the mean, which is narrower than the spread of one run, so step 4 uses the larger of the interval's half-width and the spread.

Check: The noise band is the spread across the three runs at each setting. Write it down as a number in points before you change anything.

#### Step 3 · Instrument everything

Status: not run yet. Needs: step 2's job folders. Run: `./run.sh step3`

The harness records input tokens, cache-read tokens, cost, tool calls, tool errors and steps for every task (`solution/metrics.py`). Cache hit rate is cache-read tokens divided by all input tokens. Cost per solved task is the money spent on all tasks divided by the tasks solved, not attempted.

Check: Cache hit rate = cache-read tokens ÷ all input tokens, from the usage fields on every response.

#### Step 4 · Apply context changes one at a time

Status: not run yet. Needs: Docker, an API key, and step 2. Run: `./run.sh step4 --yes`

The ladder in `harbor_agent.LADDER` adds one change per rung to the previous one: a stable prompt prefix (the `naive` start puts the step number and time in the system prompt, which breaks the cache), long outputs written to a file, a to-do list recited at the end of the request, compaction at phase boundaries, and a read-only `explore` sub-agent. The rungs stack: each starts from the one below, whether or not that change counted. `counts` in the result only reports which rungs beat the noise band; to keep only those, build the settings by hand from them. Each rung is a single run compared with a band from three, which understates single-run noise, so treat a gain just over the band with care. Set `FLAB_PRICE_IN` and `FLAB_PRICE_OUT` (dollars per million tokens), or the cost is recorded as zero; the steps refuse to start without them.

Check: A change only counts if its gain is larger than your noise band on the dev split.

#### Step 5 · Apply tool changes

Status: offline part run; model part not run yet. Run: `./run.sh step5` (and `--yes` to have a model rewrite the tool descriptions)

Results, from `results/step5_tools.json`: this harness's tool definitions are 608 characters. For 40 made-up tools, loading every definition costs 8,180 characters and a one-line-per-tool index costs 899. The 40 tools are stand-ins I generated, not a real MCP server. I did not write the comparison against GitHub's MCP server: it needs a GitHub token and the server running. Fix-it hints (the last rung, `f_fixit_hints`) are in `solution/tools.py` and are not run.

Check: Compare tokens spent on tool definitions per task, not just pass rate. Loading every definition up front costs tokens on every call.

#### Step 6 · Package one skill

Status: offline part run; model check not run yet. Run: `./run.sh step6` (and `--yes` for the two-request check, in Docker)

The skill is `skills/run-evals/SKILL.md`. Only its name and description go into the prompt (199 characters, from `results/step6_skill.json`); the body (552 characters) loads through a `load_skill` tool when the model asks for it. The check is that an unrelated request does not load it and a matching one does; that needs a model and has not run.

Check: Ask for something unrelated and confirm the skill does not load, then ask for the procedure and confirm it does.

### Tier 1 · Automated search

#### Step 7 · Run a small Meta-Harness

Status: not run yet, and not meant to run unattended. Needs: Docker, an API key, and a coding agent such as Claude Code or Codex. Run: `./run.sh step7`

It sets up `search/v00` from the best rung and prints the request for the proposer. You run the coding agent on the `search/` folder, then score each new version with `./run.sh step7 --score vNN`. The search folder is ignored by git.

Check: Keep every version's code, traces and scores in the folder, including the failures; the search learns from them.

#### Step 8 · Open the sealed split

Status: not run yet. Needs: Docker and an API key. Run: `./run.sh step8 --yes --tuned <rung> --searched <version>`

This is the one time the sealed tasks run. It compares each harness's dev pass rate with its sealed pass rate and says whether the drop is larger than the noise band.

Check: A dev-to-test drop larger than your noise band means the search overfit the dev split.

#### Step 9 · Swap the model

Status: not run yet. Needs: the vLLM server from lab 10 (one H100). Run: `./run.sh step9`

### Tier 2 · Stretch

#### Step 10 · Let the model manage context

Status: not run yet. Needs: one GPU. Run: `./run.sh step10`

#### Step 11 · Distill the harness

Status: not run yet. Needs: one GPU. Run: `./run.sh step11`

## Lab checks

The course's success criteria for the whole lab. None is met yet: they all need the paid runs.

- [ ] A measured noise band, and an ablation table that reports only changes that beat it, on both dev and sealed splits.
- [ ] Before-and-after numbers for cache hit rate and cost per solved task.
- [ ] A dev-to-test gap for the searched harness, with a sentence on whether it overfit.
- [ ] A list of harness code you deleted after the model swap, and why.

## Tests

`./run.sh test` runs the 40 tests in `tests/` that are marked `cpu`, the same ones CI runs. They use scripted models and cover the metrics, the splits, each rung of the ladder, offloading, the to-do recitation, phase compaction, the read-only explore sub-agent, hints, skills and the search folder.

## Results

`results/step1_splits.json`, `step5_tools.json` and `step6_skill.json`. They hold no agent scores. Each records the date, hardware, OS, Python version and package versions.

## Links

- Course: [Frontier AI from zero](https://alidarbehani.com/2026/12/24/frontier-ai-course/), chapter 23
- vLLM: https://github.com/vllm-project/vllm
- Harbor: https://github.com/laude-institute/harbor
- Terminal-Bench 2.0: https://github.com/laude-institute/terminal-bench
- GitHub MCP server: https://github.com/github/github-mcp-server
- Claude Code: https://code.claude.com/docs/en/overview
- Codex: https://github.com/openai/codex
