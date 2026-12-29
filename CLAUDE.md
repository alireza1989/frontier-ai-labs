# frontier-ai-labs

Companion code for the free course "Frontier AI from zero" (https://alidarbehani.com/2026/12/24/frontier-ai-course/). One folder per lab, each with a starter, a full solution, a run script and the checks that tell a reader the lab worked.

Read PLAN.md for the phases. The lab briefs are in `spec/labs/NN-<id>.md` and the capstone brief in `spec/capstone.md`. They are the source of truth for what each lab asks. `spec/` is local input only and is gitignored (see "Course content" below).

## Rules

### Commits
- Commit as me with my normal git config. Never add "Co-Authored-By: Claude", "Generated with Claude Code" or any other Claude trailer or mention in commits, PRs, code comments or docs.
- Commits must be signed. My machine signs with an SSH key; never pass `--no-gpg-sign` or change signing settings. After the first commit, run `git log --show-signature -1` and stop if it is not signed.
- Push over HTTPS. One commit per logical change, with plain messages such as "lab 02: KV cache calculator and tests".
- Never commit secrets, API keys, `.env` files, model weights or datasets. Large outputs go in `.gitignore`; data is downloaded by scripts.

### Honesty about results
- Every number in a README must come from a run whose log is committed under that lab's `results/`. Each result file records the date, hardware, OS, Python version and package versions.
- Never write expected or typical numbers as if they were measured. A script that has not been run yet gets `Status: not run yet` at the top of its README section, with the hardware it needs.
- If a step can't be done here (needs a GPU, Docker or a paid API), write the code, mark it not run, and say exactly what is missing.
- When a tool's behaviour matters, check it against the tool's source or docs for the pinned version. Link the file you checked.
- If something in a spec is wrong or out of date (a renamed command, a dead link), fix it in the code, note it in `NOTES.md` at the repo root, and tell me. Don't silently follow a broken instruction.

### Spending
- Ask me before any step that costs money (API calls, GPU rental) and tell me the expected cost first. Default cap per lab run: $5 of API calls unless I approve more.
- Use cheap models for development runs. Record the model id and the actual cost in `results/`.

### Code style
- Python 3.11+. Each lab is its own `uv` project (`labs/NN-<id>/pyproject.toml` with pinned versions), because labs need conflicting packages (vLLM, SGLang, MLX).
- Shared helpers live in `common/` as a small installable package (`flab`): timing with warm-up and device sync, a results writer that captures environment info, a seed helper and one plotting style.
- Starters are the solution with the core logic replaced by `TODO` and a clear docstring. They must import and run up to the first TODO.
- Each lab has `run.sh` with subcommands per step, for example `./run.sh step3`. `scripts/run_all.sh` runs every step that works on a laptop CPU, at small sizes.
- Tests in `labs/NN-<id>/tests/` turn the spec's "Check:" lines into asserts wherever they can be automated, for example the KV cache bytes for Qwen3-8B, DPO loss against TRL, or zero GRPO advantage for groups with equal rewards.
- Keep code small and readable. Readers learn from it; prefer clarity over cleverness.

### Writing (READMEs and docs)
- First person, plain words, full sentences. No em dashes. No hashtags, no marketing tone.
- Write for someone who has not used the tool before: say what each command does and what its output means.
- Say what is not done or not tested. Don't oversell.
- No mention of my employer, my work projects or work data anywhere.

## Course content
The course chapters and lab briefs stay behind the free subscription on my site. So:
- Don't copy the briefs into the repo. Each lab README has a short summary in your own words (two or three sentences), the hardware it needs, setup, how to run each step, the checks, and what the results show. It links to the course for the full brief and the chapter that teaches it.
- Step titles and the checks can appear in READMEs. Long passages from the briefs cannot.
- Never commit `spec/` or any course HTML.
