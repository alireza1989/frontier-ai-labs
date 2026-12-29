# Setting up on another machine

This file is temporary. I will delete it from the repo once the work has moved. It has no secrets in it and must never get any.

## 1. Tools

Install and log in to: git, `gh` (`gh auth login`, HTTPS), `uv` (https://docs.astral.sh/uv/), Docker Desktop (needed for labs 09, 10, 11, 12, 14 and 21), and Claude Code. Python comes from uv, so you do not need to install it.

## 2. Clone

```bash
git clone https://github.com/alireza1989/frontier-ai-labs.git
cd frontier-ai-labs
git config user.name alireza1989
git config user.email <the email you use on GitHub>
```

## 3. Commit signing

Commits must be signed with an SSH key, and the key must be registered on GitHub as a signing key. Do not copy a private key from another machine. Make a new one:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_signing -C "signing key"
git config gpg.format ssh
git config user.signingkey ~/.ssh/id_ed25519_signing.pub
git config commit.gpgsign true
ssh-add ~/.ssh/id_ed25519_signing
```

Then add `~/.ssh/id_ed25519_signing.pub` at GitHub, Settings, SSH and GPG keys, as a **Signing key**. After the first commit run `git log --show-signature -1` and stop if it does not say the signature is good.

## 4. Files that are not in the repo

Three things are kept out of git on purpose, so a clone does not have them. Copy them from the old machine into the repo root by a route you control:

- `CLAUDE.md` (the rules Claude Code follows) and `PLAN.md` (the phases). Both are listed in `.git/info/exclude`, so they stay untracked.
- `spec/` (`spec/labs/NN-<id>.md`, `spec/capstone.md`). It is in `.gitignore`.

Never commit them. `git status` must show none of them. Without `CLAUDE.md` Claude Code does not know the rules, so do this before starting it.

## 5. Claude Code memory

The three notes live on the old machine in `~/.claude/projects/-Users-alireza-Desktop-frontier-ai-labs/memory/`. Either copy that folder to the matching folder for the new path (Claude Code names it after the repo's path), or just paste the three decisions into the first prompt below. They are already in the prompt.

## 6. Keys and credit

Keep every key in your shell environment, never in a file in the repo:

```bash
export OPENAI_API_KEY=...        # or the key of whichever provider you use
export ANTHROPIC_API_KEY=...
export HF_TOKEN=...              # gated models and the XSTest dataset
```

Request access to the XSTest dataset at https://huggingface.co/datasets/walledai/XSTest (lab 21). Result files record hardware and OS, so check one of them before the first commit to be sure the machine name in it is not something you want to keep private.

## 7. Check that it works

```bash
uvx ruff@0.17.8 check .
./scripts/run_all.sh        # every laptop step at small sizes; the MLX ones need Apple silicon
cd labs/12-evaluation && ./run.sh test
```

Steps that need Apple silicon (the MLX ones in labs 07, 08, 09 and 19) will not run on other hardware. Their old results stay valid, and a rerun would record the new machine.

## 8. First prompt for Claude Code

Start `claude` in the repo folder and paste:

```
Read CLAUDE.md, PLAN.md, NOTES.md and gpu/BACKLOG.md. I moved this work to a new machine, so first check that it is set up: run `git config --get user.signingkey`, `ssh-add -l`, `gh auth status`, `docker info`, `uv --version`, and that CLAUDE.md, PLAN.md and spec/ exist and are not tracked. Tell me what is missing.

Standing decisions from before: you pick versions, models and budget (record the reasons in NOTES.md and tell me); merge lab PRs by fast-forward after a fresh subagent review and green CI; every number in a README comes from a committed result; ask me before any step that costs money and state the cost first; no mention of my employer or work anywhere in the repo.

All laptop work is merged. What is left: (1) the paid API steps listed in gpu/BACKLOG.md under "Laptop steps that wait for a paid model or an API key"; (2) Phase 3, the GPU scripts and gpu/README.md, written lab by lab and run on a rented GPU; (3) the capstone stage commands in capstone/.
My API budget is $<amount> and my GPU budget is $<amount>. The keys are in my environment. Start with (1): list each paid step with its expected cost in dollars, wait for my yes, then run them lab by lab, one PR per lab as before. Use cheap models for development runs.
```
