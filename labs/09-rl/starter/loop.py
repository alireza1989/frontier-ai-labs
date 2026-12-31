# Same as solution/loop.py: nothing to write in this file.
"""The RL loop of Tier 1: a sampler thread and a trainer, with an off-policy lag between them.

    python -m solution.loop --calibrate [--smoke]     step 6's calibration of the base model
    python -m solution.loop --run main [--smoke]      one run from tier1.toml (resumes if stopped)

One step of the loop has four parts, each timed (step 7):

1. sync: the trainer saves its LoRA adapter and the sampler (vLLM) loads it;
2. generate: the sampler plays the step's episodes (16 prompts x 8 samples), tool calls included;
3. grade: each final reply is scored with reward.reward on the three databases;
4. train: one optimizer step of GRPO on those episodes (loss and mismatch in grpo.py).

The sampler runs in a thread of its own and hands finished batches to the trainer through a
queue. Batch s may be sampled with any adapter from step s - lag on, so with lag 0 the sampler
waits for every update (synchronous) and with lag 1 or 2 it samples the next batches while the
trainer is still training (step 8). With the split layout (two GPUs) the two really run at the
same time; with the colocate layout (one GPU) a lock makes them take turns, so a lag changes
only how stale the samples are, not the speed.

Spot machines are taken back without warning, so a run saves a checkpoint (adapter, optimizer,
clocks) every `save_every` steps and a rerun resumes from the last one. The logs of the steps
after it are dropped and those steps are redone; their time is not counted twice.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import random
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import calibrate as cal
from . import grpo, rlconfig, sigmoid
from . import rollout as R
from . import tasks as T

LAB = Path(__file__).resolve().parents[1]
# A run ends early after this many skipped updates in a row (nan or inf). In float16 the loss
# scaler skips a few on purpose while it finds its scale, so this is well above that.
MAX_SKIPPED = 20
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_config(rank: int, alpha: int):
    from peft import LoraConfig

    return LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"
    )


# --- models and devices -----------------------------------------------------------------------


def model_ref(cfg: dict, root: Path) -> tuple[str, str | None]:
    """(path or Hub id, revision) of the base model: the tiny random one for smoke runs."""
    if cfg["smoke"]:
        from . import tiny

        return str(tiny.make(root / "tiny")), None
    return cfg["model"]["name"], cfg["model"]["revision"]


def use_vllm(cfg: dict) -> bool:
    """Full runs always use CUDA and vLLM. Smoke runs do when the machine has both (the Tier 1
    environment on the GPU machine, `./run.sh tier1-smoke`), and otherwise run on the CPU with
    transformers' `generate` in place of vLLM."""
    import importlib.util

    import torch

    have = torch.cuda.is_available() and importlib.util.find_spec("vllm") is not None
    if not cfg["smoke"] and not have:
        raise RuntimeError("full runs need an NVIDIA GPU and vLLM (the tier1 environment)")
    return have


def trainer_device(run: dict, smoke: bool) -> str:
    """cuda:1 for the split layout (vLLM has cuda:0), cuda:0 to colocate, cpu without a GPU."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    if run["layout"] == "colocate":
        return "cuda:0"
    if torch.cuda.device_count() < 2:
        raise RuntimeError(
            "the split layout needs two GPUs; on one GPU set layout = 'colocate' in tier1.toml"
        )
    return "cuda:1"


def run_settings(cfg: dict, name: str) -> dict:
    """A run's settings. Smoke runs on a machine with two GPUs use the split layout, so
    `./run.sh tier1-smoke` tests it before the real run does."""
    import torch

    run = dict(cfg["runs"][name])
    if cfg["smoke"] and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        run["layout"] = "split"
    return run


def make_sampler(run: dict, ref: tuple[str, str | None], vllm: bool, device: str):
    from .backends import HFSampler, VLLMSampler

    if vllm:
        # Start vLLM's engine with spawn: this process may already have touched CUDA.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        share = run["vllm_gpu_memory" if run["layout"] == "split" else "vllm_gpu_memory_colocate"]
        return VLLMSampler(
            ref[0], ref[1], run["dtype"], share, run["max_model_len"], run["lora_rank"], run["seed"]
        )
    return HFSampler(ref[0], run["dtype"], run["lora_rank"], run["lora_alpha"], device)


def load_tokenizer(ref: tuple[str, str | None]):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ref[0], revision=ref[1])


# --- the trainer ------------------------------------------------------------------------------


class Learner:
    """The model being trained: the base model's weights frozen in `dtype`, LoRA adapters in
    float32 (peft's default) trained with AdamW at a constant learning rate. In float16 a loss
    scaler keeps small gradients from rounding to zero."""

    def __init__(self, ref: tuple[str, str | None], run: dict, device: str):
        import torch
        from peft import get_peft_model
        from transformers import AutoModelForCausalLM

        self.run, self.device = run, torch.device(device)
        dtype = getattr(torch, run["dtype"])
        base = AutoModelForCausalLM.from_pretrained(ref[0], revision=ref[1], dtype=dtype)
        base.config.use_cache = False
        if run["gradient_checkpointing"]:
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.model = get_peft_model(
            base.to(self.device), lora_config(run["lora_rank"], run["lora_alpha"])
        )
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=run["lr"], weight_decay=0.0)
        fp16_gpu = dtype == torch.float16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if fp16_gpu else None
        self.pad = base.config.pad_token_id or 0

    def batch_tensors(self, episodes: list[R.Episode], advantages: list[float], idx: list[int]):
        """Right-padded [batch, length] tensors for the episodes in `idx`."""
        import torch

        width = max(len(episodes[i].tokens) for i in idx)
        shape = (len(idx), width)
        ids = torch.full(shape, self.pad, dtype=torch.long)
        att = torch.zeros(shape, dtype=torch.long)
        gen = torch.zeros(shape, dtype=torch.bool)
        lq = torch.zeros(shape, dtype=torch.float32)
        adv = torch.zeros(shape, dtype=torch.float32)
        for row, i in enumerate(idx):
            ep, n = episodes[i], len(episodes[i].tokens)
            ids[row, :n] = torch.tensor(ep.tokens)
            att[row, :n] = 1
            gen[row, :n] = torch.tensor(ep.mask, dtype=torch.bool)
            lq[row, :n] = torch.tensor(ep.sampler_logprobs)
            adv[row, :n] = advantages[i]
        return [t.to(self.device) for t in (ids, att, gen, lq, adv)]

    def train_step(self, episodes: list[R.Episode], advantages: list[float]) -> dict:
        """One optimizer step on the batch. Returns the loss, the gradient norm and the mismatch
        between the trainer's and the sampler's log-probabilities (measured before the update,
        on the weights the sampler used when the lag is 0)."""
        import torch

        run = self.run
        self.model.train()
        n_tokens = sum(ep.completion_tokens() for ep in episodes)
        sums = {"kl_k3": 0.0, "kl_k1": 0.0, "over_cap": 0.0, "max_abs": 0.0, "loss": 0.0}
        for idx in grpo.pack([len(ep.tokens) for ep in episodes], run["micro_batch_tokens"]):
            ids, att, gen, lq, adv = self.batch_tensors(episodes, advantages, idx)
            logp = grpo.token_logprobs(self.model, ids, att, gen)
            where = gen[:, 1:]
            lq_flat, adv_flat = lq[:, 1:][where], adv[:, 1:][where]
            loss = grpo.policy_loss(logp, lq_flat, adv_flat, run["tis"], run["tis_cap"], n_tokens)
            (self.scaler.scale(loss) if self.scaler else loss).backward()
            m = grpo.mismatch_sums(logp, lq_flat, run["tis_cap"])
            for k in ("kl_k3", "kl_k1", "over_cap"):
                sums[k] += m[k]
            sums["max_abs"] = max(sums["max_abs"], m["max_abs"])
            sums["loss"] += float(loss.detach())
        if self.scaler:
            self.scaler.unscale_(self.opt)
        norm = float(torch.nn.utils.clip_grad_norm_(self.params, run["max_grad_norm"]))
        finite = math.isfinite(norm) and math.isfinite(sums["loss"])
        if self.scaler:
            self.scaler.step(self.opt)  # skips the step if a gradient is inf or nan
            self.scaler.update()
        elif finite:
            self.opt.step()  # a step with nan or inf in it would ruin the adapter: skip it
        self.opt.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        n = max(n_tokens, 1)
        return {
            "loss": sums["loss"],
            "grad_norm": norm,
            "mismatch_kl": sums["kl_k3"] / n,
            "mismatch_kl_k1": sums["kl_k1"] / n,
            "mismatch_max_abs_logp": sums["max_abs"],
            "tis_over_cap_share": sums["over_cap"] / n,
            "completion_tokens": n_tokens,
            "update_skipped": not finite,
        }

    def save_adapter(self, out: Path) -> Path:
        """Save the adapter (adapter_config.json and adapter_model.safetensors), atomically."""
        out = Path(out)
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        self.model.save_pretrained(tmp)
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
        return out

    def save_checkpoint(self, out: Path, state: dict) -> None:
        import torch

        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        self.save_adapter(tmp / "adapter")
        extra = {
            "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
        }
        torch.save(extra, tmp / "trainer.pt")
        (tmp / "state.json").write_text(json.dumps(state, indent=2))
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)

    def load_checkpoint(self, folder: Path) -> dict:
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(folder / "adapter" / "adapter_model.safetensors")
        set_peft_model_state_dict(self.model, weights)
        extra = torch.load(folder / "trainer.pt", weights_only=False)
        self.opt.load_state_dict(extra["opt"])
        if self.scaler and extra["scaler"]:
            self.scaler.load_state_dict(extra["scaler"])
        torch.set_rng_state(extra["torch_rng"])
        random.setstate(extra["python_rng"])
        return json.loads((folder / "state.json").read_text())


# --- logs and checkpoints ---------------------------------------------------------------------


class JsonLog:
    """A JSON-lines file with one row per step. `keep_before(step)` drops the rows of the steps
    a resumed run will redo."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line]

    def keep_before(self, step: int) -> None:
        rows = [r for r in self.rows() if r["step"] < step]
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def append(self, rows: list[dict]) -> None:
        with open(self.path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))


def checkpoints(folder: Path) -> list[Path]:
    """Finished checkpoints, oldest first (a folder still being written ends in .tmp)."""
    return sorted(p.parent for p in folder.glob("step-*/state.json") if p.parent.suffix == "")


def last_checkpoint(folder: Path) -> Path | None:
    done = checkpoints(folder)
    return done[-1] if done else None


def sync_folder(root: Path, name: str) -> Path:
    """Where adapters go for the sampler to load: memory (/dev/shm) on Linux, else the disk."""
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        key = rlconfig.digest(str(root.resolve()))
        return shm / f"flab-09-rl-{key}" / name
    return rlconfig.run_dir(root, name) / "sync"


def finished(root: Path, name: str) -> dict | None:
    path = rlconfig.run_dir(root, name) / "final" / "flab_run.json"
    return json.loads(path.read_text()) if path.exists() else None


# --- tasks ------------------------------------------------------------------------------------


def read_tasks(split: str) -> list[dict]:
    return T.read_jsonl(LAB / "tasks" / f"{split}.jsonl")


def databases(root: Path) -> list[Path]:
    dbs = T.build_dbs(root / "dbs")
    R.check_dbs(dbs)
    return dbs


def training_pool(root: Path) -> list[dict]:
    """The training tasks step 6's calibration kept (pass rate inside the band)."""
    path = root / "calibration.json"
    if not path.exists():
        raise RuntimeError(f"{path} is missing: run step 6 (its calibration comes first)")
    keep = set(json.loads(path.read_text())["selected"])
    return [t for t in read_tasks("train") if t["id"] in keep]


def step_jobs(pool: list[dict], step: int, run: dict) -> list[tuple[dict, int]]:
    """The (task, group) pairs of one step: `prompts_per_step` tasks drawn without replacement,
    each repeated `samples_per_prompt` times in a row. The draw depends only on the seed and the
    step, so a resumed run gets the same prompts."""
    rng = random.Random(f"{run['seed']}-{step}")
    picks = rng.sample(pool, run["prompts_per_step"])
    return [(t, g) for g, t in enumerate(picks) for _ in range(run["samples_per_prompt"])]


# --- calibration (step 6) ---------------------------------------------------------------------


def run_calibration(cfg: dict, root: Path) -> dict:
    """Sample every training task with the base model, with the training sampling settings
    (one reply, temperature 1, `max_tokens`), and keep the tasks whose pass rate (share of
    samples with reward at least 0.9) is in the band. Reuses a saved calibration with the same
    settings."""
    c, run = cfg["calibrate"], run_settings(cfg, "main")
    settings = {
        "calibrate": c,
        "model": cfg["model"],
        "max_tokens": run["max_tokens"],
        "temperature": run["temperature"],
        "dtype": run["dtype"],
        "smoke": cfg["smoke"],
    }
    path = root / "calibration.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings_digest"] == rlconfig.digest(settings):
            return {**saved, "skipped": True}
    tasks = read_tasks("train")
    if c["max_tasks"]:
        tasks = tasks[: c["max_tasks"]]
    ref = model_ref(cfg, root)
    vllm = use_vllm(cfg)
    dbs = databases(root)
    sampler = make_sampler(run, ref, vllm, trainer_device(run, cfg["smoke"]))
    sampler.set_adapter(None, 0)
    tok = load_tokenizer(ref)
    jobs = [(t, g) for g, t in enumerate(tasks) for _ in range(c["samples"])]
    t0 = time.time()
    eps = R.rollout(sampler, tok, jobs, dbs, 1, run["max_tokens"], run["max_model_len"])
    R.score(eps, {t["id"]: t for t in tasks}, dbs)
    rows = [{"id": e.task_id, "reward": e.reward} for e in eps]
    rates = cal.pass_rates(rows)
    selected = cal.keep(rates, c["low"], c["high"])
    result = {
        "settings": settings,
        "settings_digest": rlconfig.digest(settings),
        "tasks": len(tasks),
        "samples_per_task": c["samples"],
        "mean_pass_rate": sum(rates.values()) / len(rates),
        "by_level": cal.by_level(rates, tasks),
        "selected": selected,
        "pass_rates": rates,
        "seconds": time.time() - t0,
        "completion_tokens": sum(e.completion_tokens() for e in eps),
    }
    if len(selected) < c["min_tasks"]:
        raise RuntimeError(
            f"only {len(selected)} tasks are in the {c['low']}-{c['high']} band "
            f"(min_tasks = {c['min_tasks']}); see {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


# --- one run ----------------------------------------------------------------------------------


@dataclass
class Batch:
    step: int
    version: int  # the adapter version (optimizer steps taken) that sampled it
    episodes: list
    sync_load: float
    generate: float
    grade: float


class Published:
    """The newest adapter the trainer has saved, which the sampler thread waits on."""

    def __init__(self, version: int, path: Path):
        self.version, self.path = version, path
        self.cond = threading.Condition()

    def publish(self, version: int, path: Path) -> None:
        with self.cond:
            self.version, self.path = version, path
            self.cond.notify_all()

    def wait_for(self, version: int, stop: threading.Event) -> tuple[int, Path]:
        with self.cond:
            while self.version < version and not stop.is_set():
                self.cond.wait(timeout=1.0)
            return self.version, self.path


def _put(q: queue.Queue, item, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            q.put(item, timeout=1.0)
            return
        except queue.Full:
            continue


def sampler_thread(
    sampler, tok, pool, tasks_by_id, dbs, run, start, steps, published, lock, q, stop
):
    """Sample batch s for s = start .. steps-1 with the newest adapter at least as new as
    s - lag, grade it, and put it on the queue. Any error goes on the queue too."""
    loaded = None
    try:
        for s in range(start, steps):
            version, path = published.wait_for(s - run["lag"], stop)
            if stop.is_set():
                return
            with lock:
                t0 = time.perf_counter()
                if version != loaded:
                    sampler.set_adapter(path, version)
                    loaded = version
                t1 = time.perf_counter()
                eps = R.rollout(
                    sampler,
                    tok,
                    step_jobs(pool, s, run),
                    dbs,
                    run["max_turns"],
                    run["max_tokens"],
                    run["max_model_len"],
                    run["temperature"],
                )
                t2 = time.perf_counter()
            R.score(eps, tasks_by_id, dbs)
            t3 = time.perf_counter()
            _put(q, Batch(s, version, eps, t1 - t0, t2 - t1, t3 - t2), stop)
    except BaseException as err:  # noqa: BLE001 - handed to the trainer, which raises it
        _put(q, err, stop)


def step_row(s: int, batch: Batch, stats: dict, t: dict, run: dict) -> dict:
    """The log row of one step: rewards, the four timed parts, the mismatch, the lag."""
    eps = batch.episodes
    rewards = [e.reward for e in eps]
    adv = grpo.group_advantages(rewards, run["samples_per_prompt"])
    groups = len(eps) // run["samples_per_prompt"]
    flat = sum(
        all(
            a == 0 for a in adv[g * run["samples_per_prompt"] : (g + 1) * run["samples_per_prompt"]]
        )
        for g in range(groups)
    )
    parts = {
        "sync": batch.sync_load + t["save"],
        "generate": batch.generate,
        "grade": batch.grade,
        "train": t["train"],
    }
    return {
        "step": s,
        "version": batch.version,
        "lag": s - batch.version,
        "reward_mean": sum(rewards) / len(rewards),
        "pass_rate": sum(r >= 0.9 for r in rewards) / len(rewards),
        "groups_with_zero_advantage": flat / groups,
        "mean_turns": sum(e.turns for e in eps) / len(eps),
        "tool_calls": sum(e.tool_calls for e in eps),
        "tool_seconds": sum(e.tool_seconds for e in eps),
        "no_answer": sum(e.finish != "answer" for e in eps) / len(eps),
        "seconds": parts,
        "sync_load_seconds": batch.sync_load,
        "sync_save_seconds": t["save"],
        "checkpoint_seconds": t["checkpoint"],  # the checkpoint after the previous step
        "step_seconds": t["step"],
        "elapsed_seconds": t["elapsed"],
        **stats,
    }


def sample_rows(s: int, batch: Batch, tok) -> list[dict]:
    return [
        {
            "step": s,
            "version": batch.version,
            "task_id": e.task_id,
            "group": e.group,
            "reward": e.reward,
            "finish": e.finish,
            "turns": e.turns,
            "reply": e.reply,
            "transcript": tok.decode(e.tokens[e.prompt_len :], skip_special_tokens=False),
        }
        for e in batch.episodes
    ]


def run_training(
    name: str, cfg: dict, root: Path, out: Path | None = None, stop_after: int | None = None
) -> dict:
    """Run `name` from tier1.toml to the end, resuming from its last checkpoint, and return its
    record. A finished run is not run again ("skipped": True). With `stop_after`, the run stops
    after that many steps with a checkpoint saved, as if the machine had been taken back.

    When the run is [sigmoid].run, the loop writes step 10's prediction to `out` as soon as the
    run passes [sigmoid].fit_share of its steps."""
    from flab import seed_everything

    done = finished(root, name)
    if done is not None:
        return {**done, "skipped": True}
    run = run_settings(cfg, name)
    folder = rlconfig.run_dir(root, name)
    ckpts = folder / "checkpoints"
    ref = model_ref(cfg, root)
    vllm = use_vllm(cfg)
    device = trainer_device(run, cfg["smoke"])
    seed_everything(run["seed"])
    dbs = databases(root)
    pool = training_pool(root)
    if len(pool) < run["prompts_per_step"]:
        raise RuntimeError(f"{len(pool)} training tasks, fewer than prompts_per_step")
    tasks_by_id = {t["id"]: t for t in read_tasks("train")}
    tok = load_tokenizer(ref)
    R.check_tool_delta(tok)
    sampler = make_sampler(run, ref, vllm, device)  # vLLM first, before the trainer takes memory
    learner = Learner(ref, run, device)

    checkpoint = last_checkpoint(ckpts)
    state = learner.load_checkpoint(checkpoint) if checkpoint else {"step": 0, "elapsed": 0.0}
    start, elapsed = state["step"], state["elapsed"]
    metrics, samples = JsonLog(folder / "metrics.jsonl"), JsonLog(folder / "samples.jsonl")
    metrics.keep_before(start)
    samples.keep_before(start)
    sync = sync_folder(root, name)
    shutil.rmtree(sync, ignore_errors=True)
    sync.mkdir(parents=True)
    published = Published(start, learner.save_adapter(sync / f"v{start:05d}"))

    lock = (
        threading.Lock()
        if run["layout"] == "colocate" or device == "cpu"
        else contextlib.nullcontext()
    )
    q: queue.Queue = queue.Queue(maxsize=run["lag"] + 1)
    stop = threading.Event()
    worker = threading.Thread(
        target=sampler_thread,
        args=(
            sampler,
            tok,
            pool,
            tasks_by_id,
            dbs,
            run,
            start,
            run["steps"],
            published,
            lock,
            q,
            stop,
        ),
        daemon=True,
    )
    fit_at = sigmoid.fit_steps(run["steps"], cfg["sigmoid"]["fit_share"])
    started = datetime.now(UTC).isoformat(timespec="seconds")
    worker.start()
    t_last, ckpt_seconds, bad, ended_early = time.perf_counter(), 0.0, 0, None
    try:
        for s in range(start, run["steps"]):
            item = q.get()
            if isinstance(item, BaseException):
                raise item
            batch: Batch = item
            if batch.step != s:
                raise RuntimeError(f"expected the batch of step {s}, got {batch.step}")
            advantages = grpo.group_advantages(
                [e.reward for e in batch.episodes], run["samples_per_prompt"]
            )
            with lock:
                t0 = time.perf_counter()
                stats = learner.train_step(batch.episodes, advantages)
                t1 = time.perf_counter()
                path = learner.save_adapter(sync / f"v{s + 1:05d}")
                t2 = time.perf_counter()
            t_end = time.perf_counter()
            step_seconds = t_end - t_last
            elapsed += step_seconds
            t = {"train": t1 - t0, "save": t2 - t1, "checkpoint": ckpt_seconds}
            t |= {"step": step_seconds, "elapsed": elapsed}
            metrics.append([step_row(s, batch, stats, t, run)])
            samples.append(sample_rows(s, batch, tok))
            ckpt_seconds = 0.0
            # The prediction comes before the checkpoint: a machine taken back between the two
            # would otherwise resume after step fit_at and never write it.
            if name == cfg["sigmoid"]["run"] and s + 1 == fit_at and out is not None:
                rewards = [r["reward_mean"] for r in metrics.rows()]
                sigmoid.predict_and_freeze(
                    rewards,
                    run["steps"],
                    out / "step10_prediction.json",
                    name,
                    cfg["sigmoid"]["r0_steps"],
                )
            last = s + 1 == run["steps"] or (stop_after is not None and s + 1 >= stop_after)
            if (s + 1) % run["save_every"] == 0 or last:
                c0 = time.perf_counter()
                learner.save_checkpoint(
                    ckpts / f"step-{s + 1:05d}", {"step": s + 1, "elapsed": elapsed}
                )
                for old in checkpoints(ckpts)[:-1]:
                    shutil.rmtree(old, ignore_errors=True)
                ckpt_seconds = time.perf_counter() - c0
            published.publish(s + 1, path)
            for old in sorted(sync.glob("v*"))[: -(run["lag"] + 3)]:
                shutil.rmtree(old, ignore_errors=True)
            t_last = t_end
            bad = bad + 1 if stats["update_skipped"] else 0
            if bad == MAX_SKIPPED:
                ended_early = f"{bad} updates in a row skipped (nan or inf), the last at step {s}"
                break
            if stop_after is not None and s + 1 >= stop_after:
                return {"run": name, "stopped_at": s + 1, "elapsed_seconds": elapsed}
    finally:
        stop.set()
        worker.join(timeout=60)
        shutil.rmtree(sync, ignore_errors=True)

    meta = {
        "run": name,
        "settings": run,
        "model": {"name": ref[0], "revision": ref[1]},
        "steps": len(metrics.rows()),
        "ended_early": ended_early,  # None, or why the run stopped before run["steps"]
        "elapsed_seconds": elapsed,  # sum of step times, every step counted once
        "gpus": 2 if run["layout"] == "split" and device != "cpu" else 1,
        "sampler": "vllm" if vllm else "transformers",
        "resumed_from_step": start or None,
        "last_process_started": started,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_tasks": len(pool),
    }
    final, tmp = folder / "final", folder / "final-unfinished"
    learner.save_adapter(tmp)
    (tmp / "flab_run.json").write_text(json.dumps(meta, indent=2, default=str))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    shutil.rmtree(ckpts, ignore_errors=True)
    return meta


def metrics_of(root: Path, name: str) -> list[dict]:
    return JsonLog(rlconfig.run_dir(root, name) / "metrics.jsonl").rows()


def ensure(name: str, smoke: bool, package: str) -> dict:
    """Run `name` in a fresh Python process unless it has finished, so each run gets the GPUs
    to itself (vLLM keeps its memory until its process ends). Returns the run's record."""
    import subprocess
    import sys

    root = rlconfig.root(package, smoke)
    if (done := finished(root, name)) is not None:
        return {**done, "skipped": True}
    cmd = [sys.executable, "-m", f"{package}.loop", "--run", name] + (["--smoke"] if smoke else [])
    subprocess.run(cmd, check=True)
    return finished(root, name)


def ensure_calibration(smoke: bool, package: str) -> dict:
    import subprocess
    import sys

    cmd = [sys.executable, "-m", f"{package}.loop", "--calibrate"] + (["--smoke"] if smoke else [])
    subprocess.run(cmd, check=True)
    return json.loads((rlconfig.root(package, smoke) / "calibration.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description="One Tier 1 run, or the calibration")
    ap.add_argument("--run", choices=sorted(rlconfig.TESTS))
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stop-after", type=int, help="stop after this many steps (to test resume)")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    root = rlconfig.root(__package__, a.smoke)
    if a.calibrate:
        r = run_calibration(cfg, root)
        print({k: v for k, v in r.items() if k not in ("pass_rates", "selected", "settings")})
    elif a.run:
        r = run_training(a.run, cfg, root, rlconfig.results(__package__, a.smoke), a.stop_after)
        print({k: v for k, v in r.items() if k != "settings"})
    else:
        ap.error("pass --run NAME or --calibrate")


if __name__ == "__main__":
    main()
