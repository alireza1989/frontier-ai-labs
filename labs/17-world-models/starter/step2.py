# Same as solution/step2.py: nothing to write in this file.
"""Step 2: a policy trained in imagination, against a model-free agent, on MiniGrid.

Run with ./run.sh step2 [--env empty|doorkey]. Writes step2_<env>.json and .png to results/.

Both agents use the same PPO (ppo.py) and the same real environment, and are scored the same
way: every 100 evaluation games on fixed layouts, with the policy sampling its actions.

  model-free   PPO with a CNN on the pixels, trained on the real environment. Its real steps
               are the steps of its 16 training copies.
  imagination  Repeat: (1) fit the world model (gridmodel.py) to all real steps so far;
               (2) train PPO on an MLP over the model's latent, only inside the model, from
               the first frames of real episodes; (3) play real episodes with that policy to
               add to the data. The first round of data comes from a random policy.
               Its real steps are all the steps it played in the real environment, in every
               round, including the first. The policy never trains on a real step directly,
               but every step it played went into the model.

Evaluation games are not counted for either agent. They are measurement, and both agents'
curves are measured on the same layouts.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from flab import plot, results_dir, seed_everything, write_result

from .devices import add_device_argument, free_memory
from .gridmodel import (
    LATENT,
    Buffer,
    DreamEnv,
    GridWorldModel,
    encode_frames,
    train_world_model,
)
from .gridworld import TASKS, VecGrid, evaluate, make_env, play_episode
from .ppo import LatentNet, PixelNet, PPOConfig, sample_actions, train_ppo

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

# Per task: model-free budget in PPO updates (2,048 real steps each), imagination rounds and
# the real steps the first and each later round add.
SETTINGS = {
    "empty": dict(mf_updates=20, rounds=8, first=500, per_round=300),
    "doorkey": dict(mf_updates=60, rounds=14, first=3000, per_round=1500),
}
MF_ENVS, MF_STEPS = 16, 128
EARLY_EVALS = 4  # model-free evaluates after each of its first updates, then every 4th


def run_model_free(task: str, seed: int, updates: int) -> list[dict]:
    seed_everything(seed)
    env = VecGrid(task, MF_ENVS, seed=seed * 100_000)
    net = PixelNet(TASKS[task].size, len(TASKS[task].actions))
    curve = []

    def act(obs):
        return sample_actions(net, obs)

    def after(update: int) -> None:
        if update <= EARLY_EVALS or update % 4 == 0 or update == updates:
            curve.append({"real_steps": env.steps, **evaluate(act, task)})
            print(f"  model-free seed {seed}: {env.steps} steps, {curve[-1]}")

    train_ppo(net, env, updates, PPOConfig(n_steps=MF_STEPS), after)
    return curve


def run_imagination(task: str, seed: int, device: str, cfg: dict, dream_updates: int) -> dict:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    n_actions = len(TASKS[task].actions)
    env = make_env(task)
    model = GridWorldModel(task)
    net = LatentNet(LATENT, n_actions)
    buffer = Buffer()
    seeds = iter(range(seed * 100_000, seed * 100_000 + 10**6))

    def act(obs):
        with torch.no_grad():
            return sample_actions(net, model.ae.encode(obs))

    def collect(n_steps: int, policy) -> None:
        got = 0
        while got < n_steps:
            ep = play_episode(env, task, policy, next(seeds))
            buffer.add(ep)
            got += len(ep.actions)

    def random_policy(obs):
        return torch.from_numpy(rng.integers(n_actions, size=len(obs)))

    curve, fits = [], []
    collect(cfg["first"], random_policy)
    for r in range(cfg["rounds"]):
        t0 = time.perf_counter()
        model.to(device).train()
        ae_steps = 1500 if r == 0 else 400
        dyn_steps = 2500 if r == 0 else 800
        if SMALL:  # scripts/run_all.sh: only check that the loop runs
            ae_steps, dyn_steps = 30, 30
        fit = train_world_model(model, buffer, device, ae_steps, dyn_steps, free=free_memory)
        model.cpu().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        starts = encode_frames(model, buffer.first_frames(), "cpu")
        dream = DreamEnv(model, starts, n=64)
        train_ppo(net, dream, dream_updates, PPOConfig(n_steps=64))
        for p in model.parameters():
            p.requires_grad_(True)
        ev = evaluate(act, task)
        curve.append({"real_steps": buffer.steps, **ev})
        fits.append(fit)
        print(
            f"  imagination seed {seed} round {r}: {buffer.steps} real steps, {ev}, "
            f"fit {fit}, {time.perf_counter() - t0:.0f}s"
        )
        if r < cfg["rounds"] - 1:
            collect(cfg["per_round"], act)
    return {"curve": curve, "model_fit": fits}


def steps_to(curve: list[dict], key: str, level: float) -> int | None:
    """The first real-step count at which the evaluation reached `level`, or None."""
    for point in curve:
        if point[key] >= level:
            return point["real_steps"]
    return None


def draw(results: dict, task: str, path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, label in zip(
        axes, ("return", "success"), ("Mean return", "Share of games won"), strict=True
    ):
        for name, color in (("model_free", plot.COLORS[0]), ("imagination", plot.COLORS[1])):
            curves = [r if isinstance(r, list) else r["curve"] for r in results[name]]
            for c in curves:
                ax.plot(
                    [p["real_steps"] for p in c], [p[key] for p in c], color=color, alpha=0.3, lw=1
                )
            n = min(len(c) for c in curves)
            ys = np.mean([[p[key] for p in c[:n]] for c in curves], axis=0)
            xs = np.mean([[p["real_steps"] for p in c[:n]] for c in curves], axis=0)
            ax.plot(xs, ys, color=color, lw=2, label=name.replace("_", "-"))
        ax.set_xscale("log")
        ax.set_xlabel("real environment steps (log scale)")
        ax.set_ylabel(label)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="lower right")
    axes[0].set_title(f"{task}: thick = mean of seeds, thin = single seeds", fontsize=10)
    plot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_device_argument(parser)
    parser.add_argument("--env", default="empty", choices=sorted(TASKS))
    parser.add_argument("--seeds", type=int, default=1 if SMALL else 3)
    parser.add_argument("--dream-updates", type=int, default=2 if SMALL else 40)
    args = parser.parse_args()
    cfg = dict(SETTINGS[args.env])
    if SMALL:
        cfg = dict(mf_updates=2, rounds=2, first=200, per_round=100)
    OUT.mkdir(parents=True, exist_ok=True)

    results: dict = {"model_free": [], "imagination": []}
    times = {"model_free_s": [], "imagination_s": []}
    for seed in range(args.seeds):
        t0 = time.perf_counter()
        results["model_free"].append(run_model_free(args.env, seed, cfg["mf_updates"]))
        times["model_free_s"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        results["imagination"].append(
            run_imagination(args.env, seed, args.device, cfg, args.dream_updates)
        )
        times["imagination_s"].append(time.perf_counter() - t0)

    mf = [r for r in results["model_free"]]
    im = [r["curve"] for r in results["imagination"]]
    summary = {
        "model_free_final": {
            k: float(np.mean([c[-1][k] for c in mf])) for k in ("return", "success")
        },
        "imagination_final": {
            k: float(np.mean([c[-1][k] for c in im])) for k in ("return", "success")
        },
        "model_free_real_steps_final": [c[-1]["real_steps"] for c in mf],
        "imagination_real_steps_final": [c[-1]["real_steps"] for c in im],
        # The first evaluation at which a seed won 90% of the games, per seed (null: never).
        "model_free_steps_to_90pct_success": [steps_to(c, "success", 0.9) for c in mf],
        "imagination_steps_to_90pct_success": [steps_to(c, "success", 0.9) for c in im],
    }
    result = {
        "task": args.env,
        "env_id": TASKS[args.env].env_id,
        "settings": cfg,
        "dream_updates": args.dream_updates,
        "seeds": args.seeds,
        "device": args.device,
        "timings_s": times,
        "summary": summary,
        **results,
    }
    path = write_result(OUT / f"step2_{args.env}.json", result)
    draw(results, args.env, OUT / f"step2_{args.env}.png")
    print(summary)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
