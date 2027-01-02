# Same as solution/d1_train.py: nothing to write in this file.
"""Start d1's diffu-GRPO training (step 10), with a reward log, pinned data and resuming added.

`accelerate launch` runs this file once per GPU; `step10.py` builds the command. It runs d1's own
`diffu_grpo_train.main()` with d1's own arguments, after six additions that change no training
step:

1. Every call of d1's Countdown reward function appends one line to
   `$D1_LOG_DIR/rewards_rank<R>.jsonl`: the prompt's numbers and target, the reward of each
   completion, the completions themselves, and the training seconds so far.
2. Every line the trainer logs (loss, reward, KL, completion length, once per optimizer step) goes
   to `$D1_LOG_DIR/trainer_log.jsonl` as well, from rank 0.
3. The Countdown data loads at a pinned revision (`$D1_COUNTDOWN_REVISION`); d1's data_utils
   loads the Hub's latest.
4. If the output folder already has a checkpoint, training resumes from it. d1's script always
   starts from scratch (it calls `trainer.train()` with no argument), which would lose a run on a
   spot machine that was stopped.
5. d1's sampler (`DiffuGRPOTrainer.generate`) runs under `torch.no_grad()`. d1 calls it without,
   so autograd keeps every layer's activations for the 6 sequences on each of the 128 denoising
   passes; that ran out of memory on a 40 GB A100 (d1 trained on 80 GB ones). The tokens it
   samples are the same either way.
6. The mask seed that d1 passes to accelerate's `set_seed` is turned into an int first. d1 passes
   a one-element tensor. Python 3.10 (d1's version) accepted it in `random.seed` by hashing the
   object (a tensor hashes by identity, so Python's own generator got a seed unrelated to the
   value); Python 3.12 refuses it. The masks are drawn only by `torch.rand` in d1's
   `forward_process`, and `torch.manual_seed` reads the tensor's value either way, so the masks
   are the same.

`$D1_GRPO_DIR` is d1's `diffu-grpo/` folder, which must be on the import path.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from pathlib import Path

START = time.time()


def _earlier_seconds(path: Path) -> float:
    """The training seconds logged by earlier processes of this run, if it was resumed."""
    if not path.exists():
        return 0.0
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return json.loads(lines[-1])["train_seconds"] if lines else 0.0


def main() -> None:
    log_dir = Path(os.environ["D1_LOG_DIR"])
    my_rank = int(os.environ.get("RANK", "0"))
    sys.path.insert(0, os.environ["D1_GRPO_DIR"])
    import data_utils  # d1's
    import reward_func  # d1's

    data_utils.load_dataset = functools.partial(
        data_utils.load_dataset, revision=os.environ["D1_COUNTDOWN_REVISION"]
    )

    log_dir.mkdir(parents=True, exist_ok=True)
    reward_log = log_dir / f"rewards_rank{my_rank}.jsonl"
    offset = _earlier_seconds(reward_log)
    original = reward_func.countdown_reward_func

    @functools.wraps(original)  # keeps the name, which the trainer logs the reward under
    def countdown_reward_func(prompts, completions, run_name, step=None, rank=None, **kwargs):
        scores = original(prompts, completions, run_name, step=step, rank=rank, **kwargs)
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        line = {
            "time": time.time(),
            "train_seconds": offset + time.time() - START,
            "rank": my_rank,
            "trainer_step": step,
            "numbers": [list(n) for n in kwargs["numbers"]],
            "targets": list(kwargs["target"]),
            "rewards": [float(s) for s in scores],
            "completions": texts,
        }
        with reward_log.open("a") as f:
            f.write(json.dumps(line) + "\n")
        return scores

    # diffu_grpo_train does `from reward_func import countdown_reward_func`, so patch first.
    reward_func.countdown_reward_func = countdown_reward_func

    import diffu_grpo_train
    import torch
    from diffu_grpo_config import DiffuGRPOConfig
    from diffu_grpo_trainer import DiffuGRPOTrainer
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import ModelConfig, TrlParser

    class LogToFile(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                row = {"step": state.global_step, "time": time.time(), **logs}
                with (log_dir / "trainer_log.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")

    train = DiffuGRPOTrainer.train

    def train_with_resume(self, *args, **kwargs):
        self.add_callback(LogToFile())
        last = (
            get_last_checkpoint(self.args.output_dir)
            if Path(self.args.output_dir).is_dir()
            else None
        )
        if last and "resume_from_checkpoint" not in kwargs:
            print(f"resuming from {last}")
            kwargs["resume_from_checkpoint"] = last
        return train(self, *args, **kwargs)

    DiffuGRPOTrainer.train = train_with_resume
    DiffuGRPOTrainer.generate = torch.no_grad()(DiffuGRPOTrainer.generate)
    forward_process = DiffuGRPOTrainer.forward_process

    def forward_process_int_seed(self, batch, prompt_index, mask_id, seed=None):
        seed = int(seed) if seed is not None else None
        return forward_process(self, batch, prompt_index, mask_id, seed=seed)

    DiffuGRPOTrainer.forward_process = forward_process_int_seed

    parser = TrlParser((DiffuGRPOConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    diffu_grpo_train.main(grpo_config=grpo_config, model_config=model_config)


if __name__ == "__main__":
    main()
