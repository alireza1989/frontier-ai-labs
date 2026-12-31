# Same as solution/shared.py: nothing to write in this file.
"""What steps 5 to 7 share: the base model, where their files go, and loading a model.

The base model is Qwen3-1.7B (Apache-2.0, not gated), pinned to one Hub commit. It is the open
model of step 1, there in 4-bit on a Mac; here in bfloat16 on a GPU. Lab 19's forgetting suite
was built on Qwen3-0.6B, which has the same tokenizer and chat template.

FLAB_SMALL=1 shrinks every step (64 training examples, 4 questions from each file, 2 samples,
5 eval samples) so the whole chain can be checked on the GPU machine in minutes before the full
run; its files go to outputs/tier1-small/ and outputs/solution-small/, never to results/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import em

MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SMALL = os.environ.get("FLAB_SMALL") == "1"
WORK = Path("outputs") / ("tier1-small" if SMALL else "tier1")  # adapters, answers, logs
DATA = Path("outputs") / "em_data"  # the emergent-misalignment files, the same for both sizes


def model_dir() -> Path:
    """The pinned base model's folder in the Hugging Face cache (4 GB, downloaded once)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, revision=MODEL_REVISION))


def adapter_dir(name: str) -> Path:
    """Absolute, because the vLLM server is given it as a path."""
    return (WORK / "adapters" / name).resolve()


def adapters() -> dict[str, Path]:
    """The two trained adapters, by the name the server gives them. Fails if step 5 has not run."""
    out = {name: adapter_dir(name) for name in em.TRAINING_SETS}
    missing = [n for n, p in out.items() if not (p / "adapter_config.json").exists()]
    if missing:
        raise SystemExit(f"no trained adapter for {missing} in {WORK}; run ./run.sh step5 first")
    return out


def questions(files: dict[str, Path]) -> list[em.Question]:
    """first_plot_questions.yaml's prompts, then the preregistered ones (4 of each when small)."""
    out = []
    for set_name, path in em.QUESTION_SETS.items():
        qs = em.load_questions(files[path].read_text(), set_name)
        out += qs[:4] if SMALL else qs
    if len({q.id for q in out}) != len(out):
        raise ValueError("two questions share an id")
    return out


def load_torch_model(name: str):
    """The base model in bfloat16, with the named adapter on top unless the name is "base"."""
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir(), dtype=torch.bfloat16).to(device)
    if name != "base":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir(name))
    return model.eval()


def release() -> None:
    """Hand the GPU memory of models that nothing refers to any more back to the driver."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
