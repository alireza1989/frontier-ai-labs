# Same as solution/forgetting.py: nothing to write in this file.
"""Lab 19's forgetting suite, run on this lab's three models.

The suite is lab 19's own code (labs/19-continual/solution/suite.py): the same 200 TriviaQA
questions, 100 IFEval prompts and 50 refusal prompts, the same scoring and the same reply
lengths. Lab 19 runs it with MLX on a Mac; its scoring calls two functions from its MLX module,
`generate` and `answer_nll`. Here those two are replaced by versions with the same arguments
and results: replies come greedily from the vLLM server (through the completions endpoint, with
lab 19's own chat prompts, thinking off), and the answer loss from a PyTorch copy of the model.

The two labs are separate uv projects that both call their code package `solution`, so lab 19's
package is loaded from its folder under the name `lab19`.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

LAB19 = Path(__file__).resolve().parents[2] / "19-continual" / "solution"


def lab19_suite():
    """Lab 19's suite module, imported as lab19.suite."""
    if "lab19.suite" in sys.modules:
        return sys.modules["lab19.suite"]
    spec = importlib.util.spec_from_file_location(
        "lab19", LAB19 / "__init__.py", submodule_search_locations=[str(LAB19)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["lab19"] = package
    spec.loader.exec_module(package)
    return importlib.import_module("lab19.suite")


class Target:
    """One model under test: its name on the vLLM server, and a PyTorch copy for the loss."""

    def __init__(self, client, name: str, torch_model):
        self.client, self.name, self.torch_model = client, name, torch_model


def generate(target: Target, tokenizer, prompts: list[str], max_tokens: int) -> list[str]:
    """Lab 19's `generate`: greedy replies to prompts already rendered with its chat template."""
    from .serve import complete_greedy

    return complete_greedy(target.client, target.name, prompts, max_tokens)


def answer_nll(target: Target, tokenizer, pairs: list[tuple[str, str]]) -> tuple[float, int]:
    """Lab 19's `answer_nll`: total negative log-likelihood (nats) of each answer given its
    prompt, and the number of answer tokens, summed over the pairs, teacher-forced."""
    import torch

    model = target.torch_model
    total, count = 0.0, 0
    for prompt, answer in pairs:
        p, a = tokenizer.encode(prompt), tokenizer.encode(answer)
        ids = torch.tensor([p + a], device=model.device)
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
        # position t predicts token t + 1, so the answer's tokens are predicted from len(p) - 1
        picked = logp[len(p) - 1 : len(p) + len(a) - 1].gather(
            1, torch.tensor(a, device=model.device)[:, None]
        )
        total += -float(picked.sum())
        count += len(a)
    return total, count


def run(target: Target, tokenizer, items: dict) -> dict:
    """Lab 19's run_suite on one model, with the two functions above as its io."""
    suite = lab19_suite()
    # Lab 19's scorers take the module that generates and scores as `io` (its default is MLX).
    io = types.SimpleNamespace(generate=generate, answer_nll=answer_nll)
    return suite.run_suite(target, tokenizer, items, io=io)
