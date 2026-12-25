"""DPO by hand: the loss from the paper, on pairs tokenized the way TRL tokenizes them.

DPO (Rafailov et al., "Direct Preference Optimization", https://arxiv.org/abs/2305.18290)
trains on pairs of answers to one prompt x: a preferred answer y_c (chosen) and a
worse one y_r (rejected). With the policy pi, a frozen reference model pi_ref and the
logistic function sigma, the loss of one pair is

    -log sigma(beta * [(log pi(y_c|x) - log pi_ref(y_c|x)) - (log pi(y_r|x) - log pi_ref(y_r|x))])

where log pi(y|x) is the sum of the log-probabilities of the answer's tokens given
the prompt and the answer's earlier tokens. beta * (log pi - log pi_ref) is the
"implicit reward" of an answer, so the loss asks the policy to give the chosen answer
a higher implicit reward than the rejected one.

To compare with TRL's DPOTrainer on the same batch, the answer tokens have to be the
same ones TRL scores, so `tokenize_pair` and `collate` follow TRL's rules: they are
the plumbing. The two functions to write are `sequence_logps` and `dpo_loss`.
"""

from __future__ import annotations

import torch


def _ids(tokenizer, text_or_messages, generation_prompt: bool = False) -> list[int]:
    if isinstance(text_or_messages, list):  # chat messages: use the chat template
        return list(
            tokenizer.apply_chat_template(
                text_or_messages,
                add_generation_prompt=generation_prompt,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
        )
    return list(tokenizer(text_or_messages)["input_ids"])


def _shared_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def tokenize_pair(tokenizer, prompt, chosen, rejected) -> dict[str, list[int]]:
    """Token ids of the prompt and of each answer.

    prompt, chosen and rejected are either plain strings or lists of chat messages
    (the prompt's messages, then one assistant message for each answer). Plain-text
    answers get the end-of-sequence token appended if they lack it. Each answer is
    tokenized together with its prompt, and the answer is what comes after the
    tokens the prompt and both full sequences share. Usually that is the whole
    prompt; when a tokenizer merges characters across the boundary, or a chat
    template renders the prompt differently on its own, the answer starts earlier.
    """
    if isinstance(prompt, list):
        prompt_ids = _ids(tokenizer, prompt, generation_prompt=True)
        chosen_full = _ids(tokenizer, prompt + chosen)
        rejected_full = _ids(tokenizer, prompt + rejected)
    else:
        eos = tokenizer.eos_token
        chosen = chosen if chosen.endswith(eos) else chosen + eos
        rejected = rejected if rejected.endswith(eos) else rejected + eos
        prompt_ids = _ids(tokenizer, prompt)
        chosen_full = _ids(tokenizer, prompt + chosen)
        rejected_full = _ids(tokenizer, prompt + rejected)
    n = min(_shared_prefix(prompt_ids, chosen_full), _shared_prefix(prompt_ids, rejected_full))
    return {
        "prompt_ids": prompt_ids[:n],
        "chosen_ids": chosen_full[n:],
        "rejected_ids": rejected_full[n:],
    }


def collate(
    pairs: list[dict[str, list[int]]], pad_id: int, width: int | None = None
) -> dict[str, torch.Tensor]:
    """One batch: the prompt+chosen rows first, then the prompt+rejected rows, right-padded.

    completion_mask is 1 on answer tokens and 0 on prompt tokens and padding. Rows are
    padded to the longest row, as TRL's collator does, or to `width` if it is given.
    """
    rows, masks = [], []
    for key in ("chosen_ids", "rejected_ids"):
        for p in pairs:
            rows.append(p["prompt_ids"] + p[key])
            masks.append([0] * len(p["prompt_ids"]) + [1] * len(p[key]))
    longest = max(len(r) for r in rows)
    if width is None:
        width = longest
    elif width < longest:
        raise ValueError(f"a row has {longest} tokens, more than width={width}")
    pad = [width - len(r) for r in rows]
    return {
        "input_ids": torch.tensor([r + [pad_id] * n for r, n in zip(rows, pad, strict=True)]),
        "attention_mask": torch.tensor(
            [[1] * len(r) + [0] * n for r, n in zip(rows, pad, strict=True)]
        ),
        "completion_mask": torch.tensor([m + [0] * n for m, n in zip(masks, pad, strict=True)]),
    }


def sequence_logps(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """log pi(y|x) for every row of `batch`: the sum of the answer tokens' log-probs.

    `token_logps(model, input_ids, attention_mask)` from lm.py returns, for t = 1 .. T-1, the
    log-prob of token t given the tokens before it, shape (rows, T-1). Keep only the
    positions where completion_mask is 1 (note the shift by one) and sum them.
    Returns shape (rows,).
    """
    # BEGIN SOLUTION
    from .lm import token_logps

    logps = token_logps(model, batch["input_ids"], batch["attention_mask"])
    return (logps * batch["completion_mask"][:, 1:]).sum(dim=1)
    # END SOLUTION


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The DPO loss of the module docstring, averaged over the batch.

    Each argument has shape (pairs,): log pi(y|x) of the chosen or rejected answers
    under the policy or the reference. Returns (loss, chosen_rewards,
    rejected_rewards), where a reward is beta * (log pi - log pi_ref), detached, for
    logging. Use torch.nn.functional.logsigmoid rather than log(sigmoid(...)): it
    stays finite for large margins.
    """
    # BEGIN SOLUTION
    chosen_logratio = policy_chosen - ref_chosen
    rejected_logratio = policy_rejected - ref_rejected
    loss = -torch.nn.functional.logsigmoid(beta * (chosen_logratio - rejected_logratio)).mean()
    return loss, beta * chosen_logratio.detach(), beta * rejected_logratio.detach()
    # END SOLUTION
