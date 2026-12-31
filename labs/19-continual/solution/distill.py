"""The losses of Tier 1: supervised fine-tuning, self-distillation, and KL from the base model.

Every training example has three parts:

- `student`: the prompt the student sees, a chat turn with only the question;
- `teacher`: the prompt the teacher sees, the same chat turn with a system message in front
  that holds the relevant handbook section (or, for a skill, its rules and a worked reply);
- `answer`: a reference reply, which only supervised fine-tuning uses.

Because the system message comes first in Qwen3's chat format, the teacher's prompt is the
student's prompt with extra tokens in front: the question tokens, and everything after them,
are the same in both (`same_question_tokens` checks this).

Self-distillation (step 6): sample a reply from the student, then score every token position
of that reply with both models and minimise the reverse KL, KL(student || teacher), summed
over the vocabulary and averaged over the reply's tokens. The reply is treated as fixed
context (no gradient through the sampling), as in on-policy distillation.

The teacher must not be the student's own current weights. In the first GPU run it was, and
self-distillation collapsed: by step 40 every sampled reply ran to the length limit (the log's
mean reply length), the loss fell below 1e-7 by step 90, and the greedy replies saved at later
checkpoints repeat one fragment. Nothing was learned. That the teacher, sharing the weights,
repeated the same thing despite its context is an inference from the near-zero loss; its
replies were not recorded. A teacher that is a frozen copy of the starting weights cannot be
pulled along like that. `reply_stats` measures how many sampled replies are degenerate, so a
collapse now shows in the training log.
"""

from __future__ import annotations

from dataclasses import dataclass

from .modelio import chat_prompt


@dataclass(frozen=True)
class Example:
    student: str  # rendered prompt, question only
    teacher: str  # rendered prompt, with the context in a system message
    answer: str  # reference reply, without the end-of-turn token
    task: str = ""  # which data set it comes from, for logs


def teacher_prompt(tokenizer, context: str, user: str) -> str:
    """The prompt with `context` as a system message in front of the user turn."""
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": context}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def make_example(tokenizer, context: str, user: str, answer: str, task: str = "") -> Example:
    return Example(
        chat_prompt(tokenizer, user), teacher_prompt(tokenizer, context, user), answer, task
    )


def same_question_tokens(tokenizer, ex: Example) -> bool:
    """True if the teacher's prompt ends with exactly the student's prompt tokens, and starts
    with something more (the context)."""
    s = tokenizer.encode(ex.student, add_special_tokens=False)
    t = tokenizer.encode(ex.teacher, add_special_tokens=False)
    return len(t) > len(s) and t[-len(s) :] == s


def reverse_kl(student_logp, teacher_logp, mask):
    """Mean over real tokens of KL(student || teacher) = sum_v p_s(v) (log p_s(v) - log p_t(v)).

    student_logp and teacher_logp are (batch, tokens, vocab) log-probabilities at the same
    reply positions; mask is (batch, tokens), 1 for a real token. Gradients flow into
    whichever input requires them (the student's).
    """
    # BEGIN SOLUTION
    per_token = (student_logp.exp() * (student_logp - teacher_logp)).sum(-1)
    return (per_token * mask).sum() / mask.sum()
    # END SOLUTION


def encode_batch(tokenizer, examples: list[Example]):
    """Token ids of the student prompts, the teacher prompts and the reference answers (each
    answer followed by the end-of-turn token, so the model learns to stop)."""
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    return (
        [enc(e.student) for e in examples],
        [enc(e.teacher) for e in examples],
        [enc(e.answer) + [tokenizer.eos_token_id] for e in examples],
    )


def sft_loss(model, tokenizer, examples: list[Example]):
    """Cross-entropy on the reference answer's tokens only, given the student prompt."""
    import torch

    from .torchio import answer_logprobs

    prompts, _, answers = encode_batch(tokenizer, examples)
    logp, mask = answer_logprobs(model, prompts, answers, tokenizer.pad_token_id)
    width = mask.shape[1]
    targets = torch.tensor([a + [0] * (width - len(a)) for a in answers], device=logp.device)
    picked = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return -(picked * mask).sum() / mask.sum()


def _kl_chunk(s_hidden, t_hidden, s_head, t_head, mask):
    """Sum over masked positions of KL(student || teacher) for a few positions of a batch, with
    the logits computed here from hidden states. The teacher's side has no gradient."""
    import torch

    from .torchio import autocast

    with autocast(s_hidden.device):
        s_logp = torch.log_softmax(s_head(s_hidden).float(), dim=-1)
        with torch.no_grad():
            t_logp = torch.log_softmax(t_head(t_hidden).float(), dim=-1)
    return ((s_logp.exp() * (s_logp - t_logp)).sum(-1) * mask).sum()


def reverse_kl_chunked(s_hidden, t_hidden, s_head, t_head, mask, chunk: int = 8):
    """The same value as `reverse_kl`, from hidden states, holding only `chunk` positions of
    full-vocabulary logits at a time.

    s_hidden and t_hidden are (batch, tokens, d_model) from torchio.answer_hidden; s_head and
    t_head are the two models' output layers. When gradients are on, each chunk is
    recomputed in the backward pass (activation checkpointing), so the float32 logits of the
    whole reply are never stored. The result is exact, over the whole vocabulary.
    """
    # BEGIN SOLUTION
    import torch
    from torch.utils.checkpoint import checkpoint

    total = s_hidden.new_zeros((), dtype=torch.float32)
    for j in range(0, mask.shape[1], chunk):
        part = (s_hidden[:, j : j + chunk], t_hidden[:, j : j + chunk], s_head, t_head)
        m = mask[:, j : j + chunk]
        if torch.is_grad_enabled():
            total = total + checkpoint(_kl_chunk, *part, m, use_reentrant=False)
        else:
            total = total + _kl_chunk(*part, m)
    return total / mask.sum()
    # END SOLUTION


def sd_loss(model, teacher, tokenizer, examples: list[Example], max_tokens: int):
    """Self-distillation on one batch: sample from the student, match the teacher per token.

    `model` is the student. `teacher` is the model whose distribution, given the teacher
    prompt, is the target: a frozen copy of the run's starting weights in steps 6 and 7, the
    untouched base model in step 9 (or the student itself, which collapses; see above). The
    teacher is run without gradients. Returns (loss, the sampled replies' token ids).
    """
    # BEGIN SOLUTION
    import torch

    from .torchio import answer_hidden, generate_ids

    s_prompts, t_prompts, _ = encode_batch(tokenizer, examples)
    replies = generate_ids(model, tokenizer, s_prompts, max_tokens, sample=True)
    replies = [r or [tokenizer.eos_token_id] for r in replies]
    s_hidden, mask = answer_hidden(model, s_prompts, replies, tokenizer.pad_token_id)
    with torch.no_grad():
        was_training = teacher.training
        teacher.eval()
        t_hidden, _ = answer_hidden(teacher, t_prompts, replies, tokenizer.pad_token_id)
        teacher.train(was_training)
    loss = reverse_kl_chunked(
        s_hidden, t_hidden, model.get_output_embeddings(), teacher.get_output_embeddings(), mask
    )
    return loss, replies
    # END SOLUTION


def distinct_ngram_share(ids: list[int], n: int = 4) -> float:
    """Distinct n-grams over all n-grams in a reply: near 1 for normal text, near 0 for a reply
    that repeats one short fragment."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 1.0


def is_degenerate(ids: list[int], max_tokens: int, stops: list[int]) -> bool:
    """A reply that ran to the length limit without stopping and mostly repeats itself."""
    hit_limit = len(ids) >= max_tokens and not (ids and ids[-1] in stops)
    return hit_limit and distinct_ngram_share(ids) < 0.25


def reply_stats(replies: list[list[int]], max_tokens: int, stops: list[int]) -> dict:
    """Mean length, share that hit the length limit, and share degenerate, for sampled replies."""
    n = len(replies)
    return {
        "mean_reply_tokens": sum(len(r) for r in replies) / n,
        "hit_limit_share": sum(len(r) >= max_tokens and r[-1] not in stops for r in replies) / n,
        "degenerate_share": sum(is_degenerate(r, max_tokens, stops) for r in replies) / n,
    }


def kl_from_base(tuned, base, tokenizer, prompts: list[str], max_tokens: int, seed: int = 0):
    """Per-token KL between a tuned model and the base model, both directions, in nats.

    Replies to `prompts` are sampled from the tuned model (temperature 1, seeded), and at
    every reply token the two models' next-token distributions are compared over the whole
    vocabulary. Returns {"forward": KL(base || tuned), "reverse": KL(tuned || base)}, each the
    mean over all reply tokens. RL's Razor (arXiv 2509.04259) uses KL(base || tuned) on the
    new task's prompts.
    """
    import torch

    from .torchio import answer_hidden, generate_ids

    fwd = rev = tokens = 0.0
    head_t, head_b = tuned.get_output_embeddings(), base.get_output_embeddings()
    for i in range(0, len(prompts), 32):
        ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompts[i : i + 32]]
        torch.manual_seed(seed + i)
        replies = [
            r or [tokenizer.eos_token_id]
            for r in generate_ids(tuned, tokenizer, ids, max_tokens, sample=True)
        ]
        with torch.no_grad():
            ht, mask = answer_hidden(tuned, ids, replies, tokenizer.pad_token_id)
            hb, _ = answer_hidden(base, ids, replies, tokenizer.pad_token_id)
            n = float(mask.sum())
            rev += float(reverse_kl_chunked(ht, hb, head_t, head_b, mask)) * n
            fwd += float(reverse_kl_chunked(hb, ht, head_b, head_t, mask)) * n
            tokens += n
    return {"forward": fwd / tokens, "reverse": rev / tokens, "tokens": int(tokens)}
