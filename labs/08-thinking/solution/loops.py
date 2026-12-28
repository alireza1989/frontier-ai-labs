"""The thinking loops: greedy, self-consistency, best-of-N, pass@N, self-refinement, budget forcing.

The first four are pure functions over a list of samples, so they are easy to test. The `run_*`
functions at the bottom call the model.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Problem
from .modelio import THINK_END, Gen, chat_ids, generate
from .verifier import extract_answer, is_correct, is_equivalent


@dataclass
class Sample:
    text: str
    n_tokens: int  # generated tokens, as the model produced them
    mean_logprob: float  # the model's own score for the text
    answer: str | None  # the final answer pulled out of the text
    correct: bool


def to_sample(tokenizer, gen: Gen, gold: str) -> Sample:
    text = tokenizer.decode(gen.ids)
    return Sample(
        text, gen.n_tokens, gen.mean_logprob, extract_answer(text), is_correct(text, gold)
    )


def tokens_of(samples: list[Sample]) -> int:
    """What a method that drew these samples spent."""
    return sum(s.n_tokens for s in samples)


def vote(samples: list[Sample]) -> Sample:
    """Self-consistency: the sample whose answer most samples agree with.

    Answers are grouped with the verifier, so "1/2" and "0.5" count as one answer. Samples with no
    answer don't vote. Ties go to the answer that appeared first. If nobody gave an answer, the
    first sample is returned.
    """
    # BEGIN SOLUTION
    groups: list[list[Sample]] = []
    for s in samples:
        if s.answer is None:
            continue
        for g in groups:
            if is_equivalent(s.answer, g[0].answer):
                g.append(s)
                break
        else:
            groups.append([s])
    if not groups:
        return samples[0]
    return max(groups, key=len)[0]  # max keeps the first of equal groups
    # END SOLUTION


def best_by_logprob(samples: list[Sample]) -> Sample:
    """Best-of-N scored by the model itself: the sample with the highest mean log-probability
    per token. (The mean, not the sum, so a short answer doesn't win just for being short.)"""
    # BEGIN SOLUTION
    return max(samples, key=lambda s: s.mean_logprob)
    # END SOLUTION


def any_correct(samples: list[Sample]) -> bool:
    """pass@N, the ceiling: did any of the N samples get it right?"""
    # BEGIN SOLUTION
    return any(s.correct for s in samples)
    # END SOLUTION


# ---- the loops that call the model -------------------------------------------------------------


def run_samples(
    model,
    tokenizer,
    problems: list[Problem],
    n: int,
    max_tokens: int,
    temp: float,
    top_p: float,
    seed: int,
) -> list[list[Sample]]:
    """`n` non-thinking replies per problem. Sample i of every problem uses the same seed batch."""
    prompts = [chat_ids(tokenizer, p.prompt, thinking=False) for p in problems]
    flat = [pr for pr in prompts for _ in range(n)]
    gens = generate(model, tokenizer, flat, max_tokens, temp=temp, top_p=top_p, seed=seed)
    return [
        [to_sample(tokenizer, gens[i * n + j], p.answer) for j in range(n)]
        for i, p in enumerate(problems)
    ]


REFINE = (
    "Here is a problem and a proposed solution. Check the solution step by step. If you find a "
    "mistake, fix it. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}\n\n"
    "Proposed solution:\n{solution}"
)


def run_refine(
    model, tokenizer, problems: list[Problem], first: list[Sample], rounds: int, max_tokens: int
) -> list[list[Sample]]:
    """Self-refinement. `first` is each problem's greedy reply (round 0). Returns, for every
    problem, the list [round 0, round 1, ..., round `rounds`]; every round reads the one before."""
    chain = [[s] for s in first]
    for _ in range(rounds):
        prompts = [
            chat_ids(
                tokenizer,
                REFINE.format(question=p.question, solution=c[-1].text.strip()),
                thinking=False,
            )
            for p, c in zip(problems, chain, strict=True)
        ]
        gens = generate(model, tokenizer, prompts, max_tokens, temp=0.0)
        for p, c, g in zip(problems, chain, gens, strict=True):
            c.append(to_sample(tokenizer, g, p.answer))
    return chain


WAIT = "\nWait"
CLOSE = "\n</think>\n\n"
MIN_LEFT = 32  # don't force another "Wait" if fewer thinking tokens than this are left


@dataclass
class Forced:
    thinking: str
    answer_text: str
    n_tokens: int  # thinking + forced "Wait"s + forced closing + answer, all counted
    waits: int
    hit_budget: bool
    answer: str | None
    correct: bool


def run_budget_forcing(
    model,
    tokenizer,
    problems: list[Problem],
    budget: int,
    answer_tokens: int,
    seed: int,
    temp: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    max_waits: int = 4,
) -> list[Forced]:
    """Thinking mode with a cap of `budget` thinking tokens.

    If the model closes its thoughts early and more than MIN_LEFT tokens of budget remain, the
    close is cut off and "Wait" is put in its place, so the model thinks on. When the budget is
    spent, or too little is left, the thoughts are closed by hand and the model writes its
    answer. Every token counts toward the cost: thinking, the "Wait"s, the forced closing and the
    answer.
    """
    prompts = [chat_ids(tokenizer, p.prompt, thinking=True) for p in problems]
    wait_ids = tokenizer.encode(WAIT)
    close_ids = tokenizer.encode(CLOSE)
    think: list[list[int]] = [[] for _ in problems]
    spent = [0] * len(problems)
    waits = [0] * len(problems)
    forced_close = [False] * len(problems)
    active = list(range(len(problems)))
    rnd = 0
    while active:
        left = [budget - len(think[i]) for i in active]
        gens = generate(
            model,
            tokenizer,
            [prompts[i] + think[i] for i in active],
            left,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            seed=seed + rnd,
        )
        rnd += 1
        still = []
        for i, g, room in zip(active, gens, left, strict=True):
            if THINK_END in g.ids:  # the model closed its thoughts by itself
                cut = g.ids.index(THINK_END)
                think[i] += g.ids[:cut]
                spent[i] += cut + 1  # the </think> token was generated, so it counts
                if budget - len(think[i]) - len(wait_ids) >= MIN_LEFT and waits[i] < max_waits:
                    think[i] += wait_ids
                    spent[i] += len(wait_ids)
                    waits[i] += 1
                    still.append(i)
                # else: too little budget left to think on; the answer comes next
            else:
                think[i] += g.ids
                spent[i] += g.n_tokens
                forced_close[i] = len(g.ids) >= room  # ran out of budget in the middle of thinking
                if forced_close[i]:
                    spent[i] += len(close_ids)
        active = still
    answer_prompts = [prompts[i] + think[i] + close_ids for i in range(len(problems))]
    answers = generate(model, tokenizer, answer_prompts, answer_tokens, temp=0.0)
    out = []
    for i, p in enumerate(problems):
        text = tokenizer.decode(answers[i].ids)
        out.append(
            Forced(
                thinking=tokenizer.decode(think[i]),
                answer_text=text,
                n_tokens=spent[i] + answers[i].n_tokens,
                waits=waits[i],
                hit_budget=forced_close[i],
                answer=extract_answer(text),
                correct=is_correct(text, p.answer),
            )
        )
    return out
