"""Step 6's test items: a RULER subset and NoLiMa, built at any context length.

Both benchmarks hide something in a long text and ask for it. An item is fixed once (its keys,
values, needle depths, book and question come from a seed), and then rendered at each context
length with more or less filler around the same needles. So the short-context baseline and
the long runs score the same items, as the brief's check asks.

RULER (https://github.com/NVIDIA/RULER, Apache-2.0), four of its synthetic tasks, with its
prompt templates and needle format from scripts/data/synthetic/constants.py, niah.py and
variable_tracking.py at commit db43f92:

- niah_single_1: one needle ("One of the special magic numbers for <key> is: <value>.") in a
  haystack of a repeated noise paragraph; the answer is the 7-digit value.
- niah_multikey_2: the same, but the haystack is made of other needles with other keys.
- niah_multivalue: four needles with the same key and different values; all four count.
- vt (variable tracking): a chain "VAR A = 12345", "VAR B = VAR A", ... of five variables
  spread through the noise; the answer is all five names.

RULER appends an answer prefix to the prompt ("The special magic number for <key> mentioned
in the provided text is"); here it starts the assistant's turn and the model continues it, so
the chat model answers at once. (The smoke run of 31 December 2026 had no prefix: Qwen3-8B
spent its 128 tokens on vt explaining its method and never listed the names.) Changes from
RULER, so nothing needs downloading and every prompt goes through the chat endpoint:
multivalue uses the noise haystack (RULER uses Paul Graham essays), keys are adjective-noun
pairs from the short lists below (RULER uses the wonderwords package), and vt has no few-shot
example.
Scoring is RULER's `string_match_all`: the share of expected values that appear in the answer,
ignoring case (scripts/eval/synthetic/constants.py).

NoLiMa (https://github.com/adobe-research/NoLiMa, data at
https://huggingface.co/datasets/amodaresi/NoLiMa, Adobe Research License, noncommercial
research and teaching only): needles whose question shares almost no words with them, so
finding them takes a step of reasoning ("Actually, Yuki lives next to the Semper Opera House."
answers "Which character has been to Dresden?"). Every needle and question pair of
needle_set.json (58 tests) is one item, with a character, one of NoLiMa's 26 depths and one of
its five long books drawn from the item's seed. The haystack is consecutive lines of the book;
the needle goes at the end of a line, as NoLiMa's BookHaystack does. The prompt is NoLiMa's
task template with its default system prompt, and an answer counts if it contains the
character's name (NoLiMa's "contains" metric, evaluation/async_evaluate.py at commit cb14780).
The data is downloaded by the step and never committed; result files keep test ids, scores
and the models' short answers, not the needles or the books.

Lengths are counted by the server's tokenizer, with the chat template: a prompt for length L
plus the tokens the model may write is at most L.
"""

from __future__ import annotations

import json
import random
import string
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache

RULER_TASKS = ("niah_single_1", "niah_multikey_2", "niah_multivalue", "vt")
RULER_MAX_TOKENS = 128  # RULER's tokens_to_generate for NIAH (30 for vt; 128 is more room)
NOLIMA_MAX_TOKENS = 192  # NoLiMa's model configs (evaluation/model_configs/*.json)

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
NIAH_TEMPLATE = (
    "Some special magic {type_needle_v} are hidden within the following text. Make sure to "
    "memorize it. I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are "
    "all the special magic {type_needle_v} for {query} mentioned in the provided text?"
)
NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
# RULER appends these to the prompt so the model's reply starts with the answer. Here they
# start the assistant's turn, and vLLM continues it (continue_final_message, client.py).
NIAH_PREFIX = "The special magic {type_needle_v} for {query} mentioned in the provided text are"
VT_PREFIX = (
    "Answer: According to the chain(s) of variable assignment in the text above, {num_v} "
    "variables are assigned the value {query}, they are: "
)
VT_TEMPLATE = (
    "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
    "{context}\nQuestion: Find all variables that are assigned the value {query} in the text "
    "above."
)
NOLIMA_SYSTEM = "You are a helpful assistant"  # async_api_connector.py's default
NOLIMA_REPO = "amodaresi/NoLiMa"
NOLIMA_REVISION = "378115b1f136b6ba78f90f78682bc55f70ec3ddd"
NOLIMA_BOOKS = 5
NOLIMA_DEPTHS = 26  # document_depth_percent_intervals in run_config/*.yaml

ADJECTIVES = (
    "ancient amber bitter brave bright calm clever cold cosmic crisp curious damp dark eager "
    "early empty faint fancy fierce fluffy frozen gentle giant golden grumpy hidden hollow "
    "humble icy jolly keen lazy little lively loud lucky mellow misty modern muddy narrow noble "
    "odd orange pale plain proud quick quiet rapid rough round rusty salty scarlet shiny silent "
    "silver sleepy smooth soft spicy steady stormy sturdy sunny swift tall tame tiny velvet "
    "vivid warm wild windy wise wooden young"
).split()
NOUNS = (
    "anchor apple badger basket beacon bicycle blanket bottle bridge bucket cabin camera candle "
    "canyon castle cedar chair cherry cloud comet compass cottage crayon desert dragon drum "
    "eagle engine falcon feather fiddle forest fountain garden glacier guitar hammer harbor "
    "helmet island jacket kettle kitten ladder lantern lemon library lizard magnet meadow "
    "mirror mountain needle notebook ocean orchard otter oyster paddle parrot pebble pencil "
    "pepper piano pillow planet pocket puzzle rabbit radio river rocket saddle sailor scarf "
    "shovel spoon spring statue teapot tiger tower trumpet tunnel turtle umbrella valley violin "
    "wagon walnut whistle window"
).split()


@dataclass
class Item:
    """One test item, fixed across lengths."""

    bench: str  # "ruler" or "nolima"
    task: str  # a RULER task, or a NoLiMa test name
    index: int
    seed: int
    answers: list[str]  # what the answer must contain
    needles: list[str]  # the sentences hidden in the haystack, in order
    depths: list[float]  # where each needle goes, as a share of the haystack (0 to 1)
    question: str = ""  # RULER: the query that goes into the template; NoLiMa: the question
    extra: dict = field(default_factory=dict)  # NoLiMa: book, template; RULER: haystack kind

    @property
    def id(self) -> str:
        return f"{self.task}#{self.index}"

    @property
    def max_tokens(self) -> int:
        return RULER_MAX_TOKENS if self.bench == "ruler" else NOLIMA_MAX_TOKENS


# Scoring


def ruler_score(answer: str, expected: list[str]) -> float:
    """RULER's string_match_all for one item: the share of expected values found in the
    answer, ignoring case. 1.0 when all are there."""
    # BEGIN SOLUTION
    found = sum(1.0 for value in expected if value.lower() in answer.lower())
    return found / len(expected)
    # END SOLUTION


def nolima_score(answer: str, gold: list[str]) -> float:
    """NoLiMa's "contains" metric for one item: 1.0 if any gold answer appears in the
    answer, case-sensitive as in NoLiMa, else 0.0."""
    # BEGIN SOLUTION
    return 1.0 if any(g in answer for g in gold) else 0.0
    # END SOLUTION


def score(item: Item, answer: str) -> float:
    if item.bench == "ruler":
        return ruler_score(answer, item.answers)
    return nolima_score(answer, item.answers)


def effective_context(base: float, by_length: dict[int, float], ratio: float = 0.85) -> dict:
    """The brief's effective context: the length where accuracy falls below `ratio` times the
    short-context score.

    `base` is the accuracy at the short baseline length and `by_length` the accuracy at each
    longer length. Return a dict with:

    - "threshold": ratio x base.
    - "effective": the longest tested length L such that L and every shorter tested length
      score at least the threshold, or None if the shortest tested length already falls
      below it.
    - "holds_at_all": True if every tested length scores at least the threshold, so the
      effective context is at least the longest length tested.

    If the baseline scores 0, there is nothing to stand on: "effective" is None and "note"
    says why.
    """
    # BEGIN SOLUTION
    threshold = ratio * base
    if base <= 0:
        return {
            "threshold": threshold,
            "effective": None,
            "holds_at_all": False,
            "note": "the baseline scored 0",
        }
    effective = None
    for length in sorted(by_length):
        if by_length[length] < threshold:
            break
        effective = length
    lengths = sorted(by_length)
    return {
        "threshold": threshold,
        "effective": effective,
        "holds_at_all": bool(lengths) and effective == lengths[-1],
    }
    # END SOLUTION


# RULER items


def _word(rng: random.Random) -> str:
    return f"{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}"


def _number(rng: random.Random) -> str:
    return str(rng.randint(10**6, 10**7 - 1))  # 7 digits, as RULER


def ruler_items(task: str, n: int, base_seed: int = 42) -> list[Item]:
    """n items of one RULER task, the same every time for the same seed."""
    items = []
    for i in range(n):
        seed = base_seed * 1000 + RULER_TASKS.index(task) * 100 + i
        rng = random.Random(seed)
        # Needle depths from RULER's grid of 40 depths, without repeats.
        grid = [round(d / 39, 4) for d in range(40)]
        if task == "vt":
            names: list[str] = []
            while len(names) < 5:  # five different names, in the order drawn
                name = "".join(rng.choices(string.ascii_uppercase, k=5))
                if name not in names:
                    names.append(name)
            value = str(rng.randint(10000, 99999))
            chain = [f"VAR {names[0]} = {value}"]
            chain += [f"VAR {names[j + 1]} = VAR {names[j]} " for j in range(4)]
            items.append(
                Item(
                    bench="ruler",
                    task=task,
                    index=i,
                    seed=seed,
                    answers=names,
                    needles=chain,
                    depths=sorted(rng.sample(grid, 5)),
                    question=value,
                    extra={"haystack": "noise"},
                )
            )
            continue
        key = _word(rng)
        values = [_number(rng) for _ in range(4 if task == "niah_multivalue" else 1)]
        needles = [NEEDLE.format(type_needle_v="numbers", key=key, value=v) for v in values]
        rng.shuffle(needles)
        items.append(
            Item(
                bench="ruler",
                task=task,
                index=i,
                seed=seed,
                answers=values,
                needles=needles,
                depths=sorted(rng.sample(grid, len(needles))),
                question=key,
                extra={"haystack": "needle" if task == "niah_multikey_2" else "noise"},
            )
        )
    return items


@cache
def _distractor(seed: int, i: int, avoid: str) -> str:
    """The i-th haystack needle of a niah_multikey_2 item: another key, another value."""
    rng = random.Random(f"{seed}-distractor-{i}")
    key = _word(rng)
    while key == avoid:
        key = _word(rng)
    return NEEDLE.format(type_needle_v="numbers", key=key, value=_number(rng))


def insert(units: list[str], needles: list[str], depths: list[float]) -> list[str]:
    """The haystack units with each needle placed at its depth (a share of the units)."""
    out = list(units)
    # From the deepest needle to the shallowest, so earlier insertions don't move later ones.
    for needle, depth in sorted(zip(needles, depths, strict=True), key=lambda p: -p[1]):
        out.insert(round(depth * len(units)), needle)
    return out


def ruler_messages(item: Item, n: int) -> list[dict]:
    """The chat messages of a RULER item with n haystack units."""
    if item.extra["haystack"] == "needle":
        units = [_distractor(item.seed, i, item.question) for i in range(n)]
    else:
        units = [NOISE] * n
    context = "\n".join(insert(units, item.needles, item.depths))
    if item.task == "vt":
        user = VT_TEMPLATE.format(context=context, query=item.question)
        prefix = VT_PREFIX.format(num_v=len(item.answers), query=item.question)
    else:
        template, answer, kind = NIAH_TEMPLATE, NIAH_PREFIX, "numbers"
        if len(item.answers) == 1:  # RULER's wording for a single answer
            template, answer = (
                t.replace("Some", "A").replace("are all", "is").replace("are", "is")
                for t in (template, answer)
            )
            kind = "number"
        user = template.format(type_needle_v=kind, context=context, query=item.question)
        prefix = answer.format(type_needle_v=kind, query=item.question)
    return [{"role": "user", "content": user}, {"role": "assistant", "content": prefix}]


# NoLiMa items


def nolima_tests(needle_set: list[dict]) -> list[dict]:
    """Every (needle, question type, test) of NoLiMa's needle set, filled in as its
    evaluation/run_tests.py fills them: {1}, {2}, ... in the needle and the question become
    the test's input_args."""
    tests = []
    for exp in needle_set:
        for qtype, question in exp["questions"].items():
            for test_id, test in exp["tests"].items():
                needle, q = exp["needle"], question
                for k, arg in enumerate(test["input_args"]):
                    needle = needle.replace("{" + str(k + 1) + "}", arg)
                    q = q.replace("{" + str(k + 1) + "}", arg)
                tests.append(
                    {
                        "name": f"{exp['id']}_{test_id}_{qtype}",
                        "needle": needle,
                        "question": q,
                        "characters": exp.get("character_set") or [],
                        "gold": test.get("gold_answers") or [],
                        "template": exp["task_template"],
                    }
                )
    return tests


def nolima_items(tests: list[dict], n: int | None = None, base_seed: int = 42) -> list[Item]:
    """One item per NoLiMa test (or the first n), each with its character, depth and book."""
    items = []
    for i, test in enumerate(tests[:n] if n else tests):
        seed = base_seed * 1000 + 500 + i
        rng = random.Random(seed)
        needle, question, gold = test["needle"], test["question"], list(test["gold"])
        if "{CHAR}" in needle:
            char = rng.choice(test["characters"])
            needle, question, gold = (
                needle.replace("{CHAR}", char),
                question.replace("{CHAR}", char),
                [char],
            )
        items.append(
            Item(
                bench="nolima",
                task=test["name"],
                index=i,
                seed=seed,
                answers=gold,
                needles=[needle],
                depths=[rng.randrange(NOLIMA_DEPTHS) / (NOLIMA_DEPTHS - 1)],
                question=question,
                extra={"book": 1 + i % NOLIMA_BOOKS, "template": test["template"]},
            )
        )
    return items


def nolima_messages(item: Item, n: int, books: dict[int, list[str]]) -> list[dict]:
    """The chat messages of a NoLiMa item with n lines of its book, starting at a line drawn
    from the item's seed (wrapping round at the end of the book)."""
    lines = books[item.extra["book"]]
    start = random.Random(f"{item.seed}-start").randrange(len(lines))
    units = [lines[(start + j) % len(lines)] for j in range(n)]
    at = round(item.depths[0] * n)
    haystack = "\n".join(units[:at]) + " " + item.needles[0] + "\n" + "\n".join(units[at:])
    user = item.extra["template"].format(haystack=haystack, question=item.question)
    return [{"role": "system", "content": NOLIMA_SYSTEM}, {"role": "user", "content": user}]


@cache
def nolima_data() -> tuple[list[dict], dict[int, list[str]]]:
    """Download NoLiMa's needle set and its five long books (about 6 MB) at the pinned commit,
    into the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    def fetch(name: str) -> str:
        return hf_hub_download(NOLIMA_REPO, name, repo_type="dataset", revision=NOLIMA_REVISION)

    with open(fetch("needlesets/needle_set.json")) as f:
        needle_set = json.load(f)
    books = {}
    for b in range(1, NOLIMA_BOOKS + 1):
        with open(fetch(f"haystack/rand_shuffle_long/rand_book_{b}.txt")) as f:
            books[b] = [line for line in f.read().split("\n") if line.strip()]
    return needle_set, books


# Fitting a prompt to a length


def fit(count: Callable[[int], int], target: int, n0: int, max_calls: int = 16) -> tuple[int, int]:
    """The largest number of haystack units n with count(n) <= target, and count(n).

    count(n) is the prompt's length in tokens with n units; it grows with n. Each guess scales
    the last one by target / count, and bisects once a guess lands outside what is already
    known. It stops when the prompt is within 0.5% (and at least 8 tokens) of the target, or
    when n and n + 1 bracket it.
    """
    slack = max(8, target // 200)
    lo_n, lo_t, hi_n = 0, None, None
    n = max(1, n0)
    for _ in range(max_calls):
        t = count(n)
        if t <= target:
            if n > lo_n:
                lo_n, lo_t = n, t
            if target - t <= slack:
                break
        else:
            hi_n = n if hi_n is None else min(hi_n, n)
        if hi_n is not None and hi_n - lo_n <= 1:
            break
        guess = max(1, round(n * target / max(t, 1)))
        if guess <= lo_n or (hi_n is not None and guess >= hi_n) or guess == n:
            guess = (lo_n + hi_n) // 2 if hi_n is not None else max(lo_n + 1, 2 * n)
        n = guess
    if lo_t is None:
        raise ValueError(f"even {max(lo_n, 1)} haystack unit is longer than {target} tokens")
    return lo_n, lo_t
