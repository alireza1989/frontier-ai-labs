# Starter version of solution/handbook.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""A handbook for a company that does not exist, and questions about it.

Every name and number is made up from syllables and random digits, so no model has seen
them and none can be guessed. There are 500 facts of four kinds: what each of 80 people
sits at, reports to, leads and wears as a badge; what each of 30 teams may spend, has in
budget and in headcount; what each of 30 products costs and promises; and how many people
fit in each of 30 offices.

Each fact has four statements (paraphrases of one sentence) and two question wordings. The
split is by fact:

- 200 test facts. The model may see their four statements while it trains, and nothing
  else: no question about them, in any wording. Each gets one question, so the
  200 test questions measure whether a statement was learned and can be recalled when
  asked. The question templates are shared with the training questions (wording B is
  used for both), so what is held out is the fact, not the phrasing.
- 300 training facts. They get 400 question-and-answer pairs in all (every one asked in
  wording A, and 100 also in wording B), which teach the model what answering looks like.

So 600 questions: 400 for training and 200 held out, as the brief asks.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

ONSETS = "b br c d dr f g gr h j k kr l m n p pr qu r s st t th tr v w z".split()
VOWELS = "a e i o u ai ea ou".split()
CODAS = ["", "", "n", "r", "l", "s", "x", "th", "m", "k", "rd", "nt"]
SURNAME_ENDS = ["ov", "ek", "ard", "ington", "sen", "oux", "ani", "berg", "well", "ska", "ez"]


def _syllables(rng: random.Random, n: int) -> str:
    return "".join(
        rng.choice(ONSETS) + rng.choice(VOWELS) + (rng.choice(CODAS) if i == n - 1 else "")
        for i in range(n)
    )


class Namer:
    """Hands out invented names, never the same one twice."""

    def __init__(self, rng: random.Random):
        self.rng, self.used = rng, set()

    def _unique(self, make) -> str:
        for _ in range(1000):
            name = make()
            if name not in self.used:
                self.used.add(name)
                return name
        raise RuntimeError("out of names")

    def person(self) -> str:
        r = self.rng
        return self._unique(
            lambda: (
                f"{_syllables(r, 2).capitalize()} "
                f"{_syllables(r, 1).capitalize()}{r.choice(SURNAME_ENDS)}"
            )
        )

    def word(self) -> str:
        return self._unique(lambda: _syllables(self.rng, 3).capitalize())


@dataclass(frozen=True)
class Fact:
    id: int
    kind: str  # the attribute, such as "desk" or "budget"
    subject: str
    answer: str
    statements: tuple[str, ...]  # four paraphrases of the same fact
    questions: tuple[str, ...]  # wording A, wording B


# attribute -> (statement templates, question templates). {S} is the subject, {A} the answer.
TEMPLATES = {
    "desk": (
        (
            "{S} works from desk {A}.",
            "Desk {A} belongs to {S}.",
            "You will find {S} at desk {A}.",
            "The desk assigned to {S} is {A}.",
        ),
        ("Which desk does {S} work from?", "What is the desk number of {S}?"),
    ),
    "manager": (
        (
            "{S} reports to {A}.",
            "{A} is the manager of {S}.",
            "The line manager of {S} is {A}.",
            "Anyone who needs to escalate for {S} goes to {A}.",
        ),
        ("Who does {S} report to?", "Who is the manager of {S}?"),
    ),
    "project": (
        (
            "{S} leads {A}.",
            "{A} is led by {S}.",
            "The project that {S} leads is called {A}.",
            "If you want to join {A}, talk to {S}.",
        ),
        ("Which project does {S} lead?", "What is the name of the project led by {S}?"),
    ),
    "badge": (
        (
            "The badge number of {S} is {A}.",
            "{S} carries badge {A}.",
            "Badge {A} was issued to {S}.",
            "Security lists {S} under badge number {A}.",
        ),
        ("What is the badge number of {S}?", "Which badge was issued to {S}?"),
    ),
    "expense": (
        (
            "The {S} team may spend ${A} on each client dinner.",
            "A client dinner for the {S} team is capped at ${A}.",
            "For the {S} team, the limit per client dinner is ${A}.",
            "The {S} team's dinner allowance for a client is ${A}.",
        ),
        (
            "How much may the {S} team spend on a client dinner?",
            "What is the client dinner limit for the {S} team?",
        ),
    ),
    "budget": (
        (
            "The {S} team has a yearly budget of ${A} million.",
            "${A} million is the annual budget of the {S} team.",
            "Each year the {S} team is given ${A} million to spend.",
            "The {S} team's budget for the year is ${A} million.",
        ),
        (
            "What is the yearly budget of the {S} team, in millions of dollars?",
            "How many millions of dollars does the {S} team get each year?",
        ),
    ),
    "headcount": (
        (
            "The {S} team has {A} people.",
            "{A} people work in the {S} team.",
            "The headcount of the {S} team is {A}.",
            "There are {A} staff in the {S} team.",
        ),
        ("How many people are in the {S} team?", "What is the headcount of the {S} team?"),
    ),
    "price": (
        (
            "A seat of {S} costs ${A} a month.",
            "{S} is priced at ${A} per seat per month.",
            "The monthly price of one {S} seat is ${A}.",
            "For {S}, each seat is billed ${A} every month.",
        ),
        (
            "How much does one seat of {S} cost per month?",
            "What is the monthly price of a {S} seat?",
        ),
    ),
    "uptime": (
        (
            "{S} is promised to be up {A} percent of the time.",
            "The uptime guarantee for {S} is {A} percent.",
            "Our service level for {S} is {A} percent uptime.",
            "Customers of {S} are guaranteed {A} percent availability.",
        ),
        ("What uptime percentage is promised for {S}?", "What is the uptime guarantee for {S}?"),
    ),
    "capacity": (
        (
            "The {S} office fits {A} people.",
            "{A} people can work in the {S} office.",
            "The capacity of the {S} office is {A}.",
            "No more than {A} people may be in the {S} office.",
        ),
        ("How many people fit in the {S} office?", "What is the capacity of the {S} office?"),
    ),
}


def build(seed: int = 0) -> list[Fact]:
    """The 500 facts, the same on every call with the same seed."""
    rng = random.Random(seed)
    names = Namer(rng)
    rows: list[tuple[str, str, str]] = []  # kind, subject, answer

    def number(lo: int, hi: int, used: set) -> int:
        while True:
            n = rng.randint(lo, hi)
            if n not in used and n % 10 != 0:
                used.add(n)
                return n

    used: dict[str, set] = {k: set() for k in TEMPLATES}
    people = [names.person() for _ in range(80)]
    for p in people:
        letter = rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ")
        desk = f"{letter}{rng.randint(1, 9)}-{number(1000, 9999, used['desk'])}"
        rows.append(("desk", p, desk))
        rows.append(("manager", p, names.person()))
        rows.append(("project", p, f"Project {names.word()}"))
        rows.append(("badge", p, str(number(10000, 99999, used["badge"]))))
    for _ in range(30):
        team = names.word()
        rows.append(("expense", team, str(number(120, 990, used["expense"]))))
        rows.append(("budget", team, f"{rng.randint(1, 9)}.{number(11, 99, set())}"))
        rows.append(("headcount", team, f"{number(210, 4990, used['headcount']):,}"))
    for _ in range(30):
        product = names.word()
        rows.append(("price", product, str(number(11, 499, used["price"]))))
        rows.append(("uptime", product, f"99.{number(101, 999, used['uptime'])}"))
    for _ in range(30):
        rows.append(("capacity", names.word(), f"{number(61, 1990, used['capacity']):,}"))
    facts = []
    for i, (kind, subject, answer) in enumerate(rows):
        statements, questions = TEMPLATES[kind]
        fill = {"S": subject, "A": answer}
        facts.append(
            Fact(
                i,
                kind,
                subject,
                answer,
                tuple(t.format(**fill) for t in statements),
                tuple(t.format(**fill) for t in questions),
            )
        )
    return facts


@dataclass(frozen=True)
class QA:
    fact_id: int
    question: str
    answer: str  # the short answer, which a reply must contain
    sentence: str  # a full-sentence answer, used when training


def split(facts: list[Fact], seed: int = 0) -> tuple[list[QA], list[QA], set[int]]:
    """(training questions, test questions, ids of the test facts). See the module docstring."""
    rng = random.Random(seed + 1)
    order = list(range(len(facts)))
    rng.shuffle(order)
    test_ids = set(order[:200])
    train_ids = order[200:]
    test = [
        QA(i, facts[i].questions[1], facts[i].answer, facts[i].statements[0])
        for i in sorted(test_ids)
    ]
    train = [
        QA(i, facts[i].questions[0], facts[i].answer, facts[i].statements[0]) for i in train_ids
    ]
    # 100 of the 300 training facts are also asked in wording B: 300 + 100 = 400 pairs.
    train += [
        QA(i, facts[i].questions[1], facts[i].answer, facts[i].statements[0])
        for i in train_ids[:100]
    ]
    return train, test, test_ids


def normalise(text: str) -> str:
    return re.sub(r"[\s]+", " ", text.lower().replace(",", "").replace("$", "")).strip()


def is_correct(reply: str, answer: str) -> bool:
    """Does the reply contain the answer as a whole word or number? Case and commas ignored."""
    raise NotImplementedError("TODO: write is_correct, see its docstring")
