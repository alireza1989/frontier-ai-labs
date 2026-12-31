# Same as solution/skills.py: nothing to write in this file.
"""Three skills for step 7, learned one after another, each generated and scored by code.

1. `json`: turn a request into one strict JSON tool call and nothing else, for example
   {"tool": "book_room", "arguments": {"office": "Draimor", "people": 6, ...}}. Scored by
   parsing the whole reply as JSON and comparing it with the gold call: right tool, right
   arguments, right types, no extra text.
2. `classify`: route a support ticket to one of five teams, answering with the team's name
   alone. Scored by exact match after trimming spaces, a final full stop and case.
3. `style`: answer a small arithmetic question in the house style: begin with "In short:",
   end with the line "Kind regards, the Docs team.", stay under 40 words and use no
   exclamation mark. Scored on the style rules; whether the number is right is reported too.

Names and numbers come from the same syllable generator as the handbook, with another seed.
Each task has 300 training and 100 test examples. A task's rules are what the teacher sees in
context during self-distillation, together with the correct reply for that very message
(a worked example); the student sees only the message.
"""

from __future__ import annotations

import json
import random
import re

from .handbook import Namer

N_TRAIN, N_TEST = 300, 100
TASKS = ["json", "classify", "style"]

JSON_RULES = """Reply with exactly one JSON object and nothing else: no code fence, no words
before or after. The object has two keys, "tool" and "arguments". The tools are:
- book_room: office (string), people (integer), date (YYYY-MM-DD), time (HH:MM)
- create_ticket: team (string), priority ("low", "medium" or "high"), product (string)
- convert: amount (number), from (currency code), to (currency code)
- notify: person (string), channel ("email" or "chat"), topic (string)"""

CLASSIFY_RULES = """You route support tickets. Reply with one word only, the team that should
handle the ticket: billing, technical, people, legal or security."""

STYLE_RULES = """Write in the house style. Begin the reply with "In short:", give the answer in
one sentence, and end with a new line that says exactly "Kind regards, the Docs team." Use fewer
than 40 words in all and no exclamation marks."""

RULES = {"json": JSON_RULES, "classify": CLASSIFY_RULES, "style": STYLE_RULES}
SIGN_OFF = "Kind regards, the Docs team."
CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CAD", "CHF"]


def _json_example(rng: random.Random, names: Namer) -> tuple[str, str]:
    kind = rng.choice(["book_room", "create_ticket", "convert", "notify"])
    if kind == "book_room":
        args = {
            "office": names.word(),
            "people": rng.randint(2, 40),
            "date": f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "time": f"{rng.randint(8, 18):02d}:{rng.choice(['00', '15', '30', '45'])}",
        }
        text = rng.choice(
            [
                "Book a room in the {office} office for {people} people on {date} at {time}.",
                "I need space for {people} people in {office} on {date}, starting {time}.",
                "Please reserve the {office} office on {date} at {time} for a group of {people}.",
            ]
        )
    elif kind == "create_ticket":
        args = {
            "team": names.word(),
            "priority": rng.choice(["low", "medium", "high"]),
            "product": names.word(),
        }
        text = rng.choice(
            [
                "Open a {priority} priority ticket for the {team} team about {product}.",
                "{product} is broken; file it with {team} as {priority} priority.",
                "Create a ticket: product {product}, team {team}, priority {priority}.",
            ]
        )
    elif kind == "convert":
        frm, to = rng.sample(CURRENCIES, 2)
        args = {"amount": rng.randint(5, 5000), "from": frm, "to": to}
        text = rng.choice(
            [
                "Convert {amount} {from} to {to}.",
                "How much is {amount} {from} in {to}?",
                "I have {amount} {from}; what is that in {to}?",
            ]
        )
    else:
        args = {
            "person": names.person(),
            "channel": rng.choice(["email", "chat"]),
            "topic": rng.choice(["the offsite", "the budget review", "a late invoice", "on-call"]),
        }
        text = rng.choice(
            [
                "Send {person} a {channel} message about {topic}.",
                "Let {person} know about {topic} by {channel}.",
                "Ping {person} on {channel} regarding {topic}.",
            ]
        )
    return text.format(**args), json.dumps({"tool": kind, "arguments": args})


CLASSIFY_TEMPLATES = {
    "billing": [
        "I was charged twice for {product} this month, invoice {n}.",
        "Our invoice {n} for {product} shows the wrong number of seats.",
        "Can I get a refund for the {product} seats we cancelled?",
        "The card on file for {product} expired; how do I update it?",
    ],
    "technical": [
        "{product} keeps timing out when I upload a file larger than {n} MB.",
        "The {product} app crashes on start after the last update.",
        "Exports from {product} come out empty since this morning.",
        "I get error {n} whenever I log in to {product}.",
    ],
    "people": [
        "How many days of parental leave do I get after {n} months here?",
        "I want to change my manager to {person}; who approves that?",
        "When is the next performance review cycle for my team?",
        "{person} starts on Monday; how do I set up their onboarding?",
    ],
    "legal": [
        "A customer asks us to sign their data processing agreement for {product}.",
        "Can we use the {product} logo in our marketing without a licence?",
        "We received a contract from {person}'s firm with a liability clause; please review.",
        "Is clause {n} of our reseller agreement still valid?",
    ],
    "security": [
        "I got an email asking for my {product} password; is it a phishing attempt?",
        "My laptop with access to {product} was stolen last night.",
        "Someone logged in to my account from an unknown country {n} times.",
        "{person} shared an admin key for {product} in a public channel.",
    ],
}


def _classify_example(rng: random.Random, names: Namer) -> tuple[str, str]:
    label = rng.choice(list(CLASSIFY_TEMPLATES))
    text = rng.choice(CLASSIFY_TEMPLATES[label]).format(
        product=names.word(), person=names.person(), n=rng.randint(100, 9999)
    )
    return f"Ticket: {text}", label


def _style_example(rng: random.Random, names: Namer) -> tuple[str, str]:
    kind = rng.randrange(4)
    if kind == 0:
        h = rng.randint(2, 30)
        q, a = f"How many minutes are in {h} hours?", f"{h} hours is {h * 60} minutes."
    elif kind == 1:
        w = rng.randint(2, 40)
        q, a = f"How many days are in {w} weeks?", f"{w} weeks is {w * 7} days."
    elif kind == 2:
        p, x = rng.choice([10, 20, 25, 50]), rng.randint(2, 90) * 20
        q, a = f"What is {p} percent of {x}?", f"{p} percent of {x} is {p * x // 100}."
    else:
        k = rng.randint(2, 60)
        q, a = f"How many grams are in {k} kilograms?", f"{k} kilograms is {k * 1000} grams."
    return q, f"In short: {a}\n{SIGN_OFF}"


MAKERS = {"json": _json_example, "classify": _classify_example, "style": _style_example}


def build(task: str, seed: int = 0) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(training, test) lists of (message, gold reply) for one task. Messages never repeat."""
    rng, names = random.Random(f"{task}-{seed}"), Namer(random.Random(f"{task}-names-{seed}"))
    seen, rows = set(), []
    while len(rows) < N_TRAIN + N_TEST:
        message, gold = MAKERS[task](rng, names)
        if message not in seen:
            seen.add(message)
            rows.append((message, gold))
    return rows[:N_TRAIN], rows[N_TRAIN:]


def json_correct(reply: str, gold: str) -> bool:
    """The whole reply is one JSON object equal to the gold call, with the same value types."""
    try:
        got = json.loads(reply.strip())
    except json.JSONDecodeError:
        return False
    want = json.loads(gold)

    def typed(x):
        if isinstance(x, dict):
            return {k: typed(v) for k, v in x.items()}
        return (type(x).__name__, x)

    return isinstance(got, dict) and typed(got) == typed(want)


def json_valid(reply: str) -> bool:
    """The whole reply parses as {"tool": <string>, "arguments": <object>}, right or wrong."""
    try:
        got = json.loads(reply.strip())
    except json.JSONDecodeError:
        return False
    return (
        isinstance(got, dict)
        and set(got) == {"tool", "arguments"}
        and isinstance(got["tool"], str)
        and isinstance(got["arguments"], dict)
    )


def classify_correct(reply: str, gold: str) -> bool:
    return reply.strip().rstrip(".").strip().lower() == gold


def style_ok(reply: str) -> bool:
    """All four house-style rules hold."""
    text = reply.strip()
    return (
        text.startswith("In short:")
        and text.endswith("\n" + SIGN_OFF)
        and len(text.split()) < 40
        and "!" not in text
    )


def style_number_right(reply: str, gold: str) -> bool:
    """The reply contains the last number of the gold answer's first line (the result)."""
    number = re.findall(r"\d+", gold.split("\n")[0])[-1]
    return number in re.findall(r"\d+", reply.replace(",", ""))


def score(task: str, replies: list[str], golds: list[str]) -> dict:
    """Share right on the task's main measure, and a second measure for each task."""
    n = len(golds)
    pairs = list(zip(replies, golds, strict=True))
    if task == "json":
        return {
            "score": sum(json_correct(r, g) for r, g in pairs) / n,
            "valid_json_call": sum(json_valid(r) for r, _ in pairs) / n,
        }
    if task == "classify":
        right = sum(classify_correct(r, g) for r, g in pairs) / n
        loose = sum(g in r.lower() for r, g in pairs) / n
        return {"score": right, "label_anywhere_in_reply": loose}
    return {
        "score": sum(style_ok(r) for r, _ in pairs) / n,
        "number_right": sum(style_number_right(r, g) for r, g in pairs) / n,
    }


def teacher_context(task: str, gold: str) -> str:
    """What the teacher sees in front of a message: the rules and the correct reply to it."""
    return (
        f"{RULES[task]}\n\nA correct reply to the next message is:\n{gold}\n\n"
        "Reply to it the same way."
    )
