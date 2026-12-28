# Same as solution/longdoc.py: nothing to write in this file.
"""Step 6's task: a 300,000-token pile of order records and ten questions about the whole pile.

The records are made up (seeded, so everyone gets the same ones), sorted by date and cut into
52 weekly exports. Every question needs records from across the year: a count, a sum, a most or
a highest. The gold answers are computed from the records in Python.

A plain prompt can only fit the first `KEEP_TOKENS` of the pile, which is January to about
April. `unfair_check` computes each question's answer from that part alone and returns the
questions where it is still the same as the true answer. Those would be unfair to the plain
prompt, so the lab needs that list to be empty.
"""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

SEED = 0
N_ORDERS = 5500
KEEP_TOKENS = 100_000  # what the plain prompt can hold, of a pile of about 300,000
REGIONS = ["EMEA", "North America", "LATAM", "APAC", "India", "Nordics", "Oceania", "Africa"]
PRODUCTS = [
    "desk lamp",
    "standing desk",
    "monitor arm",
    "mechanical keyboard",
    "webcam",
    "headset",
    "laptop stand",
    "usb hub",
    "ergonomic chair",
    "desk mat",
    "cable kit",
    "docking station",
    "wireless mouse",
    "notebook set",
    "whiteboard",
    "air purifier",
    "footrest",
    "speaker",
    "microphone",
    "task light",
]
STATUSES = ["delivered", "delivered", "delivered", "refunded", "cancelled", "pending"]
FIRST = [
    "Alice",
    "Bruno",
    "Chen",
    "Dara",
    "Elif",
    "Farid",
    "Gita",
    "Hugo",
    "Ines",
    "Jonas",
    "Kavya",
    "Liam",
    "Mina",
    "Nadia",
    "Omar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sven",
    "Tariq",
]
LAST = [
    "Moreno",
    "Okafor",
    "Lindqvist",
    "Tanaka",
    "Haddad",
    "Novak",
    "Silva",
    "Kowalski",
    "Rahimi",
    "Dubois",
    "Mensah",
    "Fischer",
    "Costa",
    "Nguyen",
    "Ivanov",
]


@dataclass(frozen=True)
class Order:
    id: str
    date: dt.date
    customer: str
    region: str
    product: str
    qty: int
    unit_price: float
    status: str

    @property
    def total(self) -> float:
        return round(self.qty * self.unit_price, 2)

    def line(self) -> str:
        return (
            f"{self.date.isoformat()} | order {self.id} | customer {self.customer} | "
            f"region {self.region} | {self.product} x{self.qty} @ ${self.unit_price:.2f} | "
            f"total ${self.total:.2f} | status {self.status}"
        )


def make_orders(seed: int = SEED, n: int = N_ORDERS) -> list[Order]:
    """`n` orders over 2026, with more in November and December, sorted by date."""
    rng = random.Random(seed)
    customers = [f"{f} {last}" for f in FIRST for last in LAST][:240]
    price = {p: round(rng.uniform(9, 420), 2) for p in PRODUCTS}
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(365)]
    weights = [1.0 + (1.2 if d.month >= 11 else 0.0) for d in days]
    picked = sorted(rng.choices(days, weights=weights, k=n))
    out = []
    for i, d in enumerate(picked):
        product = rng.choice(PRODUCTS)
        out.append(
            Order(
                id=f"A{100000 + i * 7 + rng.randrange(7)}",
                date=d,
                customer=rng.choice(customers[:60])
                if rng.random() < 0.3
                else rng.choice(customers),
                region=rng.choice(REGIONS),
                product=product,
                qty=rng.choice([1, 1, 1, 2, 2, 3, 5, 10]),
                unit_price=round(price[product] * rng.uniform(0.9, 1.1), 2),
                status=rng.choice(STATUSES),
            )
        )
    return out


def weekly_documents(orders: list[Order]) -> list[str]:
    """The pile as 52 or so text documents, one per ISO week."""
    weeks: dict[int, list[Order]] = defaultdict(list)
    for o in orders:
        weeks[
            min(o.date.isocalendar().week, 52) if o.date.month < 12 or o.date.day < 29 else 52
        ].append(o)
    return [
        f"WEEKLY ORDER EXPORT, week {w} of 2026\n" + "\n".join(o.line() for o in weeks[w])
        for w in sorted(weeks)
    ]


def _most(counter: Counter, strict: bool) -> str:
    """The key with the highest count. On the full pile a tie is an error (the question would be
    ambiguous); on the truncated pile it is broken by name, which only has to be repeatable."""
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    if strict:
        assert len(ranked) < 2 or ranked[0][1] > ranked[1][1], "a tie makes the question ambiguous"
    return ranked[0][0]


QUESTIONS = [
    "How many orders have status refunded?",
    "What is the total value, in dollars, of delivered orders in the region EMEA? "
    "Give it to two decimals.",
    "Which customer placed the most orders?",
    "In which month was the total value of delivered orders highest? Answer with the month's name.",
    "Which product had the most units sold, counting all statuses?",
    "How many different customers ordered a standing desk?",
    "What is the average total of the cancelled orders, in dollars, to two decimals?",
    "How many orders were placed in the last quarter of the year (October to December)?",
    "Which region has the highest share of orders with status refunded? "
    "Answer with the region's name.",
    "What is the id of the order with the largest total value?",
]


def answers(orders: list[Order], strict: bool = True) -> list[str]:
    """The ten answers, computed from `orders`."""
    refunded = sum(o.status == "refunded" for o in orders)
    emea = sum(o.total for o in orders if o.region == "EMEA" and o.status == "delivered")
    by_month: Counter = Counter()
    for o in orders:
        if o.status == "delivered":
            by_month[o.date.strftime("%B")] += o.total
    units: Counter = Counter()
    for o in orders:
        units[o.product] += o.qty
    desk = len({o.customer for o in orders if o.product == "standing desk"})
    cancelled = [o.total for o in orders if o.status == "cancelled"]
    share = {r: 0.0 for r in REGIONS}
    for r in REGIONS:
        rs = [o for o in orders if o.region == r]
        share[r] = sum(o.status == "refunded" for o in rs) / max(len(rs), 1)
    best_region = max(share, key=share.get)
    return [
        str(refunded),
        f"{emea:.2f}",
        _most(Counter(o.customer for o in orders), strict),
        max(by_month, key=by_month.get),
        _most(units, strict),
        str(desk),
        f"{sum(cancelled) / max(len(cancelled), 1):.2f}",
        str(sum(o.date.month >= 10 for o in orders)),
        best_region,
        max(orders, key=lambda o: o.total).id,
    ]


def truncate(docs: list[str], count_tokens, keep_tokens: int = KEEP_TOKENS) -> list[str]:
    """The leading documents that fit in `keep_tokens`: what a plain prompt can hold."""
    kept, used = [], 0
    for d in docs:
        n = count_tokens(d)
        if used + n > keep_tokens:
            break
        kept.append(d)
        used += n
    return kept


def unfair_check(orders: list[Order], docs: list[str], count_tokens) -> dict:
    """Which questions would a plain prompt on the truncated pile still get right by luck?

    The truncated pile is parsed back into orders, the ten answers are computed from them, and
    compared with the true ones. Every question should differ.
    """
    kept = truncate(docs, count_tokens)
    seen = {
        line.split(" | ")[1].removeprefix("order ") for d in kept for line in d.splitlines()[1:]
    }
    part = [o for o in orders if o.id in seen]
    true, partial = answers(orders), answers(part, strict=False)
    return {
        "documents": len(docs),
        "documents_kept": len(kept),
        "orders": len(orders),
        "orders_kept": len(part),
        "same_answer_from_truncated_pile": [
            i + 1 for i, (a, b) in enumerate(zip(true, partial, strict=True)) if a == b
        ],
    }
