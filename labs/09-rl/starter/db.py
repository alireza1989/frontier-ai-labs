# Same as solution/db.py: nothing to write in this file.
"""The database every task runs against: a small shop with customers, products, orders and staff.

`build_db(path, seed)` makes the same schema with different data for each seed. Seed 0 is the
database the agent sees. Two more seeds are used only by the reward (see reward.py), so a query
that copies the reference answer as literals passes on seed 0 and fails on the others.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

COUNTRIES = ["Norway", "Brazil", "Japan", "Kenya", "Canada", "Spain"]
CATEGORIES = ["books", "toys", "garden", "kitchen", "sport"]
DEPTS = ["sales", "support", "engineering", "finance"]
STATUSES = ["shipped", "returned", "cancelled"]
FIRST = ["Ada", "Ben", "Chen", "Dara", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lea"]
LAST = ["Stone", "Reyes", "Okafor", "Sato", "Lindqvist", "Marsh", "Novak", "Haas", "Duarte"]

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT, signup_year INTEGER);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER,
    quantity INTEGER, order_year INTEGER, status TEXT
);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER, manager_id INTEGER
);
"""


def build_db(path: str | Path, seed: int = 0) -> Path:
    path = Path(path)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)
    names = [f"{f} {last}" for f in FIRST for last in LAST]
    rng.shuffle(names)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany(
        "INSERT INTO customers VALUES (?,?,?,?)",
        [(i + 1, names[i], rng.choice(COUNTRIES), rng.randint(2019, 2025)) for i in range(40)],
    )
    con.executemany(
        "INSERT INTO products VALUES (?,?,?,?)",
        [
            (i + 1, f"item-{i + 1}", CATEGORIES[i % len(CATEGORIES)], round(rng.uniform(3, 120), 2))
            for i in range(25)
        ],
    )
    con.executemany(
        "INSERT INTO orders VALUES (?,?,?,?,?,?)",
        [
            (
                i + 1,
                rng.randint(1, 40),
                rng.randint(1, 25),
                rng.randint(1, 6),
                rng.randint(2022, 2025),
                rng.choices(STATUSES, [8, 1, 1])[0],
            )
            for i in range(400)
        ],
    )
    con.executemany(
        "INSERT INTO employees VALUES (?,?,?,?,?)",
        [
            (
                i + 1,
                names[40 + i],
                rng.choice(DEPTS),
                rng.randint(40, 140) * 1000,
                None if i < 4 else rng.randint(1, 4),
            )
            for i in range(30)
        ],
    )
    con.commit()
    con.close()
    return path
