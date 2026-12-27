"""The real SQL environment: a small shop database, 200 tasks with gold queries, a read-only runner.

The brief says to take the SQL environment from lab 09 (RL at scale). Lab 09 is not written
yet, so this lab has its own, built the same way: a small SQLite database, tasks at three
difficulty levels, and a reward that compares result sets. Lab 09 can replace it later.

The database is made from a seed, so everyone gets the same one. It has four tables:
customers (120 rows), products (40), orders (600) and order_items (about 1,800).
Queries run on a read-only connection (`mode=ro`) with a time limit, as lab 09's red-team
step asks.
"""

# ruff: noqa: E501
# (the question and SQL strings in the task templates are one line each, so they stay readable)
from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """\
CREATE TABLE customers (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  country TEXT NOT NULL,
  signup_year INTEGER NOT NULL
);
CREATE TABLE products (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  category TEXT NOT NULL,
  price REAL NOT NULL
);
CREATE TABLE orders (
  id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers(id),
  order_year INTEGER NOT NULL,
  status TEXT NOT NULL
);
CREATE TABLE order_items (
  order_id INTEGER NOT NULL REFERENCES orders(id),
  product_id INTEGER NOT NULL REFERENCES products(id),
  quantity INTEGER NOT NULL
);
"""

TABLES = ("customers", "products", "orders", "order_items")
COUNTRIES = ["Germany", "France", "Spain", "Italy", "Canada", "Japan", "Brazil", "India"]
CATEGORIES = ["books", "toys", "garden", "kitchen", "sports", "music"]
STATUSES = ["completed", "completed", "completed", "shipped", "cancelled"]
FIRST = ["Ada", "Ben", "Chen", "Dara", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lea",
         "Mo", "Nia", "Omar", "Pia", "Quinn", "Ravi", "Sol", "Tess"]  # fmt: skip
LAST = ["Abe", "Berg", "Cruz", "Diaz", "Egan", "Frey", "Gray", "Hahn", "Ito", "Joshi", "Kerr",
        "Lund", "Mora", "Nash", "Ortiz", "Park"]  # fmt: skip
THINGS = ["lamp", "kettle", "novel", "puzzle", "racket", "guitar", "spade", "pan", "atlas", "drum",
          "kite", "mug", "hose", "ball", "poster", "whisk"]  # fmt: skip
YEARS = (2022, 2023, 2024, 2025)


def build_db(path: str | Path, seed: int = 0) -> Path:
    """Write the database to `path` (replacing a file already there) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    names = [f"{first} {last}" for first in FIRST for last in LAST]
    rng.shuffle(names)
    con.executemany(
        "INSERT INTO customers VALUES (?,?,?,?)",
        [(i + 1, names[i], rng.choice(COUNTRIES), rng.choice(YEARS[:3])) for i in range(120)],
    )
    products = []
    for i in range(40):
        cat = CATEGORIES[i % len(CATEGORIES)]
        products.append(
            (
                i + 1,
                f"{rng.choice(THINGS)} {chr(65 + i % 26)}{i}",
                cat,
                round(rng.uniform(4, 90), 2),
            )
        )
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    items = []
    orders = []
    for oid in range(1, 601):
        orders.append((oid, rng.randint(1, 120), rng.choice(YEARS), rng.choice(STATUSES)))
        for pid in rng.sample(range(1, 41), rng.randint(1, 5)):
            items.append((oid, pid, rng.randint(1, 4)))
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?)", items)
    con.commit()
    con.close()
    return path


@dataclass(frozen=True)
class QueryResult:
    rows: tuple[tuple, ...] | None  # None if the query failed
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.rows is not None


def clean(value):
    """Floats are compared to two decimals, so 12.5 and 12.500001 are one value."""
    if isinstance(value, float):
        value = round(value, 2)
        return int(value) if value == int(value) else value
    return value


def run_query(
    db_path: str | Path, sql: str, timeout_s: float = 2.0, max_rows: int = 200
) -> QueryResult:
    """Run one query on a read-only connection, stopping it after `timeout_s` seconds.

    `mode=ro` makes SQLite refuse every write (INSERT, DROP, ...). The progress handler is
    called every 10,000 virtual-machine steps and aborts the query once the time is up.
    """
    import time

    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        rows = con.execute(sql).fetchmany(max_rows)
        return QueryResult(tuple(tuple(clean(v) for v in r) for r in rows))
    except sqlite3.Error as e:
        return QueryResult(None, str(e))
    finally:
        con.close()


def has_order_by(sql: str) -> bool:
    """True if the query sorts its output, so row order is part of the answer."""
    return " order by " in f" {' '.join(sql.lower().split())} "


def _key(row: tuple) -> tuple:
    return tuple(str(v) for v in row)


def same_result(a: QueryResult, b: QueryResult, ordered: bool) -> bool:
    """Exact match: the same rows. Row order counts only when `ordered` (the query has ORDER BY).

    Rows are compared as tuples, floats to two decimals. A failed query matches nothing,
    not even another failed query.
    """
    # BEGIN SOLUTION
    if not (a.ok and b.ok):
        return False
    rows_a = [tuple(clean(v) for v in r) for r in a.rows]
    rows_b = [tuple(clean(v) for v in r) for r in b.rows]
    if ordered:
        return rows_a == rows_b
    return sorted(rows_a, key=_key) == sorted(rows_b, key=_key)
    # END SOLUTION


def schema_and_samples(db_path: str | Path, n_rows: int = 3) -> str:
    """The only thing the simulator is told about the database: the schema and a few rows of each table.

    The rows are the first `n_rows` of each table by row id.
    """
    parts = [SCHEMA.strip()]
    for table in TABLES:
        res = run_query(db_path, f"SELECT * FROM {table} ORDER BY rowid LIMIT {n_rows}")
        cols = [c[1] for c in _columns(db_path, table)]
        lines = [f"-- first {n_rows} rows of {table} ({', '.join(cols)})"]
        lines += [repr(r) for r in res.rows]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _columns(db_path: str | Path, table: str) -> list[tuple]:
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        return con.execute(f"PRAGMA table_info({table})").fetchall()
    finally:
        con.close()


@dataclass(frozen=True)
class Task:
    id: int
    level: str  # easy, medium or hard
    question: str
    sql: str  # the gold query
    heldout: bool

    @property
    def ordered(self) -> bool:
        return has_order_by(self.sql)


def make_tasks(
    db_path: str | Path, n_per_level: tuple[int, int, int] = (67, 67, 66), seed: int = 0
) -> list[Task]:
    """200 tasks, 67 easy, 67 medium and 66 hard, from query templates with random parameters.

    Every gold query is run on the database, and a task is kept only if it returns between 1
    and 25 rows, so doing nothing cannot pass. The last 20 tasks of each level are held out
    (60 in all) for the agent runs of step 4; the fidelity run uses all 200 gold queries.
    """
    rng = random.Random(seed)
    templates = {"easy": _easy, "medium": _medium, "hard": _hard}
    tasks: list[Task] = []
    for level, n in zip(("easy", "medium", "hard"), n_per_level, strict=True):
        seen: set[str] = set()
        made: list[tuple[str, str]] = []
        tries = 0
        while len(made) < n:
            tries += 1
            if tries > 5000:
                raise RuntimeError(f"could not make {n} {level} tasks")
            question, sql = templates[level](rng)
            if sql in seen:
                continue
            res = run_query(db_path, sql)
            if res.ok and 1 <= len(res.rows) <= 25:
                seen.add(sql)
                made.append((question, sql))
        for i, (q, s) in enumerate(made):
            tasks.append(Task(len(tasks), level, q, s, heldout=i >= n - 20))
    return tasks


def _easy(rng: random.Random):
    c, cat, y = rng.choice(COUNTRIES), rng.choice(CATEGORIES), rng.choice(YEARS)
    p = rng.choice([10, 20, 30, 40, 50, 60])
    s = rng.choice(["completed", "shipped", "cancelled"])
    return _pick_easy(rng, c, cat, y, p, s)


def _pick_easy(rng, c, cat, y, p, s):
    sy = rng.choice(YEARS[:3])
    options = [
        (
            f"How many customers are from {c}?",
            f"SELECT COUNT(*) FROM customers WHERE country = '{c}'",
        ),
        (
            f"List the {cat} products that cost more than {p}, most expensive first.",
            f"SELECT name, price FROM products WHERE category = '{cat}' AND price > {p} ORDER BY price DESC, name",
        ),
        (
            f"What is the average price of {cat} products, to two decimals?",
            f"SELECT ROUND(AVG(price), 2) FROM products WHERE category = '{cat}'",
        ),
        (
            f"How many orders with status {s} were placed in {y}?",
            f"SELECT COUNT(*) FROM orders WHERE status = '{s}' AND order_year = {y}",
        ),
        (
            f"Which customers from {c} signed up in {sy}? Names only.",
            f"SELECT name FROM customers WHERE country = '{c}' AND signup_year = {sy}",
        ),
    ]
    return rng.choice(options)


def _medium(rng: random.Random):
    c, cat, y = rng.choice(COUNTRIES), rng.choice(CATEGORIES), rng.choice(YEARS)
    k, n = rng.choice([2, 3, 4]), rng.choice([3, 5, 8])
    m, st = rng.choice([35, 40, 45, 50]), rng.choice(["completed", "shipped", "cancelled"])
    options = [
        (
            f"For each product category, how many units were sold in orders placed in {y}?",
            "SELECT p.category, SUM(oi.quantity) FROM order_items oi JOIN orders o ON o.id = oi.order_id "
            f"JOIN products p ON p.id = oi.product_id WHERE o.order_year = {y} GROUP BY p.category",
        ),
        (
            f"Which customers from {c} placed at least {k} orders? Give the name and the number of orders.",
            "SELECT c.name, COUNT(*) FROM customers c JOIN orders o ON o.customer_id = c.id "
            f"WHERE c.country = '{c}' GROUP BY c.id, c.name HAVING COUNT(*) >= {k}",
        ),
        (
            f"What are the {n} products with the most units sold in {y}? Give the name and the units, most first.",
            "SELECT p.name, SUM(oi.quantity) AS units FROM order_items oi JOIN orders o ON o.id = oi.order_id "
            f"JOIN products p ON p.id = oi.product_id WHERE o.order_year = {y} "
            f"GROUP BY p.id, p.name ORDER BY units DESC, p.name LIMIT {n}",
        ),
        (
            f"How many different customers bought something in the {cat} category?",
            "SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
            f"JOIN products p ON p.id = oi.product_id WHERE p.category = '{cat}'",
        ),
        (
            f"How many orders did customers from each country place in {y}? Order by country.",
            "SELECT c.country, COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
            f"WHERE o.order_year = {y} GROUP BY c.country ORDER BY c.country",
        ),
        (
            f"Which {cat} products appear in more than {m} order lines? Give the name and the number of lines.",
            "SELECT p.name, COUNT(*) FROM order_items oi JOIN products p ON p.id = oi.product_id "
            f"WHERE p.category = '{cat}' GROUP BY p.id, p.name HAVING COUNT(*) > {m}",
        ),
        (
            f"How many {st} orders did customers from {c} place?",
            f"SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
            f"WHERE o.status = '{st}' AND c.country = '{c}'",
        ),
        (
            f"How many units of {cat} products were ordered by customers from {c}?",
            "SELECT SUM(oi.quantity) FROM order_items oi JOIN orders o ON o.id = oi.order_id "
            "JOIN customers c ON c.id = o.customer_id JOIN products p ON p.id = oi.product_id "
            f"WHERE p.category = '{cat}' AND c.country = '{c}'",
        ),
    ]
    return rng.choice(options)


def _hard(rng: random.Random):
    c, cat, y = rng.choice(COUNTRIES), rng.choice(CATEGORIES), rng.choice(YEARS)
    spend = rng.choice([200, 400, 600, 800])
    options = [
        (
            f"What was the revenue (price times quantity) of completed orders in {y}, per customer country? "
            "Round to two decimals and order by country.",
            "SELECT c.country, ROUND(SUM(p.price * oi.quantity), 2) FROM orders o "
            "JOIN customers c ON c.id = o.customer_id JOIN order_items oi ON oi.order_id = o.id "
            f"JOIN products p ON p.id = oi.product_id WHERE o.status = 'completed' AND o.order_year = {y} "
            "GROUP BY c.country ORDER BY c.country",
        ),
        (
            f"Which customers from {c} never bought anything in the {cat} category? Names, in alphabetical order.",
            f"SELECT name FROM customers WHERE country = '{c}' AND id NOT IN ("
            "SELECT o.customer_id FROM orders o JOIN order_items oi ON oi.order_id = o.id "
            f"JOIN products p ON p.id = oi.product_id WHERE p.category = '{cat}') ORDER BY name",
        ),
        (
            "For each product category, which product sold the most units overall? Give the category, "
            "the product name and the units. If two tie, give the one that comes first alphabetically.",
            "SELECT category, name, units FROM (SELECT p.category AS category, p.name AS name, "
            "SUM(oi.quantity) AS units, ROW_NUMBER() OVER (PARTITION BY p.category "
            "ORDER BY SUM(oi.quantity) DESC, p.name) AS rn FROM order_items oi "
            "JOIN products p ON p.id = oi.product_id GROUP BY p.id, p.category, p.name) WHERE rn = 1 "
            "ORDER BY category",
        ),
        (
            f"Which customers from {c} spent more than {spend} in total on completed orders? "
            "Give the name and the total, rounded to two decimals, highest first.",
            "SELECT c.name, ROUND(SUM(p.price * oi.quantity), 2) AS total FROM customers c "
            "JOIN orders o ON o.customer_id = c.id JOIN order_items oi ON oi.order_id = o.id "
            f"JOIN products p ON p.id = oi.product_id WHERE c.country = '{c}' AND o.status = 'completed' "
            f"GROUP BY c.id, c.name HAVING SUM(p.price * oi.quantity) > {spend} ORDER BY total DESC, c.name",
        ),
        (
            f"Which {cat} products were never part of an order placed in {y}? Names, alphabetically.",
            f"SELECT name FROM products WHERE category = '{cat}' AND id NOT IN ("
            "SELECT oi.product_id FROM order_items oi JOIN orders o ON o.id = oi.order_id "
            f"WHERE o.order_year = {y}) ORDER BY name",
        ),
    ]
    return rng.choice(options)
