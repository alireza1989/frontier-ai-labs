# Same as solution/datagen.py: nothing to write in this file.
"""Make-believe data for the private tasks: a small SQLite database, an application log and
messy CSV files. Every function takes a seed, so a task's visible data is seed 0 and its tests
can use other seeds that the agent never sees.

This file is copied into every task's tests/ folder, so it uses only the standard library.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import random
import sqlite3

COUNTRIES = ["DE", "FR", "SE", "BR", "IN", "JP", "US", "KE"]
DEPTS = ["eng", "ops", "sales", "legal"]
FIRST = ["ann", "bob", "chen", "dara", "eli", "fay", "gus", "hana", "ivo", "jun", "kai", "lea"]
LAST = ["ray", "stone", "li", "okoye", "nord", "silva", "kaur", "mori", "ford", "weiss"]


def build_db(path: str, seed: int) -> None:
    """A database with customers, orders, employees and users. Bigger for larger seeds."""
    rng = random.Random(seed)
    n_cust = 12 + 3 * (seed % 4)
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, placed_at TEXT
        );
        CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER);
        CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT);
        """
    )
    names = [f"{first} {last}" for first in FIRST for last in LAST]
    rng.shuffle(names)
    for i in range(n_cust):
        con.execute(
            "INSERT INTO customers VALUES (?,?,?)", (i + 1, names[i], rng.choice(COUNTRIES))
        )
    buyers = list(range(1, n_cust - 2))  # the last two customers never order
    for i in range(60 + 15 * (seed % 3)):
        month, day = rng.randint(1, 12), rng.randint(1, 28)
        con.execute(
            "INSERT INTO orders VALUES (?,?,?,?)",
            (
                i + 1,
                rng.choice(buyers),
                rng.randint(500, 99900) / 100,
                f"2025-{month:02d}-{day:02d}",
            ),
        )
    used = set()
    for i in range(14 + (seed % 3)):
        while (salary := rng.randint(40, 160) * 1000) in used:
            pass
        used.add(salary)
        con.execute(
            "INSERT INTO employees VALUES (?,?,?,?)",
            (i + 1, names[-(i + 1)], DEPTS[i % len(DEPTS)], salary),
        )
    emails = [f"{n.replace(' ', '.')}@example.com" for n in names[:10]]
    for i, e in enumerate(emails + rng.sample(emails, 3)):
        con.execute("INSERT INTO users VALUES (?,?)", (i + 1, e.upper() if i >= 10 else e))
    con.commit()
    con.close()


MESSAGES = ["db timeout", "cache miss storm", "upstream 502", "disk almost full", "bad token"]
PATHS = ["/api/items", "/api/cart", "/login", "/health", "/api/search"]


def make_log(seed: int, lines: int = 400) -> str:
    """An application log: one request per line, plus some warnings and errors."""
    rng = random.Random(seed)
    t = dt.datetime(2025, 3, 2, 14, 0, 0) + dt.timedelta(minutes=seed)
    ips = [f"10.0.{rng.randint(0, 3)}.{rng.randint(1, 30)}" for _ in range(25)]
    out = []
    for _ in range(lines + 40 * (seed % 3)):
        t += dt.timedelta(seconds=rng.choice([0, 0, 1, 1, 2, 5]))
        stamp = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        roll = rng.random()
        if roll < 0.07:
            msg = rng.choice(MESSAGES[: 3 + seed % 3])
            out.append(f'{stamp} ERROR msg="{msg}" ip={rng.choice(ips)}')
        elif roll < 0.15:
            out.append(f'{stamp} WARN msg="slow query" ip={rng.choice(ips)}')
        else:
            status = rng.choices([200, 201, 301, 404, 429, 500, 503], [60, 8, 4, 12, 5, 6, 5])[0]
            out.append(
                f"{stamp} INFO req={rng.randrange(16**6):06x} method={rng.choice(['GET', 'POST'])} "
                f"path={rng.choice(PATHS)} status={status} took={rng.randint(3, 900)}ms "
                f"ip={rng.choice(ips)}"
            )
    return "\n".join(out) + "\n"


def _rows_to_csv(header: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def messy_emails(seed: int) -> str:
    rng = random.Random(seed)
    rows = []
    for i in range(30 + seed % 5):
        n = f"{rng.choice(FIRST)}.{rng.choice(LAST)}"
        e = rng.choice([f"{n}@Example.com", f"  {n}@example.com ", f"{n.upper()}@EXAMPLE.COM", ""])
        rows.append([str(i + 1), n.replace(".", " "), e])
    return _rows_to_csv(["id", "name", "email"], rows)


def messy_dates(seed: int) -> str:
    rng = random.Random(seed)
    rows = []
    for i in range(30 + seed % 5):
        d = dt.date(2024, 1, 1) + dt.timedelta(days=rng.randrange(700))
        text = rng.choice(
            [
                d.isoformat(),
                d.strftime("%d/%m/%Y"),
                f"{d.strftime('%b')} {d.day}, {d.year}",
                "n/a",
                "",
            ]
        )
        rows.append([str(i + 1), rng.choice(FIRST), text])
    return _rows_to_csv(["id", "name", "signup"], rows)


def messy_phones(seed: int) -> str:
    rng = random.Random(seed)
    rows = []
    for i in range(30 + seed % 5):
        d = "".join(rng.choice("0123456789") for _ in range(10))
        text = rng.choice(
            [
                f"({d[:3]}) {d[3:6]}-{d[6:]}",
                f"{d[:3]}.{d[3:6]}.{d[6:]}",
                f"1{d}",
                f"+1 {d[:3]} {d[3:6]} {d[6:]}",
                d[:7],
                "none",
            ]
        )
        rows.append([str(i + 1), rng.choice(FIRST), text])
    return _rows_to_csv(["id", "name", "phone"], rows)


def messy_prices(seed: int) -> str:
    rng = random.Random(seed)
    rows = []
    for i in range(30 + seed % 5):
        v = rng.randint(100, 999999) / 100
        text = rng.choice(
            [f"${v:,.2f}", f"USD {v:.0f}", f"{v:.2f}", f"({v:.2f})", f"-{v:.2f}", f"{v:,.2f}"]
        )
        rows.append([str(i + 1), rng.choice(PATHS[:4]), text])
    return _rows_to_csv(["id", "item", "price"], rows)


def messy_scores(seed: int) -> str:
    rng = random.Random(seed)
    rows = []
    for i in range(36 + seed % 5):
        team = rng.choice(["red", "blue", "green"])
        score = "" if rng.random() < 0.25 else str(rng.randint(40, 99))
        rows.append([str(i + 1), team, score])
    return _rows_to_csv(["id", "team", "score"], rows)


def messy_names(seed: int) -> str:
    rng = random.Random(seed)
    rows = []
    for i in range(30 + seed % 5):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        text = rng.choice(
            [
                f"{last.upper()}, {first}",
                f"{first} {last}",
                f"  {first.upper()}   {last.lower()} ",
                f"{last}, {first}",
            ]
        )
        rows.append([str(i + 1), text])
    return _rows_to_csv(["id", "full_name"], rows)
