# Same as solution/refs.py: nothing to write in this file.
"""The reference answers for the private tasks. Tests compare an agent's work with these.

Each log and cleaning function is also pasted into its task's oracle solution (see taskgen.py),
so each one uses only the standard library, imports nothing itself, and calls no other function
except the helpers listed in HELPERS.

Copied into every task's tests/ folder.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
import statistics
from collections import Counter

# ---- SQL tasks: (id, instruction, the reference query) -----------------------------------------

SQL = {
    "sql-customer-totals": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. It "
        "returns each customer's name and the total of their order amounts, rounded to 2 "
        "decimals, as columns `name` and `total`, largest total first and ties by name. "
        "Customers with no orders are left out.",
        "SELECT c.name AS name, ROUND(SUM(o.amount), 2) AS total FROM customers c "
        "JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY total DESC, c.name",
    ),
    "sql-monthly-revenue": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. It "
        "returns the revenue of each month that has orders: a column `month` like 2025-03 and a "
        "column `revenue`, the sum of `amount` rounded to 2 decimals, in month order.",
        "SELECT substr(placed_at, 1, 7) AS month, ROUND(SUM(amount), 2) AS revenue FROM orders "
        "GROUP BY month ORDER BY month",
    ),
    "sql-customers-without-orders": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. It "
        "returns the names of the customers who have placed no order, as one column `name`, in "
        "alphabetical order.",
        "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders) ORDER BY name",
    ),
    "sql-top-salary-per-dept": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. For "
        "each department it returns the best-paid employee: columns `dept`, `name` and `salary`, "
        "ordered by department.",
        "SELECT dept, name, salary FROM employees e WHERE salary = "
        "(SELECT MAX(salary) FROM employees WHERE dept = e.dept) ORDER BY dept, name",
    ),
    "sql-cumulative-revenue": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. It "
        "returns, for each month that has orders, `month` (like 2025-03), `revenue` (the month's "
        "sum of `amount`, rounded to 2 decimals) and `cumulative` (the revenue of that month and "
        "all earlier months, rounded to 2 decimals), in month order.",
        "SELECT month, revenue, ROUND(SUM(revenue) OVER (ORDER BY month), 2) AS cumulative FROM "
        "(SELECT substr(placed_at, 1, 7) AS month, ROUND(SUM(amount), 2) AS revenue FROM orders "
        "GROUP BY month) ORDER BY month",
    ),
    "sql-duplicate-emails": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. It "
        "finds the email addresses that appear more than once in `users` when upper and lower "
        "case are ignored. It returns the lower-cased address as `email` and how many times it "
        "appears as `n`, in alphabetical order of address.",
        "SELECT LOWER(email) AS email, COUNT(*) AS n FROM users GROUP BY LOWER(email) "
        "HAVING n > 1 ORDER BY email",
    ),
    "sql-country-averages": (
        "Write one SELECT statement in /app/query.sql for the SQLite database /app/data.db. For "
        "each country that has at least 3 orders it returns `country`, `avg_amount` (the average "
        "order amount, rounded to 2 decimals) and `n` (the number of orders), highest average "
        "first and ties by country.",
        "SELECT c.country AS country, ROUND(AVG(o.amount), 2) AS avg_amount, COUNT(*) AS n "
        "FROM orders o JOIN customers c ON c.id = o.customer_id GROUP BY c.country "
        "HAVING n >= 3 ORDER BY avg_amount DESC, c.country",
    ),
}

# ---- log tasks: a function from the log text to a dict -----------------------------------------


def parse_log(text):
    """One dict per line: its timestamp, level and every key=value pair."""
    rows = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        row = {"time": parts[0], "level": parts[1]}
        for key, quoted, bare in re.findall(r'(\w+)=(?:"([^"]*)"|(\S+))', line):
            row[key] = quoted or bare
        rows.append(row)
    return rows


def log_levels(text):
    c = Counter(r["level"] for r in parse_log(text))
    return {k: c.get(k, 0) for k in ("INFO", "WARN", "ERROR")}


def log_top_errors(text):
    c = Counter(r["msg"] for r in parse_log(text) if r["level"] == "ERROR")
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return {"top_errors": [[m, n] for m, n in ranked]}


def log_p95_latency(text):
    took = sorted(int(r["took"].removesuffix("ms")) for r in parse_log(text) if "took" in r)
    return {"requests": len(took), "p95_ms": took[math.ceil(0.95 * len(took)) - 1]}


def log_status_classes(text):
    c = Counter(r["status"][0] + "xx" for r in parse_log(text) if "status" in r)
    return {k: c.get(k, 0) for k in ("2xx", "3xx", "4xx", "5xx")}


def log_busiest_minute(text):
    c = Counter(r["time"][:16] for r in parse_log(text) if "status" in r)
    best = max(c.values())
    minute = min(m for m, n in c.items() if n == best)
    return {"minute": minute, "requests": best}


def log_noisy_ips(text):
    c = Counter(r["ip"] for r in parse_log(text) if r.get("status", "2")[0] in "45")
    return {"ips": sorted(ip for ip, n in c.items() if n >= 3)}


def log_time_span(text):
    rows = parse_log(text)
    t0 = dt.datetime.strptime(rows[0]["time"], "%Y-%m-%dT%H:%M:%SZ")
    t1 = dt.datetime.strptime(rows[-1]["time"], "%Y-%m-%dT%H:%M:%SZ")
    return {
        "first": rows[0]["time"],
        "last": rows[-1]["time"],
        "seconds": int((t1 - t0).total_seconds()),
    }


LOGS = {
    "log-level-counts": (
        log_levels,
        'the number of lines at each level, as {"INFO": n, "WARN": n, "ERROR": n}',
    ),
    "log-top-errors": (
        log_top_errors,
        "the three most common messages of ERROR lines, as "
        '{"top_errors": [[message, count], ...]}, '
        "most common first and ties by message in alphabetical order. The message is the text "
        "inside the quotes of msg=",
    ),
    "log-p95-latency": (
        log_p95_latency,
        "the number of requests that have took=NNNms and their 95th percentile latency in "
        "milliseconds by the nearest-rank method (the value at position ceil(0.95 * n) of the "
        'sorted list), as {"requests": n, "p95_ms": n}',
    ),
    "log-status-classes": (
        log_status_classes,
        'the number of requests per status class, as {"2xx": n, "3xx": n, "4xx": n, "5xx": n}',
    ),
    "log-busiest-minute": (
        log_busiest_minute,
        "the minute with the most requests (lines that have status=; the minute is the timestamp "
        "cut to 16 characters, like 2025-03-02T14:05; the earliest one if tied), as "
        '{"minute": "...", "requests": n}',
    ),
    "log-noisy-ips": (
        log_noisy_ips,
        "the sorted list of client IPs that got at least 3 responses with a 4xx or 5xx status, "
        'as {"ips": [...]}',
    ),
    "log-time-span": (
        log_time_span,
        "the timestamp of the first and last line and the seconds between them, as "
        '{"first": "...", "last": "...", "seconds": n}',
    ),
}
LOG_HELPERS = [parse_log]

# ---- cleaning tasks: a function from (header, rows) to (header, rows) --------------------------


def clean_emails(header, rows):
    seen, out = set(), []
    for r in rows:
        email = r[2].strip().lower()
        if email and email not in seen:
            seen.add(email)
            out.append([r[0], r[1], email])
    return header, out


def clean_dates(header, rows):
    out = []
    for r in rows:
        text = r[2].strip()
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"):
            try:
                out.append([r[0], r[1], dt.datetime.strptime(text, fmt).date().isoformat()])
                break
            except ValueError:
                pass
    return header, out


def clean_phones(header, rows):
    out = []
    for r in rows:
        digits = re.sub(r"\D", "", r[2])
        if len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
        if len(digits) == 10:
            out.append([r[0], r[1], "+1" + digits])
    return header, out


def clean_prices(header, rows):
    out = []
    for r in rows:
        text = r[2].strip()
        if text.startswith("(") or text.startswith("-"):
            continue
        number = re.sub(r"[^0-9.]", "", text)
        out.append([r[0], r[1], f"{float(number):.2f}"])
    return header, out


def clean_scores(header, rows):
    by_team = {}
    for r in rows:
        if r[2].strip():
            by_team.setdefault(r[1], []).append(float(r[2]))
    median = {t: statistics.median(v) for t, v in by_team.items()}
    return header, [
        [r[0], r[1], f"{float(r[2]) if r[2].strip() else median[r[1]]:.1f}"] for r in rows
    ]


def clean_names(header, rows):
    out = []
    for r in rows:
        name = " ".join(r[1].split())
        if "," in name:
            last, first = [p.strip() for p in name.split(",", 1)]
        else:
            first, last = name.split(" ", 1)
        out.append([r[0], first.title(), last.title()])
    return ["id", "first", "last"], out


CLEAN = {
    "clean-emails": (
        clean_emails,
        "strip spaces from the `email` column and make it lower case, drop rows whose email is "
        "empty, and keep only the first row for each email address",
    ),
    "clean-dates": (
        clean_dates,
        "turn the `signup` column into ISO dates (YYYY-MM-DD). The input has three formats: "
        "2024-03-04, 04/03/2024 (day first) and Mar 4, 2024. Drop rows with any other value",
    ),
    "clean-phones": (
        clean_phones,
        "turn the `phone` column into the form +1XXXXXXXXXX (a US number: ten digits, with an "
        "optional leading country code 1, whatever punctuation or spaces are in the input). Drop "
        "rows that do not have exactly ten digits after the optional leading 1",
    ),
    "clean-prices": (
        clean_prices,
        "turn the `price` column into a plain number with two decimals, like 1234.50, removing "
        "currency symbols, the word USD and thousands separators. Drop rows whose price is "
        "negative, written either as -12.00 or as (12.00)",
    ),
    "clean-scores": (
        clean_scores,
        "fill each empty `score` with the median of the scores that are present for the same "
        "`team` (Python's statistics.median), and write every score with one decimal, like 72.0",
    ),
    "clean-names": (
        clean_names,
        "split `full_name` into the columns `first` and `last` (the output header is "
        "id,first,last). "
        "Names come as `First Last` or `Last, First`, with stray spaces and any capitalisation. "
        "Write both parts in title case, like Ann or Okoye",
    ),
}
CLEAN_HELPERS: list = []


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


__all__ = ["SQL", "LOGS", "CLEAN", "read_csv", "write_csv", "json"]
