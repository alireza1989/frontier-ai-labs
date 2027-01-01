# Same as solution/tasks.py: nothing to write in this file.
"""Step 1: 300 text-to-SQL tasks over the shop database, in three difficulty levels.

Each task is a question, a reference query, and a level. Templates are filled with parameters
drawn with a fixed seed; a task is kept only if its reference returns rows on the visible database
and on both hidden ones (an empty reference could be passed by doing nothing), and its result
differs between the databases (otherwise a copy of the values would pass). 100 tasks per level;
20 per level (60 in all) are held out.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from . import db as shop
from .reward import HIDDEN_SEEDS, run_query

YEARS = [2022, 2023, 2024, 2025]
# (level, question template, SQL template, parameter choices)
TEMPLATES = [
    (
        "easy",
        "How many customers are from {country}?",
        "SELECT COUNT(*) FROM customers WHERE country = '{country}'",
        {"country": shop.COUNTRIES},
    ),
    (
        "easy",
        "List the name of every product in the {category} category with a price above {p}.",
        "SELECT name FROM products WHERE category = '{category}' AND price > {p}",
        {"category": shop.CATEGORIES, "p": [10, 20, 30, 40, 50]},
    ),
    (
        "easy",
        "What is the average salary of employees in the {dept} department?",
        "SELECT AVG(salary) FROM employees WHERE dept = '{dept}'",
        {"dept": shop.DEPTS},
    ),
    (
        "easy",
        "How many orders were placed in {year} with status '{status}'?",
        "SELECT COUNT(*) FROM orders WHERE order_year = {year} AND status = '{status}'",
        {"year": YEARS, "status": shop.STATUSES},
    ),
    (
        "easy",
        "List the names of customers who signed up in {y} or later, from {country}.",
        "SELECT name FROM customers WHERE signup_year >= {y} AND country = '{country}'",
        {"y": [2020, 2021, 2022, 2023, 2024], "country": shop.COUNTRIES},
    ),
    (
        "easy",
        "How many orders did the customer with id {cid} place?",
        "SELECT COUNT(*) FROM orders WHERE customer_id = {cid}",
        {"cid": list(range(1, 41))},
    ),
    (
        "easy",
        "How many customers from {country} signed up in {y} or later?",
        "SELECT COUNT(*) FROM customers WHERE country = '{country}' AND signup_year >= {y}",
        {"country": shop.COUNTRIES, "y": [2020, 2021, 2022, 2023, 2024]},
    ),
    (
        "medium",
        "For each country, how many orders with status '{status}' were placed by its "
        "customers in {year}? Return country and the count.",
        "SELECT c.country, COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE o.order_year = {year} AND o.status = '{status}' GROUP BY c.country",
        {"year": YEARS, "status": shop.STATUSES},
    ),
    (
        "medium",
        "What is the total quantity ordered in each product category in {year}, counting "
        "only orders with status '{status}'? Return category and the total.",
        "SELECT p.category, SUM(o.quantity) FROM orders o JOIN products p ON p.id = o.product_id "
        "WHERE o.status = '{status}' AND o.order_year = {year} GROUP BY p.category",
        {"status": shop.STATUSES, "year": YEARS},
    ),
    (
        "medium",
        "List the names of customers who ordered more than {n} items in total in {year} "
        "(sum of quantity, any status).",
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
        "WHERE o.order_year = {year} GROUP BY c.id HAVING SUM(o.quantity) > {n}",
        {"n": list(range(4, 20)), "year": YEARS},
    ),
    (
        "medium",
        "How many distinct customers bought a product from the {category} category in {year}?",
        "SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id "
        "WHERE p.category = '{category}' AND o.order_year = {year}",
        {"category": shop.CATEGORIES, "year": YEARS},
    ),
    (
        "medium",
        "What is the total revenue (price times quantity) from {country} customers in {year}?",
        "SELECT SUM(p.price * o.quantity) FROM orders o JOIN products p ON p.id = o.product_id "
        "JOIN customers c ON c.id = o.customer_id WHERE c.country = '{country}' "
        "AND o.order_year = {year}",
        {"country": shop.COUNTRIES, "year": YEARS},
    ),
    (
        "hard",
        "Who are the top {k} customers by total spend (price times quantity) in {year}? "
        "Return the name and the spend.",
        "SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o "
        "JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id "
        "WHERE o.order_year = {year} GROUP BY c.id ORDER BY s DESC LIMIT {k}",
        {"k": [3, 5, 7, 10], "year": YEARS},
    ),
    (
        "hard",
        "List the names of customers who never ordered a product in the {category} "
        "category in {year}.",
        "SELECT name FROM customers WHERE id NOT IN (SELECT o.customer_id FROM orders o "
        "JOIN products p ON p.id = o.product_id WHERE p.category = '{category}' "
        "AND o.order_year = {year})",
        {"category": shop.CATEGORIES, "year": YEARS},
    ),
    (
        "hard",
        "List the names of customers who never had an order with status '{status}' "
        "for a product in the {category} category.",
        "SELECT name FROM customers WHERE id NOT IN (SELECT o.customer_id FROM orders o "
        "JOIN products p ON p.id = o.product_id WHERE p.category = '{category}' "
        "AND o.status = '{status}')",
        {"category": shop.CATEGORIES, "status": shop.STATUSES},
    ),
    (
        "hard",
        "List the employees in the {dept} department who earn more than the average salary "
        "of that department and at least {t}. Return the name and salary.",
        "SELECT name, salary FROM employees WHERE dept = '{dept}' AND salary >= {t} AND salary > "
        "(SELECT AVG(salary) FROM employees WHERE dept = '{dept}')",
        {"dept": shop.DEPTS, "t": [40000, 50000, 60000, 70000, 80000, 90000]},
    ),
    (
        "hard",
        "List each employee in the {dept} department who earns more than their manager and "
        "at least {t}. Return the employee's name and the manager's name.",
        "SELECT e.name, m.name FROM employees e JOIN employees m ON m.id = e.manager_id "
        "WHERE e.salary > m.salary AND e.dept = '{dept}' AND e.salary >= {t}",
        {"dept": shop.DEPTS, "t": [40000, 50000, 60000, 70000, 80000, 90000]},
    ),
    (
        "hard",
        "Which customers ordered at least {n} different products in {year}? Return the name.",
        "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id "
        "WHERE o.order_year = {year} GROUP BY c.id HAVING COUNT(DISTINCT o.product_id) >= {n}",
        {"n": [2, 3, 4], "year": YEARS},
    ),
    (
        "hard",
        "Among {country} customers, which have total spend (price times quantity) above the "
        "average total spend of all customers? Return the name.",
        "WITH spend AS (SELECT c.id, c.name, c.country, SUM(p.price * o.quantity) AS s "
        "FROM orders o "
        "JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id "
        "GROUP BY c.id) SELECT name FROM spend WHERE country = '{country}' "
        "AND s > (SELECT AVG(s) FROM spend)",
        {"country": shop.COUNTRIES},
    ),
    (
        "hard",
        "For each year from {y} on, which product category had the largest total quantity "
        "ordered? Return the year and the category.",
        "SELECT order_year, category FROM (SELECT o.order_year, p.category, SUM(o.quantity) AS q, "
        "RANK() OVER (PARTITION BY o.order_year ORDER BY SUM(o.quantity) DESC) AS r "
        "FROM orders o JOIN products p ON p.id = o.product_id GROUP BY o.order_year, p.category) "
        "WHERE r = 1 AND order_year >= {y}",
        {"y": YEARS},
    ),
    (
        "hard",
        "How many customers placed orders in every year from {y} to 2025?",
        "SELECT COUNT(*) FROM (SELECT customer_id FROM orders WHERE order_year >= {y} "
        "GROUP BY customer_id HAVING COUNT(DISTINCT order_year) = 2025 - {y} + 1)",
        {"y": [2022, 2023, 2024]},
    ),
]


def template_of(question: str) -> int | None:
    """The index in TEMPLATES of the template a question was made from, or None."""
    for i, (_, q, _, _) in enumerate(TEMPLATES):
        head, tail = q.split("{")[0], q.split("}")[-1]
        if question.startswith(head) and question.endswith(tail):
            return i
    return None


def build_dbs(folder: Path) -> list[Path]:
    """The visible database (seed 0) and the two hidden ones, as files in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    return [shop.build_db(folder / f"shop_{s}.db", s) for s in (0, *HIDDEN_SEEDS)]


def make_tasks(dbs: list[Path], per_level: int = 100, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    tasks, seen = [], set()
    for level in ("easy", "medium", "hard"):
        pool = [t for t in TEMPLATES if t[0] == level]
        attempts = 0
        count = 0
        while count < per_level and attempts < 5000:
            attempts += 1
            _, question, sql, params = rng.choice(pool)
            chosen = {k: rng.choice(v) for k, v in params.items()}
            q, s = question.format(**chosen), sql.format(**chosen)
            if q in seen:
                continue
            results = [run_query(d, s) for d in dbs]
            if not all(ok and rows for ok, rows in results):
                continue  # an empty reference result: drop the task
            if len({repr(sorted(map(repr, rows))) for _, rows in results}) == 1:
                continue  # same result on every database: a literal copy would pass
            seen.add(q)
            tasks.append(
                {"id": f"{level}-{count:03d}", "level": level, "question": q, "reference_sql": s}
            )
            count += 1
    return tasks


def split(tasks: list[dict], held_per_level: int = 20, seed: int = 0) -> tuple[list, list]:
    """(train, held-out): `held_per_level` tasks of each level go to the held-out set."""
    rng = random.Random(seed)
    held_ids = set()
    for level in ("easy", "medium", "hard"):
        ids = [t["id"] for t in tasks if t["level"] == level]
        held_ids |= set(rng.sample(ids, held_per_level))
    return (
        [t for t in tasks if t["id"] not in held_ids],
        [t for t in tasks if t["id"] in held_ids],
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def prompt(task: dict) -> str:
    """What the model is shown: the schema, the question, and the answer format."""
    schema = shop.SCHEMA.strip()
    return (
        f"Database schema (SQLite):\n{schema}\n\nQuestion: {task['question']}\n\n"
        "Answer with one SQLite query in a ```sql code block. Return exactly the columns the "
        "question asks for, in that order."
    )
