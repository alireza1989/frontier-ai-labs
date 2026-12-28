"""Pull the final answer out of a model's reply and decide whether it equals the gold answer.

Every accuracy in this lab goes through `is_correct`, so it is the part to get right first.
String matching alone is wrong in both directions: "1/2" and "0.5" are the same answer, and
"5 cm" is the same as "5". The plan is: normalise the text, compare strings, and if that
fails compare the values with SymPy.
"""

from __future__ import annotations

import math
import re
import signal
from contextlib import contextmanager

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def last_boxed(text: str) -> str | None:
    r"""The contents of the last `\boxed{...}` in `text`, with its braces balanced."""
    start = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if start < 0:
        return None
    i = text.index("{", start)
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1 : j]
    return None  # the box never closed: the reply was cut off


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_answer(text: str) -> str | None:
    r"""The final answer in a reply: the last \boxed{}, else `#### x`, else "the answer is x",
    else the last number in the text. None if there is nothing like an answer."""
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed.strip()
    if "\\boxed{" in text:
        return None  # a box that never closed: the reply was cut off, so the number may be too
    if "####" in text:
        return text.split("####")[-1].strip().split("\n")[0].strip()
    found = re.findall(r"answer is[:\s]*\$?([^\n]+)", text, flags=re.IGNORECASE)
    if found:
        return found[-1].strip().rstrip(".")
    numbers = NUMBER.findall(text)
    return numbers[-1] if numbers else None


UNIT_WORDS = (
    r"(?:dollars?|cents?|degrees?|units?|square|sq|cm|mm|km|m|meters?|inches|inch|feet|foot|ft|"
    r"miles?|hours?|minutes?|seconds?|days?|weeks?|years?|pounds?|ounces?|oz|lbs?|grams?|kg|g|"
    r"liters?|gallons?|mph|people|students?|apples?|cookies?|pages?|points?|ways|times)"
)


def normalize(answer: str) -> str:
    """A canonical spelling: LaTeX decoration, units, thousands separators and "x =" removed."""
    s = answer.strip()
    s = re.sub(r"\\text\{\s*([^{}]*?)\s*\}", r" \1 ", s)  # \text{cm} -> cm
    s = re.sub(r"\\(?:mbox|textbf|mathrm)\{\s*([^{}]*?)\s*\}", r" \1 ", s)
    for junk in (
        "\\left",
        "\\right",
        "\\!",
        "\\,",
        "\\;",
        "\\ ",
        "\\$",
        "$",
        "\\%",
        "%",
        "^\\circ",
        "^{\\circ}",
        "\\(",
        "\\)",
        "\\[",
        "\\]",
    ):
        s = s.replace(junk, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cdot", "*")
    s = s.replace("\\times", "*").replace("\\le", "<=").replace("\\ge", ">=")
    s = s.strip().rstrip(".").strip()
    if "=" in s and "<=" not in s and ">=" not in s:
        left, right = s.rsplit("=", 1)
        if len(left.strip()) <= 3:  # "x = 3": keep the value, drop the variable
            s = right.strip()
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # 1,000 -> 1000
    # units after a number: "5 cm", "18 dollars", "12 square units"
    s = re.sub(rf"^(-?[\d./]+)\s+(?:{UNIT_WORDS}\b\s*)+(?:\^?\{{?\d\}}?)?$", r"\1", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if re.fullmatch(r"[A-Za-z .()]+", s) else s


def latex_to_expr(s: str):
    r"""A SymPy expression for simple LaTeX such as `\frac{1}{2}`, `2\sqrt{3}`, `3\pi`, `x^2+1`.
    Returns None if the text isn't maths this function understands."""
    t = s
    t = re.sub(r"\\sqrt\s*\[(\d+)\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", t)
    t = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", t)
    t = re.sub(r"\\sqrt\s*(\d+)", r"sqrt(\1)", t)
    for _ in range(5):  # nested fractions: innermost first
        t = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", t)
        t = re.sub(r"\\frac\s*(\d)\s*(\d)", r"((\1)/(\2))", t)
    t = t.replace("\\pi", "pi").replace("{", "(").replace("}", ")")
    if "\\" in t or re.search(r"[A-Za-z]{4,}", t.replace("sqrt", "").replace("pi", "")):
        return None
    try:
        return parse_expr(t, transformations=TRANSFORMS, evaluate=True)
    except Exception:
        return None


@contextmanager
def time_limit(seconds: int):
    """Stop SymPy if it runs away on an odd answer. A no-op where SIGALRM doesn't exist."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def handler(signum, frame):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def split_top_level(s: str) -> list[str]:
    """Split "a, (b, c), d" at the commas that are not inside brackets."""
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch in "([{") - (ch in ")]}")
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return parts + [cur]


def same_value(a: str, b: str) -> bool:
    """Do two normalised answers denote the same number or expression?"""
    ea, eb = latex_to_expr(a), latex_to_expr(b)
    if ea is None or eb is None:
        return False
    try:
        with time_limit(3):
            diff = sympy.simplify(ea - eb)
            if diff == 0:
                return True
            if not diff.free_symbols:
                return abs(float(diff)) <= 1e-9 * max(1.0, abs(float(eb)))
    except Exception:
        return False
    return False


def is_equivalent(pred: str | None, gold: str) -> bool:
    """True if `pred` is the same answer as `gold`.

    Strings are compared after `normalize`. If they differ, both are read as maths and their
    difference is simplified with SymPy, so "1/2", "\\frac{1}{2}" and "0.5" agree but 1/3 and
    0.33 do not. A list or tuple is compared item by item.
    """
    # BEGIN SOLUTION
    if pred is None:
        return False
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return True
    open_p = bool(p) and p[0] in "([" and p[-1] in ")]"
    open_g = bool(g) and g[0] in "([" and g[-1] in ")]"
    if open_p != open_g:
        return same_value(p, g)
    if open_p and (p[0], p[-1]) != (g[0], g[-1]):
        return False  # (1, 2) is not [1, 2]
    pp, gg = split_top_level(p[1:-1] if open_p else p), split_top_level(g[1:-1] if open_g else g)
    if len(pp) != len(gg):
        return False
    if len(pp) == 1:
        return same_value(p, g)
    return all(
        x.strip() == y.strip() or same_value(x.strip(), y.strip())
        for x, y in zip(pp, gg, strict=True)
    )
    # END SOLUTION


def is_correct(reply: str, gold: str) -> bool:
    """Extract the reply's final answer and check it against `gold`."""
    return is_equivalent(extract_answer(reply), gold)


def check_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))
