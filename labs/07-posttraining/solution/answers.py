"""Final answers: where they are in a reply, when they count as right, and the GRPO reward.

Every stage is asked to end its reasoning with the answer in \\boxed{...}, the format of the SFT
data and of MATH. The same extraction serves the GRPO reward, the check after SFT and the
scoreboard, so a stage can't gain or lose points from a change in how answers are read.

- GSM8K answers are numbers. A reply is right if its last \\boxed{} holds the same number as the
  reference (exact match after removing commas, a dollar sign or a trailing ".0"). That is also
  GRPO's reward: 1.0 or 0.0.
- MATH-500 answers are LaTeX expressions such as \\frac{\\sqrt{3}}{2}. They are compared with
  math-verify (https://github.com/huggingface/Math-Verify), which parses both sides and checks
  that they are mathematically equal.
"""

from __future__ import annotations

import re

BOXED = "\\boxed{"


def extract_boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...} in `text`, or None if there is none.

    Braces nest: in "\\boxed{\\frac{1}{2}}" the answer is "\\frac{1}{2}", so count the braces
    after the last "\\boxed{" until the one that closes it. An unclosed box (a reply cut off
    by the token limit) gives None, and so does an empty one. Strip surrounding whitespace.
    """
    # BEGIN SOLUTION
    start = text.rfind(BOXED)
    if start < 0:
        return None
    depth, i = 1, start + len(BOXED)
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip() or None
    return None
    # END SOLUTION


def normalize_number(text: str) -> str | None:
    """A GSM8K-style number in one canonical spelling, or None if `text` isn't a plain number.

    "1,000" -> "1000", "$18" -> "18", "18.00" -> "18", "-3.50" -> "-3.5", "\\$5" -> "5",
    "5\\%" -> "5". Anything else ("x = 4", "\\frac{1}{2}", "four") gives None.
    """
    t = text.strip().replace(",", "").replace("\\$", "").replace("$", "")
    t = t.replace("\\%", "").replace("%", "").replace("\\!", "").strip()
    if t.startswith("\\text{") and t.endswith("}"):
        t = t[len("\\text{") : -1].strip()
    if not re.fullmatch(r"-?\d+(\.\d+)?", t):
        return None
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return "0" if t in ("-0", "") else t


def gsm8k_correct(reply: str, gold: str) -> bool:
    """True if the reply's last \\boxed{} holds the reference number.

    `gold` is the number after "####" in GSM8K's answer field (see tier1_data.gsm8k_gold).
    Both sides go through `normalize_number`; a reply with no box, or a box that doesn't hold
    a plain number, is wrong.
    """
    # BEGIN SOLUTION
    boxed = extract_boxed(reply)
    if boxed is None:
        return False
    got, want = normalize_number(boxed), normalize_number(gold)
    return got is not None and got == want
    # END SOLUTION


def gsm8k_reward(prompts, completions, answer, **kwargs) -> list[float]:
    """GRPO's reward function, in the form TRL's GRPOTrainer calls it.

    TRL passes the prompts, the sampled completions (plain strings here, because the prompts are
    plain text) and every other dataset column as a keyword argument; `answer` is the GSM8K
    reference number of each completion's prompt. Returns 1.0 for a right answer, else 0.0.
    See https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py (the
    `_calculate_rewards` method) for how it is called.
    """
    return [float(gsm8k_correct(c, a)) for c, a in zip(completions, answer, strict=True)]


def math_correct(reply: str, gold: str) -> bool:
    """True if the reply's last \\boxed{} is mathematically equal to MATH-500's answer.

    Uses math-verify: both sides are wrapped in \\boxed{} so its LaTeX extractor reads them
    whole, parsed, and compared with `verify(gold, prediction)` (the order matters to it).
    """
    from math_verify import parse, verify

    boxed = extract_boxed(reply)
    if boxed is None:
        return False
    try:
        return bool(verify(parse(f"\\boxed{{{gold}}}"), parse(f"\\boxed{{{boxed}}}")))
    except Exception:  # math-verify raises on a few malformed expressions
        return False


def format_report(replies: list[str], finish_reasons: list[str], golds: list[str]) -> dict:
    """Step 4's check after SFT: can the reward read the model's answers?

    For replies sampled the way GRPO will sample them, return a dict with
    - "parse_rate": the share with a final answer `extract_boxed` finds,
    - "number_rate": the share whose answer is also a plain number `normalize_number` accepts,
    - "stopped_rate": the share that ended on their own (finish reason "stop") rather than at
      the token limit ("length"),
    - "reward_mean": the mean GRPO reward against `golds`,
    - "n": the number of replies.
    """
    # BEGIN SOLUTION
    n = len(replies)
    boxed = [extract_boxed(r) for r in replies]
    return {
        "n": n,
        "parse_rate": sum(b is not None for b in boxed) / n,
        "number_rate": sum(b is not None and normalize_number(b) is not None for b in boxed) / n,
        "stopped_rate": sum(f == "stop" for f in finish_reasons) / n,
        "reward_mean": sum(gsm8k_correct(r, g) for r, g in zip(replies, golds, strict=True)) / n,
    }
    # END SOLUTION
