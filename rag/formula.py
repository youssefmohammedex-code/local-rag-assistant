"""Amounts that the passages don't state but that can be calculated from them: "What do dinner and drinks cost per guest?"

The answer model listed 46 and 21 euros and stopped there, or added up wrong. It is good at saying what has to be calculated, so it is asked for just
that first ("46 + 21"), code does the calculation, and the answer is written with the result in view. The passages come first in both prompts,
and Ollama reads them only once.

Only a calculation whose every number stands in the passages or the question is used."""

from __future__ import annotations

import re

from rag.prompts import CITATION_RULE, MODES
from rag.store import Hit
from rag.sums import numbers, value_of, without_units

MAX_TOKENS = 60
# In no document, but in many calculations: months, percent, minutes, weeks
_USUAL = {1.0, 12.0, 52.0, 60.0, 100.0}
_AMOUNT = re.compile(r"\bhow\s+(?:much|many)\b|\b(?:in\s+total|total|altogether|together|sum|left\s+over|remain\w*|difference|on\s+average)\b|"
                     r"\bwhat\b.*\b(?:costs?|pays?|paid|spen[dt]|price|fees?|rent|earns?|earned)\b", re.I)

# Offered the word NONE for "nothing to calculate", the model gave it to 16 of 22 questions that needed a calculation.
PROMPT = """Do not answer the question yet. Write the arithmetic that gives its answer, as one line with numbers and + - * / only, for example \
12 * 30 + 45. If a single number from the passages is the answer, write only that number."""


def may_calculate(question: str, hits: list[Hit]) -> bool:
    """Could the question ask for an amount to be calculated? Not if code worked it out from a table already."""
    return bool(_AMOUNT.search(question)) and not any(h.note for h in hits) and sum(len(re.findall(r"\d+", h.text)) for h in hits) > 1


def formula_prompt(prompt: str, mode: str) -> str:
    """The prompt of an answer, asking for the calculation instead."""
    return prompt.removesuffix(f"{MODES[mode].instructions} {CITATION_RULE}") + PROMPT


def worked_out_note(reply: str, question: str, hits: list[Hit]) -> str:
    """What the answer prompt says about the calculation in the model's reply, or ""."""
    line = next((x for x in reply.strip().splitlines() if x.strip()), "").strip("`*$ .")
    if re.search(r"\bnone\b", line, re.I):
        return ""
    shown, steps = without_units(re.sub(r"\\\\times|×", "*", line.partition("=")[0]))
    if re.search(r"(?<!\b1)(?<!%)[-+]\d+(?:\.\d+)?%", steps.replace(" ", "")):
        return ""  # "1450 - 20%": of what?
    if not re.search(r"\d\D*[-+*/]\D*\d", steps) or (value := value_of(steps)) is None or value < 0:
        return ""
    known = numbers(question + "\n" + "\n".join(h.text for h in hits)) | _USUAL
    for n in map(float, re.findall(r"\d+(?:\.\d+)?", steps)):
        if n not in known and not (0 < n < 1 and {round(n * 100, 6), round(100 - n * 100, 6)} & known):  # 0.2 for 20%, 0.8 for 20% off
            return ""
    result = f"{round(value, 2):,.2f}".rstrip("0").rstrip(".")
    return f"A program did a calculation for this question: {shown} = {result}. If this is the amount asked for, state it and show the calculation."


def with_note(prompt: str, note: str, block: str) -> str:
    """The answer prompt with the note between the passages and the question (`block`)."""
    before, found, after = prompt.rpartition(block)
    return f"{before}{note}\n\n{found}{after}" if note and found else prompt
