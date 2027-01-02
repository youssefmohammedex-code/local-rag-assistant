"""Amounts that the passages don't state but that can be calculated from them: "What do dinner and drinks cost per guest?"

The answer model listed 46 and 21 euros and stopped there, or added up wrong. It is good at saying what has to be calculated, so it is asked for just
that first ("46 + 21"), code does the calculation, and the answer is written with the result in view. The passages come first in both prompts,
and Ollama reads them only once.

Only a calculation whose every number stands in the passages or the question is used."""

from __future__ import annotations

import re

from rag.citations import content_words
from rag.prompts import CITATION_RULE, MODES
from rag.store import Hit
from rag.sums import _NAME, SHOWN, TWICE, explains, halfway, is_share, last_calculation, usable, value_of, without_units

MAX_TOKENS = 100
_AMOUNT = re.compile(r"\bhow\s+(?:much|many)\b|\b(?:in\s+total|total|altogether|together|sum|left\s+over|remain\w*|difference|on\s+average)\b|"
                     r"\bwhat\b.*\b(?:costs?|pays?|paid|spen[dt]|price|fees?|rent|earns?|earned)\b", re.I)

# Offered the word NONE for "nothing to calculate", the model gave it to 16 of 22 questions that needed a calculation.
# Naming each number makes it read the conditions: 13 of 15 calculations right, 9 without ("three months' rent without heating").
PROMPT = """Do not answer the question yet. Write the arithmetic that gives its answer, as one line, with what each number is in brackets, \
for example 12 (months) * 30 (fee per month) + 45 (joining fee). Leave out what the question does not ask for. If a single number from the \
passages is the answer, write only that number."""

# The answer sees what the numbers stand for, so it can tell a calculation that fits from one that doesn't. The model gets about one in five wrong.
NOTE = """A program did this calculation for the question: {calculation}. Compare what its numbers stand for with the question. If they fit, \
the result is the answer: state it and show this calculation, without adding or taking off anything else. If they do not fit, calculate it yourself."""
SETTLED = "\n\nCode has compared the conditions."  # behind a note, for shown_below only (rag.terms.settled)
MAX_NAMED = 300  # characters of a calculation that is shown with its names

_DIFFERENCE = re.compile(r"\b(?:sav(?:e|es|ed|ing)|cheaper|dearer|difference|(?:more|less)\s+expensive|how\s+much\s+(?:more|less))\b", re.I)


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
    shown, steps = without_units(re.sub(r"\\\\times|×", "*", _NAME.sub("", line).partition("=")[0]))
    if re.search(r"(?<!\b1)(?<!%)[-+]\d+(?:\.\d+)?%", steps.replace(" ", "")):
        return ""  # "1450 - 20%": of what?
    if not re.search(r"\d\D*[-+*/]\D*\d", steps) or (value := value_of(steps)) is None or value < 0 and not _DIFFERENCE.search(question):
        return ""
    known = usable("\n".join(h.text for h in hits), question)
    for n in map(float, re.findall(r"\d+(?:\.\d+)?", steps)):
        if n not in known and not is_share(n, known):
            return ""
    named, between = line.partition("=")[0].strip(), halfway(steps)
    result = (f"{between} = " if between else "") + f"{round(value, 2):,.2f}".rstrip("0").rstrip(".")
    if value < 0:  # "430 - 10 * 48", asked what is saved
        result += f", so the difference is {result.rpartition('-')[2]}"
    return NOTE.format(calculation=f"{named if len(named) <= MAX_NAMED else shown} = {result}")


def with_note(prompt: str, note: str, block: str) -> str:
    """The answer prompt with the note between the passages and the question (`block`)."""
    before, found, after = prompt.rpartition(block)
    return f"{before}{note}\n\n{found}{after}" if note and found else prompt


def shown_below(answer: str, note: str, question: str, hits: list[Hit]) -> str:
    """What to add to an answer that gives the result of the program's calculation and doesn't show how it comes about: "Three hours with a
    trainer cost 144 euros". Also to one that gives this result and then works out another one. Nothing if it gives only another result: the model
    had to judge whether the calculation fits. Unless code has checked its conditions (SETTLED)."""
    if not (found := re.match(r"A program did this calculation for the question: (.*)\. Compare what its", note)):
        return ""
    numbers = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", found[1])]
    result, below = numbers[-1], f"\n\n{SHOWN}{found[1].replace('*', '×')}.)*"
    if result not in {float(n) for n in content_words(answer) if re.fullmatch(r"\d+(?:\.\d+)?", n)}:
        return f"{below}\n\n{TWICE}" if note.endswith(SETTLED) and last_calculation(answer) else ""
    source, last = "\n".join(h.text for h in hits), last_calculation(answer)
    if last and result in last[1] and last[0] != result and result in usable(source, ""):
        return ""  # "19 + 19 = 38 euros" has the 19 of "19 + 0 = 19", but it is the price of one ticket there
    if _another(answer, result, numbers):
        return f"{below}\n\n{TWICE}"
    return "" if explains(answer, result, source, question) else below


def _another(answer: str, result: float, numbers: list[float]) -> bool:
    """Does the last calculation of an answer come to something else than the program's? Not if it is a step of it, or goes on from its result ("1,500 cents
    / 100 = 15 euros", "42 / 3 = 14 euros each")."""
    if not (last := last_calculation(answer)):
        return False
    value, steps = abs(last[0]), last[1]
    return value not in numbers and result not in steps and round(value * 100, 2) != result
