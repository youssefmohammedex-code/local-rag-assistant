"""Calculations that an answer writes out, done again by code.

"The total is 1,675 euros. This is calculated by adding the rent of 980 euros, the heating of 140 euros and the parking space of 55 euros": every
number that was added is right, the sentence is proven, and the total is 1,175. The model gets such sums wrong now and then, and nobody checks a
sum that looks finished.

The answer keeps its number, and the right calculation is put next to it. Replacing the number would be wrong when the steps are the mistake: "3 *
(980 - 140) = 2,940" has the right result. What is added is true in both cases."""

from __future__ import annotations

import ast
import re

MARK = "*(Calculated again: "
MAX_SHOWN = 60  # characters of a calculation that are repeated
ROUGHLY = 0.02  # how far "about 470" may be off

_NUMBER = r"[€$£¥]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_UNIT = r"(?:\s*(?:[€$£¥%]|(?![x×]\s)(?!(?:is|are|was|and|or|then|so)\b)[A-Za-z][\w/'’-]*)){0,4}"  # "euros per night"
_NOTE = r"(?:\s*\([^()\d=]*\))?"  # "18 euros (for the pitch)"
_TERM = rf"[(\s]*{_NUMBER}{_UNIT}{_NOTE}[)\s]*"
_CALCULATION = re.compile(rf"(?P<left>{_TERM}(?:[-+*/−–×÷·x]{_TERM})+)(?P<sign>=|≈)\s*(?P<about>about|roughly|approximately|around|~)?\s*(?P<right>-?{_NUMBER})(?P<unit>\s*%)?")
_BEFORE = re.compile(r"(?:[-+*/−–×÷·=≈.…,]|\d)\s*$")  # the calculation starts further to the left than what was read
_AFTER = re.compile(rf"{_UNIT}{_NOTE}\s*(?:[+*/×÷·=≈]|[-−–]\s*\d|\.\.)")  # and goes on to the right
_ADDING = re.compile(r"\b(?:by\s+adding|adding\s+up|adding|(?:the\s+)?sum\s+of)\b", re.I)
_TAKING = re.compile(r"\bsubtract(?:ing|ed)?\s+(?P<less>[^.;]*?\d[^.;]*?)\s+from\s+(?P<whole>[^.;]*?\d[\d,]*(?:\.\d+)?(?:\s*[€$£¥]|\s+[A-Za-z]+)?)", re.I)
_MONEY = re.compile(r"(?P<sign>[€$£¥])?(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(?P<unit>[€$£¥%]|[A-Za-z]+))?")
_GIVES = re.compile(r"\b(?:is|are|equals|gives|makes|get|gets|totals?|totall?ing|comes\s+to|results?\s+in)\b|=", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])(?:\s*\[[\d,\s]+\])*\s+(?=[A-Z*(])")
_NOT_A_SUM = re.compile(r"[*/×÷=≈]|\d\s*[-+−–]\s*\d|\b(?:times|multipl\w+|divid\w+|each|every|per|average|minus|less|percent)\b|%", re.I)


def _value(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _value(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        a, b = _value(node.left), _value(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
    raise ValueError("not a calculation")


def _written(value: float, decimals: int) -> str:
    text = f"{value:,.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _decimals(number: str) -> int:
    return len(number.partition(".")[2])


def _plain(text: str) -> str:
    """The line without what may stand inside a calculation: citations, bold marks and the marks of a formula."""
    return re.sub(r"\[\d+(?:\s*,\s*\d+)*\]|\*\*|\\[()\[\]]?", " ", text.replace("\\times", "×").replace("\\cdot", "×").replace("\\div", "÷").replace("\\approx", "≈"))


def _written_out(line: str, instead: dict[str, str]) -> list[str]:
    """What is wrong in "565 + 639 + 694 = 1,900". `instead`: right results by the wrong ones, which later steps go on with. Those of plain sums
    are added to it; in other calculations the steps may be the mistake."""
    found = []
    for m in _CALCULATION.finditer(line):
        if _BEFORE.search(line[:m.start()]) and not re.match(r"\s*[-*+]\s*$", line[:m.start()]) or _AFTER.match(line, m.end()):
            continue
        left = re.sub(_NOTE.removesuffix("?"), " ", m["left"])
        shown = " ".join(re.sub(r"[€$£¥]|[A-Za-wyz][\w/'’-]*|[A-Za-z][\w/'’-]+", " ", left).split())
        while shown.count("(") > shown.count(")") and shown.startswith("("):  # "(0.12 * 45 = 5.40)"
            shown = shown[1:].lstrip()
        shown = re.sub(_NUMBER, lambda number: instead.get(number.group(), number.group()), shown)
        percent = "%" in shown
        steps = re.sub(r"[−–]", "-", re.sub(r"[×·x]", "*", shown.replace("÷", "/"))).replace(",", "")
        if percent and re.search(r"[-+]", steps):
            continue  # "100 - 20% = 80": of what?
        try:
            value = _value(ast.parse(re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", steps), mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        said, decimals = float(re.sub(r"[^\d.-]", "", m["right"])), _decimals(m["right"])
        room = abs(value) * ROUGHLY if m["about"] or m["sign"] == "≈" else 0.0
        room = max(room, 1.01 * 10 ** -decimals if value != round(value, decimals) else 1e-6)
        if any(abs(v - said) <= room for v in ((value, value * 100) if m["unit"] else (value,))):
            continue
        shown = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", shown))
        right = value * 100 if m["unit"] and "/" in steps and "100" not in steps else value
        unit = "%" if m["unit"] else ""
        if not re.search(r"[*/()%]", steps):
            instead[m["right"].lstrip("€$£¥")] = _written(right, max(decimals, 2))
        result = f"{_written(right, max(decimals, 2))}{unit}, not {m['right']}{unit}"
        shown = shown.replace("*", "×")  # an asterisk would end the italics of the note
        found.append(f"{shown} = {result}" if len(shown) <= MAX_SHOWN else f"the {len(re.findall(_NUMBER, shown))} numbers come to {result}")
    return found


def _in_words(line: str) -> list[str]:
    """What is wrong in "The total is 1,675 euros. This is calculated by adding the rent of 980 euros, 140 euros for heating and 55 euros"."""
    sentences = _SENTENCE.split(line)
    for n, sentence in enumerate(sentences):
        taking = _TAKING.search(sentence)
        start = taking or _ADDING.search(sentence)
        if not start or _NOT_A_SUM.search(sentence):
            continue
        before, after = sentence[:start.start()], sentence[taking.end():] if taking else sentence[start.end():]
        if taking:
            less, whole = (list(_MONEY.finditer(taking[part])) for part in ("less", "whole"))
            kinds = {p["sign"] or p["unit"] for p in (*less, *whole)}
            if len(less) != 1 or len(whole) != 1 or len(kinds) != 1 or None in kinds:
                continue
            places = (after, before, sentences[n - 1] if n else "")
            where = next((p for p in places if any((t["sign"] or t["unit"]) in kinds for t in _MONEY.finditer(p))), "")
            if (wrong := _compared([whole[0]["number"], less[0]["number"]], "-", where, kinds)):
                return [wrong]
            continue
        gives = next((g for g in reversed(list(_GIVES.finditer(after))) if len(_MONEY.findall(after[:g.start()])) > 1), None)
        parts = list(_MONEY.finditer(after[:gives.start()] if gives else after))
        kinds = {p["sign"] or p["unit"] for p in parts}
        if len(parts) < 2 or len(kinds) != 1 or None in kinds:
            continue  # numbers of different things
        where = after[gives.end():] if gives else before if _MONEY.search(before) else sentences[n - 1] if n else ""
        if (wrong := _compared([p["number"] for p in parts], "+", where, kinds)):
            return [wrong]
    return []


def _compared(numbers: list[str], sign: str, where: str, kinds: set[str]) -> str:
    """What is wrong when the one number of this kind in `where` is given as the result."""
    totals = [t["number"] for t in _MONEY.finditer(where) if (t["sign"] or t["unit"]) in kinds]
    if len(totals) != 1:
        return ""
    first, *others = (float(x.replace(",", "")) for x in numbers)
    value = first + sum(others) if sign == "+" else first - sum(others)
    return f"{f' {sign} '.join(numbers)} = {_written(value, 2)}, not {totals[0]}" if abs(value - float(totals[0].replace(",", ""))) > 0.011 else ""


def mistakes(line: str, instead: dict[str, str] | None = None) -> list[str]:
    """The calculations in a line that come to something else, each with its right result. `instead`: what earlier lines got wrong."""
    line = _plain(line)
    return _written_out(line, {} if instead is None else instead) or _in_words(line)


def calculated_again(answer: str) -> str:
    """The answer with the right result behind every line whose calculation is wrong."""
    lines, in_code = answer.split("\n"), False
    instead: dict[str, str] = {}
    for n, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif not in_code and not line.lstrip().startswith("|") and MARK not in line and (wrong := mistakes(line, instead)):
            lines[n] = f"{line.rstrip()} {MARK}{'; '.join(wrong)}.)*"
    return "\n".join(lines)


def notes(answer: str) -> list[str]:
    """What calculated_again added to an answer."""
    return re.findall(rf"{re.escape(MARK)}(.*?)\)\*", answer)
