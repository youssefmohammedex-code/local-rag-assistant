"""Calculations that an answer writes out, done again by code.

"The total is 1,675 euros. This is calculated by adding the rent of 980 euros, the heating of 140 euros and the parking space of 55 euros": every
number that was added is right, the sentence is proven, and the total is 1,175. The model gets such sums wrong now and then, and nobody checks a
sum that looks finished.

The answer keeps its number, and the right calculation is put next to it. Replacing the number would be wrong when the steps are the mistake: "3 *
(980 - 140) = 2,940" has the right result. What is added is true in both cases."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from itertools import chain
from typing import NamedTuple

from rag.citations import content_words
from rag.deadlines import miscounted, without_dates

MARK = "*(Calculated again: "
SHOWN = "*(Calculated from the passages: "  # below an answer that gives a result without its calculation (rag.formula)
TWICE = "*(The answer above comes to another result. Compare both with the passages.)*"
_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_USUAL = {0.0, 1.0, 12.0, 52.0, 60.0, 100.0}  # in no document, but in many calculations: what is free, months, weeks, minutes, percent
MAX_SHOWN = 60  # characters of a calculation that are repeated
ROUGHLY = 0.02  # how far "about 470" may be off

_NUMBER = r"[€$£¥]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_UNIT = r"(?:\s*(?:[€$£¥%]|(?![x×]\s)(?!(?:is|are|was|and|or|then|so)\b)[A-Za-z][\w/'’-]*)){0,4}"  # "euros per night"
_NOTE = r"(?:\s*\([^()\d=]*\))?"  # "18 euros (for the pitch)"
_TERM = rf"[(\s]*{_NUMBER}{_UNIT}{_NOTE}[)\s]*"
_CALCULATION = re.compile(rf"(?P<left>{_TERM}(?:[-+*/−–×÷·x]{_TERM})+)(?P<sign>=|≈)\s*(?P<about>about|roughly|approximately|around|~)?\s*(?P<right>-?{_NUMBER})(?P<unit>\s*%)?")
_CHAIN = re.compile(rf"(?P<left>{_TERM}(?:[-+*/−–×÷·x]{_TERM})+)=(?P<middle>{_TERM}(?:[-+*/−–×÷·x]{_TERM})+)=\s*(?P<right>-?{_NUMBER})")
_BEFORE = re.compile(r"(?:[-+*/−–×÷·=≈…,]|\.\.|\d)\s*$")  # the calculation starts further to the left than what was read
_LEADS_IN = re.compile(r"(?:^|[.!?:]\s)[^\d=+*/×÷]*[A-Za-z][)\s]*[=,]\s*$")  # but not "Therefore, 24 + 11 = 35" or "Net balance = 975 - 699 = 276"
_AFTER = re.compile(rf"{_UNIT}{_NOTE}\s*(?:[+*/×÷·=≈]|[-−–]\s*\d|\.\.)")  # and goes on to the right
_ADDING = re.compile(r"\b(?:by\s+adding|adding\s+up|adding|(?:the\s+)?sum\s+of)\b", re.I)
_TAKING = re.compile(r"\bsubtract(?:ing|ed)?\s+(?P<less>[^.;]*?\d[^.;]*?)\s+from\s+(?P<whole>[^.;]*?\d[\d,]*(?:\.\d+)?(?:\s*[€$£¥]|\s+[A-Za-z]+)?)", re.I)
_MONEY = re.compile(r"(?P<sign>[€$£¥])?(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(?P<unit>[€$£¥%]|[A-Za-z]+))?")
_ABOUT_SUMS = re.compile(r"\b(?:(?:re)?calculat\w+|add(?:s|ed|ing)?|sum(?:s|med)?|subtract\w*|deduct\w*|multipl\w+|divid\w+|total\w*|altogether|together|combined|"
                         r"minus|plus|times|equals?|amounts?|comes?|gives?|results?|number|cost|price|per|each|therefore|thus|hence|determine|consider|need|"
                         r"remaining|left|follows|means|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|text|frac|cdot|first|then)\b", re.I)
_CALCULATES = re.compile(r"\b(?:calculat|add(?:ing|ed)?\b|sum\b|subtract|deduct|multipl|divid)", re.I)
_MONTH = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b")
_NO_FEE = re.compile(r"\b(?:no\s+(?:\w+\s+)?(?:fee|charge|rent|cost)s?\s+(?:is|are)|(?:is|are)\s+free|nothing\s+is)\b", re.I)
_SPAN = re.compile(r"\d|\b(?:to|until|from|between|since)\b")  # "from June to August", "until 1 May": not just the months that are named
_ANY_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_LESS = re.compile(r"\b(?:subtract|deduct)\w*", re.I)
_STEP = re.compile(r"\b(?P<add>adding|sum\s+of)\b|\b(?P<less>subtracting|deducting)\b|\b(?P<times>multiplying)\b|\b(?P<by>dividing)\b|(?P<share>\d+(?:\.\d+)?)\s*%\s+of\b", re.I)
_FORMULA_TEXT = re.compile(r"\\(?:text|mathrm)\{([^{}]*)\}")  # "114 \text{ euros}"
_FRACTION = re.compile(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}")
_NAME = re.compile(r"(?<=[\d%])\s*\((?=[^()]*[A-Za-z]{2})[^()]*\)")  # "24 (euros, for the first 3 days)", "0.9 (10% discount)"
_DIVIDED = re.compile(rf"({_NUMBER})[^.;\d]*\bdivided\s+by\b[^.;\d]*({_NUMBER})", re.I)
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
    text = _FRACTION.sub(r"(\1) / (\2)", _FORMULA_TEXT.sub(r" \1 ", text))
    return re.sub(r"\[\d+(?:\s*,\s*\d+)*\]|\*\*|\\[()\[\]]?", " ", text.replace("\\times", "×").replace("\\cdot", "×").replace("\\div", "÷").replace("\\approx", "≈"))


class _Written(NamedTuple):
    shown: str  # "565 + 639 + 694"
    steps: str  # the same for Python
    value: float
    said: str  # "1,900", as the answer writes it
    percent: bool
    right: bool
    between: str = ""  # "1800 + 600", the step in the middle


def value_of(steps: str) -> float | None:
    """The value of "2 * (980 - 140)" or "20% * 1450"; None when it isn't a calculation."""
    try:
        return _value(ast.parse(re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", steps), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def halfway(steps: str) -> str:
    """"1,350 + 600 - 1,720" for "18 * 75 + 600 - (1120 + 240 + 315 + 45)": its parts worked out. "" if there is nothing to work out first."""
    for signs in ("+-", "*/"):
        parts, depth = [""], 0
        for c in steps:
            depth += (c == "(") - (c == ")")
            parts += [c, ""] if c in signs and not depth else []
            parts[-1] += "" if c in signs and not depth else c
        if len(parts) > 1:
            break
    values = [value_of(x.strip()) for x in parts[::2]]
    if len(parts) < 3 or all(re.fullmatch(r"\s*[\d.]+\s*", x) for x in parts[::2]) or any(v is None or v < 0 or v != round(v, 2) for v in values):
        return ""
    return "".join(_written(v, 2) if n % 2 == 0 else f" {parts[n]} " for n in range(len(parts)) for v in [values[n // 2] or 0.0])


def without_units(text: str) -> tuple[str, str]:
    """"38 euros + 1,096 euros (hostel)" as it is shown, "38 + 1,096", and for Python."""
    text = re.sub(_NOTE.removesuffix("?"), " ", text)
    shown = " ".join(re.sub(r"[€$£¥]|[A-Za-wyz][\w/'’-]*|[A-Za-z][\w/'’-]+", " ", text).split())
    while shown.count("(") > shown.count(")") and shown.startswith("("):  # "(0.12 * 45 = 5.40)"
        shown = shown[1:].lstrip()
    return shown, re.sub(r"[−–]", "-", re.sub(r"[×·x]", "*", shown.replace("÷", "/"))).replace(",", "")


def _goes_before(text: str) -> bool:
    """Is a calculation cut off on its left, behind this text?"""
    return bool(_BEFORE.search(text)) and not re.match(r"\s*[-*+]\s*$", text) and not _LEADS_IN.search(text)


def _calculations(line: str, instead: dict[str, str]) -> Iterator[_Written]:
    """The calculations that a line writes with signs. `instead`: see mistakes."""
    line = _NAME.sub(" ", line)  # "0.8 (20% off for groups of eight or more)"
    for m in _CALCULATION.finditer(line):
        if _goes_before(line[:m.start()]) or _AFTER.match(line, m.end()):
            continue
        shown, steps = without_units(re.sub(_NUMBER, lambda number: instead.get(number.group(), number.group()), m["left"]))
        if "%" in shown and re.search(r"[-+]", steps):
            continue  # "100 - 20% = 80": of what?
        if (value := value_of(steps)) is None:
            continue
        said, decimals = float(re.sub(r"[^\d.-]", "", m["right"])), _decimals(m["right"])
        room = abs(value) * ROUGHLY if m["about"] or m["sign"] == "≈" else 0.0
        room = max(room, 1.01 * 10 ** -decimals if value != round(value, decimals) else 1e-6)
        right = any(abs(v - said) <= room for v in ((value, value * 100) if m["unit"] else (value,)))
        yield _Written(shown, steps, value, m["right"], bool(m["unit"]), right)


def _chains(line: str) -> Iterator[_Written]:
    """"18 × 75 + 600 = 1800 + 600 = 2400": the first calculation with the last result, when the middle is the same calculation, a step further."""
    for m in _CHAIN.finditer(line):
        if _goes_before(line[:m.start()]) or _AFTER.match(line, m.end()):
            continue
        (shown, steps), (_, middle) = without_units(m["left"]), without_units(m["middle"])
        value, between, said = value_of(steps), value_of(middle), _number(m["right"])
        if value is None or between is None or "%" in shown or _terms(steps) != _terms(middle) and abs(value - between) > 0.011:
            continue
        if not re.search(r"[*/]", steps) and abs(value - said) > 0.011:
            continue  # "540 + 285 = 825 + 150 = 975", a running total
        if abs(float(re.findall(_NUMBER, middle)[0]) - value) < 0.011:
            continue  # a running total: "12 * 30 = 360 * 2 = 720"
        room = abs(value) * ROUGHLY if "/" in steps else 0.011  # a quotient may be rounded on the way
        yield _Written(shown, steps, value, m["right"], False, abs(value - said) <= room, middle)


def _terms(steps: str) -> int:
    """How many numbers or products are added and subtracted, those in brackets not counted."""
    while (less := re.sub(r"\([^()]*\)", "1", steps)) != steps:
        steps = less
    return len(re.split(r"[-+]", steps))


def _written_out(line: str, instead: dict[str, str]) -> list[str]:
    """What is wrong in "565 + 639 + 694 = 1,900". `instead`: right results by the wrong ones, which later steps go on with. Those of plain sums
    are added to it; in other calculations the steps may be the mistake."""
    found = []
    for c in chain(_calculations(line, instead), _chains(line)):  # one after the other: `instead` grows
        if c.right:
            continue
        shown = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", c.shown)).replace("*", "×")  # an asterisk would end the italics of the note
        right = c.value * 100 if c.percent and "/" in c.steps and "100" not in c.steps else c.value
        decimals, unit = max(_decimals(c.said), 2), "%" if c.percent else ""
        if not re.search(r"[*/()%]", c.steps):
            instead[c.said.lstrip("€$£¥")] = _written(right, decimals)
        result = f"{_written(right, decimals)}{unit}, not {c.said}{unit}"
        found.append(f"{shown} = {result}" if len(shown) <= MAX_SHOWN else f"the {len(re.findall(_NUMBER, shown))} numbers come to {result}")
    return found


def _in_words(line: str) -> list[str]:
    """What is wrong in "The total is 1,675 euros. This is calculated by adding the rent of 980 euros, 140 euros for heating and 55 euros"."""
    sentences = _SENTENCE.split(line)
    for n, sentence in enumerate(sentences):
        taking = _TAKING.search(sentence)
        start = taking or _ADDING.search(sentence)
        if not start or _NOT_A_SUM.search(sentence) or not taking and _LESS.search(sentence):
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
    if wrong := miscounted(line):
        return wrong
    line = without_dates(line)
    return _written_out(line, {} if instead is None else instead) or _in_words(line)


def calculated_again(answer: str) -> str:
    """The answer with the right result behind every line whose calculation is wrong."""
    lines, in_code = answer.split("\n"), False
    instead: dict[str, str] = {}
    for n, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif not in_code and not line.lstrip().startswith("|") and MARK not in line and not line.startswith(SHOWN) and (wrong := mistakes(line, instead)):
            lines[n] = f"{line.rstrip()} {MARK}{'; '.join(wrong)}.)*"
    return "\n".join(lines)


def notes(answer: str) -> list[str]:
    """What calculated_again added to an answer."""
    return re.findall(rf"{re.escape(MARK)}(.*?)\)\*", answer)


def numbers(text: str) -> set[float]:
    """The numbers in a text, also those written as words."""
    words = {float(n) for n, word in enumerate(_WORDS) if re.search(rf"\b{word}\b", text, re.I)}
    return words | {_number(n) for n in re.findall(_NUMBER, text)}


def months_charged(source: str) -> set[float]:
    """10 for "No fee is charged in July and August"."""
    return {12.0 - len(months) for s in _ANY_SENTENCE.split(source) if (months := set(_MONTH.findall(s))) and _NO_FEE.search(s) and not _SPAN.search(s)}


def usable(source: str, question: str) -> set[float]:
    """The numbers that a calculation may use: those of the passages and the question, usual ones, and what follows from the question."""
    asked, given = numbers(question), numbers(source)
    known = asked | given | _USUAL | months_charged(source) | {round(abs(a - b), 6) for a in asked for b in given}  # 8 hours worked of 12: 4 are missing
    known |= {7.0} if re.search(r"\bweek", question, re.I) else set()
    return known | {2.0, 0.5} if re.search(r"\bhalf\b", f"{source} {question}", re.I) else known


def is_share(value: float, known: set[float]) -> bool:
    """0.2 for 20%, 0.8 for 20% off, 0.12 euros for 12 cents."""
    return 0 < value < 1 and bool({round(value * 100, 6), round(100 - value * 100, 6)} & known)


def _number(text: str) -> float:
    return float(text.strip("€$£¥").replace(",", ""))


def _explained(sentence: str, known: set[float]) -> float | None:
    """The result of "dividing the total cost (114 euros) by the number of lessons (12)", with the numbers that are known."""
    if (m := _DIVIDED.search(sentence)) and {a := _number(m[1]), b := _number(m[2])} <= known and b:
        return a / b
    if not (steps := list(_STEP.finditer(sentence))):
        return None
    parts = [[v for n in re.findall(_NUMBER, sentence[m.end():after]) if (v := _number(n)) in known]
             for m, after in zip(steps, [*(m.start() for m in steps[1:]), len(sentence)], strict=True)]
    kinds = [m.lastgroup for m in steps]
    if kinds == ["add"] and len(parts[0]) > 1:
        return sum(parts[0])
    if kinds == ["add", "less"] and all(parts):
        return sum(parts[0]) - sum(parts[1])
    if len(kinds) != 1 or len(parts[0]) != (1 if kinds == ["share"] else 2):
        return None
    first, last = parts[0][0], parts[0][-1]
    if kinds == ["share"]:
        share = float(steps[0]["share"])
        return share * first / 100 if share in known else None
    if kinds == ["less"]:  # "subtracting 7 from 23"
        return last - first if re.search(r"\bfrom\b", sentence) else None
    return first * last if kinds == ["times"] else first / last if kinds == ["by"] and last else None


def calculated(answer: str, source: str, question: str = "") -> set[str]:
    """The numbers of an answer, as it writes them, that don't stand in the passages (`source`) but come out of a right calculation with numbers
    that do, and the numbers of the question in it: "46 * 60 = 2,760", asked about 60 guests. Also a sum without signs: "1,450, 180 and 220
    euros. Together, that is 1,850 euros", and one explained in words (see _explained)."""
    given, known = numbers(source), usable(source, question)
    found: set[str] = set()
    written = content_words(source)  # "3 floors" is in the question, and the passages have only "three"

    def add(texts: list[str]) -> None:
        found.update(t for n in texts for t in [n.strip("€$£¥").replace(",", "")] if t not in written)

    before: dict[str, list[float]] = {}  # the numbers of each kind so far
    for line in without_dates(_plain(answer)).split("\n"):
        if line.startswith(SHOWN):  # the program's own
            shown = _NAME.sub("", line)
            add(re.findall(_NUMBER, shown))
            found.add(re.findall(_NUMBER, shown)[-1].replace(",", ""))  # also if the passages have this number, for something else
            known |= {_number(n) for n in re.findall(_NUMBER, shown)}
            continue
        for c in chain(_calculations(line, {}), _chains(line)):
            steps = re.findall(_NUMBER, c.shown)
            if c.right and all(_number(n) in known or is_share(_number(n), known) for n in steps):
                add([c.said, *steps, *re.findall(_NUMBER, c.between), *(f"{_number(n) * 100:g}" for n in steps if _number(n) not in known)])  # 65% for the 0.65
                known.add(_number(c.said))
        for m in _MONEY.finditer(line):
            value, kind = _number(m["number"]), m["sign"] or m["unit"] or ""
            row = before.setdefault(kind, [])
            if kind and value not in known and any(abs(sum(row[-n:]) - value) < 0.001 for n in range(2, len(row) + 1)):
                add([m["number"]])
                known.add(value)
            elif value in known:
                row.append(value)
        for sentence in _SENTENCE.split(line):
            if (result := _explained(sentence, known)) is not None and result > 0:
                if given_as := [n for n in re.findall(_NUMBER, _plain(answer)) if _number(n) not in given and abs(_number(n) - result) < 0.006]:
                    add([*given_as, *(n for n in re.findall(_NUMBER, sentence) if _number(n) in known or is_share(_number(n), known))])
    return found | {n for n in re.findall(_NUMBER, answer) if n not in found and any(x in found and "." in n and _number(x) == _number(n) for x in found)}


def about_sums(sentence: str) -> set[str]:
    """The words of a sentence that only tell how something is calculated: no passage has to say "multiplying" or "in total"."""
    return {w.lower() for w in _ABOUT_SUMS.findall(sentence)}


def is_sum(sentence: str, results: set[str], known: set[float], calculation: bool = True) -> bool:
    """Does a sentence give a result that was calculated (`results`: see calculated), say how it is, or calculate right with `known` numbers?
    `calculation`: also when it only speaks of "the calculation"."""
    says_how = _CALCULATES.search(sentence) and (calculation or re.search(r"\d", sentence) and not re.search(r"\bcalculations?\b", sentence, re.I))
    if results and (content_words(sentence) & results or says_how):
        return True
    return calculates(sentence, known)


def last_calculation(answer: str) -> tuple[float, set[float]] | None:
    """The result of the last right calculation that an answer writes out, and the numbers in it."""
    lines = [line for line in without_dates(_plain(re.sub(rf"{re.escape(MARK)}.*?\)\*", "", answer))).split("\n") if not line.startswith(SHOWN)]
    found = [c for line in lines for c in chain(_calculations(line, {}), _chains(line)) if c.right]
    return (_number(found[-1].said), {_number(n) for n in re.findall(_NUMBER, found[-1].shown)}) if found else None


def explains(answer: str, result: float, source: str, question: str) -> bool:
    """Does an answer show how this result comes about, from numbers of the passages or of its earlier steps?"""
    known = usable(source, question) | {_number(n) for n in calculated(answer, source, question)}
    lines = without_dates(_plain(answer)).split("\n")
    return any(_number(n) == result for n in calculated(answer, source, question)) or any(
        c.right and abs(_number(c.said) - result) < 0.006 and all(_number(n) in known for n in re.findall(_NUMBER, c.shown))
        for line in lines for c in chain(_calculations(line, {}), _chains(line)))


def calculates(sentence: str, known: set[float]) -> bool:
    """Does it write out a right calculation with `known` numbers?"""
    line = without_dates(_plain(sentence))
    return any(c.right and all(_number(n) in known for n in re.findall(_NUMBER, c.shown)) for c in chain(_calculations(line, {}), _chains(line)))
