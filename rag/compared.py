"""Two groups of a table compared: "How many more trips went to Oslo than to Lima?", "Did the total cost rise from 2021 to 2022, and by how much?".

Such a question names two entries of one column, and is two plain questions that rag.conditions can answer: "How many trips went to Oslo?" and "How
many trips went to Lima?". Both have to be clear by the rules there, and be about the same number; then code subtracts one from the other."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from rag.citations import content_words
from rag.conditions import _cells_named, worked_out
from rag.extremes import FullTable, called, match_words, number_columns, without_summaries
from rag.shares import _COUNT_IS, _NUMBER, _THINGS, _TOTAL_IS, _counted, _decimal
from rag.totals import _AVERAGE, _MEDIAN, _TOTAL, _YEAR, _unit, _written

_UP = r"more|higher|larger|greater|bigger|older|heavier|taller|longer"
_DOWN = r"fewer|less|lower|smaller|younger|lighter|shorter"
_OF = {"older": "age", "younger": "age", "heavier": "weight", "lighter": "weight", "taller": "height", "longer": "length", "shorter": "length"}
_DIR = rf"(?P<dir>{_UP}|{_DOWN})"
_PERCENT = r"(?:percent|per\s+cent|%)"
_A, _B = "\u27e81\u27e9", "\u27e82\u27e9"  # stand for the two entries while a question is read
_MARK = r"\u27e8[12]\u27e9"
_COMPARED_WITH = re.compile(r"^\W*(?:compared|in\s+comparison)\s+(?:with|to)\s+(?P<right>[^,]+),\s*(?P<rest>.+)$", re.I)
_COMPARED_LAST = re.compile(r",?\s+(?:compared|in\s+comparison)\s+(?:with|to)\s+(?P<right>[^,]+)$", re.I)
_MORE = re.compile(rf"^\W*(?:by\s+)?(?:how\s+(?P<how>many|much)(?:\s+(?P<percent>{_PERCENT}))?|(?P<percent2>what\s+(?:percentage|percent)))\s+{_DIR}\b(?P<left>.*)\s+than\s+(?P<right>.+)$", re.I)
_CHANGE = re.compile(rf"^\W*(?:by\s+)?(?:how\s+much|(?P<percent>how\s+(?:many|much)\s+{_PERCENT}|what\s+(?:percentage|percent)))\s+did\s+(?P<what>.+?)\s+"
                     r"(?:(?P<up>rise|grow|increase|go\s+up|improve)|change|(?P<down>fall|drop|decrease|decline|shrink|go\s+down))"
                     rf"\s+(?:from|between)\s+(?P<left>{_MARK})\s+(?:to|and)\s+(?P<right>{_MARK})(?P<tail>.*)$", re.I)
_DIFFERENCE = re.compile(r"^\W*what(?:['’]s|\s+(?:is|was))\s+the\s+(?P<kind>(?!per)[\w' -]+?\s+)?difference\s+(?:(?:in|of)\s+(?P<what>.+?)\s+)?between\s+(?P<left>.+)\s+and\s+(?P<right>.+)$", re.I)
_WHICH = re.compile(rf"^\W*(?:which|who|what)\b(?P<kind>.*?)\b{_DIR}\b(?P<what>.*?),\s*(?P<left>[^,]+?)\s*,?\s+or\s+(?P<right>[^,]+)$", re.I)
_WERE = re.compile(rf"^\W*(?:were|are|was|is|did|do|does|have|has)\s+(?P<kind>.*?)\b{_DIR}\b(?P<left>.*)\s+or\s+(?P<right>.+)$", re.I)
_MAY = re.compile(rf"\b(?:{_UP}|{_DOWN})\b.*\b(?:than|or|compared|comparison)\b|\b(?:compared|comparison)\b.*\b(?:{_UP}|{_DOWN})\b|\bdifference\b.*\bbetween\b|"
                  r"\b(?:how\s+(?:much|many)|what\s+percent(?:age)?)\b.*\b(?:from|between)\b.*\d{4}", re.I)
_YEARS = re.compile(r"(?<![\w$€£¥.,/-])(?:19|20)\d\d(?![\w%/-]|[.,]\d)")
_NUMBER_OF = re.compile(r"\b(?:the\s+)?(?:total\s+)?number\s+of\b", re.I)
_ONE = re.compile(r"\b(?:an?|each|every|per|usually|normally|typically|times|twice)\b", re.I)  # "a trip to Oslo" costs no total
_SMALL = set("the those these ones one that there it we they you i our their of for from to by in at on with did do does was were is are had has have been a an".split())
_VERBS = re.compile(r"\b(?:sell|sold|make|made|earn|earned|(?:bring|brought)(?:\s+in)?|work|works|worked|get|got|receive|received|generate|generated)\b", re.I)
_SPENT = re.compile(r"\b(?:spend|spent)\b", re.I)
_NO_SUM = re.compile(r"\b(?:price|rate|rating|score|age|temperature|speed|height|weight|percentage|percent|grade)\b", re.I)
_HEAD_ENDS = re.compile(rf"\s(?:of|in|from|to|by|with|at|on|for|over|under|above|below|between|that|which|who|did|do|does|was|were|is|are|had|has|have|went|cost|took|work\w*|{_MARK})\b|{_MARK}", re.I)
_RESULT = re.compile(rf"^The ((?:average|median) .*?) of .* is ((?:{_NUMBER}).*?)( \(rounded\))?\.$", re.S)
_ONE_ROW = re.compile(r"\bof the (?:one |only )?row\b|\b1 rows?\b")


def may_compare(question: str) -> bool:
    return _MAY.search(question) is not None


def _pair(question: str, table: FullTable) -> tuple[int, list[tuple[int, int, str]]] | None:
    """(the column, where its two entries stand and what they are) when a question names two entries of exactly one column, each of them once."""
    numeric = number_columns(table)
    held: dict[int, list[tuple[int, int, str]]] = {}
    for start, end, cell, columns in _cells_named(question, table, numeric):
        for i in columns:
            held.setdefault(i, []).append((start, end, next(r[i] for r in table.rows if r[i].casefold() == cell)))
    years = [i for i in numeric if all(_YEAR.fullmatch(r[i].strip()) for r in table.rows)]
    if len(years) == 1:
        there = {r[years[0]].strip() for r in table.rows}
        said = [(m.start(), m.end(), m.group()) for m in _YEARS.finditer(question)]
        if said and all(y in there for _, _, y in said):
            held[years[0]] = said
    several = [(i, found) for i, found in held.items() if len({cell for _, _, cell in found}) > 1]
    return several[0] if len(several) == 1 and len(several[0][1]) == 2 else None


def _again(right: str, left: str, table: FullTable, column: int) -> str | None:
    """What follows the second entry ("than to Lima | in 2022"), if the words before it only repeat what stands before the first one."""
    mark = re.search(_MARK, right)
    if mark is None:
        return None
    after = right[mark.end():]
    known = f"{left} {table.names[column]}"
    def repeated(text: str) -> bool:
        said = {w for w in content_words(text) if w not in _SMALL}
        return match_words(said, known) == said
    if not repeated(right[:mark.start()]):
        return None
    return "" if repeated(after) else after


def _read(question: str, table: FullTable, column: int) -> tuple[str, str, bool, str, str] | None:
    """(what is asked: "more", "change", "difference" or "which", the word for the direction, in percent?, the words of the plain question with the mark of
    its entry, that mark)."""
    if first := _COMPARED_WITH.match(question):
        question = f"{first['rest']} than {first['right']}"
    elif last := _COMPARED_LAST.search(question):
        question = f"{question[:last.start()]} than {last['right']}"
    if match := _CHANGE.match(question):
        return "change", "fewer" if match["down"] else "more" if match["up"] else "", bool(match["percent"]), f"{match['what']} for {match['right']}{match['tail']}", match["right"]
    for kind, pattern in (("more", _MORE), ("difference", _DIFFERENCE), ("which", _WHICH), ("which", _WERE)):
        if (match := pattern.match(question)) is None:
            continue
        said = match.groupdict()
        left, right = said["left"], said["right"]
        if len(re.findall(_MARK, left)) != 1 or len(re.findall(_MARK, right)) != 1:
            return None
        before = f"{said.get('kind') or ''} {said.get('what') or ''}"
        if (tail := _again(right, f"{before} {left}", table, column)) is None:
            return None
        found = re.search(_MARK, left)
        assert found is not None
        if pattern is _WHICH:  # "Which city had more trips, Oslo or Lima?"
            of_column = content_words(table.names[column])
            before = " ".join(w for w in before.split() if not match_words(content_words(w), " ".join(of_column)))
        link = " for" if pattern in (_WHICH, _DIFFERENCE) and before.strip() else ""
        return kind, (said.get("dir") or "").lower(), bool(said.get("percent") or said.get("percent2")), f"{before}{link} {left} {tail}", found.group()
    return None


def _plain(words: str, direction: str, kind: str, table: FullTable) -> tuple[str, bool] | None:
    """(the plain question for one of the entries, may it add up several rows?)"""
    cells = " ".join([*table.names, *{c for r in table.rows for i, c in enumerate(r) if i}])
    def small(match: re.Match[str]) -> str:  # "were sold" says nothing, unless a column is called "Sold"
        return match.group() if match_words(content_words(match.group()), cells) else " "
    numeric = [i for i in number_columns(table) if not all(_YEAR.fullmatch(r[i].strip()) for r in table.rows)]
    words = _VERBS.sub(small, words)
    words = _SPENT.sub(" " if any(match_words(content_words(words), called(table, i)) for i in numeric) else "cost", words)  # "the days we spent in Oslo"
    words = f"{words} {_OF.get(direction, '')}".strip()
    if _NUMBER_OF.search(words):
        return f"How many {_NUMBER_OF.sub(' ', words)} are there?", True
    if _AVERAGE.search(words) or _MEDIAN.search(words):
        return f"What is the {words}?", True
    if direction in ("more", "fewer", "less"):
        head = content_words(_TOTAL.sub(" ", _HEAD_ENDS.split(f" {words}", maxsplit=1)[0]))
        counted = [i for i in numeric if head and match_words(head, called(table, i)) == head]
        if not counted and (kind == "much" or not head):
            counted = [i for i in numeric if match_words(content_words(words), called(table, i))]
        if len(counted) > 1 or kind == "much" and not counted:
            return None
        if not counted:
            return f"How many {_TOTAL.sub(' ', words)}?", True
        return f"What is the total {_TOTAL.sub(' ', words)}?", bool(_TOTAL.search(words)) or not _NO_SUM.search(table.names[counted[0]])
    return f"What is the {words}?" if _TOTAL.search(words) else f"What is the total {words}?", bool(_TOTAL.search(words))


def _value(note: str) -> tuple[str, str, bool] | None:
    """(what a result is, the number as it is written, was it rounded?)"""
    if match := _RESULT.match(note):
        return match[1], match[2], bool(match[3])
    if match := _TOTAL_IS.match(note):
        return note.split(" of ", 1)[0], match[1], False
    if match := _COUNT_IS.match(note):
        return f"count {_THINGS.findall(f'{note} ')}", match[1], False
    return None


def compared_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    question = question.strip().rstrip("?.! ")
    whole = without_summaries(table) if may_compare(question) else None
    if whole is None or _ONE.search(question) or re.search(r"\b(?:not|without|except|why)\b|n['’]t\b", question, re.I):
        return []
    if (pair := _pair(question, whole)) is None:
        return []
    column, [(start, end, one), (start2, end2, two)] = pair
    marked = f"{question[:start]}{_A}{question[end:start2]}{_B}{question[end2:]}"
    if (read := _read(marked, whole, column)) is None:
        return []
    kind, direction, percent, words, mark = read
    first, second = (one, two) if mark == _A else (two, one)
    much = "much" if re.match(r"\W*(?:compared[^,]*,\s*)?(?:by\s+)?how\s+much\b", question, re.I) else ""
    if (plain := _plain(words, direction or "higher", much, whole)) is None:
        return []
    results = []
    for entry in (first, second):
        found = worked_out(table, re.sub(r"\s+", " ", plain[0].replace(mark, entry)))
        name = table.names[column]
        if len(found) != 1 or "\n" in found[0][0] or not (f"{name} is {entry}" in found[0][0] or f"{name} {entry}" in found[0][0]):
            return []  # the entry chose no rows
        if (value := _value(found[0][0])) is None or not plain[1] and not _ONE_ROW.search(found[0][0]):
            return []
        results.append((entry, found[0][0], *value))
    note = _compared(kind, direction, percent, results)
    return [(note, note)] if note else []


def _compared(kind: str, direction: str, percent: bool, results: list[tuple[str, str, str, str, bool]]) -> str:
    """The comparison with both results it comes from; "" when they are not about the same number."""
    (one, note, what, said, rounded), (two, note2, what2, said2, rounded2) = results
    a, b = _decimal(said), _decimal(said2)
    if what != what2 or a is None or b is None:
        return ""
    counts = what.startswith("count")
    down = re.fullmatch(_DOWN, direction) is not None
    first, last = ((two, said2, note2), (one, said, note)) if kind == "change" else ((one, said, note), (two, said2, note2))
    shown_notes = [_counted(m) if (m := _COUNT_IS.match(n)) else n for _, _, n in (first, last)]
    from_both = f"{first[0]}: {first[1]}. {last[0]}: {last[1]}. {' '.join(shown_notes)}"
    if a == b:
        return f"The answer is: {'neither' if kind == 'which' else 'no difference'}, both have the same number. {from_both}"
    unit = _unit([said])
    size = f"{_written(abs(a - b), unit)}{' (rounded)' if rounded or rounded2 else ''}"
    high, low = (one, two) if a > b else (two, one)
    less = "fewer" if counts else "less"
    if kind == "which":
        best, other = (low, high) if down else (high, low)
        return f"The answer is: {best}. It has {size} {less if down else 'more'} than {other}. {from_both}"
    if percent:
        if "%" in unit or b <= 0 or a < 0 or (rounded or rounded2) and b < 10:
            return ""
        exact = 100 * abs(a - b) / b
        shown = exact.quantize(Decimal("0.1"), ROUND_HALF_UP)
        size = f"{shown.normalize():f}%{'' if shown == exact else ' (rounded)'}"
    if kind == "difference":
        return f"The answer is: {size}. The number for {high} is higher than the one for {low}. {from_both}"
    if kind == "change":
        went = "rose" if a > b else "fell"
        return f"The answer is: it {went} by {size}{', so it did not ' + ('fall' if a > b else 'rise') if direction and (a > b) == down else ''}. {from_both}"
    if (a > b) == down:
        return f"The answer is: not {'less' if down else 'more'} but {size} {'more' if down else less}. {one} has {'more' if down else less} than {two}. {from_both}"
    return f"The answer is: {size} {less if down else 'more'}. {from_both}"
