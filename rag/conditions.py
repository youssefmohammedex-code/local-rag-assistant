"""Results over some of the rows: "the average cost of trips over 5 days", "how many homes in Ghent have more than 3 rooms and a rent below
€2,000", "the cheapest trip after 2022".

The condition is taken out of the question and applied to the table; rag.totals and rag.extremes then answer the plain question over the rows
that are left. As there, a condition only counts when it is clear: it names one column of numbers (by its name, its unit or its sign), and it
stands behind a word for the rows. "Cities with more than 5 days" may mean the days of all their trips, and "the cost over 5 days" is no limit
on the trips."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal

from rag.citations import _STOPWORDS, content_words
from rag.extremes import (
    EXTREME,
    NUMBER,
    FullTable,
    NothingLeft,
    called,
    extremes_shown,
    match_words,
    number_columns,
    numbers,
    without_summaries,
)
from rag.totals import (
    _AVERAGE,
    _BETWEEN,
    _COUNT,
    _LIMIT,
    _LISTS,
    _MEDIAN,
    _SAID,
    _TOTAL,
    _YEAR,
    _limits_said,
    _unit,
    _within,
    _written,
    totals_shown,
)

MAX_CONDITIONS = 3

# Other ways to say "more than" and "less than".
_SAME = [(re.compile(rf"\b{said}\s+than\b", re.I), instead) for said, instead in (
    ("older", "with an age more than"), ("younger", "with an age less than"), ("heavier", "with a weight more than"), ("lighter", "with a weight less than"),
    ("taller", "with a height more than"),
    ("longer", "more than"), ("shorter", "less than"), ("more expensive", "that cost more than"), ("(?:cheaper|less expensive)", "that cost less than"))]
_IN_YEAR = re.compile(r"\b(?P<when>in|from|during|of|for|since|after|before)\s+(?:the\s+year\s+)?(?P<year>(?:19|20)\d\d)\b(?P<on>\s+on(?:wards?)?\b)?"
                      r"(?!\s*(?:,|/|-|–|\band\b|\bor\b|\bto\b)\s*(?:in\s+)?\d)(?!-?\w)", re.I)
_SCALES = {"thousand": Decimal(1000), "million": Decimal(10**6), "billion": Decimal(10**9)}
_SCALED = re.compile(rf"\b(\d[\d,]*(?:\.\d+)?)\s+({'|'.join(_SCALES)})\b(?!\s+(?:{'|'.join(_SCALES)}))", re.I)  # "100 million"
_IN_SCALE = re.compile(rf"\b(?:in\s+)?(?:{'|'.join(_SCALES)})s?\b", re.I)
_VERBS = frozenset("have has had having took take takes taking lasted lasting lasts is are was were being".split())
_LEADS = _VERBS | frozenset("that which who whose where with of for and but also a an the".split())
_WORD = r"[^\W\d][\w'-]*"
_AFTER = re.compile(rf"\s+(?P<one>{_WORD})(?P<two>\s+{_WORD})?")
_RESULT = re.compile(r"\b(?:average|mean|median|total|combined|sum|highest|lowest|maximum|minimum|most|least)\s+$", re.I)  # "an average cost above 100"
_NUMBER_OF = re.compile(r"\b(?:number|amount) of\s+$", re.I)
_BY = re.compile(r"\s+by\s+(?:the\s+)?([^\W\d][\w' -]*?)[\s,]*$", re.I)
_UNCLEAR = re.compile(r"\b(?:or|not|never|neither|nor|without|except|excluding|unless|if|than|cannot)\b|n['’]t\b", re.I)
_ROWS = frozenset(("row", "rows", "entry", "entries"))

Limit = tuple[str, Decimal, str]


@dataclass(frozen=True)
class Condition:
    start: int  # where it stands in the question
    end: int
    column: int
    limits: tuple[Limit, ...]
    said: str  # "Days above 5"


def may_have_condition(question: str) -> bool:
    """A cheap look, before any table is read."""
    question = _plain(question)
    return bool((_LIMIT.search(question) or _BETWEEN.search(question) or _IN_YEAR.search(question))
                and any(p.search(question) for p in (_COUNT, _TOTAL, _AVERAGE, _MEDIAN, EXTREME, _LISTS)))


def _plain(question: str) -> str:
    for pattern, instead in _SAME:
        question = pattern.sub(instead, question)
    return _SCALED.sub(lambda m: f"{Decimal(m[1].replace(',', '')) * _SCALES[m[2].lower()].normalize():f}", question)


def _limit_at(match: re.Match[str]) -> tuple[Limit, ...] | None:
    """The limit, or the lower and the upper one."""
    if match.re is _LIMIT:
        found = [(next(k for k in _SAID if match[k]), match["number"], match["sign"] or match["percent"])]
    else:
        n = 1 if match["number1"] else 2
        signs = {match[f"{name}{i}"] for name in ("sign", "percent") for i in (n, 3)} - {""}
        if len(signs) > 1:
            return None
        sign = signs.pop() if signs else ""
        low, high = sorted((match[f"number{i}"] for i in (n, 3)), key=lambda x: float(x.replace(",", "")))
        found = [("ge", low, sign), ("le", high, sign)]
    if not all(NUMBER.fullmatch(number) for _, number, _ in found):
        return None
    return tuple((kind, Decimal(number.replace(",", "")), sign) for kind, number, sign in found)


def _named_before(text: str, table: FullTable, numeric: dict[int, list[float | None]]) -> tuple[int, int] | None:
    """(the column, where its name starts) when a text ends in it: "with a stock", "whose cost was"."""
    text = re.sub(r"(?:\s+(?:is|are|was|were|of))?\s*$", "", text, flags=re.I)
    words = list(re.finditer(_WORD, text))
    for n in (3, 2, 1):
        if len(words) < n or words[-1].end() != len(text) or words[-n].group().lower() in _STOPWORDS:
            continue
        said = content_words(text[words[-n].start():])
        if len(said) == n and len(fits := [i for i in numeric if match_words(said, called(table, i)) == said]) == 1:
            return fits[0], words[-n].start()
    return None


def _unit_after(text: str, table: FullTable, numeric: dict[int, list[float | None]]) -> tuple[int, int] | None:
    """(the column, where its name ends) when a text starts with it: "5 days", "300 pages"."""
    if (after := _AFTER.match(text)) is None:
        return None
    for group in ("two", "one") if after["two"] else ("one",):
        said = content_words(after["one"] + (after["two"] if group == "two" else ""))
        if len(said) == (2 if group == "two" else 1) and len(fits := [i for i in numeric if match_words(said, called(table, i)) == said]) == 1:
            end = after.end(group)
            return fits[0], end + len(m.group()) if (m := re.match(r"\s+(?:long|each)\b", text[end:], re.I)) else end
    return None


def _is_row(word: str, table: FullTable, numeric: dict[int, list[float | None]]) -> bool:
    """Does a word stand for the rows of the table: "trips", "Oslo" or "valves", but not "cities" or "cost"?"""
    said = content_words(word)
    if not said or any(match_words(said, called(table, i)) for i in numeric):
        return False
    others = [i for i in range(1, len(table.names)) if i not in numeric]
    if any(len(content_words(table.names[i])) == 1 and match_words(said, table.names[i]) for i in others):
        return False
    first = [r[0] for r in table.rows]
    file_name = re.sub(r"[\W_]+", " ", table.source.rpartition(".")[0])
    return (word.lower() in _ROWS or bool(match_words(said, f"{table.section} {file_name}")) or len(set(first)) == len(first) and bool(match_words(said, table.names[0]))
            or any(match_words(said, r[i]) for r in table.rows for i in (0, *others)))


def _conditions(question: str, table: FullTable) -> list[Condition]:
    """The clear ones, in the order of the question."""
    numeric = number_columns(table)
    years = [i for i in numeric if all(_YEAR.fullmatch(r[i].strip()) for r in table.rows)]
    ranges = list(_BETWEEN.finditer(question))
    found = sorted([*ranges, *(m for p in (_LIMIT, _IN_YEAR) for m in p.finditer(question) if not any(r.start() <= m.start() < r.end() for r in ranges))],
                   key=lambda m: m.start())
    out: list[Condition] = []
    taken = 0  # words before this belong to an earlier limit
    for match in found:
        if match.re is _IN_YEAR:
            year = match["year"]
            if len(years) != 1 or year in table.section:
                continue
            when, number = match["when"].lower(), Decimal(year)
            kinds = {"after": ("gt",), "before": ("lt",), "since": ("ge",)}.get(when, ("ge",) if match["on"] else ("ge", "le"))
            said = f"{table.names[years[0]]} {'' if len(kinds) == 2 else 'of at least ' if kinds == ('ge',) else f'{when} '}{year}"
            out.append(Condition(match.start(), match.end(), years[0], tuple((k, number, "") for k in kinds), said))
            taken = match.end()
            continue
        if (limits := _limit_at(match)) is None:
            continue
        start, end = match.span()
        named, unit = _named_before(question[taken:start], table, numeric), _unit_after(question[end:], table, numeric)
        sign = limits[0][2]
        if (match.re is _BETWEEN and len(years) == 1 and not sign and not unit and all(_YEAR.fullmatch(str(n)) for _, n, _ in limits)
                and (named is None or named[0] == years[0] or _RESULT.search(question[:taken + named[1]]))):  # "the total cost between 2020 and 2022"
            out.append(Condition(start, end, years[0], limits, f"{table.names[years[0]]} {_limits_said(limits, [str(n) for _, n, _ in limits])}"))
            taken = end
            continue
        if named:
            column, start = named[0], taken + named[1]
            if unit and unit[0] == column:
                end += unit[1]
            elif unit and not _LIMIT.match(question[end + unit[1]:].lstrip()):  # "the cost over 5 days"
                continue
            if of := _NUMBER_OF.search(question[taken:start]):
                start = taken + of.start()
            if _RESULT.search(question[:start]):
                continue
        elif unit:
            column, end = unit[0], end + unit[1]
        elif sign and len(with_sign := [i for i in numeric if sign in _unit([r[i] for r in table.rows])]) == 1:
            column = with_sign[0]
        else:
            continue
        name_start = start
        leads = []
        while (word := re.search(rf"({_WORD})[\s,]*$", question[taken:start])) and word[1].lower() in _LEADS:
            leads.append(word[1].lower())
            start = taken + word.start()
        article = bool({"a", "an", "the"} & set(leads))
        cell_unit = _unit([r[column] for r in table.rows])
        if sign and sign not in cell_unit and (sign == "%" or any(cell_unit)):
            continue  # another currency
        if out and out[-1].end == taken and not question[taken:start].strip(" ,"):
            if not named and not leads and "," not in question[taken:start]:  # "Is the total cost of trips over 5 days more than $1,000?"
                continue
        else:
            before = question[:start]
            if (by := _BY.search(before)) and _named_before(by[1], table, numeric):  # "the 3 largest homes by area with a rent under 1,000"
                before = before[:by.start()]
            nouns = re.findall(r"[\w'-]+", before)
            if not nouns or not _is_row(nouns[-1], table, numeric):
                continue
            joined = "and" in leads or "but" in leads  # "... went to Oslo and took over 5 days", but not "the most trips and more than 5 days"
            if joined and (EXTREME.search(question[:start]) or not (_VERBS & set(leads) or named and not article)):
                continue
        shown = [str(n) if column in years else _written(n, cell_unit) for _, n, _ in limits]
        out.append(Condition(min(start, name_start), end, column, limits, f"{table.names[column]} {_limits_said(limits, shown)}"))
        taken = end
    return out


def _agree(conditions: list[Condition]) -> bool:
    """At most one lower and one upper limit for a column, the lower one below the upper one."""
    for column in {c.column for c in conditions}:
        limits = [limit for c in conditions if c.column == column for limit in c.limits]
        lower = [n for kind, n, _ in limits if kind in ("ge", "gt")]
        upper = [n for kind, n, _ in limits if kind in ("le", "lt")]
        if len(lower) > 1 or len(upper) > 1 or lower and upper and (lower[0] > upper[0] or lower[0] == upper[0] and len(limits) == 2 and "gt" in {k for k, _, _ in limits}):
            return False
    return True


def _applied(question: str, table: FullTable, conditions: list[Condition]) -> tuple[str, FullTable]:
    """(the question without the conditions, the table with only the rows that meet them)"""
    rows = set(range(len(table.rows)))
    said = []
    for c in conditions:
        cells = numbers([r[c.column] for r in table.rows]) or []
        rows &= {r for r in rows if (n := cells[r]) is not None and _within(Decimal(str(n)), c.limits)}
        empty = sum(n is None for n in cells)
        said.append(f"{c.said}{f' ({empty} without a value left out)' if empty else ''}")
    for c in reversed(conditions):
        question = f"{question[:c.start]} {question[c.end:]}"
    return question, replace(table, only=frozenset(rows), condition=f" with {' and '.join(said)}")


def conditioned(question: str, table: FullTable) -> list[tuple[str, FullTable]]:
    """The ways to read a question as a plain one over some of the rows: with all its limits as conditions, and with one of them as what it
    asks ("Which trips over 5 days cost more than $500?")."""
    question = _plain(question)
    if _UNCLEAR.search(_BETWEEN.sub(" ", _LIMIT.sub(" ", question))) or (whole := without_summaries(table)) is None:
        return []
    found = _conditions(question, whole)
    if not 0 < len(found) <= MAX_CONDITIONS or not _agree(found):
        return []
    fewer = [found[:i] + found[i + 1:] for i in reversed(range(len(found)))] if len(found) > 1 else []
    return [_applied(question, whole, some) for some in (found, *fewer)]


def worked_out(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question, over all its rows or over some of them."""
    if found := totals_shown(table, question) or extremes_shown(table, question):
        return found
    if not may_have_condition(question) or _SCALED.search(question) and any(_IN_SCALE.search(x) for x in (*table.names, table.section)):
        return []  # "above 20 million" of a column "Net worth (millions)"
    for plain, some in ((_plain(question), table), *conditioned(question, table)):
        try:
            if found := totals_shown(some, plain) or extremes_shown(some, plain):
                return found
        except NothingLeft as nothing:
            note = f"The answer is: {'0' if _COUNT.search(plain) else 'none'}. {nothing}"
            return [(note, note)]
    return []
