"""The first and the latest rows of a table with dates: "How much did the most recent repair cost?", "When was pump 3 last serviced?", "the
three newest contracts".

Dates are read by code, because a 7B model compares them as badly as other numbers. The rules are those of rag.extremes: only when every word
of the question is accounted for by the table, and only when it is clear which dates are meant."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

from rag.citations import all_forms, content_words, word_forms
from rag.extremes import (
    EXTREME,
    FILLER,
    MAX_TIES,
    MIN_ROWS,
    FullTable,
    about,
    label,
    match_words,
    number_columns,
    place,
    rows_meant,
    spelled_out,
    without_summaries,
)
from rag.ranks import _NUMBERS, MAX_PLACES, _number

Day = tuple[int, int, int, str]  # year, month, day, time; month and day are 0 when the cell doesn't say

_MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
_SWAPPED = re.compile(r"(\d{1,2})([/.])(\d{1,2})\2(\d{4})(?:[ ,]+(\d\d?:\d\d.*))?")  # "05/03/2024": May or March?
_N = rf"(?P<n{{0}}>{'|'.join(_NUMBERS)}|\d{{{{1,2}}}})"
_LATE = r"(?:latest|newest|most recent(?:ly)?|last)"
_EARLY = r"(?:earliest|oldest|first)"
_ENDS = re.compile(rf"\b(?:{_N.format(1)}\s+)?(?:(?P<late>{_LATE})|(?P<early>{_EARLY}))\b(?:\s+{_N.format(2)}\b)?", re.I)
# "The first name", "last week" and "the last row" are not about the dates of the rows.
_NOT_A_DATE = re.compile(r"\b(?:first|last)\s+(?:\w+\s+)?(?:names?|rows?|columns?|entry|entries|words?|letters?|digits?|line|lines|page|pages|section|"
                         r"(?:day|week|month|quarter|year|night|hour|minute|second)s?)\b|\bat (?:first|last)\b|\bfirst (?:class|aid|floor|place|of all)\b", re.I)
_OTHER = re.compile(r"\b(?:how (?:many|long|often|old)|why|if|not|no|or|without|except|excluding|besides|other|than|before|after|since|until|between|above|below|"
                    r"over|under|each|every|per|vs|versus|difference|compared?|percent(?:age)?|total|sum|average|mean|median|count|number of|second|third|next|"
                    r"previous|happens?|versions?|releases?|both|and (?:what|which|who|where|how))\b", re.I)
_PAST = re.compile(r"\b(?:was|were|did|had|has|have|last|most recent(?:ly)?|latest)\b", re.I)
_FILLER = FILLER | set("date dates day time when happened held occurred took place much did does do was were make made".split())
_PLANNED = re.compile(r"\b(?:next|due|expir\w*|planned|deadline|expected|scheduled)\b", re.I)
_IN = re.compile(r"\b(?:in|of|from|during)\s+((?:19|20)\d\d)\b(?!-?\w)", re.I)
_BORN = re.compile(r"\b(?:birth|born|birthday)\b", re.I)
_MADE = re.compile(r"\b(?:birth|born|birthday|built|founded|established|opened|made|introduced)\b", re.I)


def day(cell: str, month_first: bool | None = None) -> Day | None:
    """A date as something to sort by: "2018-03-25 06:58:44", "14 April 1205", "September 24, 2007", "June 1205"."""
    cell = re.sub(r"[*_`]", "", cell).strip()
    time = ""
    if m := re.fullmatch(r"(\d{4})-(\d\d)(?:-(\d\d)(?:[ T](\d\d:\d\d.*))?)?", cell):
        found, time = (int(m[1]), int(m[2]), int(m[3] or 0)), m[4] or ""
    elif (m := re.fullmatch(r"(?:(\d{1,2})(?:st|nd|rd|th)?\.? (?:of )?)?([A-Za-z]{3,9})\.?,? (\d{4})", cell)) and m[2][:3].lower() in _MONTHS:
        found = int(m[3]), _MONTHS[m[2][:3].lower()], int(m[1] or 0)
    elif (m := re.fullmatch(r"([A-Za-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", cell)) and m[1][:3].lower() in _MONTHS:
        found = int(m[3]), _MONTHS[m[1][:3].lower()], int(m[2])
    elif (m := _SWAPPED.fullmatch(cell)) and (month_first is not None or m[2] == "."):
        a, b = int(m[1]), int(m[3])
        found, time = (int(m[4]), *((a, b) if month_first and m[2] == "/" else (b, a))), m[5] or ""
    else:
        return None
    try:
        date(found[0], found[1], found[2] or 1)
    except ValueError:
        return None
    return *found, time.zfill(5) if time else ""


def days(cells: list[str], beside: list[str] | None = None) -> list[Day | None] | None:
    """The cells of a column as dates (None for an empty one), or None when one of them is none, or when it isn't clear what they mean. `beside`: the
    other cells of the table, where "20/03/2024" shows how the "05/03/2024" of this column is meant."""
    swapped = [m for c in (*cells, *(beside or [])) if (m := _SWAPPED.fullmatch(c.strip())) and m[2] == "/"]
    month_first = None
    if swapped:
        first, second = any(int(m[1]) > 12 for m in swapped), any(int(m[3]) > 12 for m in swapped)
        if first == second:
            return None
        month_first = second
    out = [day(c, month_first) if c.strip() and c.strip() not in ("-", "–", "—") else None for c in cells]
    filled = sum(bool(c.strip()) and c.strip() not in ("-", "–", "—") for c in cells)
    return out if filled and filled == sum(d is not None for d in out) else None


def comparable(found: list[Day]) -> bool:
    """Is their order certain? "June 1205" may be before or after "14 June 1205"."""
    return not any(a[:2] == b[:2] and (not a[2]) != (not b[2]) or a[:3] == b[:3] and (not a[3]) != (not b[3]) for a, b in zip(found, found[1:], strict=False))


def may_ask_dates(question: str) -> bool:
    return bool(_ENDS.search(question)) and not _OTHER.search(question) and not _NOT_A_DATE.search(question)


def _column(words: set[str], table: FullTable, numeric: dict[int, list[float | None]]) -> tuple[int, list[Day | None]] | None:
    """The column of dates that is meant: the one that the question names, or the only one."""
    beside = [c for r in table.rows for c in r]
    found: dict[int, list[Day | None] | None] = {}
    for i in range(len(table.names)):
        cells = [r[i] for r in table.rows]
        if i not in numeric and ((read := days(cells, beside)) or any(day(c, False) or day(c, True) for c in cells)):
            found[i] = read  # None: dates, but not clear ones
    if not found:  # years
        found = {i: [(int(n), 0, 0, "") if n is not None else None for n in cells] for i, cells in numeric.items()
                 if re.search(r"\byear\b", table.names[i], re.I) and all(re.fullmatch(r"\d{4}|", r[i].strip()) for r in table.rows)}
    plain = all_forms({"date", "time", "day", "year", "last", "first", "latest"})
    rows = match_words(words, f"{table.section} {table.names[label(table)]}")  # "the last visit" doesn't name the column "Next visit"
    named = {i: used for i in found if (used := {w for w in match_words(words, table.names[i]) - rows if not word_forms(w) & plain})}
    fits = [i for i, used in named.items() if len(used) == max(map(len, named.values()))] if named else [i for i in found if not _PLANNED.search(table.names[i])]
    if len(fits) > 1:
        fits = [i for i in fits if not {w for w in content_words(table.names[i]) if not word_forms(w) & plain}]  # just "Date"
    return (fits[0], when) if len(fits) == 1 and (when := found[fits[0]]) else None


def dates_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    ends = list(_ENDS.finditer(question))
    if len(ends) != 1 or not may_ask_dates(question):
        return []
    [end] = ends
    rest = f"{question[:end.start()]} {question[end.end():]}"
    if EXTREME.search(rest) or end["n1"] and end["n2"]:
        return []
    n = _number(end["n1"] or end["n2"]) if end["n1"] or end["n2"] else 1
    whole = without_summaries(table)
    if whole is None or len(whole.rows) < MIN_ROWS or not 1 <= n <= MAX_PLACES:
        return []
    table = whole
    numeric = number_columns(table)
    year = _IN.search(rest)
    if year:
        rest = f"{rest[:year.start()]} {rest[year.end():]}"
    words = content_words(rest)
    if (chosen := _column(words, table, numeric)) is None:
        return []
    column, when = chosen
    word = (end["late"] or end["early"]).lower()
    late = bool(end["late"])
    name = table.names[column]
    named = match_words(words, name)
    if _BORN.search(name) and (word != "oldest" and not named):
        return []  # the newest employee is not the youngest one
    if word == "oldest" and not named and table.names[label(table)].strip().lower() == "name" and not _MADE.search(name):
        return []  # nor is the oldest one the one who started first
    of = re.match(r"\s*([^\W\d][\w'-]*)", question[end.end():])
    row_names = f"{table.section.rpartition(' > ')[2]} {table.names[0]} {table.names[label(table)]} {name}"
    if of and (thing := content_words(of[1])) and not match_words(thing, row_names) and any(
            match_words(thing, table.names[i]) for i in range(len(table.names)) if i not in numeric):
        return []  # "the newest customer" is not the one with the latest invoice
    fill = all_forms(_FILLER)
    numbers_named = set().union(*(match_words(words, table.names[i]) for i in numeric))
    if (meant := rows_meant({w for w in words - named - numbers_named if not word_forms(w) & fill}, table, numeric, set())) is None:
        return []
    rows, left = meant
    if year:
        rows = [r for r in rows if (d := when[r]) and d[0] == int(year[1])]
        table = replace(table, only=frozenset(rows), condition=f"{table.condition} with {name} in {year[1]}")
    dated = {r: d for r in rows if (d := when[r]) is not None}
    if len(dated) < max(2, n + (n > 1)) or not comparable(sorted(dated.values())):
        return []
    today = date.today()
    if late and _PAST.search(question) and max(dated.values())[:3] > (today.year, today.month, today.day):
        return []  # a planned one is not "the last inspection"
    order = sorted(dated, key=lambda r: dated[r], reverse=late)
    top = [r for r in order if dated[r] == dated[order[0]]] if n == 1 else order[:n]
    if len(top) > (MAX_TIES if n == 1 else n) or n > 1 and len(order) > n and dated[order[n]] == dated[order[n - 1]]:
        return []
    missing = len(rows) - len(dated)
    kind = "latest" if late else "earliest"
    name_of = label(table)
    have = f"this one, {table.names[name_of]} {table.rows[top[0]][name_of]}, has" if len(top) == 1 else "these have" if n == 1 else f"these {n} have"
    said = (f"The answer is {'this row' if len(top) == 1 else f'these {len(top)} rows'}. Of {about(rows, left, table)} of the table{place(table)}"
            f"{f' ({missing} without a date left out)' if missing else ''}, {have} the {kind} {name}{', in this order' if n > 1 else ''}:")
    note = "\n".join([said, *(spelled_out(table, table.rows[r]) for r in top)])
    return [(note, note)]
