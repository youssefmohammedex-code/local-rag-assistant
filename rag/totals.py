"""Totals, averages, counts and the rows above or below a limit, worked out over a whole table by code.

"What is the average price of a valve?", "How many trips went to Oslo?", "Which parts have a stock below 50?": a 7B model can't add
up seventy numbers. The rules are those of rag.extremes: only when every word of the question is accounted for by the table."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from rag.citations import _STOPWORDS, content_words, word_forms
from rag.extremes import (
    FILLER,
    MIN_ROWS,
    NUMBER,
    FullTable,
    about,
    called,
    match_words,
    numbers,
    place,
    rows_meant,
    without_summaries,
)

MAX_LISTED = 15  # rows above a limit that are named; of more, only the number and the first ones

_COUNT = re.compile(r"\b(?:how many|(?:the )?(?:total |overall )?(?:number|count) of)\b", re.I)
_TOTAL = re.compile(r"\b(?:(?:in )?total|sum|altogether|combined)\b", re.I)
_AVERAGE = re.compile(r"\b(?:on average|average|mean)\b", re.I)
_LISTS = re.compile(r"\b(?:which|what|list|show|name)\b", re.I)
_LIMIT = re.compile(r"\b(?:(?P<ge>at least|no less than|not less than)|(?P<le>at most|no more than|not more than|up to)|"
                    r"(?P<gt>(?:more|greater|higher|larger|bigger) than|above|over|exceed(?:s|ed|ing)?)|"
                    r"(?P<lt>(?:less|fewer|lower|smaller) than|below|under))\s+"
                    r"(?P<sign>[$€£¥]?)\s?(?P<number>\d[\d,]*(?:\.\d+)?)\s?(?P<percent>%?)(?![.,]?\w)", re.I)
_SAID = {"ge": "of at least", "le": "of at most", "gt": "above", "lt": "below"}
# What is left of the question may not ask for anything else.
_OTHER = re.compile(r"\b(?:how|why|when|not|no|without|except|excluding|besides|other|than|before|after|since|until|between|above|below|over|under|"
                    r"every|each|per|by|or|vs|versus|if|difference|compared?|percent(?:age)?|share|ratio|median|most|least|highest|lowest|largest|smallest|"
                    r"greatest|biggest|fewest|maximum|minimum|max|min|top|cheapest|expensive|second|third|last|next|total|sum|average|mean|"
                    r"at least|at most|more|less|fewer|half|twice)\b", re.I)
_QUANTITY = re.compile(r"\b(?:stock|quantity|qty|units?|pieces|amount|number|on hand|available|inventory)\b", re.I)
_AS_ROWS = re.compile(r"\b(?:list(?:ed)?|table|different|distinct|kinds?|types?|rows?|entries)\b", re.I)
_FILLER = FILLER | set("different distinct unique together exactly go goes went take takes took make makes made contain contains include "
                       "includes included".split())


@dataclass(frozen=True)
class Asked:
    what: str  # "total", "average", "count" or "rows"
    words: set[str]
    counted: set[str]  # the words after "how many"
    totalled: bool = False  # "how many visitors ... in total": a total, if visitors is a column of numbers
    limit: tuple[str, Decimal, str] | None = None  # (kind, number, sign)


def asked_totals(question: str) -> Asked | None:
    """What a question asks to be worked out, or None when it asks for anything else."""
    limits = list(_LIMIT.finditer(question))
    if len(limits) > 1:
        return None
    limit = None
    if limits:
        found = limits[0]
        if not NUMBER.fullmatch(found["number"]):
            return None
        limit = (str(found.lastgroup if found.lastgroup in _SAID else next(k for k in _SAID if found[k])),
                 Decimal(found["number"].replace(",", "")), found["sign"] or found["percent"])
        question = f"{question[:found.start()]} {question[found.end():]}"
    average = bool(_AVERAGE.search(question))
    count = _COUNT.search(question)
    counted: set[str] = set()
    if count:
        for word in re.findall(r"[\w'-]+", question[count.end():]):
            if word.lower() in _STOPWORDS:
                if counted or word.lower() not in ("of", "the"):
                    break
            else:
                counted |= content_words(word)
    totalled = bool(_TOTAL.search(question))
    rest = _AVERAGE.sub(" ", _TOTAL.sub(" ", _COUNT.sub(" ", question)))
    if average or totalled:
        rest = re.sub(r"\bhow much\b", " ", rest, flags=re.I)
    if _OTHER.search(rest) or limit and (average or totalled and not count):  # "Is the total above 100?"
        return None
    if average:
        what = "average"
    elif count:
        what = "count"
    elif totalled:
        what = "total"
    elif limit and _LISTS.search(rest):
        what = "rows"
    else:
        return None
    fill = set().union(*(word_forms(f) for f in _FILLER))
    return Asked(what, {w for w in content_words(rest) if not word_forms(w) & fill}, {w for w in counted if not word_forms(w) & fill}, totalled, limit)


def _unit(cells: list[str]) -> tuple[str, str]:
    """(sign before, unit after) of a column that `numbers` accepted."""
    found = next(m for c in cells if (m := NUMBER.fullmatch(re.sub(r"[*_`]", "", c).strip())))
    return found.group(1), found.group(3)


def _written(value: Decimal, unit: tuple[str, str]) -> str:
    before, after = unit
    return f"{'-' if value < 0 else ''}{before}{abs(value):,f}{' ' if after[:1].isalpha() else ''}{after}"


def work_out(question: str, table: FullTable) -> tuple[str, list[str]] | None:
    """(the result in words, the rows to name with it) for a table that answers the question; None when it may not."""
    asked = asked_totals(question)
    whole = without_summaries(table) if asked else None
    if asked is None or whole is None or len(whole.rows) < MIN_ROWS:
        return None
    table = whole
    if any(re.search(r"\b(?:total|sum|average|avg|mean|count)\b", name, re.I) for name in table.names):
        return None  # "What is the total cost?" may just ask for the column "Total cost"
    numeric = {i: n for i in range(len(table.names)) if (n := numbers([r[i] for r in table.rows])) is not None}
    named = {i: m for i in numeric if (m := match_words(asked.words, called(table, i)))}
    column = max(named, key=lambda i: len(named[i])) if named else None
    if column is not None and any(i != column and not other < named[column] for i, other in named.items()):
        return None
    what = asked.what
    if what == "count" and asked.totalled and asked.limit is None and column is not None:
        what = "total"
    if (column is None) != (what == "count" and asked.limit is None):  # a count needs no column, everything else needs one
        return None
    used = named[column] if column is not None else set()
    if (meant := rows_meant(asked.words, table, numeric, used)) is None:
        return None
    rows, left = meant
    if not rows:
        return None
    which, where = about(rows, left, table), place(table)
    condition = ""
    unit = ("", "")
    values: dict[int, Decimal] = {}
    missing = 0
    if column is not None:
        cells = [r[column] for r in table.rows]
        unit = _unit(cells)
        values = {r: Decimal(str(NUMBER.fullmatch(re.sub(r"[*_`]", "", cells[r]).strip()).group(2)).replace(",", "").replace("−", "-"))  # type: ignore[union-attr]
                  for r in rows if numeric[column][r] is not None}
        missing = len(rows) - len(values)
        if not values:
            return None
    if asked.limit and column is not None:
        kind, limit, sign = asked.limit
        if sign and sign not in unit and (sign == "%" or any(unit)):
            return None
        keep = {"ge": Decimal.__ge__, "le": Decimal.__le__, "gt": Decimal.__gt__, "lt": Decimal.__lt__}[kind]
        values = {r: v for r, v in values.items() if keep(v, limit)}
        rows = list(values)
        condition = f" with {table.names[column]} {_SAID[kind]} {_written(limit, unit)}"
    empty = f" ({missing} without a value left out)" if missing else ""
    if what == "rows" and column is not None:
        if not rows:
            return f"The answer is: none. Not one of {which} of the table{where} is{condition}{empty}.", []
        first = f"; the first {MAX_LISTED} are" if len(rows) > MAX_LISTED else ""
        return f"The answer is: these {len(rows)}. Of {which} of the table{where}, they are the ones{condition}{empty}{first}:", [
            f"{table.rows[r][0]} ({table.names[column]}: {table.rows[r][column]})" if column else table.rows[r][0] for r in rows[:MAX_LISTED]]
    if what == "count":
        targets = [i for i in range(len(table.names)) if i not in numeric and match_words(asked.counted, table.names[i])]
        first_cells = [r[0] for r in table.rows]
        if len(targets) > 1 or not targets and len(set(first_cells)) != len(first_cells):
            return None  # rows that repeat a name are not that many things
        if asked.limit is None and not _AS_ROWS.search(question) and any(_QUANTITY.search(table.names[i]) for i in numeric):
            return None  # "How many valves do we have?": the rows with valves, or their stock?
        if targets:
            different = {table.rows[r][targets[0]] for r in rows} - {""}
            among = f"{which} of the table{where}{condition}{empty}" if left or condition else f"the table{where}"
            return f"The answer is: {len(different)}. That is the number of different entries under {table.names[targets[0]]} in {among}.", []
        if condition:
            return f"The answer is: {len(rows)}. That is how many of {which} of the table{where} are{condition}{empty}.", []
        if left:
            return f"The answer is: {len(rows)}. The table{where} has {len(table.rows)} rows, and this counts {which}.", []
        return f"The answer is: {len(rows)}. That is the number of rows of the table{where}.", []
    if not values or column is None or what == "total" and "%" in unit:
        return None
    result = sum(values.values(), Decimal(0))
    rounded = ""
    if what == "average":
        exact = result / len(values)
        result = exact.quantize(Decimal("0.01"), ROUND_HALF_UP)
        rounded = " (rounded)" if result != exact else ""
        result = result.quantize(Decimal(1)) if result == result.to_integral_value() else result
    return f"The {what} {table.names[column]} of {which} of the table{where}{condition}{empty} is {_written(result, unit)}{rounded}.", []


def totals_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    result = work_out(question, table)
    if result is None:
        return []
    note = "\n".join([result[0], *result[1]])
    return [(note, note)]
