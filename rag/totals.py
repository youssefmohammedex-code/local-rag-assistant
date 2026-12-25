"""Totals, averages, counts and the rows above, below or between limits, worked out over a whole table by code, also per group.

"What is the average price of a valve?", "How many trips went to each city?", "Which parts have a stock below 50?": a 7B model can't
add up seventy numbers. The rules are those of rag.extremes: only when every word of the question is accounted for by the table."""

from __future__ import annotations

import re
from collections.abc import Callable, Container
from dataclasses import dataclass, replace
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
MAX_GROUPS = 25  # a list of more groups is no answer

_COUNT = re.compile(r"\b(?:how many|(?:the )?(?:total |overall )?(?:number|count) of)\b", re.I)
_TOTAL = re.compile(r"\b(?:(?:in )?total|sum|altogether|combined)\b", re.I)
_AVERAGE = re.compile(r"\b(?:on average|average|mean)\b", re.I)
_LISTS = re.compile(r"\b(?:which|what|list|show|name)\b", re.I)
_AMOUNT = r"(?P<sign{0}>[$€£¥]?)\s?(?P<number{0}>\d[\d,]*(?:\.\d+)?)\s?(?P<percent{0}>%?)"
_BETWEEN = re.compile(rf"\b(?:between\s+{_AMOUNT.format(1)}\s*and|from\s+{_AMOUNT.format(2)}\s*to)\s+{_AMOUNT.format(3)}(?![.,]?\w)", re.I)
# "per city", "for each city", "in every city"; "by city" unless one of the others is there, and then "by train" is not a group.
_EACH = re.compile(r"\b(?:per|(?:(?:for|in|of|at|to|from|on|with|by)\s+)?(?:each|every)(?:\s+(?:one\s+)?of\s+the)?)\s+([^\W\d][\w'-]*)", re.I)
_BY = re.compile(r"\bby\s+([^\W\d][\w'-]*)", re.I)
_BEST = re.compile(r"(?<!\bat )\b(?:(?P<max>highest|largest|biggest|greatest|most|maximum)|(?P<min>lowest|smallest|least|fewest|minimum))\b", re.I)
_COMMON = re.compile(r"\b(?P<which>most|least) (?:common|frequent)\s+([^\W\d][\w'-]*)", re.I)
_AND_MORE = re.compile(r"\s*(?:,|/|&|\band\b|\bor\b)\s*\w", re.I)  # "for each city and year"
_WHICH = re.compile(r"\b(?:which|what)\s+([^\W\d][\w'-]*)", re.I)
_LIMIT = re.compile(r"\b(?:(?P<ge>at least|no less than|not less than)|(?P<le>at most|no more than|not more than|up to)|"
                    r"(?P<gt>(?:more|greater|higher|larger|bigger) than|above|over|exceed(?:s|ed|ing)?)|"
                    r"(?P<lt>(?:less|fewer|lower|smaller) than|below|under))\s+"
                    r"(?P<sign>[$€£¥]?)\s?(?P<number>\d[\d,]*(?:\.\d+)?)\s?(?P<percent>%?)(?![.,]?\w)", re.I)
_SAID = {"ge": "of at least", "le": "of at most", "gt": "above", "lt": "below"}
# What is left of the question may not ask for anything else.
_OTHER = re.compile(r"\b(?:how|why|when|not|no|without|except|excluding|besides|other|than|before|after|since|until|between|above|below|over|under|"
                    r"every|each|per|or|vs|versus|if|difference|compared?|percent(?:age)?|share|ratio|median|most|least|highest|lowest|largest|smallest|"
                    r"greatest|biggest|fewest|maximum|minimum|max|min|top|cheapest|expensive|second|third|last|next|total|sum|average|mean|"
                    r"at least|at most|more|less|fewer|half|twice)\b", re.I)
_YEAR = re.compile(r"(?:19|20)\d\d")
_QUANTITY = re.compile(r"\b(?:stock|quantity|qty|units?|pieces|amount|number|on hand|available|inventory)\b", re.I)
_AS_ROWS = re.compile(r"\b(?:list(?:ed)?|table|different|distinct|kinds?|types?|rows?|entries)\b", re.I)
_FILLER = FILLER | set("different distinct unique together exactly go goes went take takes took make makes made contain contains include "
                       "includes included".split())


@dataclass(frozen=True)
class Asked:
    what: str  # "total", "average", "count" or "rows", or, for each group, "highest" or "lowest"
    words: set[str]
    counted: set[str]  # the words after "how many"
    totalled: bool = False  # "how many visitors ... in total": a total, if visitors is a column of numbers
    limits: tuple[tuple[str, Decimal, str], ...] = ()  # (kind, number, sign): one, or a lower and an upper one
    group: str = ""  # "city" in "per city": a result for each entry of that column
    by: bool = False  # the group was asked for with "by", which may mean something else ("the trips by train")
    best: Callable | None = None  # max or min: only the group with the highest or lowest result


def _limits(question: str) -> tuple[tuple[tuple[str, Decimal, str], ...], str] | None:
    """(the limits, the question without them), or None when they aren't one limit or one range."""
    found = list(_LIMIT.finditer(question))
    if between := _BETWEEN.search(question):
        n = 1 if between["number1"] else 2
        if found or not all(NUMBER.fullmatch(between[f"number{i}"]) for i in (n, 3)):
            return None
        signs = {between[f"{name}{i}"] for name in ("sign", "percent") for i in (n, 3)} - {""}
        if len(signs) > 1:
            return None
        low, high = sorted(Decimal(between[f"number{i}"].replace(",", "")) for i in (n, 3))
        sign = signs.pop() if signs else ""
        return (("ge", low, sign), ("le", high, sign)), f"{question[:between.start()]} {question[between.end():]}"
    if len(found) > 2 or not all(NUMBER.fullmatch(m["number"]) for m in found):
        return None
    limits = tuple((next(k for k in _SAID if m[k]), Decimal(m["number"].replace(",", "")), m["sign"] or m["percent"]) for m in found)
    if len(found) == 2:  # "more than 10 but less than 30"
        if not re.fullmatch(r"\s*,?\s*(?:and|but)\s*", question[found[0].end():found[1].start()], re.I):
            return None
        lower, upper = sorted(limits, key=lambda limit: limit[0] in ("le", "lt"))
        if lower[0] in ("le", "lt") or upper[0] in ("ge", "gt") or lower[1] > upper[1] or len({lower[2], upper[2]} - {""}) > 1:
            return None
        limits = (lower, upper)
    return limits, f"{question[:found[0].start()]} {question[found[-1].end():]}" if found else question


def _grouping(question: str) -> tuple[str, bool, Callable | None, str] | None:
    """(the word for the group, was it asked for with "by", max or min, the question without these words); None for two groups."""
    best: Callable | None = None
    if common := _COMMON.search(question):
        return common[2], False, max if common["which"].lower() == "most" else min, f"{question[:common.start()]} how many {question[common.end():]}"
    superlatives = list(_BEST.finditer(question))
    each = list(_EACH.finditer(question)) or list(_BY.finditer(question))
    if each and _AND_MORE.match(question, each[-1].end()):
        return None
    if len(superlatives) == 1 and (each or _WHICH.search(question)):
        found = superlatives[0]
        best = max if found["max"] else min
        # "the most trips" counts them, "the highest total cost" doesn't.
        counts = found.group().lower() in ("most", "fewest", "least") and not (_TOTAL.search(question) or _AVERAGE.search(question))
        group = each[-1] if each else _WHICH.search(question)
        assert group is not None
        words = " how many " if counts else " "
        spans = sorted([(group.start(), group.end(), " "), (found.start(), found.end(), words)])
        for start, end, instead in reversed(spans):
            question = f"{question[:start]}{instead}{question[end:]}"
        return group[1], False, best, question
    if each:
        return each[-1][1], each[-1].group().lower().startswith("by ") and not _EACH.search(question), None, (
            f"{question[:each[-1].start()]} {question[each[-1].end():]}")
    return "", False, None, question


def asked_totals(question: str) -> Asked | None:
    """What a question asks to be worked out, or None when it asks for anything else."""
    asked_for = question
    if (limited := _limits(question)) is None:
        return None
    limits, question = limited
    if (grouped := _grouping(question)) is None:
        return None
    group, by, best, question = grouped
    each = bool(best and (_EACH.search(asked_for) or _BY.search(asked_for)))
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
    if _OTHER.search(rest) or limits and (average or totalled and not count) or best and limits:  # "Is the total above 100?"
        return None
    if average:
        what = "average"
    elif count:
        what = "count"
    elif totalled:
        what = "total"
    elif best and each:  # "the highest price of each kind"
        what, best = "highest" if best is max else "lowest", None
    elif limits and not group and _LISTS.search(rest):
        what = "rows"
    else:
        return None
    fill = set().union(*(word_forms(f) for f in _FILLER))
    return Asked(what, {w for w in content_words(rest) if not word_forms(w) & fill}, {w for w in counted if not word_forms(w) & fill}, totalled,
                 limits, group, by, best)


def _unit(cells: list[str]) -> tuple[str, str]:
    """(sign before, unit after) of a column that `numbers` accepted."""
    found = next(m for c in cells if (m := NUMBER.fullmatch(re.sub(r"[*_`]", "", c).strip())))
    return found.group(1), found.group(3)


def _written(value: Decimal, unit: tuple[str, str]) -> str:
    before, after = unit
    return f"{'-' if value < 0 else ''}{before}{abs(value):,f}{' ' if after[:1].isalpha() else ''}{after}"


def _group_column(asked: Asked, table: FullTable, numeric: Container[int]) -> int | None:
    """The column that a question's group names; None when none or several do."""
    named = [i for i, name in enumerate(table.names) if match_words(content_words(asked.group), name)]
    if len(named) > 1:  # "per product line": there may be a column "Product name" too
        named = [i for i in named if match_words(asked.words, table.names[i])]
    if len(named) != 1:
        return None
    # "Cost per day" is a rate. Of the columns of numbers, only years are groups.
    return named[0] if named[0] not in numeric or all(_YEAR.fullmatch(r[named[0]].strip()) for r in table.rows) else None


def _per_group(asked: Asked, what: str, table: FullTable, by: int, column: int | None, rows: list[int], values: dict[int, Decimal],
               unit: tuple[str, str], over: str) -> tuple[str, list[str]] | None:
    """A result for each entry of the column `by`, or only the highest or lowest. `rows` are those meant, `values` the numbers of
    those within the limits."""
    members: dict[str, list[int]] = {}
    said: dict[str, str] = {}
    for r in rows:
        if name := re.sub(r"[*_`]", "", table.rows[r][by]).strip():
            members.setdefault(name.casefold(), []).append(r)
            said.setdefault(name.casefold(), name)
    if sum(map(len, members.values())) < len(rows) or not 2 <= len(members) <= MAX_GROUPS:
        return None
    if len(members) == len(rows) and (what == "count" or not asked.best):
        return None  # every group is one row
    results: dict[str, Decimal] = {}
    names: dict[str, str] = {}  # of the rows with the highest or lowest number
    if what == "count":
        targets = [i for i, name in enumerate(table.names) if i != by and i != column and match_words(asked.counted, name)]
        if len(targets) > 1:
            return None
        first = targets[0] if targets else 0
        if not first and len({r[0] for r in table.rows}) != len(table.rows):
            return None  # rows that repeat a name are not that many things
        for g, of in members.items():
            results[g] = Decimal(len({table.rows[r][first] for r in of if column is None or r in values} - {""}))
        name = f"number of different entries under {table.names[first]}" if targets and first else "number of rows"
        unit = ("", "")
    else:
        if any(not any(r in values for r in of) for of in members.values()) or what == "total" and "%" in unit:
            return None
        for g, of in members.items():
            numbers_of = [values[r] for r in of if r in values]
            if what in ("highest", "lowest"):
                results[g] = (max if what == "highest" else min)(numbers_of)
                have = [table.rows[r][0] for r in of if r in values and values[r] == results[g]]
                if by and column and len(have) <= 3:
                    names[g] = f" ({' and '.join(have)})"
            else:
                results[g] = sum(numbers_of, Decimal(0)) / (len(numbers_of) if what == "average" else 1)
        name = f"{what} {table.names[column or 0]}"
    shown = {g: _rounded(v) if what == "average" else (v, False) for g, v in results.items()}
    rounded = " (rounded)" if any(r for _, r in shown.values()) else ""
    if asked.best:
        top = [g for g, v in results.items() if v == asked.best(results.values())]
        if len(top) > 3:
            return None
        kind = "highest" if asked.best is max else "lowest"
        return (f"The answer is: {' and '.join(said[g] for g in top)}. Of the {len(members)} entries under {table.names[by]}, "
                f"{'it has' if len(top) == 1 else 'they have'} the {kind} {name}: {_written(shown[top[0]][0], unit)}{rounded}, over {over}."), []
    exact = ", to two decimals," if rounded else ""  # told "(rounded)", the model rounded them again: "about €40"
    return f"The answer is this list: the {name}{exact} for each {table.names[by]}, over {over}:", [
        f"{said[g]}: {_written(v, unit)}{names.get(g, '')}" for g, (v, _) in shown.items()]


def _rounded(exact: Decimal) -> tuple[Decimal, bool]:
    """(the number with at most two decimals, was it rounded?)"""
    result = exact.quantize(Decimal("0.01"), ROUND_HALF_UP)
    changed = result != exact
    return result.quantize(Decimal(1)) if result == result.to_integral_value() else result, changed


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
    by = _group_column(asked, table, numeric) if asked and asked.group else None
    if asked.group and by is None:
        if not asked.by:
            return None
        asked = replace(asked, words=asked.words | content_words(asked.group), group="")  # "the trips by train"
    named = {i: m for i in numeric if i != by and (m := match_words(asked.words, called(table, i)))}
    column = max(named, key=lambda i: len(named[i])) if named else None
    if column is not None and any(i != column and not other < named[column] for i, other in named.items()):
        return None
    what = asked.what
    if what == "count" and asked.totalled and not asked.limits and column is not None:
        what = "total"
    if (column is None) != (what == "count" and not asked.limits):  # a count needs no column, everything else needs one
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
    if asked.limits and column is not None:
        for kind, limit, sign in asked.limits:
            if sign and sign not in unit and (sign == "%" or any(unit)):
                return None
            keep = {"ge": Decimal.__ge__, "le": Decimal.__le__, "gt": Decimal.__gt__, "lt": Decimal.__lt__}[kind]
            values = {r: v for r, v in values.items() if keep(v, limit)}
        rows = list(values)
        years = all(_YEAR.fullmatch(c.strip()) for c in cells)
        said = [str(n) if years else _written(n, unit) for _, n, _ in asked.limits]
        if [kind for kind, _, _ in asked.limits] == ["ge", "le"]:
            low, high = said
            condition = f" with {table.names[column]} between {low} and {high} (both included)"
        else:
            condition = f" with {table.names[column]} {' and '.join(f'{_SAID[k]} {n}' for (k, _, _), n in zip(asked.limits, said, strict=True))}"
    empty = f" ({missing} without a value left out)" if missing else ""
    if by is not None:
        single = len({table.rows[r][by].casefold() for r in meant[0]}) == len(meant[0])
        if not (single and what == "average" and not asked.best):  # "the average cost per trip" is that of all trips
            counts_rows = what == "count" and any(_QUANTITY.search(table.names[i]) for i in numeric)
            over = f"{which} of the table{where}{condition}{empty}{' (rows are counted, not what is in stock)' if counts_rows else ''}"
            return _per_group(asked, what, table, by, column, meant[0], values, unit, over)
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
        if not asked.limits and not _AS_ROWS.search(question) and any(_QUANTITY.search(table.names[i]) for i in numeric):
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
        result, changed = _rounded(result / len(values))
        rounded = " (rounded)" if changed else ""
    return f"The {what} {table.names[column]} of {which} of the table{where}{condition}{empty} is {_written(result, unit)}{rounded}.", []


def totals_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    result = work_out(question, table)
    if result is None:
        return []
    note = "\n".join([result[0], *result[1]])
    return [(note, note)]
