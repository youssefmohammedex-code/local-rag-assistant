"""Totals, averages, medians, counts and the rows above, below or between limits, worked out over a whole table by code, also per group.

"What is the average price of a valve?", "How many trips went to each city?", "Which parts have a stock below 50?": a 7B model can't
add up seventy numbers. The rules are those of rag.extremes: only when every word of the question is accounted for by the table."""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable, Container
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal

from rag.citations import _STOPWORDS, content_words, word_forms
from rag.extremes import (
    _ID,
    FILLER,
    MIN_ROWS,
    NUMBER,
    FullTable,
    about,
    called,
    label,
    match_words,
    number_columns,
    place,
    rows_meant,
    without_summaries,
)
from rag.ranks import nth, places_taken, ranked

_NUMBERED = re.compile(r"^(?!total\b).*\w\W+(?:num|number|no|nr)\W*$", re.I)  # "Match num", "Room number"
MAX_LISTED = 15  # rows above a limit that are named; of more, only the number and the first ones
MAX_GROUPS = 25  # a list of more groups is no answer

_COUNT = re.compile(r"(?:^\W*count (?:the )?(?:number of )?|\bhow many\b|\b(?:the )?(?:total |overall )?(?:number|count) of\b)", re.I)
_COUNTED = re.compile(rf"{_COUNT.pattern}\s*(?:the\s+)?([^\W\d][\w'-]*)", re.I)
_ID_WORD = re.compile(r"\b(?:id|uid|code|number|no)\b", re.I)
_TOTAL = re.compile(r"\b(?:(?:in )?total|sum|altogether|combined)\b", re.I)
_AVERAGE = re.compile(r"\b(?:on average|average|mean)\b", re.I)
_MEDIAN = re.compile(r"\bmedian\b", re.I)
_HIGHEST = re.compile(r"\b(?:highest|largest|maximum|max)\b", re.I)
_LOWEST = re.compile(r"\b(?:lowest|smallest|minimum|min)\b", re.I)
_LISTS = re.compile(r"\b(?:which|what|list|show|name)\b", re.I)
_AMOUNT = r"(?P<sign{0}>[$€£¥]?)\s?(?P<number{0}>\d[\d,]*(?:\.\d+)?)\s?(?P<percent{0}>%?)"
_BETWEEN = re.compile(rf"\b(?:between\s+{_AMOUNT.format(1)}\s*and|from\s+{_AMOUNT.format(2)}\s*to)\s+{_AMOUNT.format(3)}(?![.,]?\w)", re.I)
# "per city", "for each city", "in every city"; "by city" unless one of the others is there, and then "by train" is not a group.
_EACH = re.compile(r"\b(?:per|(?:(?:for|in|of|at|to|from|on|with|by)\s+)?(?:each|every)(?:\s+(?:one\s+)?of\s+the)?(?:\s+(?:listed|different|single))?)\s+([^\W\d][\w'-]*)", re.I)
_BY = re.compile(r"\bby\s+([^\W\d][\w'-]*)", re.I)
_BEST = re.compile(r"(?<!\bat )\b(?:(?P<max>highest|largest|biggest|greatest|most|maximum)|(?P<min>lowest|smallest|least|fewest|minimum))\b", re.I)
_COMMON = re.compile(r"\b(?P<which>most|least) (?:common|frequent)\s+([^\W\d][\w'-]*)", re.I)
_AND_MORE = re.compile(r"\s*(?:,|/|&|\band\b|\bor\b)\s*\w", re.I)  # "for each city and year"
_SECOND = re.compile(r"\s*(?:,|/|&|\band\b)\s*(?:(?:by|per|(?:for\s+)?(?:each|every))\s+)?([^\W\d][\w'-]*)", re.I)
_ALSO = re.compile(r"\s*(?:,|&|,?\s*\band\b)\s*(?:the\s+)?", re.I)  # "the average and the median"
_WHICH = re.compile(r"\b(?:which|what)\s+([^\W\d][\w'-]*)", re.I)
_WHAT_IS = re.compile(r"\bwhat\s+(?:is|was|are|were)\s+the\s+([^\W\d][\w'-]*)\s+(?=(?:that|with|where|which|in)\b)", re.I)
_WHAT_ARE = re.compile(r"^\W*(?:(?:what|which)\s+(?:are|were)|(?:please\s+)?(?:list|show|give|name|find)(?:\s+me)?)\s+(?:(?:all|of|the|different|distinct|unique)\s+)*([^\W\d][\w'-]*)", re.I)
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
_AND_COUNT = re.compile(r"\band\s+(?:the\s+)?(?:how many|(?:total |overall )?(?:number|count) of)\b", re.I)  # two questions in one
_YEAR = re.compile(r"(?:19|20)\d\d")
_QUANTITY = re.compile(r"\b(?:stock|quantity|qty|units?|pieces|amount|on hand|available|inventory)\b|^\W*number\b", re.I)
_AS_ROWS = re.compile(r"\b(?:list(?:ed)?|table|different|distinct|kinds?|types?|rows?|entries)\b", re.I)
_FILLER = FILLER | set("different distinct unique together exactly go goes went take takes took make makes made contain contains include "
                       "includes included".split())


@dataclass(frozen=True)
class Asked:
    what: str  # "total", "average", "median", "count" or "rows", or, for each group, "highest" or "lowest"
    words: set[str]
    counted: set[str]  # the words after "how many", or after a limit ("more than 20 trips")
    totalled: bool = False  # "how many visitors ... in total": a total, if visitors is a column of numbers
    limits: tuple[tuple[str, Decimal, str], ...] = ()  # (kind, number, sign): one, or a lower and an upper one
    group: str = ""  # "city" in "per city": a result for each entry of that column
    by: bool = False  # the group was asked for with "by", which may mean something else ("the trips by train")
    second: str = ""  # "transport" in "per city and transport"
    best: Callable | None = None  # max or min: only the group with the highest or lowest result
    places: tuple[int, int] | None = None  # with `best`: the second highest is (2, 2), the top 3 are (1, 3)
    also: tuple[str, ...] = ()  # "median" in "the average and the median price"
    results_limited: bool = False  # the limits are for the results of the groups: "cities with an average cost above 100"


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


def _grouping(question: str) -> tuple[str, str, bool, Callable | None, str] | None:
    """(the word for the group, the one for a second group, was it asked for with "by", max or min, the question without these words);
    None for more groups, or two where only one can be used."""
    best: Callable | None = None
    question = _WHAT_IS.sub(r"which \1 ", question)  # "What is the city with the most trips?"
    if common := _COMMON.search(question):
        return common[2], "", False, max if common["which"].lower() == "most" else min, f"{question[:common.start()]} how many {question[common.end():]}"
    superlatives = list(_BEST.finditer(question))
    each = list(_EACH.finditer(question)) or list(_BY.finditer(question))
    if each and (more := _AND_MORE.match(question, each[-1].end()) or len(each) == 2):
        first, second = each[0], _SECOND.match(question, each[0].end())
        if not more or superlatives or second is None or second[1].lower() in _STOPWORDS or _AND_MORE.match(question, second.end()):
            return None
        by = not _EACH.search(question)
        return first[1], second[1], by, None, f"{question[:first.start()]} {question[second.end():]}"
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
        return group[1], "", False, best, question
    if each:
        return each[-1][1], "", each[-1].group().lower().startswith("by ") and not _EACH.search(question), None, (
            f"{question[:each[-1].start()]} {question[each[-1].end():]}")
    return "", "", False, None, question


def _things(text: str) -> set[str]:
    """The words up to the next small one: "novels" in "of the novels are in ..."."""
    things: set[str] = set()
    for word in re.findall(r"[\w'-]+", text):
        if word.lower() in _STOPWORDS:
            if things or word.lower() not in ("of", "the"):
                break
        else:
            things |= content_words(word)
    return things


def _with_extremes(question: str) -> tuple[tuple[str, ...], str]:
    """("the average, minimum and maximum age": these three, the question without them), or nothing when it isn't such a row of results."""
    found = sorted((m.start(), m.end(), what) for what, pattern in (("average", _AVERAGE), ("median", _MEDIAN), ("total", _TOTAL), ("highest", _HIGHEST), ("lowest", _LOWEST))
                   for m in pattern.finditer(question))
    whats = tuple(what for _, _, what in found)
    if len(set(whats)) != len(whats) or not {"highest", "lowest"} & set(whats) or not {"average", "median", "total"} & set(whats) or not all(
            _ALSO.fullmatch(question[a[1]:b[0]]) for a, b in zip(found, found[1:], strict=False)):
        return (), question
    return whats, f"{question[:found[0][0]]} {question[found[-1][1]:]}"


def _statistics(question: str) -> tuple[str, ...] | None:
    """The ones asked for, in order; None when it isn't clear how they belong together."""
    found = sorted((m.start(), m.end(), what) for what, pattern in (("average", _AVERAGE), ("median", _MEDIAN), ("total", _TOTAL))
                   if (m := pattern.search(question)))
    whats = tuple(what for _, _, what in found)
    if len(found) < 2 or all(_ALSO.fullmatch(question[a[1]:b[0]]) for a, b in zip(found, found[1:], strict=False)):
        return whats
    return None if "median" in whats else ("average",)


def asked_totals(question: str) -> Asked | None:
    """What a question asks to be worked out, or None when it asks for anything else."""
    question, places = ranked(question)
    asked_for = question
    if (limited := _limits(question)) is None:
        return None
    limits, question = limited
    several, question = ((), question) if places else _with_extremes(question)
    if (grouped := _grouping(question)) is None:
        return None
    group, second, by, best, question = grouped
    each = bool(best and (_EACH.search(asked_for) or _BY.search(asked_for)))
    if places and (best is None or each) or _AND_COUNT.search(question):
        return None
    if (stats := several or _statistics(question)) is None or len(stats) > 1 and (group or limits):
        return None
    totalled = "total" in stats
    middle = bool(several) or "average" in stats or "median" in stats
    count = _COUNT.search(question)
    counted = _things(question[count.end():]) if count else set()
    rest = _MEDIAN.sub(" ", _AVERAGE.sub(" ", _TOTAL.sub(" ", _COUNT.sub(" ", question))))
    if stats:
        rest = re.sub(r"\bhow much\b", " ", rest, flags=re.I)
    results_limited = False
    if limits and not group and (which := re.match(r"\s*(?:which|what)\s+([^\W\d][\w'-]*)", rest, re.I)) and which[1].lower() not in _STOPWORDS:
        if results_limited := middle or totalled:  # "Which cities have an average cost above 100?"
            group, rest = which[1], rest[which.end():]
        elif not count:  # "Which cities had more than 20 trips?", if no column says how many trips
            counted, group = _things(asked_for[max(m.end() for m in (*_LIMIT.finditer(asked_for), *_BETWEEN.finditer(asked_for))):]), ""
    if _OTHER.search(rest) or limits and not results_limited and (middle or totalled and not count) or best and limits:  # "Is the total above 100?"
        return None
    if middle:
        what = stats[0]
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
                 limits, group, by, second, best, places, stats[1:], results_limited)


def _unit(cells: list[str]) -> tuple[str, str]:
    """(sign before, unit after) of a column that `numbers` accepted."""
    found = next(m for c in cells if (m := NUMBER.fullmatch(re.sub(r"[*_`]", "", c).strip())))
    return found.group(1), found.group(3)


def _written(value: Decimal, unit: tuple[str, str]) -> str:
    before, after = unit
    return f"{'-' if value < 0 else ''}{before}{abs(value):,f}{' ' if after[:1].isalpha() else ''}{after}"


def _within(value: Decimal, limits: tuple[tuple[str, Decimal, str], ...]) -> bool:
    keep = {"ge": Decimal.__ge__, "le": Decimal.__le__, "gt": Decimal.__gt__, "lt": Decimal.__lt__}
    return all(keep[kind](value, limit) for kind, limit, _ in limits)


def _limits_said(limits: tuple[tuple[str, Decimal, str], ...], said: list[str]) -> str:
    if [kind for kind, _, _ in limits] == ["ge", "le"]:
        return f"between {said[0]} and {said[1]} (both included)"
    return " and ".join(f"{_SAID[k]} {n}" for (k, _, _), n in zip(limits, said, strict=True))


def _group_column(group: str, asked: Asked, table: FullTable, numeric: Container[int]) -> int | None:
    """The column that a question's group names; None when none or several do."""
    named = [i for i, name in enumerate(table.names) if match_words(content_words(group), name)]
    if len(named) > 1:  # "per product line": there may be a column "Product name" too
        named = [i for i in named if match_words(asked.words, table.names[i])]
    if len(named) != 1:
        return None
    # "Cost per day" is a rate. Of the columns of numbers, only years are groups.
    if asked.what == "count" and not asked.best and named[0] in numeric and group.lower() == table.names[named[0]].strip().lower() and (
            all(re.fullmatch(r"\d{1,3}", r[named[0]]) for r in table.rows) and 2 * len({r[named[0]] for r in table.rows}) <= len(table.rows)):
        return named[0]  # "for each grade": 9, 10, 11 and 12
    return named[0] if named[0] not in numeric or all(_YEAR.fullmatch(r[named[0]].strip()) for r in table.rows) else None


def _per_group(asked: Asked, what: str, table: FullTable, by: list[int], column: int | None, rows: list[int], values: dict[int, Decimal],
               unit: tuple[str, str], over: str) -> tuple[str, list[str]] | None:
    """A result for each entry of the columns `by`, or only the highest or lowest, or those within limits. `rows` are those meant, `values` the numbers of
    those within the limits."""
    members: dict[str, list[int]] = {}
    said: dict[str, str] = {}
    for r in rows:
        cells = [re.sub(r"[*_`]", "", table.rows[r][i]).strip() for i in by]
        if all(cells):
            name = ", ".join(cells)
            members.setdefault(name.casefold(), []).append(r)
            said.setdefault(name.casefold(), name)
    entries = " and ".join(table.names[i] for i in by)
    if sum(map(len, members.values())) < len(rows):
        return None
    if len(members) == len(rows) and (what == "count" or not asked.best) and (
            table.only is None or len({table.rows[r][by[0]].casefold() for r in range(len(table.rows))}) == len(table.rows)):
        return None  # every group is one row
    if what == "count" and len(by) == 1 and len(rows) < len(table.rows):  # the city with the fewest trips by train may have none
        for cell in (re.sub(r"[*_`]", "", r[by[0]]).strip() for r in table.rows):
            if cell:
                members.setdefault(cell.casefold(), [])
                said.setdefault(cell.casefold(), cell)
    if not 2 <= len(members) <= MAX_GROUPS:
        return None
    results: dict[str, Decimal] = {}
    names: dict[str, str] = {}  # of the rows with the highest or lowest number
    if what == "count":
        counted = asked.counted - match_words(asked.counted, " ".join(table.names[i] for i in by))  # "cartoons directed by each director"
        if (targets := _things_counted(counted or asked.counted, table, {*by, column})) is None:
            return None
        first = targets[0]
        for g, of in members.items():
            results[g] = Decimal(len({table.rows[r][first] for r in of if column is None or r in values} - {""}))
        name = f"number of different entries under {table.names[first]}" if targets[1] and first else "number of rows"
        unit = ("", "")
    else:
        if what == "total" and "%" in unit:
            return None
        if none := [g for g, of in members.items() if not any(r in values for r in of)]:
            if len(members) - len(none) < 2 or len(none) > 3:
                return None
            over += f" (no value for {' and '.join(said[g] for g in none)})"
            members = {g: of for g, of in members.items() if g not in none}
        for g, of in members.items():
            numbers_of = [values[r] for r in of if r in values]
            if what in ("highest", "lowest"):
                results[g] = (max if what == "highest" else min)(numbers_of)
                have = [table.rows[r][label(table)] for r in of if r in values and values[r] == results[g]]
                if label(table) not in by and column and len(have) <= 3:
                    names[g] = f" ({' and '.join(have)})"
            else:
                results[g] = _worked_out(what, numbers_of)
        name = f"{what} {table.names[column or 0]}"
    shown = {g: _rounded(v) if what in ("average", "median") else (v, False) for g, v in results.items()}
    rounded = " (rounded)" if any(r for _, r in shown.values()) else ""
    if asked.results_limited:
        limits = _limits_said(asked.limits, [_written(n, unit) for _, n, _ in asked.limits])
        within = [g for g, v in results.items() if _within(v, asked.limits)]
        whose, a = f"the {len(members)} entries under {entries}", "an" if what == "average" else "a"
        if not within:
            return f"The answer is: none. Not one of {whose} has {a} {name} {limits}, over {over}.", []
        return (f"The answer is: {' and '.join(said[g] for g in within)}. Of {whose}, only {'this one has' if len(within) == 1 else f'these {len(within)} have'} "
                f"{a} {name} {limits}, over {over}:"), [f"{said[g]}: {_written(shown[g][0], unit)}" for g in within]
    if asked.best:
        kind = "highest" if asked.best is max else "lowest"
        top = places_taken(results, asked.places, asked.best)
        first, last = asked.places or (1, 1)
        if top is None or len(top) > (3 if first == last else last):  # equal ones at the end of "the top 3"
            return None
        if first < last:
            return f"The answer is this list: of the {len(members)} entries under {entries}, these {last} have the {kind} {name}{rounded}, over {over}:", [
                f"{said[g]}: {_written(shown[g][0], unit)}" for g in top]
        kind = f"{nth(first)} {kind}" if first > 1 else kind
        return (f"The answer is: {' and '.join(said[g] for g in top)}. Of the {len(members)} entries under {entries}, "
                f"{'it has' if len(top) == 1 else 'they have'} the {kind} {name}: {_written(shown[top[0]][0], unit)}{rounded}, over {over}."), []
    exact = ", to two decimals," if rounded else ""  # told "(rounded)", the model rounded them again: "about €40"
    return f"The answer is this list: the {name}{exact} for each {entries}, over {over}:", [
        f"{said[g]}: {_written(v, unit)}{names.get(g, '')}" for g, (v, _) in shown.items()]


def _worked_out(what: str, values: list[Decimal]) -> Decimal:
    if what == "median":
        return statistics.median(values)
    if what in ("highest", "lowest"):
        return max(values) if what == "highest" else min(values)
    return sum(values, Decimal(0)) / (len(values) if what == "average" else 1)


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
    if any(re.search(r"\b(?:total|sum|average|avg|mean|median|count)\b", name, re.I) for name in table.names):
        return None  # "What is the total cost?" may just ask for the column "Total cost"
    numeric = number_columns(table)
    by: list[int] = []
    for group in filter(None, (asked.group, asked.second)):
        if (group_column := _group_column(group, asked, table, numeric)) is None or group_column in by:
            if not asked.by or asked.second:
                return None
            asked = replace(asked, words=asked.words | content_words(asked.group), group="")  # "the trips by train"
        else:
            by.append(group_column)
    named = {i: m for i in numeric if i not in by and (m := match_words(asked.words, called(table, i)))}
    column = max(named, key=lambda i: len(named[i])) if named else None
    if column is not None and any(i != column and not other < named[column] for i, other in named.items()):
        return None
    years = column is not None and all(_YEAR.fullmatch(r[column].strip()) for r in table.rows)
    if years and asked.what != "count" and not asked.limits:
        return None  # an average year
    if years and asked.limits and not all(_YEAR.fullmatch(str(n)) for _, n, _ in asked.limits):
        column = None  # "Which year had more than 3 trips?"
    what = asked.what
    if what == "count" and asked.totalled and (not asked.limits or asked.results_limited) and column is not None:
        what = "total"
    if what == "rows" and column is None and (more := _groups_counted(asked, question, table, numeric)):
        asked, by = more  # "Which cities had more than 20 trips?"
        what = asked.what
    if (what == "count" and asked.limits and not asked.results_limited and column is not None and (thing := _COUNTED.search(question))
            and match_words(content_words(thing[1]), table.names[column])):
        return None  # "How many days did trips over $500 take?" has no limit for the days
    if (len(asked.limits) == 2 and column is not None and not years and all(_YEAR.fullmatch(str(n)) and not sign for _, n, sign in asked.limits)
            and any(all(_YEAR.fullmatch(r[i].strip()) for r in table.rows) for i in numeric)):
        return None  # "the cost between 2021 and 2022"
    if (column is None) != (what == "count" and (not asked.limits or asked.results_limited)):  # a count needs no column, everything else needs one
        return None
    used = named[column] if column is not None else set()
    if (meant := rows_meant(asked.words, table, numeric, used)) is None:
        return None
    rows, left = meant
    if not rows:
        return None
    which, where = about(rows, left, table), place(table)
    some = bool(left) or table.only is not None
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
        for _, _, sign in asked.limits:
            if sign and sign not in unit and (sign == "%" or any(unit)):
                return None
    if asked.limits and column is not None and not asked.results_limited:
        values = {r: v for r, v in values.items() if _within(v, asked.limits)}
        rows = list(values)
        said = [str(n) if years else _written(n, unit) for _, n, _ in asked.limits]
        condition = f" with {table.names[column]} {_limits_said(asked.limits, said)}"
    empty = f" ({missing} without a value left out)" if missing else ""
    if column is not None and what in ("total", "average", "median") and _NUMBERED.search(table.names[column]):
        return None  # "the total number of matches" is not the sum of the match numbers
    if by:
        single = len(by) == 1 and len({table.rows[r][by[0]].casefold() for r in meant[0]}) == len(meant[0])
        if not (single and what in ("average", "median") and not asked.best and not asked.results_limited):  # "the average cost per trip" is that of all trips
            counts_rows = what == "count" and has_stock(table, numeric)
            over = f"{which} of the table{where}{condition}{empty}{' (rows are counted, not what is in stock)' if counts_rows else ''}"
            return _per_group(asked, what, table, by, column, meant[0], values, unit, over)
    if what == "rows" and column is not None:
        if not rows:
            return f"The answer is: none. Not one of {which} of the table{where} is{condition}{empty}.", []
        first = f"; the first {MAX_LISTED} are" if len(rows) > MAX_LISTED else ""
        if kind := _kind_asked(asked, question, table, numeric):  # "Which cities have trips of more than 5 days?"
            entries = list(dict.fromkeys(table.rows[r][kind] for r in rows if table.rows[r][kind]))
            if not 0 < len(entries) <= MAX_LISTED:
                return None
            return (f"The answer is: {' and '.join(entries)}. Of {which} of the table{where}, {len(rows)} are the ones{condition}{empty}, and "
                    f"{'this is' if len(entries) == 1 else f'these are the {len(entries)} different entries'} under {table.names[kind]}{first}:"), [
                f"{table.rows[r][kind]} ({table.names[label(table)]}: {table.rows[r][label(table)]}; {table.names[column]}: {table.rows[r][column]})" for r in rows[:MAX_LISTED]]
        name_of = label(table)
        return f"The answer is: these {len(rows)}. Of {which} of the table{where}, they are the ones{condition}{empty}{first}:", [
            f"{table.rows[r][name_of]} ({table.names[column]}: {table.rows[r][column]})" if column != name_of else table.rows[r][name_of] for r in rows[:MAX_LISTED]]
    if what == "count":
        given = {i for i, name in enumerate(table.names) if f"where {name} is " in which}  # "cartoons written by Joseph Kuhr" are no writers
        if (counted := _things_counted(asked.counted, table, {*numeric, *given})) is None:
            return None
        target, named_so = counted
        if not named_so and re.search(r"\b(?:different|distinct)\b", question, re.I) and any(match_words(asked.counted, name) for name in table.names):
            return None  # "How many different degree names are there?": not the number of degrees
        if named_so and re.search(r"\bnames?\b", question, re.I) and _ID.search(table.names[target]):
            return None
        if not asked.limits and not _AS_ROWS.search(question) and has_stock(table, numeric):
            return None  # "How many valves do we have?": the rows with valves, or their stock?
        if named_so:
            different = {table.rows[r][target] for r in rows} - {""}
            among = f"{which} of the table{where}{condition}{empty}" if some or condition else f"the table{where}"
            return f"The answer is: {len(different)}. That is the number of different entries under {table.names[target]} in {among}.", []
        if condition:
            return f"The answer is: {len(rows)}. That is how many of {which} of the table{where} are{condition}{empty}.", []
        if some:
            return f"The answer is: {len(rows)}. The table{where} has {len(table.rows)} rows, and this counts {which}.", []
        return f"The answer is: {len(rows)}. That is the number of rows of the table{where}.", []
    if not values or column is None or "total" in (what, *asked.also) and "%" in unit:
        return None
    results = []
    for each in (what, *asked.also):
        result, rounded = _worked_out(each, list(values.values())), False
        if each != "total":
            result, rounded = _rounded(result)
        results.append((each, f"{_written(result, unit)}{' (rounded)' if rounded else ''}"))
    over = f"{table.names[column]} of {which} of the table{where}{condition}{empty}"
    return f"The {what} {over} is {results[0][1]}{''.join(f', and the {each} is {result}' for each, result in results[1:])}.", []


def has_stock(table: FullTable, numeric: Container[int]) -> bool:
    """Is there a column that says how many there are of each? An "Amount" in euros is none."""
    return any(i in numeric and _QUANTITY.search(name) and not _unit([r[i] for r in table.rows])[0] for i, name in enumerate(table.names))


def _things_counted(counted: set[str], table: FullTable, leave: Container[int | None]) -> tuple[int, bool] | None:
    """(the column whose different entries are the things counted, does its name say so? If not, each row is one); None when it isn't clear."""
    named = [i for i, name in enumerate(table.names) if i not in leave and match_words(counted, name)]
    exact = [i for i in named if (own := content_words(_ID_WORD.sub(" ", table.names[i]))) and match_words(own, " ".join(counted)) == own]
    if len(named) == 1 and not exact and _ID.search(table.names[named[0]]):
        return None  # "How many degrees are there?" is not about the "Degree program ID" of the students
    if len(exact) == 1 or len(named) == 1:
        return (exact or named)[0], True
    keys = [i for i in range(len(table.names)) if i not in leave and len({r[i] for r in table.rows}) == len(table.rows)]
    file_name = re.sub(r"[\W_]+", " ", table.source.rpartition(".")[0])
    if named and (0 in named and not keys or not match_words(counted, f"{table.section.rpartition(' > ')[2]} {file_name}")):
        return None  # "Airport code" and "Airport name", of a table that isn't about airports
    if not keys or not named and keys[0] != 0:
        return None  # rows that repeat a name are not that many things
    if counted and not named:  # "How many dogs had a treatment?" is not the number of rows of "Dog kennels > Treatment types"
        title, _, heading = table.section.rpartition(" > ")
        known = match_words(counted, heading if title else f"{heading} {file_name}").union(*(match_words(counted, cell) for r in table.rows for cell in r))
        if known != counted:
            return None
    return keys[0], False


def _kind_asked(asked: Asked, question: str, table: FullTable, numeric: Container[int]) -> int | None:
    """The column that a question's "which" is about, when it is not the first."""
    which = _WHAT_ARE.match(question) or _WHICH.search(question)
    kind = _group_column(which[1], asked, table, numeric) if which else None
    return None if kind == label(table) else kind


def _groups_counted(asked: Asked, question: str, table: FullTable, numeric: Container[int]) -> tuple[Asked, list[int]] | None:
    """(a count for each group, the column of the group) for "Which cities had more than 20 trips?", when the trips are the rows."""
    which = re.match(r"\s*(?:which|what)\s+([^\W\d][\w'-]*)", question, re.I)
    if which is None or not asked.counted or any(sign for _, _, sign in asked.limits):
        return None
    file_name = re.sub(r"[\W_]+", " ", table.source.rpartition(".")[0])
    if match_words(asked.counted, f"{table.names[0]} {table.section} {file_name}") != asked.counted:
        return None
    by = _group_column(which[1], asked, table, numeric)
    return None if not by else (replace(asked, what="count", results_limited=True, words=asked.words - content_words(which[1])), [by])


def totals_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    result = work_out(question, table)
    if result is None:
        return []
    note = "\n".join([result[0], *result[1]])
    return [(note, note)]
