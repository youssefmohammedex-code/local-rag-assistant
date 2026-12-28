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
from rag.dates import dates_shown, may_ask_dates
from rag.extremes import (
    _ID,
    EXTREME,
    NUMBER,
    FullTable,
    NothingLeft,
    called,
    extremes_shown,
    label,
    match_words,
    names_table,
    number_columns,
    numbers,
    without_summaries,
)
from rag.flags import flagged
from rag.listed import list_shown, may_list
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
from rag.unnamed import limits_named
from rag.wording import code_for_name, counts_shown, joined_words, one_compared

MAX_CONDITIONS = 3
MAX_CELL = 60  # characters of a cell that a question may name

# Other ways to say "more than" and "less than".
_SAME = [(re.compile(rf"\b{said}\s+than\b", re.I), instead) for said, instead in (
    ("older", "with an age more than"), ("younger", "with an age less than"), ("heavier", "with a weight more than"), ("lighter", "with a weight less than"),
    ("taller", "with a height more than"),
    ("longer", "more than"), ("shorter", "less than"), ("more expensive", "that cost more than"), ("(?:cheaper|less expensive)", "that cost less than"))]
_IN_YEAR = re.compile(r"\b(?P<when>in|on|from|during|of|for|since|after|before)\s+(?:the\s+year\s+)?(?P<year>(?:19|20)\d\d)\b(?P<on>\s+on(?:wards?)?\b)?"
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
_MADE_IN = re.compile(r"\s(?:(?:that\s+|which\s+)?(?:was|were)\s+)?(?:produced|built|made|held|played|happened|took\s+place)\s+$", re.I)
_ROWS = frozenset(("row", "rows", "entry", "entries"))
# "not from the USA", "in grade 9 or 10", "with 8 cylinders"
_MAY_CHOOSE = re.compile(r"\b(?:or|not|except|excluding|other than|\d+)\b|n['’]t\b", re.I)
_NOT = re.compile(r"(?:\b(?:not|except(?:\s+for)?|excluding|other than)|n['’]t)[\s\"'“”‘’]*$", re.I)
_OPENS = frozenset("that which who whose where with having".split())
_SMALL = _LEADS | frozenset("there from in at to by on as either be been do does did go goes went come comes came live lives lived living use uses used work works worked working their its".split())
_QUOTE = "[\"'“”‘’]?"
_JOINED = re.compile(rf"{_QUOTE}\s*(?P<how>,\s*or\b|,|\bor\b)\s*(?P<again>(?:[\w'-]+\s+)*?){_QUOTE}", re.I)
_SOME_NUMBER = re.compile(r"(?<![\w.,$€£¥/:-])\d[\d,]*(?:\.\d+)?(?:(?:\s*,\s*|\s*,?\s+or\s+)\d[\d,]*(?:\.\d+)?)*(?![\w%€$£/:-]|[.,]\d)", re.I)
_WITH_NUMBER = re.compile(r"\b(?:with|of|have|has|had|having|took|takes?|lasted|lasts?|for)\s+(?:exactly\s+|either\s+)?$", re.I)
_VAGUE = re.compile(r"\b(?:about|around|almost|nearly|roughly|approximately|some|top|first|last|next|the)\s+$", re.I)

Limit = tuple[str, Decimal, str]


@dataclass(frozen=True)
class Condition:
    start: int  # where it stands in the question
    end: int
    column: int
    limits: tuple[Limit, ...]
    said: str  # "Days above 5"
    cells: frozenset[str] | None = None  # instead of limits: what the column may hold, or, if `excluded`, may not
    excluded: bool = False


def may_have_condition(question: str) -> bool:
    """A cheap look, before any table is read."""
    question = _plain(question)
    if _MAY_CHOOSE.search(question):
        return may_list(question) or _COUNT.search(question) is not None or any(p.search(question) for p in (_TOTAL, _AVERAGE, _MEDIAN, EXTREME)) or may_ask_dates(question)
    return bool((_LIMIT.search(question) or _BETWEEN.search(question) or _IN_YEAR.search(question))
                and any(p.search(question) for p in (_COUNT, _TOTAL, _AVERAGE, _MEDIAN, EXTREME, _LISTS)) or may_ask_dates(question))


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
    if not said:
        return False
    if names_table(said, table) and not any(match_words(said, name) and (i or i in numeric) and len(content_words(name)) == 1 for i, name in enumerate(table.names)):
        return True  # "pets", with the columns "Pet age" and "Pet type"
    if any(match_words(said, called(table, i)) for i in numeric):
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
            made = _MADE_IN.search(question[taken:match.start()])  # "cars produced in 1974"
            said = f"{table.names[years[0]]} {'' if len(kinds) == 2 else 'of at least ' if kinds == ('ge',) else f'{when} '}{year}"
            out.append(Condition(taken + made.start() if made else match.start(), match.end(), years[0], tuple((k, number, "") for k in kinds), said))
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


def _cells_named(question: str, table: FullTable, numeric: dict[int, list[float | None]]) -> list[tuple[int, int, str, set[int]]]:
    """(start, end, the cell, the columns that hold it) of every whole cell that stands in a question, the longest ones where they overlap."""
    low = question.casefold()
    held: dict[str, set[int]] = {}
    for i in range(len(table.names)):
        if i not in numeric:
            for r in table.rows:
                cell = r[i].casefold()
                if 1 < len(cell) <= MAX_CELL and cell not in _STOPWORDS and re.search(r"[^\W\d]", cell) and (cell in held or cell in low):
                    held.setdefault(cell, set()).add(i)
    found = [(m.start(), m.end(), cell, columns) for cell, columns in held.items()
             for m in re.finditer(rf"(?<!\w){re.escape(cell)}{'s?' if cell[-1:].isalpha() and cell not in held.get(f'{cell}s', ()) else ''}(?!\w)", low)]
    return sorted((x for x in found if not any((y[0], y[1]) != (x[0], x[1]) and y[0] <= x[0] and x[1] <= y[1] for y in found)), key=lambda x: x[0])


def _back(question: str, start: int, column: str) -> tuple[int, bool]:
    """(where the words that lead to a value start: "that do not have the nationality", is it a value to leave out?)"""
    excluded = False
    while True:
        if no := _NOT.search(question[:start]):
            excluded, start = not excluded, no.start()
            start -= len(re.search(r"\w*$", question[:start])[0]) if question[start:start + 1].lower() == "n" and question[start + 1:start + 2] in "'’" else 0  # type: ignore[index]
            continue
        word = re.search(rf"({_WORD})[\s\"'“”‘’,=]*$", question[:start])
        if word is None or not (word[1].lower() in _SMALL or match_words({word[1].lower()}, column) or re.fullmatch(r"\w{3,}ed", word[1])):
            return start, excluded
        start = word.start()
        if word[1].lower() in _OPENS:
            verb = re.search(r"\b(?:\w{3,}ed|made|built|sold)\s+$", question[:start], re.I)  # "cars produced with 8 cylinders"
            return verb.start() if verb else start, excluded


def _choices(question: str, table: FullTable, limits: list[Condition]) -> list[Condition] | None:
    """The conditions that name what a column holds: one of several values, a number, or a value to leave out. None when one isn't clear. A single
    value ("trips to Oslo") needs none: rag.extremes.rows_meant finds it."""
    numeric = number_columns(table)
    out: list[Condition] = []

    def add(start: int, end: int, column: int, cells: set[str], said: str) -> bool:
        first, excluded = _back(question, start, table.names[column])
        nouns = re.findall(r"[\w'-]+", question[:first])
        joined = out and not question[out[-1].end:first].strip(" ,") or any(not question[c.end:first].strip(" ,") for c in limits if c.end <= first)
        who = not nouns and re.match(r"\W*who\b", question, re.I) and table.names[label(table)].strip().lower() == "name"
        if not joined and not who and (not nouns or not _is_row(nouns[-1], table, numeric)):
            return False
        quoted = question[end:end + 1] in tuple("\"'“”‘’")
        out.append(Condition(first, end + quoted, column, (), f"{table.names[column]} {'other than ' if excluded else ''}{said}", frozenset(cells), excluded))
        return True

    named = _cells_named(question, table, numeric)
    while named:
        start, end, cell, columns = named.pop(0)
        chain, several = [cell], False
        while named and (link := _JOINED.fullmatch(question, end, named[0][0])):
            again = [w.lower() for w in re.findall(r"[\w'-]+", link["again"])]
            both = {i for i in columns & named[0][3] if all(w in _SMALL or match_words({w}, table.names[i]) for w in again)}
            if not both:
                break
            columns, several = both, several or "or" in link["how"].lower()
            chain.append(named[0][2])
            end = named.pop(0)[1]
        if len(columns) > 1:  # "the nationality USA": of two columns, the one that is named
            columns = {i for i in columns if _back(question, start, table.names[i])[0] < _back(question, start, "")[0]} or columns
        if not several and (len(chain) > 1 or not any(_back(question, start, table.names[i])[1] for i in columns)):
            continue
        if len(columns) != 1:
            return None
        [column] = columns
        cells = set(chain)
        written = [next(r[column] for r in table.rows if r[column].casefold() == c) for c in chain]
        quoted = question[start - 1:start] in tuple("\"'“‘") and start > 0
        if not quoted and any(r[column].casefold() not in cells and re.search(rf"(?<!\w){re.escape(c)}(?!\w)", r[column].casefold()) for c in cells for r in table.rows):
            return None  # "not a republic", with "Federal Republic" in the column
        if not add(start, end, column, cells, " or ".join(written)):
            return None
    ids = {i: [None] * len(table.rows) for i, name in enumerate(table.names) if i not in numeric and _ID.search(name)}
    years = [i for i in numeric if all(_YEAR.fullmatch(r[i].strip()) for r in table.rows)]
    spans = [(c.start, c.end) for c in (*out, *limits)]
    for match in _SOME_NUMBER.finditer(question):
        if any(a <= match.start() < b for a, b in spans) or any(m.start() <= match.start() < m.end() for p in (_LIMIT, _BETWEEN) for m in p.finditer(question)):
            continue
        before = question[:match.start()]
        if _VAGUE.search(before):
            continue
        known: dict[int, list[float | None]] = {**numeric, **ids}  # type: ignore[dict-item]
        column_before = _named_before(re.sub(r"\s+(?:either|exactly|equal to)\s*$|\s*=\s*$", "", before), table, known)
        after = _unit_after(question[match.end():], table, known)
        end = match.end()
        if column_before and (after is None or after[0] == column_before[0]):
            column = column_before[0]
        elif after and column_before is None and (_WITH_NUMBER.search(before) or _NOT.search(before)):
            column, end = after[0], end + after[1]
        elif len(years) == 1 and column_before is None and re.search(r"\b(?:from|in|of)\s+$", before, re.I) and all(_YEAR.fullmatch(n) for n in re.findall(r"\d+", match.group())):
            column = years[0]  # "from 2021 or 2022"
        else:
            continue
        asked = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r",\s+", " ", match.group()))}
        cells = {r[column].casefold() for k, r in enumerate(table.rows)
                 if (n := numeric[column][k] if column in numeric else float(r[column]) if r[column].isdigit() else None) is not None and n in asked}
        if not add(match.start(), end, column, cells, " or ".join(re.findall(r"\d[\d,]*(?:\.\d+)?", re.sub(r",\s+", " ", match.group())))):
            return None
    return sorted(out, key=lambda c: c.start)


def _agree(conditions: list[Condition]) -> bool:
    """At most one lower and one upper limit for a column, the lower one below the upper one."""
    if len(chosen := [c.column for c in conditions if c.cells is not None]) > len(set(chosen)):
        return False
    for column in {c.column for c in conditions}:
        limits = [limit for c in conditions if c.column == column for limit in c.limits]
        lower = [n for kind, n, _ in limits if kind in ("ge", "gt")]
        upper = [n for kind, n, _ in limits if kind in ("le", "lt")]
        if len(lower) > 1 or len(upper) > 1 or lower and upper and (lower[0] > upper[0] or lower[0] == upper[0] and len(limits) == 2 and "gt" in {k for k, _, _ in limits}):
            return False
    return True


def _applied(question: str, table: FullTable, conditions: list[Condition]) -> tuple[str, FullTable]:
    """(the question without the conditions, the table with only the rows that meet them)"""
    rows = set(range(len(table.rows))) if table.only is None else set(table.only)
    said = [] if table.only is None else [table.condition.removeprefix(" with ")]
    for c in conditions:
        if c.cells is not None:
            held = [r[c.column].casefold().strip() for r in table.rows]
            rows &= {r for r in rows if held[r] and (held[r] in c.cells) != c.excluded}
            empty = sum(not h for h in held) if c.excluded else 0
            said.append(f"{c.said}{f' ({empty} without a value left out)' if empty else ''}")
            continue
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
    if (whole := without_summaries(table)) is None:
        return []
    found = _conditions(question, whole)
    if (choices := _choices(question, whole, found) if _MAY_CHOOSE.search(question) else []) is None:
        return []
    clear = question
    for c in reversed(choices):
        clear = f"{clear[:c.start]} {clear[c.end:]}"
    if _UNCLEAR.search(_BETWEEN.sub(" ", _LIMIT.sub(" ", clear))):
        return []
    found = sorted([*found, *choices], key=lambda c: c.start)
    if any(a.end > b.start for a, b in zip(found, found[1:], strict=False)):
        return []
    if any(a.cells is not None and " or " in a.said and b.limits and not re.search(r"\b(?:in|from|to|at|by|of|with)\b", question[a.start:a.end], re.I)
           and re.match(r"\s*(?:with|that|which|having)\b", question[a.end:]) and question[a.end:b.start].strip().lower() in ("", "with", "that", "which", "having")
           for a, b in zip(found, found[1:], strict=False)):
        return []  # "houses or apartments with more than 1 room": is that both of them?
    if not 0 < len(found) <= MAX_CONDITIONS or not _agree(found):
        return []
    fewer = [found[:i] + found[i + 1:] for i in reversed(range(len(found))) if found[i].cells is None] if len(found) > 1 else []
    return [_applied(question, whole, some) for some in (found, *fewer)]


def worked_out(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question, over all its rows or over some of them."""
    question = limits_named(joined_words(question, table), table)
    if (chosen := flagged(question, table)) is None:
        return []
    question, table = chosen
    try:
        if found := (table.only is None and counts_shown(table, question)) or totals_shown(table, question):
            return [] if code_for_name(question, found[0][0]) else found
    except NothingLeft:
        return []
    question = one_compared(question, table) or question
    try:
        if found := extremes_shown(table, question) or dates_shown(table, question) or list_shown(table, question):
            return found
    except NothingLeft:
        return []
    if not may_have_condition(question) or _SCALED.search(question) and any(_IN_SCALE.search(x) for x in (*table.names, table.section)):
        return []  # "above 20 million" of a column "Net worth (millions)"
    ways = [(_plain(question), table), *conditioned(question, table)]
    for shown, (plain, some) in [(s, way) for s in (totals_shown, extremes_shown, dates_shown, list_shown) for way in ways]:
        try:
            if found := shown(some, plain):
                return found
        except NothingLeft as nothing:
            note = f"The answer is: {'0' if _COUNT.search(plain) else 'none'}. {nothing}"
            return [(note, note)]
    return []
