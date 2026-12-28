"""Lists of table rows, chosen and put in order by code.

"List the singers in ascending order of net worth", "Which conductors are not from the USA?", "the name and weight of every pet": a 7B model
leaves rows out and loses the order after a few of them. The rules are those of rag.extremes: only when every word of the question is accounted
for by the table."""

from __future__ import annotations

import re
from datetime import date

from rag.citations import all_forms, content_words, word_forms
from rag.extremes import (
    _ID,
    EXTREME,
    FILLER,
    MIN_ROWS,
    FullTable,
    about,
    label,
    match_words,
    number_columns,
    place,
    rows_meant,
    without_summaries,
)

MAX_SHOWN = 25  # rows of a list; of more, only the number and the first ones

_ASKS = re.compile(r"^\W*(?:please\s+)?(?:(?:can|could|would) you\s+(?:please\s+)?)?(?:list|show|sort|order|rank|return|give|find|display|name|tell|which|what|who)\b", re.I)
_DOWN = r"(?:descending|decreasing|reversed?)"
_UP = r"(?:ascending|increasing)"
_LETTERS = r"(?:alpha\w*|lexico\w*)"
_ENDS = (r"(?:highest|largest|biggest|most|oldest|heaviest|tallest|longest|latest|newest|most expensive|most recent)",
         r"(?:lowest|smallest|least|youngest|lightest|shortest|earliest|cheapest|least expensive)")
_DIRECTIONS = [  # (pattern, is the order a descending one?); "the oldest" means a high age, but an early year: _by_date
    (re.compile(r"\bfrom\s+(?:the\s+)?(?:oldest|earliest)\s+to\s+(?:the\s+)?(?:newest|latest|most recent)(?:\s+one)?\b", re.I), False),
    (re.compile(r"\bfrom\s+(?:the\s+)?(?:newest|latest|most recent)\s+to\s+(?:the\s+)?(?:oldest|earliest)(?:\s+one)?\b", re.I), True),
    (re.compile(rf"\bfrom\s+(?:the\s+)?{_ENDS[0]}\s+to\s+(?:the\s+)?{_ENDS[1]}(?:\s+one)?\b", re.I), True),
    (re.compile(rf"\bfrom\s+(?:the\s+)?{_ENDS[1]}\s+to\s+(?:the\s+)?{_ENDS[0]}(?:\s+one)?\b", re.I), False),
    (re.compile(rf"(?:,\s*)?\b(?:the\s+)?{_ENDS[0]}\s+(?:one\s+)?first\b", re.I), True),
    (re.compile(rf"(?:,\s*)?\b(?:the\s+)?{_ENDS[1]}\s+(?:one\s+)?first\b", re.I), False),
    (re.compile(rf"\b(?:in\s+)?(?:an?\s+|the\s+)?{_DOWN}(?:\s+{_LETTERS})?(?:\s+order)?\b", re.I), True),
    (re.compile(rf"\b(?:in\s+)?(?:an?\s+|the\s+)?{_UP}(?:\s+{_LETTERS})?(?:\s+order)?\b", re.I), False),
    (re.compile(rf"\b(?:in\s+)?(?:an?\s+|the\s+)?(?:{_LETTERS}|chronological)\s+order\b", re.I), False),
    (re.compile(r"\balphabetically\b", re.I), False),
]
_SORT = re.compile(r"\b(?:sort|sorted|order|ordered|arrange|arranged|rank|ranked)\b(?=.*\bby\b)", re.I)
_LIST_BY = re.compile(r"^\W*(?:please\s+)?(?:list|show|give|display|return)\b.*\bby\s+(?=[^,]*$)", re.I)
_KEY = re.compile(r"\s*(?:by|of|for|on)\s+(?:the\s+|their\s+|its\s+)?", re.I)
_OTHER = re.compile(r"\b(?:how|why|when|if|not|no|or|without|except|excluding|besides|other|than|before|after|since|until|between|above|below|over|under|"
                    r"per|vs|versus|difference|compared?|percent(?:age)?|share|ratio|total|sum|average|mean|median|count|number of|combined|common|frequent|"
                    r"at least|at most|more|less|fewer|top|first|last|next|second|third|same|both|only|recent|latest|earliest|newest|half|twice|"
                    r"contain(?:s|ing)?|(?:start|end)s? with|(?:start|end)ing|do|does|did|letter|substring|and (?:what|which|who|where)|describe|explain|mean|means|used|use|should|can|could)\b", re.I)
_NAMES = re.compile(r"\b(?:names?|titles?|who)\b", re.I)
_ONE = re.compile(r"^\W*(?:what|which)\s+(?:is|was)\b(?!.*\b(?:each|every|all)\b)", re.I)
_FILLER = FILLER | set("different distinct include including included also well along together respective corresponding listing order sort sorted ordered "
                       "arranged ranked detail details information live lives living".split())
_MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def may_list(question: str) -> bool:
    return bool(_ASKS.match(question))


def _day(cell: str) -> tuple[int, int, int, str] | None:
    """A date as something to sort by: "2018-03-25 06:58:44", "14 April 1205", "September 24, 2007", "June 1205"."""
    if m := re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d:\d\d(?::\d\d)?.*))?", cell):
        year, month, day, time = int(m[1]), int(m[2]), int(m[3]), m[4] or ""
    elif (m := re.fullmatch(r"(?:(\d{1,2})\.? )?([A-Za-z]{3,9})\.?,? (\d{4})", cell)) and m[2][:3].lower() in _MONTHS:
        year, month, day, time = int(m[3]), _MONTHS[m[2][:3].lower()], int(m[1] or 1), ""
    elif (m := re.fullmatch(r"([A-Za-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", cell)) and m[1][:3].lower() in _MONTHS:
        year, month, day, time = int(m[3]), _MONTHS[m[1][:3].lower()], int(m[2]), ""
    else:
        return None
    try:
        date(year, month, day)
    except ValueError:
        return None
    return year, month, day, time


def _columns(words: set[str], table: FullTable) -> tuple[list[int], set[str]] | None:
    """(the columns that a question names, the words that name them); None when a word may mean one of several."""
    heading = content_words(table.section.rpartition(" > ")[2])
    plain = " ".join(words)
    full = {}
    for i, name in enumerate(table.names):
        own = content_words(name)
        rest = own - match_words(own, " ".join(heading))  # "the names of the sections": "Section name"
        if own and (match_words(own, plain) == own or rest and match_words(rest, plain) == rest):
            full[i] = match_words(words, name)
    # "Template type code" before "Template ID" and "Code", when its words are there.
    chosen = {i: used for i, used in full.items() if not any(used < other for other in full.values())}
    taken = set().union(*chosen.values())
    known = {w for w in words if word_forms(w) & all_forms(heading | _FILLER)}
    for w in words - taken - known:
        having = [i for i, name in enumerate(table.names) if match_words({w}, name)]
        if len(having) > 1:
            return None
        if having:  # "emails" for "Email address"
            chosen[having[0]] = {w}
            taken.add(w)
    if len({frozenset(used) for used in chosen.values()}) < len(chosen):
        return None  # two columns by the same words
    return sorted(chosen), taken


def _ids(question: str, table: FullTable) -> list[int] | None:
    """The ID columns that a question asks for: "the vote ids", "the id of every template". None when it isn't clear which."""
    held = {i: content_words(_ID.sub(" ", name)) for i, name in enumerate(table.names) if _ID.search(name)}
    out = []
    for match in re.finditer(r"(?:([\w'-]+)\s+)?\bids?\b", question, re.I):
        said = content_words(match[1] or "") - all_forms(_FILLER) or content_words(table.section.rpartition(" > ")[2])
        fits = [i for i, own in held.items() if match_words(own, " ".join(said)) == own]
        if len(fits) != 1:
            return None
        out += fits
    return out


def _order(question: str, table: FullTable) -> tuple[str, str, bool, bool] | None:
    """(the question without its order, the words for what it goes by, is it descending, is it one of letters?), or None without an order."""
    found = [(m, down) for pattern, down in _DIRECTIONS if (m := pattern.search(question))]
    sort = _SORT.search(question)
    if not found and sort is None:  # "List the homes by rent", but not "List the cartoons by Ben Jones"
        by_column = _LIST_BY.match(question)
        named = _columns(content_words(question[by_column.end():]), table) if by_column else None
        if by_column is None or named is None or len(named[0]) != 1 or named[1] != content_words(question[by_column.end():]):
            return None
        return re.sub(r"\bby\s+$", " ", question[:by_column.end()]), question[by_column.end():], False, False
    match, down = found[0] if found else (None, False)
    letters = bool(re.search(_LETTERS, question, re.I))
    rest = f"{question[:match.start()]} \0 {question[match.end():]}" if match else question
    by = None
    if (sort := _SORT.search(rest)) and (m := re.search(r"\bby\s+", rest[sort.end():])):
        start = sort.end() + m.end()
        rest = f"{rest[:sort.start()]} {rest[sort.end():sort.end() + m.start()]}\1{rest[start:]}"
        by = (rest.index("\1"), rest.index("\1") + 1)
    elif "\0" in rest and (m := _KEY.match(rest, rest.index("\0") + 1)):
        by = (rest.index("\0"), m.end())
    if by is None:
        return rest.replace("\0", " "), "", down, letters
    return rest[:by[0]].replace("\0", " "), rest[by[1]:].replace("\0", " "), down, letters


def _by_date(question: str, down: bool) -> bool | None:
    """Is a list by date or year a descending one? "From the oldest" starts with the earliest, and "from the longest" says nothing."""
    first = next((m.group().lower() for pattern, _ in _DIRECTIONS[:6] if (m := pattern.search(question))), "")
    if not first:
        return down
    start = re.search(rf"{_ENDS[0]}|{_ENDS[1]}", first, re.I)
    word = start.group() if start else ""
    return True if word in ("latest", "newest", "most recent") else False if word in ("oldest", "earliest") else None


def _sorted(rows: list[int], column: int, down: bool, letters: bool, table: FullTable, numeric: dict[int, list[float | None]]) -> tuple[list[int], int] | None:
    """(the rows in order, how many of them have no value and stand at the end)"""
    cells = {r: re.sub(r"[*_`]", "", table.rows[r][column]).strip() for r in rows}
    keys: dict[int, object] = {}
    if column in numeric and not letters:
        keys = {r: n for r in rows if (n := numeric[column][r]) is not None}
    else:
        filled = {r: c for r, c in cells.items() if c}
        days = {r: _day(c) for r, c in filled.items()}
        if all(days.values()):
            keys = dict(days)
        elif any(days.values()) or re.search(r"\b(?:date|day|time|year)\b", table.names[column], re.I):
            return None  # "14 April" and "spring 1205"
        elif not letters and any(re.search(r"\d", c) for c in filled.values()):
            return None  # "10 kg" after "9 kg"
        else:
            keys = {r: c.casefold() for r, c in filled.items()}
    ordered = sorted(keys, key=lambda r: keys[r], reverse=down)  # type: ignore[arg-type, return-value]
    return [*ordered, *(r for r in rows if r not in keys)], len(rows) - len(keys)


def list_out(question: str, table: FullTable) -> tuple[str, list[str]] | None:
    """(what the list is, its lines) for a table that answers the question; None when it may not."""
    if not may_list(question):
        return None
    question = re.sub(r"(?<=[a-z])_(?=[a-z])", " ", question)
    order = _order(question, table)
    rest, key, down, letters = order or (question, "", False, False)
    if _OTHER.search(rest) or _OTHER.search(key) or EXTREME.search(f"{rest} {key}") or re.search(r"\d", key):
        return None
    whole = without_summaries(table)
    if whole is None or len(whole.rows) < MIN_ROWS:
        return None
    table = whole
    words = content_words(rest)
    if (found := _columns(words, table)) is None or (ids := _ids(rest, table)) is None:
        return None
    columns, used = found
    columns = [i for i in columns if i in ids or not _ID.search(table.names[i])]
    columns = sorted({*columns, *ids})
    numeric = number_columns(table)
    name_of = label(table)
    by = None
    if order:
        key_words = content_words(key)
        if key_words:
            if (sorting := _columns(key_words, table)) is None:
                return None
            by_columns, by_used = sorting
            if len(by_columns) != 1:
                return None
            by, words = by_columns[0], words | (key_words - by_used)
        else:
            by = columns[0] if len(columns) == 1 else name_of
    if _NAMES.search(rest) and _ID.search(table.names[name_of]) and not any(_NAMES.search(table.names[i]) for i in columns):
        return None  # "the names of the players" of a table that only has their IDs
    fill = all_forms(_FILLER)
    words = {w for w in words - used - {"id", "ids"} if not word_forms(w) & fill}
    title, _, heading = table.section.rpartition(" > ")
    if title and any(match_words({w}, title) and not match_words({w}, " ".join([heading, *table.names])) and not any(match_words({w}, c) for r in table.rows for c in r) for w in words):
        return None  # "the teachers and their courses", of the teachers in a document about courses
    if (chosen := rows_meant(words, table, numeric, set())) is None:
        return None
    rows, left = chosen
    some = bool(left) or table.only is not None
    if not order and not some and columns in ([], [name_of]):
        return None  # "What are the options?" asks for more than their names
    if order and by not in columns and len(columns) == 1 and columns[0] != name_of and len({table.rows[r][columns[0]] for r in rows}) < len(rows) and not (
            match_words(content_words(rest) - used, f"{heading} {table.names[name_of]}")):
        return None  # "Rank the cities by rent": the rent of which home?
    if not rows or left and len(rows) == 1 and table.only is None:  # one row is easy to read
        return None
    if not order and len(rows) > 1 and _ONE.search(question) and all(i in numeric for i in columns):
        return None  # "What was the cost in 2021?": the total?
    missing = 0
    said = ""
    if by is not None:
        dated = bool(re.search(r"\b(?:date|day|year)\b", table.names[by], re.I)) and (by not in numeric or all(re.fullmatch(r"\d{4}|", r[by].strip()) for r in table.rows))
        if dated:
            if (by_date := _by_date(question, down)) is None:
                return None
            down = by_date
        if (ordered := _sorted(rows, by, down, letters, table, numeric)) is None:
            return None
        rows, missing = ordered
        said = f", in {'descending' if down else 'ascending'} order of {table.names[by]}{f' ({missing} without a value at the end)' if missing else ''}"
    show = [i for i in dict.fromkeys([*columns, *([by] if by is not None else [])]) if i != name_of]
    head = f"{about(rows, left, table)} of the table{place(table)}{said}"
    if columns and columns != [name_of] and len(columns) == 1 and by in (None, columns[0]) and columns[0] not in numeric and not (
            order and match_words(content_words(rest) - used, f"{heading} {table.names[name_of]}")):  # "the nationalities of the conductors"
        entries = list(dict.fromkeys(c for r in rows if (c := table.rows[r][columns[0]])))
        if len(entries) < len(rows):
            if not 0 < len(entries) <= MAX_SHOWN:
                return None
            return f"The answer is this list: the {len(entries)} different entries under {table.names[columns[0]]}, over {head}:", entries
    lines = [table.rows[r][name_of] + (f" ({'; '.join(f'{table.names[i]}: {table.rows[r][i] or chr(45)}' for i in show)})" if show else "") for r in rows]
    if not show:
        lines = list(dict.fromkeys(lines))
    more = f"; only the first {MAX_SHOWN} are shown" if len(lines) > MAX_SHOWN else ""
    return f"The answer is this list, complete and in the right order: {head}{more}:" if order and not more else f"The answer is this list: {head}{more}:", lines[:MAX_SHOWN]


def list_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    if (result := list_out(question, table)) is None:
        return []
    note = "\n".join([result[0], *result[1]])
    return [(note, note)]
