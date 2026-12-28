"""Highest and lowest values of a table, compared by code.

"Which part has the lowest stock?" is about every row, but search finds a few passages of a long table, and a 7B model
loses count even in a short one. Here the whole table is read from the index and compared, and the row found is given to
the model as a passage it can cite. A wrong comparison would look just as certain as a right one, so this only speaks up when
every word of the question is accounted for: by the column, the table's section or file name, or the cells of the rows
that are meant ("the highest price of a valve")."""

from __future__ import annotations

import re
from collections.abc import Callable, Container
from dataclasses import dataclass, replace

from rag.citations import all_forms, content_words, word_forms
from rag.ranks import EXTREME, nth, places_taken, ranked
from rag.tables import is_separator

MAX_TIES = 3  # rows with the same highest value; more say little
MIN_ROWS = 3

_MONEY = ("price", "cost")  # what "cheapest" and "most expensive" compare
_COMPARED = {"oldest": ("age",), "youngest": ("age",), "heaviest": ("weight",), "lightest": ("weight",), "tallest": ("height",),
             "fastest": ("speed",), "slowest": ("speed",), "longest": ("length", "duration", "minutes", "days")}
_MOST = re.compile(r"\b(?:most|fewest|least)\s+(?!expensive\b)([^\W\d][\w'-]*)", re.I)
_WHOSE_MOST = re.compile(r"\b(?:which|what)\s+([^\W\d][\w'-]*)\s+(?:has|had|have)\s+(?:the\s+)?(?:most|fewest|least)\b", re.I)
_ID = re.compile(r"\b(?:id|uid)\b", re.I)
# Questions that need more than one comparison, or another one.
_OTHER = re.compile(r"\b(?:at (?:least|most)|most (?:of|common|recent|likely|important|often)|top \d+|second|third|next|average|mean|median|total|sum|"
                    r"how many|not|no|without|except|excluding|besides|other than|than|before|after|since|until|between|above|below|(?:over|under)(?! the)|"
                    r"every|each|per|or|vs|versus|difference|compared?|why|how)\b", re.I)
# Words that say nothing about which rows are meant.
FILLER = set("value values number numbers amount figure row rows table list listed entry record recorded measured reached reach "
              "lie lies lay stand show shows shown give gives given get got single whole all overall any one ever time "
              "document documents file data tell across please find name called among return display compute calculate determine offered exist exists".split())
NUMBER = re.compile(r"([$€£¥]?)\s?([-−+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-−+]?\d+(?:\.\d+)?)\s?([%°€$£]?[A-Za-z²³/]{0,6})")
# A row that sums up the others is not one of them. Only a cell that is nothing but such a word is certain.
_SUMMARY = re.compile(r"\W*(?:(?:grand |sub-?)?totals?|sum|overall|average|avg|mean|median|max|maximum|min|minimum)\W*", re.I)
_MAYBE_SUMMARY = re.compile(r"\W*(?:grand|sub-?totals?|totals?|sum|overall|all|average|avg|mean|median|max|maximum|min|minimum)\b", re.I)
_MONTHS = frozenset("jan feb mar apr may jun jul aug sep oct nov dec".split())
_EMPTY = frozenset(["", "-", "–", "—", "n/a", "na", "?", "none", "null", "nan"])


@dataclass(frozen=True)
class FullTable:
    source: str
    page: int
    section: str
    names: list[str]
    rows: list[list[str]]
    only: frozenset[int] | None = None  # the rows that meet a condition of the question (rag.conditions)
    condition: str = ""  # " with Days above 5"


class NothingLeft(Exception):
    """No row meets the condition: that is an answer too."""


def split_row(line: str) -> list[str]:
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))]


def tables_in(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """(column names, rows) of every Markdown table in a text. Rows with another number of cells spoil a table."""
    found = []
    lines = text.split("\n")
    i = 1
    while i < len(lines):
        if not (is_separator(lines[i]) and "|" in lines[i - 1]):
            i += 1
            continue
        names, rows, whole = split_row(lines[i - 1]), [], True
        i += 1
        while i < len(lines) and "|" in lines[i]:
            rows.append(split_row(lines[i]))
            whole &= len(rows[-1]) == len(names)
            i += 1
        if whole:
            found.append((names, rows))
    return found


def whole_tables(texts: list[tuple[int, str]]) -> list[tuple[int, list[str], list[list[str]]]]:
    """(page, column names, rows) of the tables in a section's texts, one per page in a PDF. A table that ends one text and
    goes on in the next, with the same names, is one table."""
    out: list[tuple[int, list[str], list[list[str]]]] = []
    open_end, last_page = False, 0
    for page, text in texts:
        for n, (names, rows) in enumerate(tables_in(text)):
            if n == 0 and open_end and page == last_page + 1 and text.lstrip().startswith("|") and names == out[-1][1]:
                out[-1][2].extend(rows)
            else:
                out.append((page, names, list(rows)))
        open_end, last_page = bool(out) and text.rstrip().split("\n")[-1].startswith("|"), page
    return out


def numbers(cells: list[str]) -> list[float | None] | None:
    """The cells as numbers (None for an empty one), or None when they aren't all numbers in one unit."""
    out: list[float | None] = []
    units = set()
    for cell in cells:
        plain = re.sub(r"[*_`]", "", cell).strip()
        if plain.lower() in _EMPTY:
            out.append(None)
            continue
        match = NUMBER.fullmatch(plain)
        if not match or match.group(3).lower()[:3] in _MONTHS:  # "12 May"
            return None
        units.add((match.group(1), match.group(3).lower()))
        out.append(float(match.group(2).replace(",", "").replace("−", "-")))
    return out if len(units) == 1 and sum(n is not None for n in out) >= MIN_ROWS else None


def asked_extremes(question: str) -> list[tuple[Callable, str, tuple[str, ...]]]:
    """(max or min, the word used, column names it implies) for what a question asks; [] when it asks for anything else."""
    question, _ = ranked(question)
    if _OTHER.search(question):
        return []
    found: dict[Callable, tuple[Callable, str, tuple[str, ...]]] = {}
    for match in EXTREME.finditer(question):
        kind = match.lastgroup
        best = max if kind in ("max", "dear", "much") else min
        word = match.group().lower()
        found.setdefault(best, (best, word, _MONEY if kind in ("dear", "cheap") else _COMPARED.get(word, ())))
    return list(found.values())


def called(table: FullTable, column: int) -> str:
    """The name of a column, and "cost" for "Price" or the other way round when only one of them is there."""
    held = all_forms(content_words(" ".join(table.names)))
    money = [w for w in _MONEY if word_forms(w) & held]
    return f"{table.names[column]} {' '.join(_MONEY)}" if len(money) == 1 and match_words(set(money), table.names[column]) else table.names[column]


def number_columns(table: FullTable) -> dict[int, list[float | None]]:
    """The numbers of every column that holds nothing else. The numbers of an "Employee ID" are names."""
    return {i: n for i, name in enumerate(table.names) if not _ID.search(name) and (n := numbers([r[i] for r in table.rows])) is not None}


def label(table: FullTable) -> int:
    """The column that says what a row is: the first, unless a column "Name" or "Title", or behind an ID any column, has a name of its own for
    every row."""
    own = [i for i in range(len(table.names)) if all(cells := [r[i] for r in table.rows]) and len(set(cells)) == len(cells)
           and not _ID.search(table.names[i]) and numbers(cells) is None and not all(re.match(r"\d{4}-\d\d-\d\d", c) for c in cells)]
    return next((i for i in own if table.names[i].strip().lower() in ("name", "title")), own[0] if own and _ID.search(table.names[0]) else 0)


def names_table(words: set[str], table: FullTable) -> bool:
    """Do words of a question say all that the table's own heading says: "airports" for "Airports"?"""
    own = content_words(table.section.rpartition(" > ")[2])
    return bool(own) and match_words(own, " ".join(words)) == own


def match_words(words: set[str], text: str) -> set[str]:
    """Those of the words that a text holds, in any form."""
    forms = all_forms(content_words(text))
    return {w for w in words if word_forms(w) & forms}


def without_summaries(table: FullTable) -> FullTable | None:
    """The table without its total row, or None when a row may be one."""
    table = replace(table, rows=[r for r in table.rows if not any(_SUMMARY.fullmatch(c) for c in r)])
    return None if any(_MAYBE_SUMMARY.match(c) for r in table.rows for c in r) else table


def rows_meant(words: set[str], table: FullTable, numeric: Container[int], named: set[str]) -> tuple[list[int], set[str]] | None:
    """(the rows a question is about, the words that chose them). None when a word is not accounted for; `named` are those that
    name the column of numbers."""
    file_name = re.sub(r"[\W_]+", " ", table.source.rpartition(".")[0])
    text_columns = [i for i in range(len(table.names)) if i not in numeric]
    about_all = match_words(words, " ".join([table.section, file_name, *(table.names[i] for i in text_columns)])) - named
    left = words - named - about_all
    meant = list(range(len(table.rows)))
    phrase, of_phrase = _long_name(left, table, text_columns)
    if phrase:
        meant = of_phrase
    for w in words - named - phrase:
        found = {i: rows for i in text_columns if (rows := [r for r in range(len(table.rows)) if match_words({w}, table.rows[r][i])])}
        having = sorted(set().union(*found.values()))
        if w not in about_all and having:
            whole = {i: [match_words(own := content_words(table.rows[r][i]), " ".join(words)) == own for r in rows] for i, rows in found.items()}
            if not any(rows == having and all(whole[i]) for i, rows in found.items()):  # "Asia" is a continent, whatever "Southeast Asia" is
                if any(rows != having for rows in found.values()) or any(any(w) and not all(w) for w in whole.values()):
                    return None  # "Republic" as a government, in "Federal Republic" and in "Czech Republic"
        if w in about_all:
            if 0 < len(having) < len(table.rows) and not names_table({w}, table):  # "Valve and seal prices": all rows, or only the valves?
                return None
        elif w.isdigit() and len(w) < 4:
            return None
        else:
            meant = [r for r in meant if r in having]
    if table.only is not None and meant:
        some = [r for r in meant if r in table.only]
        if not some:
            raise NothingLeft(f"Not one of {about(meant, left, replace(table, only=None, condition=''))} of the table{place(table)} is{table.condition}.")
        meant = some
    return meant, left


def _long_name(words: set[str], table: FullTable, columns: list[int]) -> tuple[set[str], list[int]]:
    """(the words that make up a whole cell, its rows), for a name of more than one word: "North America" is not every cell with "north". Nothing
    when several names fit, or when two columns hold it in different rows and neither has them all."""
    found: dict[tuple[int, str], list[int]] = {}
    held: dict[str, set[str]] = {}
    for i in columns:
        for r, row in enumerate(table.rows):
            if row[i] not in held:
                own = content_words(row[i])
                used = match_words(words, row[i])
                held[row[i]] = used if len(own) > 1 and len(used) >= len(own) and match_words(own, " ".join(words)) == own else set()
            if held[row[i]]:
                found.setdefault((i, row[i].casefold()), []).append(r)
    if len({cell for _, cell in found}) != 1:
        return set(), []
    most = max(found.values(), key=len)
    if any(not set(rows) <= set(most) for rows in found.values()):
        return set(), []
    return next(used for used in held.values() if used), most


def about(rows: list[int], left: set[str], table: FullTable) -> str:
    """The rows meant, in words: "all 85 rows", "the 26 rows where City is Lima"."""
    if not left and table.only is None:
        return f"all {len(table.rows)} rows"
    values = []
    for i, name in enumerate(table.names):
        cells = {table.rows[r][i] for r in rows}
        if len(cells) == 1 and match_words(left, cell := cells.pop()):
            values.append(f"{name} is {cell}")
    said = " and ".join(values)
    where = f"where {said}" if match_words(left, said) == left else f"with {', '.join(sorted(left))}"
    return f"the {len(rows)} row{'s' if len(rows) > 1 else ''}{f' {where}' if left else ''}{table.condition}"


def place(table: FullTable) -> str:
    return f' "{table.section}"' if table.section else ""


def compare(question: str, table: FullTable) -> list[tuple[str, list[list[str]]]]:
    """[(what was compared, the rows found)] for a table that answers the question; [] when it may not."""
    asked = asked_extremes(question)
    question, places = ranked(question)
    whole = without_summaries(table) if asked else None
    if whole is None or len(whole.rows) < MIN_ROWS:
        return []
    table = whole
    words = {w for w in content_words(EXTREME.sub(" ", question)) if not word_forms(w) & all_forms(FILLER)}
    implied = {name for _, _, names in asked for name in names}
    columns = {}
    numeric = number_columns(table)
    for i in numeric:
        if named := match_words(words | implied, called(table, i)):
            columns[i] = named
    if not columns:
        return []
    column, named = max(columns.items(), key=lambda c: len(c[1]))  # "net price" before "gross price"
    if any(i != column and not other < named for i, other in columns.items()):
        return []
    if implied and not match_words(implied, called(table, column)):
        return []  # "the oldest singer" of a table without ages
    if (most := _MOST.search(question)) and not match_words(content_words(most[1]), called(table, column)):
        return []  # "the year that had the most concerts" is not the highest year
    if (whose := _WHOSE_MOST.search(question)) and any(
            i != column and match_words(content_words(whose[1]), name) and len({r[i] for r in table.rows}) < len(table.rows) for i, name in enumerate(table.names)):
        return []  # "the teacher with the most students" may have them in several courses
    if (chosen := rows_meant(words, table, numeric, named)) is None:
        return []
    meant, left = chosen
    values = {r: v for r in meant if (v := numeric[column][r]) is not None}
    if not values:
        return []
    out = []
    for best, _, _ in asked:
        taken = places_taken(values, places, best)
        first, last = places or (1, 1)
        if taken is None or len(taken) > (MAX_TIES if first == last else last + MAX_TIES):
            return []
        if places:  # "the top 2 cities by cost" are not two trips to one city
            ahead = [r for r, v in values.items() if best(v, values[taken[-1]]) == v]
            if any(match_words(words, table.names[i]) and len({table.rows[r][i] for r in ahead}) < len(ahead)
                   for i in range(1, len(table.names)) if i not in numeric):
                return []
        name = "highest" if best is max else "lowest"
        order = ""
        if first > 1:
            name = f"{nth(first)} {name}"
            if sum(best(v, values[taken[0]]) == v for v in values.values()) - len(taken) >= first:
                order = " (equal numbers share a place)"
        elif last > 1:
            order = f", in this order{f' (the last {len(taken) - last + 1} are equal)' if len(taken) > last else ''}"
        name_of = label(table)
        row = re.sub(r"[*_`]", "", table.rows[taken[0]][name_of])  # or the model names it by its kind: "the Bearing"
        have = f"this one, {table.names[name_of]} {row}, has" if row and len(taken) == 1 else "this one has" if len(taken) == 1 else "these have" if first == last else f"these {len(taken)} have"
        answer = "" if not places else f"The answer is {'this row' if len(taken) == 1 else f'these {len(taken)} rows'}. "
        out.append((f"{answer}Of {about(meant, left, table)} of the table{place(table)}, {have} the {name} {table.names[column]}{order}",
                    [table.rows[r] for r in taken]))
    return out


def extremes_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    out = []
    for what, rows in compare(question, table):
        lines = ["| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |" for cells in (table.names, *rows)]
        text = "\n".join([lines[0], "|" + "---|" * len(table.names), *lines[1:]])
        if ranked(question)[1] or table.only is not None:  # shown one row, the model said that a second lowest can't be told from it
            text = f"{what}:\n\n{text}"
        out.append(("\n".join([f"{what}:", *(spelled_out(table, r) for r in rows)]), text))
    return out


def spelled_out(table: FullTable, row: list[str]) -> str:
    return "; ".join(f"{n}: {c}" for n, c in zip(table.names, row, strict=True) if c)
