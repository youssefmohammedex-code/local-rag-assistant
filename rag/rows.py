"""The table rows a question asks about, shown again next to it.

A 7B model finds the right table and then loses its place in it: asked for one reading out of 75, it gave another day's
number, one that is in the passage, so the citation check can't tell. Matching the question's words ("2025-03-14",
"relief valve, small") to a row is exact work that code does better. Rows are only shown again, never instead of the
passages, and only when a few of them clearly match best (docs/EVALUATION.md, "Reading the right row of a table")."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from rag.bm25 import identifiers
from rag.citations import all_forms, content_words, word_forms
from rag.store import Hit
from rag.tables import is_separator

MAX_ROWS = 4  # more rows that match equally well: the question isn't about one of them
NEAR_BEST = 0.9  # of the best score: a comparison names two rows, one in slightly rarer words
MIN_TABLE_ROWS = 4  # a shorter table is easy to read
MIN_NUMBERS = 2  # numbers in a line without "|" that make it a row of a plain-text table

_NUMBER = re.compile(r"(?<![\w.])[^\W\d]{0,4}[-/]?\d[\w.,/:-]*")


@dataclass(frozen=True)
class Row:
    text: str
    header: str  # the line naming the columns, or ""
    passage: int  # index of its hit
    words: frozenset[str]


def _words(text: str) -> set[str]:
    """Content words, and dates and codes as a whole: "2025-03-09" is more than a 2025, a 03 and a 09 somewhere."""
    return content_words(text) | {code.lower() for code in identifiers(text)}


def _rows(text: str) -> list[tuple[str, str]]:
    """(row, header) for every row of the tables in a passage: Markdown tables, and runs of lines full of numbers, as a
    PDF or a text file holds them."""
    lines = text.split("\n")
    found: list[tuple[str, str]] = []
    run: list[str] = []
    header = ""

    def end_run() -> None:
        if len(run) >= MIN_TABLE_ROWS:
            found.extend((r, header) for r in run)
        run.clear()

    for i, line in enumerate(lines):
        piped = line.strip().startswith("|")
        if piped and i + 1 < len(lines) and is_separator(lines[i + 1]):
            end_run()
            header = line.strip()
        elif piped and is_separator(line):
            continue
        elif piped or len(_NUMBER.findall(line)) >= MIN_NUMBERS:
            if not run and not piped:
                above = lines[i - 1].strip() if i else ""
                header = above if above and len(above) <= 200 else ""
            run.append(line.strip())
        else:
            end_run()
            header = ""
    end_run()
    return found


def matching_rows(question: str, hits: list[Hit]) -> list[Row]:
    """The rows that share the rarest words with the question, counting the words of their section ("Water station 5").
    Empty when no row stands out, or when all it shares is one ordinary word."""
    rows = [Row(text, header, i, frozenset(_words(text))) for i, h in enumerate(hits) for text, header in _rows(h.text)]
    asked = _words(question)
    if not rows or not asked:
        return []
    places = [all_forms(_words(f"{h.section} {h.source}")) for h in hits]
    forms = [all_forms(set(r.words)) for r in rows]
    have = [{w for w in asked if word_forms(w) & (f | places[r.passage])} for r, f in zip(rows, forms, strict=True)]
    own = [{w for w in asked if word_forms(w) & f} for f in forms]
    weight = {w: math.log((len(rows) + 1) / (sum(w in h for h in have) + 0.5)) for w in asked}
    scores = [sum(weight[w] for w in h) if o else 0.0 for h, o in zip(have, own, strict=True)]
    best = max(scores)
    if best <= 0:
        return []
    found = [i for i, s in enumerate(scores) if s >= NEAR_BEST * best]
    shared = own[found[0]]
    if len(found) > MAX_ROWS or not (len(shared) > 1 or any(any(c.isdigit() for c in w) for w in shared)):
        return []
    unique: dict[str, Row] = {}  # overlapping passages repeat rows: keep the first
    for i in found:
        unique.setdefault(rows[i].text, rows[i])
    return list(unique.values())


def notes_block(hits: list[Hit], ids: list[int]) -> str:
    """What the prompt says about the rows that were compared, or ""."""
    return "\n\n".join(f"A program went through the whole table for this question; the result is passage {i}. {h.note}"
                       for h, i in zip(hits, ids, strict=True) if h.note)


def rows_block(question: str, hits: list[Hit], ids: list[int]) -> str:
    """What the prompt says about the matching rows, or ""."""
    lines = []
    last = None
    for row in matching_rows(question, hits):
        if (row.passage, row.header) != last:
            place = f", {hits[row.passage].section}" if hits[row.passage].section else ""
            lines.append(f"Passage {ids[row.passage]}{place}:" + (f"\n{row.header}" if row.header else ""))
            last = (row.passage, row.header)
        lines.append(row.text)
    return "The table rows that match the question best, copied from the passages:\n" + "\n".join(lines) if lines else ""
