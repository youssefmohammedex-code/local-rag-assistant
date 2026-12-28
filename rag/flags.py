"""Columns that say yes or no: "How many orders were paid?", "the average rent of flats without a balcony".

"Paid" names a column here, but it also chooses rows. The words are taken out of the question, and the rest is answered over the rows with
that value. When they are used in another way ("the paid status of each order"), nothing is worked out."""

from __future__ import annotations

import re
from dataclasses import replace

from rag.citations import content_words
from rag.extremes import FullTable, match_words, without_summaries

_YES = frozenset(("yes", "y", "true", "✓", "✔", "✅", "x", "t"))
_NO = frozenset(("no", "n", "false", "✗", "✘", "❌", "f", ""))
_BE = r"(?:is|are|was|were|be|been|being)"
_NOT = r"(?:not|never|n['’]t)"
_WHO = r"(?:,?\s*\b(?:that|which|who|where|whose)\s+)?"


def _plain(cell: str) -> str:
    return re.sub(r"[*_`]", "", cell).strip().casefold()


def flag_columns(table: FullTable) -> list[int]:
    """Those that hold both answers and nothing else. An empty cell means no only next to ticks."""
    out = []
    for i, name in enumerate(table.names):
        cells = {_plain(r[i]) for r in table.rows}
        if cells & _YES and cells & _NO and cells <= _YES | _NO and (cells != {"yes", ""} and re.search(r"[^\W\d]{3}", name)):
            out.append(i)
    return out


def _name(name: str) -> str:
    """"Pets allowed" also as "pets are allowed", "Has balcony" as "balcony"."""
    words = re.findall(r"[^\W_]+", re.sub(r"^\W*(?:is|has|have|was|are)[\s_]+", "", name, flags=re.I))
    return rf"(?:[\s-]+(?:{_BE}\s+)?)".join(map(re.escape, words)) + "s?"


def flagged(question: str, table: FullTable) -> tuple[str, FullTable] | None:
    """(the question without the words for such columns, the table with only the rows they choose); None when one is used in an unclear way."""
    whole = without_summaries(table)
    if whole is None or not (flags := flag_columns(whole)):
        return question, table
    rows, said = set(range(len(whole.rows))), []
    for i in flags:
        name = _name(whole.names[i])
        if not re.search(rf"\b(?:un|non-?)?{name}\b", question, re.I):
            if match_words(content_words(whole.names[i]), question) and not match_words(content_words(whole.names[i]), whole.section):
                return None  # "and allow pets"
            continue
        ways = [  # each group is one "not"
            rf"{_WHO}\b(?:(?:have|has|had)(?P<a>\s*{_NOT})?\s+(?:yet\s+)?)?{_BE}(?P<b>\s*{_NOT})?\s+(?:(?:already|yet|also)\s+)?(?P<c>un|non-?)?{name}\b(?:\s+(?:already|yet))?",
            rf"{_WHO}\b(?:(?P<d>(?:do|does|did)(?:\s+not|n['’]t)\s+have|without|(?:have|has|had|with)\s+no)|with|having|have|has|had)\s+(?:(?:a|an|any|the|their|its)\s+)?{name}\b",
            rf"\b(?:(?P<e>not)\s+)?(?P<f>un|non-?)?{name}(?=\s+[^\W\d]{{3}})"]  # "paid orders"
        if len(re.findall(r"[^\W_]+", whole.names[i])) > 1:
            ways.insert(2, rf"{_WHO}\b{name}\b")  # "where pets are allowed"
        found = [m for way in ways if (m := re.search(way, question, re.I))]
        if not found:
            return None
        match = found[0]
        no = sum(bool(v) for v in match.groupdict().values()) % 2 == 1
        before, after = question[:match.start()], question[match.end():]
        if re.search(r"\bor\s*$|\bwith(?:out)?\s+and\s*$", before, re.I) or re.match(r"\s*(?:or\b|status|column|value|date|amounts?\b|by\b)", after, re.I):
            return None
        if re.match(r"\s*,?\s*(?:and|but)\b", after, re.I) and not re.search(r"\bwh(?:ich|at)\s*$", before, re.I):
            after = re.sub(r"^\s*,?\s*(?:and|but)\b", " ", after, flags=re.I)
        elif re.search(r"\b(?:and|but)\s*$", before, re.I):
            before = re.sub(r"\s*\b(?:and|but)\s*$", " ", before, flags=re.I)
        question = f"{before} {after}"
        if re.search(rf"\b(?:un|non-?)?{name}\b", question, re.I):
            return None  # twice
        cells = [_plain(row[i]) for row in whole.rows]
        empty = cells.count("") if _NO & set(cells) - {""} else 0  # unknown, not no
        rows &= {r for r, cell in enumerate(cells) if cell in (_NO if no else _YES) and (cell or not empty)}
        said.append(f"{'no' if no else 'yes'} under {whole.names[i]}{f' ({empty} without a value left out)' if empty else ''}")
    if not said:
        return question, table
    return re.sub(r"\s+", " ", question), replace(whole, only=frozenset(rows), condition=f" with {' and '.join(said)}")
