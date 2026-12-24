"""Answers that code can work out from a whole table (rag.extremes, rag.totals), given to the model as a passage to cite."""

from __future__ import annotations

from dataclasses import replace

from rag.extremes import FullTable, asked_extremes, extremes_shown, whole_tables
from rag.store import Hit, VectorStore
from rag.totals import asked_totals, totals_shown


def may_work_out(question: str) -> bool:
    return bool(asked_extremes(question)) or asked_totals(question) is not None


def add_worked_out(question: str, hits: list[Hit], store: VectorStore) -> list[Hit]:
    """The hits with the result in front of them. The same list when the question asks for something else, or when not exactly
    one of the tables found answers it."""
    if not may_work_out(question):
        return hits
    answers = []
    seen = set()
    for h in hits:
        if "|" not in h.text or (h.source, h.section) in seen:
            continue
        seen.add((h.source, h.section))
        for page, names, rows in whole_tables(store.section_texts(h.source, h.section)):
            table = FullTable(h.source, page, h.section, names, rows)
            if found := extremes_shown(table, question) or totals_shown(table, question):
                answers.append((h, page, found))
    if len(answers) != 1:
        return hits
    [(hit, page, found)] = answers
    out = [replace(hit, text=f"{hit.section}\n\n{text}" if hit.section else text, via="table", note=note, page=page,
                   id=f"{hit.id}::{note.partition(chr(10))[0]}") for note, text in found]
    # Every word of the question is accounted for, so raw rows add nothing, but the model may prefer one of them: told that no
    # reading of one station is over 700, it named another station's.
    return out + [h for h in hits if not _mostly_rows(h.text)]


def _mostly_rows(text: str) -> bool:
    lines = [x for x in text.split("\n")[1:] if x.strip()]
    return 2 * sum(x.lstrip().startswith("|") for x in lines) > len(lines)
