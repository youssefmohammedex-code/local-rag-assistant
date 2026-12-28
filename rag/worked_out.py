"""Answers that code can work out from a whole table (rag.extremes, rag.totals), given to the model as a passage to cite."""

from __future__ import annotations

import re
from dataclasses import replace

from rag.bm25 import tokenize
from rag.citations import content_words
from rag.compared import compared_shown, may_compare
from rag.conditions import may_have_condition, worked_out
from rag.dates import may_ask_dates
from rag.extremes import FullTable, asked_extremes, match_words, names_table, whole_tables
from rag.followup import REFERENCE_WORDS
from rag.listed import may_list
from rag.shares import may_share, share_shown
from rag.store import Hit, VectorStore
from rag.totals import asked_totals
from rag.wording import may_reword

# Words that may stand for something said earlier in a conversation.
_POINTS_BACK = re.compile(r"\b(?:it|its|their|this|that|same|other|others|what about|how about)\b|^\W*(?:and|but|or|so)\b", re.I)


def may_work_out(question: str) -> bool:
    return may_share(question) or may_compare(question) or bool(asked_extremes(question)) or asked_totals(question) is not None or may_have_condition(question) or may_list(question) or may_ask_dates(question) or may_reword(question)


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
            if found := share_shown(table, question) or compared_shown(table, question) or worked_out(table, question):
                answers.append((h, page, found, table))
    if len(answers) > 1:  # "How many teachers are there?": the table of teachers, not the one of courses with a column "Teacher"
        answers = [a for a in answers if names_table(content_words(question), a[3])]
    if len(answers) != 1:
        return hits
    [(hit, page, found, _)] = answers
    out = [replace(hit, text=f"{hit.section}\n\n{text}" if hit.section else text, via="table", note=note, page=page,
                   id=f"{hit.id}::{note.partition(chr(10))[0]}") for note, text in found]
    # Every word of the question is accounted for, so raw rows add nothing, but the model may prefer one of them: told that no
    # reading of one station is over 700, it named another station's.
    return out + [h for h in hits if not _mostly_rows(h.text)]


def stands_alone(question: str, hits: list[Hit]) -> bool:
    """Can this question be answered as it was typed, whatever was said before? Code worked it out, so a table accounts for
    every word, and it names that table: "the highest price" alone may be about the one of the last answer."""
    if _POINTS_BACK.search(question) or REFERENCE_WORDS & set(tokenize(question)):
        return False
    return any(h.via == "table" and match_words(content_words(question), f"{h.section} {re.sub(r'[^a-zA-Z0-9]+', ' ', h.source.rpartition('.')[0])}")
               for h in hits)


def _mostly_rows(text: str) -> bool:
    lines = [x for x in text.split("\n")[1:] if x.strip()]
    return 2 * sum(x.lstrip().startswith("|") for x in lines) > len(lines)
