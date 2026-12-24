"""A passage from the middle of a long table gets the table's column names back (rag/tables.py)."""

import dataclasses

import pytest

from rag import tables
from rag.chunking import chunk_pages
from rag.config import Settings
from rag.loaders import Page
from rag.prompts import compact_texts
from rag.rows import matching_rows
from rag.store import Hit, VectorStore

HEAD = ("| Pump | Inlet | Outlet | Speed |", "|---|---|---|---|")
ROWS = [f"| P-{n} | {n * 7} | {n * 11} | {n * 13} |" for n in range(100, 220)]
TABLE = "\n".join([*HEAD, *ROWS])


def stored(tmp_path, monkeypatch, *pages):
    """A real index of the pages, with made-up embeddings; returns (chunks, {id: Hit})."""
    monkeypatch.setattr(VectorStore, "embed", lambda self, texts, kind="document": [[1.0, 0.5] for _ in texts])
    store = VectorStore(dataclasses.replace(Settings(), db_dir=tmp_path, rerank="off"))
    chunks = chunk_pages(list(pages), 1000, 150)
    store.add(chunks)
    return chunks, {h.id: h for h in store.hits_for([c.id for c in chunks], "q", "meaning")}


@pytest.mark.parametrize("section", ["Pump tests > All pumps", ""])
def test_every_passage_of_a_long_table_names_its_columns(tmp_path, monkeypatch, section):
    chunks, hits = stored(tmp_path, monkeypatch, Page("pumps.md", 1, TABLE, section=section))
    assert len(chunks) > 3 and sum(HEAD[1] in c.text for c in chunks) == 1  # the index itself is unchanged
    shown = set()
    for c in chunks:
        lines = hits[c.id].text.split("\n")
        assert lines[:2 if section else 0] == ([section, ""] if section else [])
        body = lines[2:] if section else lines
        assert tuple(body[:2]) == HEAD
        assert all(line in ROWS for line in body[2:])  # cut rows, whose values are in the wrong columns, are whole again
        shown.update(body[2:])
    assert shown == set(ROWS)  # and no row is lost


def test_text_after_the_table_and_other_sections_are_left_alone(tmp_path, monkeypatch):
    prose = "Pumps are tested every spring by the maintenance team. " * 60
    chunks, hits = stored(tmp_path, monkeypatch, Page("a.md", 1, f"{TABLE}\n\n{prose}", section="Pumps"),
                          Page("a.md", 1, prose, section="Notes", part=1))
    for c in chunks:
        if "|" not in c.text:
            assert hits[c.id].text == c.text


def test_the_second_table_gets_its_own_columns(tmp_path, monkeypatch):
    other = "\n".join(["| Valve | Size | Price | Stock |", "|---|---|---|---|", *(r.replace("P-", "V-") for r in ROWS)])
    chunks, hits = stored(tmp_path, monkeypatch, Page("a.md", 1, f"{TABLE}\n\nThe valves:\n\n{other}", section="Parts"))
    last = hits[chunks[-1].id].text
    assert "| Valve |" in last and "| Pump |" not in last


@pytest.mark.parametrize("text", [
    "Sales | Q1\n\nThe total is 5 | 6 in all.\nMore text.",  # prose with a bar
    "| A | B |\n|---|---|\n| 1 | 2 |",  # has its names
    "Section",
    "",
])
def test_not_the_middle_of_a_table(text):
    assert not tables.starts_inside_table(text, "Section")


def test_a_cut_row_is_kept_when_no_other_passage_has_it_whole():
    text = tables.with_head("7 | 8 |\n| a | 1 | 2 | 3 |", "", HEAD, before="| z | 5 | 6 | 9 |")
    assert text.split("\n") == [*HEAD, "7 | 8 |", "| a | 1 | 2 | 3 |"]


def test_a_cut_row_is_made_whole_from_the_passage_before():
    text = tables.with_head("7 | 8 |\n| a | 1 | 2 | 3 |", "", HEAD, before="| y | 1 | 7 | 8 |\n| z | 6 | 7 | 9 |")
    assert text.split("\n") == [*HEAD, "| y | 1 | 7 | 8 |", "| a | 1 | 2 | 3 |"]


def test_a_separator_of_many_dashes_is_shortened():
    text = tables.with_head("| 1 | 2 |", "", ("| A | B |", "| " + "-" * 300 + " | :" + "-" * 300 + ": |"), "")
    assert text == "| A | B |\n|---|:---:|\n| 1 | 2 |"


def test_a_very_long_head_is_not_repeated():
    head = ("| " + " | ".join(["a long column name"] * 40) + " |", "|" + "---|" * 40)
    assert tables.with_head("| 1 | 2 |", "", head, "") == "| 1 | 2 |"


def test_the_prompt_keeps_the_names_in_every_passage_of_a_table():
    hits = [Hit("\n".join([*HEAD, *ROWS[i:i + 5]]), "pumps.md", 1, 0.9) for i in (0, 5)]
    assert all(text.startswith("\n".join(HEAD)) for text in compact_texts(hits, [1, 2]))


def test_the_matching_row_is_shown_with_its_columns(tmp_path, monkeypatch):
    chunks, hits = stored(tmp_path, monkeypatch, Page("pumps.md", 1, TABLE, section="All pumps"))
    late = next(h for h in hits.values() if ROWS[100] in h.text)
    [row] = matching_rows("What is the speed of pump P-200?", [late])
    assert (row.text, row.header) == (ROWS[100], HEAD[0])
