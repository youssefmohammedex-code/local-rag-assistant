"""List entries searched on their own, next to the passages (rag.entries)."""

import dataclasses

import pytest

from rag.entries import embedded_text, entry_chunks, list_entries
from rag.loaders import Page

SETTINGS = """Settings of the bar:

* delay : float, optional
    Don't display until this many seconds have elapsed.
* disable : bool, optional
    If set to None, the bar is off when there is no terminal.
* initial : int, optional
    The first value of the counter, for restarting a bar.
"""


def test_an_entry_keeps_the_lines_that_continue_it():
    entries = list_entries(SETTINGS)
    assert [e.split()[1] for e in entries] == ["delay", "disable", "initial"]
    assert entries[0].endswith("seconds have elapsed.")


def test_code_blocks_and_paragraphs_are_not_entries():
    text = "- first item\n```\n- not an item\n```\nA paragraph.\n\n1. second item\n\nAnother paragraph."
    assert list_entries(text) == ["- first item", "1. second item"]


def test_short_lists_and_tables_of_contents_are_left_out():
    contents = "\n".join(f"- [Part {i}](https://example.org/a/long/address/part-{i})" for i in range(9))
    assert entry_chunks([Page("a.md", 1, contents)]) == []
    assert entry_chunks([Page("a.md", 1, "\n".join(SETTINGS.split("\n")[:6]))]) == []
    chunks = entry_chunks([Page("guide/bar.md", 1, SETTINGS), Page("guide/bar.md", 1, SETTINGS, section="Bar > Settings", part=2)])
    assert len({c.id for c in chunks}) == 6
    assert embedded_text(chunks[0]).startswith("bar\n* delay") and embedded_text(chunks[3]).startswith("Bar > Settings\n* delay")


@pytest.fixture
def manual(pipeline):
    """A question's vector is that of the entry it names, so the closest entry is known."""
    fake = pipeline.store.embed

    def embed(texts, kind="document"):
        return fake([next((w for w in ("delay", "disable", "initial") if w in t and len(t) < 160), t) for t in texts])

    pipeline.store.embed = embed
    filler = "\n\n".join(f"## Part {i}\nText number {i} about part {i}, which is long enough. " + "More words. " * 40 for i in range(12))
    (pipeline.settings.docs_dir / "bar.md").write_text(f"# Bar\n\n{filler}\n\n## Settings\n{SETTINGS}", encoding="utf-8")
    pipeline.ingest()
    return pipeline


def test_the_closest_entries_follow_the_passages(manual):
    question = "What does delay do?"
    hits = manual.retrieve(question, k=1, mode="vector")
    entry = hits[-1]
    assert entry.via == "entry" and entry.section == "Bar > Settings" and "* delay" in entry.text
    assert [h.via for h in hits].count("entry") == 1  # the entries of one section are one hit
    everything = manual.retrieve(question, k=50)  # the passage with the settings is shown: nothing is repeated
    assert all(h.via != "entry" for h in everything)


def test_only_entries_of_the_documents_already_found(manual):
    (manual.settings.docs_dir / "other.md").write_text("# Other\n\n" + SETTINGS, encoding="utf-8")
    manual.update()
    hits = [h for h in manual.retrieve("What does delay do?", k=50) if h.source == "other.md"]
    found = manual.store.closest_entries("What does delay do?", 8, [dataclasses.replace(hits[0], text="", source="bar.md")])
    assert {h.source for h in found} == {"bar.md"}
    assert manual.store.closest_entries("What does delay do?", 8, []) == []


def test_turned_off_and_part_of_the_cache_key(manual):
    key = manual.answer_key("What does delay do?")
    manual.settings = dataclasses.replace(manual.settings, entry_search=False)
    assert len(manual.retrieve("What does delay do?", k=1)) == 1
    assert manual.answer_key("What does delay do?") != key


def test_entries_follow_their_file(manual):
    store, path = manual.store, manual.settings.docs_dir / "bar.md"
    assert store._entries.count() == 3
    manual.update()
    assert store._entries.count() == 3
    path.write_text("# Bar\n\n## Settings\n" + SETTINGS + "* leave : bool, optional, keeps the finished bar\n", encoding="utf-8")
    manual.update()
    assert store._entries.count() == 4
    (manual.settings.docs_dir / "other.md").write_text("Some other text.", encoding="utf-8")
    path.unlink()
    manual.update()
    assert store._entries.count() == 0
