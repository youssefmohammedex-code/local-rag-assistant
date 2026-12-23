"""A damaged index or answer cache, and settings that are no numbers: say what to do instead of failing on every start."""

import sqlite3

import pytest

from rag.cache import AnswerCache
from rag.config import Settings
from rag.errors import IndexDamagedError, friendly_error
from rag.pipeline import RAGPipeline
from rag.store import Hit

HITS = [Hit("Alpha", "a.md", 1, 0.8)]


def test_a_damaged_cache_starts_again(tmp_path):
    path = tmp_path / "c.sqlite3"
    path.write_bytes(b"garbage" * 500)
    cache = AnswerCache(path)
    assert cache.get("k") is None
    cache.put("k", "Alpha [1].", HITS, 1.0)
    saved = cache.get("k")
    assert saved and saved.answer == "Alpha [1]."


def test_a_cache_that_cannot_be_used_never_costs_an_answer(tmp_path, monkeypatch):
    cache = AnswerCache(tmp_path / "c.sqlite3")

    def locked(*statements):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cache, "_run", locked)
    assert cache.get("k") is None
    cache.put("k", "Alpha [1].", HITS, 1.0)  # no exception


def test_a_damaged_index_names_the_file_to_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DB_DIR", str(tmp_path / "db"))
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path))
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "chroma.sqlite3").write_bytes(b"garbage" * 5000)
    with pytest.raises(IndexDamagedError) as caught:
        RAGPipeline(Settings())
    assert str(tmp_path / "db" / "chroma.sqlite3") in friendly_error(caught.value)
    assert "documents are not affected" in friendly_error(caught.value)


def test_a_setting_that_is_no_number_is_named(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "ten")
    with pytest.raises(ValueError, match="RAG_TOP_K must be a whole number, not 'ten'"):
        Settings()
