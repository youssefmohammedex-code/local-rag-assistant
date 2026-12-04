"""The answer cache: a repeated question gets the saved answer, until settings or documents change."""

import pytest
from conftest import fake_embed
from test_incremental import DOCS, write

from rag import cache as cache_module
from rag.cache import AnswerCache, cache_key, normalize_question
from rag.store import Hit


@pytest.fixture
def counted(pipeline):
    pipeline.store.embed = fake_embed
    write(pipeline, DOCS)
    return pipeline, None


HITS = [Hit(text="Alpha one text", source="a.md", page=1, score=0.81, section="Alpha > One", via="both",
            id="a.md::p1::s2::c0")]


def test_cache_round_trip_and_question_normalization(tmp_path):
    cache = AnswerCache(tmp_path / "c.sqlite3")
    key = cache_key("What is  Alpha?", model="m")
    assert cache.get(key) is None
    cache.put(key, "Alpha is a doc [1].", HITS, 42.0)
    got = cache.get(cache_key("what is alpha?", model="m"))
    assert (got.answer, got.hits, got.seconds) == ("Alpha is a doc [1].", HITS, 42.0)
    assert cache.get(cache_key("What is Alpha?", model="other")) is None
    assert normalize_question("  A\tB ") == "a b"


def test_the_cli_saves_an_answer_and_serves_it_the_second_time(counted, monkeypatch, capsys):
    from rag import cli
    pipeline, _ = counted
    pipeline.update()
    assert pipeline.cache  # an empty cache must still count as "on"
    calls = []

    def stream(question, hits, mode=None, conversation=None):
        calls.append(question)
        yield "Alpha one text about storage [1]."

    monkeypatch.setattr(pipeline, "stream", stream)
    monkeypatch.setattr(cli, "RAGPipeline", lambda settings: pipeline)
    cli.main(["ask", "What does Alpha one cover?"])
    cli.main(["ask", "what does alpha one cover?"])
    out = capsys.readouterr().out
    assert len(calls) == 1 and "Saved answer from" in out and len(pipeline.cache) == 1
    cli.main(["ask", "--no-cache", "What does Alpha one cover?"])
    assert len(calls) == 2


def test_cache_keeps_only_the_newest_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_module, "MAX_ENTRIES", 2)
    cache = AnswerCache(tmp_path / "c.sqlite3")
    for i in range(3):
        cache.put(f"k{i}", f"answer {i}", [], 1.0)
    assert len(cache) == 2 and cache.get("k0") is None


def test_answer_key_changes_with_settings_and_with_any_document_edit(counted):
    pipeline, _ = counted
    pipeline.update()
    key = pipeline.answer_key("What is Alpha?")
    assert pipeline.answer_key("what is  alpha?") == key
    assert pipeline.answer_key("What is Alpha?", mode="concise") != key
    assert pipeline.answer_key("What is Alpha?", model="llama3.2:3b") != key
    write(pipeline, {"notes/c.txt": "Plain text file about logging, metrics and tracing."})
    pipeline.update()
    assert pipeline.answer_key("What is Alpha?") != key
