"""Cross-encoder re-ranking, with a fake scorer so the tests need no model download."""

import dataclasses

import pytest

from rag.config import Settings
from rag.rerank import CrossEncoder, RerankUnavailable
from rag.store import VectorStore

DOC = """# Guide

## Setup
Install the package and its dependencies before anything else.

## Codes
### D13 - Storage module
Module D13 stores every uploaded file.

## Animals
The zebra section explains why stripes matter.

## Weather
Rain and wind are covered here, nothing else.
"""


class FakeCrossEncoder:
    """Scores a passage by how often it says `word`, recording what it was asked."""

    def __init__(self, word: str):
        self.word, self.calls = word, []

    def score(self, query, texts):
        self.calls.append(len(texts))
        return [float(t.lower().count(self.word)) for t in texts]


@pytest.fixture
def indexed(pipeline):
    (pipeline.settings.docs_dir / "guide.md").write_text(DOC, encoding="utf-8")
    pipeline.ingest()
    return pipeline


def test_the_reranker_puts_the_passage_it_scores_highest_first(indexed):
    plain = indexed.store.search("Tell me about stripes", 4, "hybrid")
    indexed.store.reranker = FakeCrossEncoder("zebra")
    reranked = indexed.store.search("Tell me about stripes", 4, "hybrid")
    assert "zebra" in reranked[0].text
    assert reranked[0].score == next(h.score for h in plain + reranked if "zebra" in h.text)  # still cosine


def test_it_only_reorders_the_first_pool_results(indexed):
    fake = FakeCrossEncoder("zebra")
    indexed.store.reranker = fake
    indexed.store.settings = dataclasses.replace(indexed.settings, rerank_pool=2)
    assert len(indexed.store.search("Install the package", 1, "hybrid")) == 1
    assert len(indexed.store.search("Install the package", 4, "hybrid")) == 4
    assert fake.calls == [2, 4]  # never fewer than k


def test_one_search_can_skip_it(indexed):
    plain = [h.id for h in indexed.store.search("Tell me about stripes", 4, "hybrid")]
    fake = FakeCrossEncoder("zebra")
    indexed.store.reranker = fake
    assert [h.id for h in indexed.retrieve("Tell me about stripes", 4, "hybrid", rerank=False)] == plain
    assert fake.calls == []


def test_a_heading_with_the_exact_code_asked_about_stays_first(indexed):
    indexed.store.reranker = FakeCrossEncoder("zebra")  # prefers a passage that isn't about D13
    hits = indexed.store.search("What does D13 do?", 4, "hybrid")
    assert hits[0].section.endswith("D13 - Storage module")


def test_a_shorter_top_k_is_a_prefix_of_a_longer_one(indexed):
    indexed.store.reranker = FakeCrossEncoder("module")
    short = [h.id for h in indexed.store.search("Which module stores files?", 2, "hybrid")]
    long = [h.id for h in indexed.store.search("Which module stores files?", 4, "hybrid")]
    assert long[:2] == short


def test_vector_search_is_reranked_too(indexed):
    indexed.store.reranker = FakeCrossEncoder("rain")
    assert "Rain" in indexed.store.search("weather", 3, "vector")[0].text


def test_minilm_by_default_off_when_asked_and_unknown_names_are_refused(pipeline, monkeypatch):
    monkeypatch.delenv("RAG_RERANK", raising=False)
    assert Settings().rerank == "minilm"
    assert pipeline.store.reranker is None  # the test fixture turns it off
    store = VectorStore(dataclasses.replace(pipeline.settings, rerank="off"))
    assert store.reranker is None
    with pytest.raises(ValueError):
        CrossEncoder("not-a-model")


class Unavailable:
    def score(self, query, texts):
        raise RerankUnavailable("no network")


def test_a_model_that_cannot_load_leaves_the_normal_ranking(indexed):
    plain = [h.id for h in indexed.store.search("Tell me about stripes", 4, "hybrid")]
    indexed.store.reranker = Unavailable()
    with pytest.warns(UserWarning, match="Re-ranking is off"):
        assert [h.id for h in indexed.store.search("Tell me about stripes", 4, "hybrid")] == plain
    assert indexed.store.reranker is None  # tried once, not on every question


class PushesDown:
    """Scores every passage that says `word` lowest."""

    def __init__(self, word: str):
        self.word = word

    def score(self, query, texts):
        return [-float(self.word in t) for t in texts]


def test_a_passage_with_a_rare_code_is_not_pushed_down(pipeline):
    rows = [f"| KX-{n} | {n * 3} | {n * 7} |" for n in range(100, 400)]
    table = "\n".join(["# Parts", "", "| Part | Stock | Weight |", "|---|---|---|", *rows])
    (pipeline.settings.docs_dir / "parts.md").write_text(table, encoding="utf-8")
    pipeline.ingest()

    def places(question, *codes):
        hits = pipeline.store.search(question, 8)
        return [next((n for n, h in enumerate(hits) if f"| {code} |" in h.text), 99) for code in codes]

    for question, codes in (("What is the stock of part KX-250?", ["KX-250"]),
                            ("Which has more stock, KX-120 or KX-380?", ["KX-120", "KX-380"])):
        pipeline.store.reranker = None
        before = places(question, *codes)
        pipeline.store.reranker = PushesDown(codes[0])
        assert max(before) < 8 and all(now <= then for now, then in zip(places(question, *codes), before, strict=True))


def test_a_code_in_many_passages_does_not_protect_them(indexed):
    text = "\n\n".join(f"## Part {i}\nThe v2 format, described in chapter {i}. " + f"Word{i} " * 80 for i in range(6))
    (indexed.settings.docs_dir / "many.md").write_text(text, encoding="utf-8")
    indexed.ingest()
    indexed.store.reranker = FakeCrossEncoder("zebra")
    assert "zebra" in indexed.store.search("Does the v2 format mention stripes and zebra?", 4)[0].text
