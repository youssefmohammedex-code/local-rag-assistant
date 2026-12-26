"""Passages of unrelated documents are left out when the question names a document's subject (rag.subject)."""

import pytest

from rag.rerank import RerankUnavailable
from rag.subject import about_subject, not_used_note, subject_words

GYM = ("# Harbour Gym terms\n\nThese terms hold for all members.\n\n## Prices\n\nA monthly contract costs 42 euros.\n\n"
       "## Ending your contract\n\nA contract can be ended with four weeks notice.\n")
NURSERY = ("# Little Oak nursery\n\nInformation for parents.\n\n## Opening times\n\nThe nursery is open from 7:30 to 17:00. It is closed in August.\n\n"
           "## Food\n\nWe charge 75 euros a month for lunch.\n")
DESK = "# Paying the town\n\nHow to pay.\n\n## Complaints\n\nComplaints about any building go to room 12.\n"
REFUSAL = "I don't know based on the provided documents."


@pytest.fixture
def town(pipeline):
    for name, text in {"gym.md": GYM, "nursery.md": NURSERY, "desk.md": DESK}.items():
        (pipeline.settings.docs_dir / name).write_text(text, encoding="utf-8")
    pipeline.ingest()
    return pipeline


def ranked(pipeline, *sections):
    """All hits, the named sections first and in this order."""
    hits = pipeline.store.search("anything", 20, "vector")
    order = {name: i for i, name in enumerate(sections)}
    return sorted(hits, key=lambda h: order.get(h.section.split(" > ")[-1], len(order)))


def sources(hits):
    return {h.source for h in hits}


@pytest.mark.parametrize("question, left", [
    ("At what times is the gym open?", {"gym.md"}),
    ("What do gyms cost?", {"gym.md"}),
    ("What do the gym and the nursery cost?", {"gym.md", "nursery.md"}),
    ("Is the gym cheaper than the nursery?", {"gym.md", "nursery.md"}),
    # The second topic may be in any document:
    ("Can I end my gym contract, and what does lunch cost?", {"gym.md", "nursery.md", "desk.md"}),
    ("Is the gym cheaper than a month of lunch?", {"gym.md", "nursery.md", "desk.md"}),
    # Nothing named, or only a word that says what kind of text it is:
    ("When is it open?", {"gym.md", "nursery.md", "desk.md"}),
    ("What are the terms for members?", {"gym.md", "nursery.md", "desk.md"}),
])
def test_which_documents_are_kept(town, question, left):
    assert sources(about_subject(question, ranked(town, "Prices"), town.store)) == left


def test_the_best_passage_goes_too_when_its_document_is_unrelated(town):
    assert sources(about_subject("When is the gym open?", ranked(town, "Opening times"), town.store)) == {"gym.md"}


def test_a_document_that_mentions_the_subject_is_kept(town):
    (town.settings.docs_dir / "desk.md").write_text(DESK + "\nThe gym has its own desk.\n", encoding="utf-8")
    town.update()
    assert sources(about_subject("When is the gym open?", ranked(town), town.store)) == {"gym.md", "desk.md"}


@pytest.mark.parametrize("first_line, words", [
    ("# User guide", set()),
    ("# Garden rules 2024 (draft)", {"garden"}),
    ("# Brio 2", {"brio"}),
    ('<p align="center"><img src="logo.png"></p>', {"orjson"}),
    ("This is a long first sentence of a text that has no title at all.", {"orjson"}),
])
def test_what_a_document_is_about(pipeline, first_line, words):
    (pipeline.settings.docs_dir / "orjson.md").write_text(f"{first_line}\n\nSome text about it.\n", encoding="utf-8")
    pipeline.ingest()
    assert subject_words(pipeline.store, "orjson.md") == words


def note(pipeline, question, *order):
    hits = ranked(pipeline, *order)
    return not_used_note(question, hits, about_subject(question, hits, pipeline.store), pipeline.store)


def test_a_refusal_quotes_the_closest_sentence_with_its_document(town):
    text = note(town, "At what times is the gym open?", "Opening times", "Complaints", "Prices")
    assert text.split("\n") == ["", "", "Close, but from documents that never mention “gym”:",
                                "- *nursery*: “The nursery is open from 7:30 to 17:00.”", "- *desk*: “Complaints about any building go to room 12.”"]


def test_what_ranks_below_everything_kept_is_not_quoted(town):
    assert note(town, "At what times is the gym open?", "Harbour Gym terms", "Prices", "Ending your contract") == ""


@pytest.mark.filterwarnings("ignore:Re-ranking is off")
def test_the_reranker_picks_the_sentence_when_there_is_one(town):
    class Last:
        def score(self, question, texts):
            return ["August" in t for t in texts]

    class Broken:
        def score(self, question, texts):
            raise RerankUnavailable("offline")

    town.store.reranker = Last()
    assert "It is closed in August." in note(town, "At what times is the gym open?", "Opening times", "Prices")
    town.store.reranker = Broken()
    assert "7:30" in note(town, "At what times is the gym open?", "Opening times", "Prices")


@pytest.mark.parametrize("answer, quoted", [(REFUSAL, True), ("It is open all day [1].", False)])
def test_only_a_refusal_gets_the_note(town, monkeypatch, answer, quoted):
    question = "At what times is the gym open?"
    found = ranked(town, "Opening times", "Prices")
    monkeypatch.setattr(town.store, "search", lambda *a, **k: found)
    monkeypatch.setattr(town, "_stream_call", lambda request: iter([answer]))
    hits = town.retrieve(question)
    assert sources(hits) == {"gym.md"}
    text = "".join(town.stream(question, hits))
    assert text.startswith(answer) and ("7:30" in text) == quoted


def test_the_second_search_stays_on_the_subject(town, monkeypatch):
    question = "At what times is the gym open?"
    found = ranked(town, "Opening times", "Prices")
    monkeypatch.setattr(town.store, "search", lambda *a, **k: found)
    monkeypatch.setattr(town, "_stream_call", lambda request: iter(["hours"]))
    first = [h for h in town.retrieve(question) if h.section.endswith("Prices")]
    more = town.search_again(question, first, REFUSAL)
    assert more and sources(more) == {"gym.md"}
