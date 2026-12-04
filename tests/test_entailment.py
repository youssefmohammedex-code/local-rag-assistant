"""The meaning check on top of the word check: what it is given, what it can change, and what
happens without its model. The model itself is replaced by fakes (no download in tests)."""

import dataclasses

import pytest

from rag.citations import best_span, check_citations, issues, summary
from rag.config import Settings
from rag.entailment import EntailmentUnavailable

PASSAGES = [
    "Changelog > 0.14.1\n\n- 'max_connections' becomes optional. (Pull #429)\n"
    "- 'certifi' is now included in the install dependancies. (Pull #428)\n- 'h2' is now strictly optional. (Pull #428)",
    "Guide > Installation\n\nInstall with pip install httpcore. Optional extras add HTTP/2 and SOCKS support.",
]


class Fake:
    """Says "contradiction" for sentences containing `word`; records every pair it is shown."""

    def __init__(self, word):
        self.word, self.seen = word, []

    def __call__(self, pairs):
        self.seen += pairs
        return [self.word in sentence for _, sentence in pairs]


def test_best_span_is_the_line_the_sentence_copies():
    assert best_span("'h2' is now strictly required", PASSAGES[:1]) == "- 'h2' is now strictly optional. (Pull #428)"
    # a bullet that wraps onto the next line needs both lines
    wrapped = "- Fix 'ImportError' occurring on Python 3.9 when using the sync client in a\nmultithreaded context."
    assert best_span("Fix 'ImportError' on Python 3.9 in a multithreaded context", [wrapped]).count("\n") == 1


def test_a_supported_sentence_the_passage_contradicts_is_flagged_with_its_line():
    fake = Fake("required")
    checks = check_citations("### 0.14.1\n- 'h2' is now strictly required [1].\n- 'certifi' is now included "
                             "in the install dependancies [1].", PASSAGES, contradicts=fake)
    assert [c.status for c in checks] == ["contradicted", "supported"]
    assert checks[0].evidence == "- 'h2' is now strictly optional. (Pull #428)"
    assert fake.seen[0] == ("- 'h2' is now strictly optional. (Pull #428)", "'h2' is now strictly required")
    assert summary(checks) == "1 of 2 cited sentences match their passage · 1 to check"
    assert issues(checks) == ["“'h2' is now strictly required” cites [1], but the passage seems to say otherwise: "
                              "“- 'h2' is now strictly optional. (Pull #428)”"]


def test_only_sentences_the_word_check_supports_are_given_to_the_model():
    fake = Fake("SOCKS")
    checks = check_citations("Optional extras add HTTP/2 and SOCKS support [1]. It supports GET and POST requests [2].",
                             PASSAGES, contradicts=fake)
    assert [c.status for c in checks] == ["miscited", "unsupported"]
    assert fake.seen == []


def test_the_pipeline_uses_it_for_the_check_shown_never_for_generation(pipeline):
    from test_lists import GUIDE

    (pipeline.settings.docs_dir / "guide.md").write_text(GUIDE, encoding="utf-8")
    pipeline.ingest()
    hits = pipeline.store.search("Which part does Module C own?", 4, "hybrid")
    right = next(i for i, h in enumerate(hits, 1) if "owns component C" in h.text)
    answer = f"Module C owns component C [{right}]."

    class Model:
        def __init__(self):
            self.calls = 0

        def contradiction(self, pairs):
            self.calls += 1
            return [0.95] * len(pairs)

    pipeline.entailment = Model()
    assert [c.status for c in pipeline.check_citations(answer, hits)] == ["contradicted"]
    assert [c.status for c in pipeline.check_citations(answer, hits, meaning=False)] == ["supported"]
    assert pipeline.fix_citations(answer, hits) == (answer, [])
    assert pipeline.entailment.calls == 1


def test_without_its_model_the_word_check_is_used_alone(pipeline, monkeypatch):
    from test_lists import GUIDE

    (pipeline.settings.docs_dir / "guide.md").write_text(GUIDE, encoding="utf-8")
    pipeline.ingest()
    hits = pipeline.store.search("Which part does Module C own?", 4, "hybrid")
    right = next(i for i, h in enumerate(hits, 1) if "owns component C" in h.text)

    class Unavailable:
        def contradiction(self, pairs):
            raise EntailmentUnavailable("no network")

    pipeline.entailment = Unavailable()
    with pytest.warns(UserWarning, match="meaning check is off"):
        assert [c.status for c in pipeline.check_citations(f"Module C owns component C [{right}].", hits)] == \
            ["supported"]
    assert pipeline.entailment is None  # tried once, not on every answer
    monkeypatch.delenv("RAG_ENTAILMENT", raising=False)
    assert Settings().entailment is True
    monkeypatch.setenv("RAG_ENTAILMENT", "0")
    assert dataclasses.replace(Settings()).entailment is False
