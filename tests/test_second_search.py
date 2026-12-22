"""After "I don't know", one more search in the documents' likely words (rag.second_search), with a fake model."""

import dataclasses

import pytest

import rag.cli as cli
from rag.second_search import SECOND_SEARCH_PASSAGES, is_refusal

REFUSAL = "I don't know based on the provided documents."
FOUND = "The client does not handle redirects [1]."


class FakeLLM:
    """Gives `answers` in turn; a request without a system prompt is the one for keywords."""

    def __init__(self, *answers):
        self.answers, self.prompts, self.keyword_calls = list(answers), [], 0

    def chat(self, model, messages, options, stream=False, keep_alive=None):
        if messages[0]["role"] == "system":
            self.prompts.append(messages[-1]["content"])
            text = self.answers.pop(0)
        else:
            self.keyword_calls += 1
            text = "redirects handling\nstatus"
        yield {"message": {"content": text}, "done": True}


@pytest.fixture
def library(pipeline):
    sections = "\n\n".join(f"## Part {i}\nText number {i} about part {i}." for i in range(20))
    (pipeline.settings.docs_dir / "guide.md").write_text(f"# Guide\n\n{sections}\n", encoding="utf-8")
    pipeline.ingest()
    return pipeline


def test_what_counts_as_a_refusal():
    assert is_refusal(REFUSAL) and is_refusal(f"- {REFUSAL} The passages discuss parts.")
    assert is_refusal("I don\u2019t know based on the provided documents")
    assert not is_refusal(f"Part 3 does [1].\n\n{REFUSAL}") and not is_refusal("") and not is_refusal("I don't know why.")


def test_a_refusal_is_answered_from_passages_not_seen_before(library):
    library._llm = FakeLLM(REFUSAL, FOUND)
    first = {h.id for h in library.retrieve("Will it follow a 301?")}
    result = library.answer("Will it follow a 301?")
    assert "does not handle redirects" in result.text and library._llm.keyword_calls == 1
    assert 0 < len(result.hits) <= SECOND_SEARCH_PASSAGES and first.isdisjoint(h.id for h in result.hits)


def test_a_second_refusal_keeps_the_first_answer_and_its_passages(library):
    library._llm = FakeLLM(REFUSAL + " First.", REFUSAL + " Second.")
    first = [h.id for h in library.retrieve("Is there Wi-Fi?")]
    result = library.answer("Is there Wi-Fi?")
    assert result.text.endswith("First.") and [h.id for h in result.hits] == first


def test_no_second_search_after_an_answer_or_when_turned_off(library):
    library._llm = FakeLLM(FOUND, REFUSAL)
    library.answer("Will it follow a 301?")
    key = library.answer_key("Will it follow a 301?")
    library.settings = dataclasses.replace(library.settings, second_search=False)
    assert library.answer("Will it follow a 301?").text == REFUSAL
    assert library._llm.keyword_calls == 0
    assert library.answer_key("Will it follow a 301?") != key  # a saved refusal isn't served once it's turned on


def test_the_command_line_shows_and_saves_the_second_answer(library, monkeypatch, capsys):
    from rag.cache import AnswerCache
    library.cache = AnswerCache(library.settings.db_dir / "answers.sqlite3")
    library._llm = FakeLLM(REFUSAL, FOUND)
    monkeypatch.setattr(cli, "RAGPipeline", lambda settings: library)
    cli.main(["ask", "Will it follow a 301?"])
    out = capsys.readouterr().out
    assert out.index(REFUSAL) < out.index("Searching again") < out.index("does not handle redirects")
    cli.main(["ask", "Will it follow a 301?"])
    saved = capsys.readouterr().out
    assert "Saved answer" in saved and "does not handle redirects" in saved and REFUSAL not in saved
