"""The app's own HTML (rag.ui), and app.py itself with a fake model."""

import dataclasses
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from rag import ui
from rag.citations import check_citations
from rag.store import Hit

HUT = Hit("Hut > Sleeping\n\nThere are 40 beds. Bring a sleeping bag. The hut has no single rooms.\nMeals", "hut.md", 1, .8, "Hut > Sleeping")
PDF = Hit("Prices\n\n| Part | Price |\n|---|---|\n| Seal | 4 euros |\n| Valve | 9 euros |", "parts.pdf", 3, .5, "Prices", via="keyword")


def evidence(answer, hits=(HUT, PDF)):
    hits = list(hits)
    return ui.evidence(hits, answer, check_citations(answer, [h.text for h in hits]), "t0")


def marked(page):
    return re.findall("<mark>(.*?)</mark>", page)


def test_the_sentence_that_backs_an_answer_is_marked():
    page = evidence("There are no single rooms in the hut [1].")
    assert marked(page) == ["The hut has no single rooms."]
    assert 'id="t0-1"' in page and "There are 40 beds." in page
    assert "Meals" not in page  # a heading at the end, without its text


def test_a_table_row_is_marked_without_its_markup():
    page = evidence("The valve costs 9 euros [2].")
    assert marked(page) == ["Valve 9 euros"] and "---" not in page and "page 3" in page


def test_passages_not_cited_are_folded_away():
    page = evidence("There are 40 beds [1].")
    assert "1 other passage it read" in page and 'id="t0-2"' not in page and "found by its words" in page
    assert "2 passages it read" in evidence("Nobody knows.")
    assert "<details" not in evidence("There are 40 beds [1] and a valve costs 9 euros [2, 7].")  # 7 doesn't exist


def test_passages_stand_in_the_order_they_are_cited():
    page = evidence("The valve costs 9 euros [2]. There are no single rooms in the hut [1].")
    assert page.index('id="t0-2"') < page.index('id="t0-1"')


def test_a_numbered_heading_stays_whole():
    hit = Hit("Rules\n\nExcuses are handed in within 7 days.\n6. Examinations\nThe exam counts for 40 percent of the grade.", "r.md", 1, .5, "Rules")
    page = evidence("The exam counts for 40 percent of the grade [1].", [hit])
    assert '<span class="line">6. Examinations</span>' in page and marked(page) == ["The exam counts for 40 percent of the grade."]


def test_next_to_an_answer_only_what_proves_it_is_shown_and_a_little_around_it():
    filler = [f"Sentence number {i} tells something else about the harbour." for i in range(20)]
    hit = Hit("Rules\n\n" + " ".join(["The ferry leaves at nine.", *filler, "A bicycle costs 5 euros extra."]), "r.md", 1, .5, "Rules")
    both = ui._passage(hit, ["The ferry leaves at nine", "A bicycle costs 5 euros extra"], 100)
    assert marked(both) == ["The ferry leaves at nine.", "A bicycle costs 5 euros extra."] and both.count("…") == 1 and "Sentence" not in both
    one = ui._passage(hit, ["A bicycle costs 5 euros extra"], 100)
    assert marked(one) == ["A bicycle costs 5 euros extra."] and "Sentence number 19" in one and len(one) < 260
    assert len(ui._passage(hit, [], 100)) > 400  # nothing proves it: enough to judge for yourself


def test_a_sentence_no_passage_backs_marks_nothing():
    assert marked(evidence("Breakfast costs 80 dollars per person [1].")) == []


def test_documents_cannot_add_html_to_the_page():
    bad = "<img src=x onerror=alert(1)>"
    hit = Hit(f"{bad}\n\nThe fee is 5 euros {bad}.", f"{bad}.md", 1, .5, f"{bad} > {bad}")
    pages = [evidence("The fee is 5 euros [1].", [hit]), evidence("No.", [hit]), ui.reading([hit]), ui.shelf({f"{bad}.md": 3}),
             ui.rules_note([(1, bad)]), ui.footnote(bad, [bad], [])]
    assert not any("<img" in page for page in pages)


def test_the_shelf_names_what_does_not_fit():
    page = ui.shelf({f"doc {i:02}.md": i + 1 for i in range(ui.MAX_SPINES + 3)})
    assert page.count('class="spine') == ui.MAX_SPINES and "and 3 more documents" in page


def test_example_questions_come_from_the_documents(pipeline):
    for name in ("Hut", "Canteen"):
        text = f"# {name}\n\n## Overview\nA text.\n\n## Opening times\nFrom 9 to 5.\n\n## Prices for {name}\nThey differ.\n"
        (pipeline.settings.docs_dir / f"{name}.md").write_text(text, encoding="utf-8")
    pipeline.ingest()
    starters = ui.starters(pipeline.store, pipeline.store.sources())
    questions = [s.question for s in starters]
    assert "What does \u201cCanteen\u201d say about Prices for Canteen?" in questions
    assert ("Prices for Canteen", "Canteen") in [(s.topic, s.title) for s in starters]
    assert sum("opening times" in q for q in questions) == 1 and not any("verview" in q for q in questions)


def test_example_questions_come_from_all_over_the_library(pipeline):
    for name in ("Atlas", "Atlas two", "Boat", "Boat two", "Canteen", "Canteen two"):
        (pipeline.settings.docs_dir / f"{name}.md").write_text(f"# {name}\n\n## Rules of {name}\nBe quiet at night.\n", encoding="utf-8")
    pipeline.ingest()
    sources = [s.source for s in ui.starters(pipeline.store, pipeline.store.sources())]
    assert {s.split(".")[0].split(" ")[0] for s in sources} == {"Atlas", "Boat", "Canteen"}


def test_a_quoted_line_is_shown_without_its_marker():
    assert ui._clean("> **Note:** bring a towel.") == "Note: bring a towel." and ui._clean("Keep it > 5 degrees.") == "Keep it > 5 degrees."


def test_the_verdict_counts_what_to_check():
    good = check_citations("There are no single rooms in the hut [1].", [HUT.text])
    bad = check_citations("There are no single rooms in the hut [1]. Breakfast costs 80 dollars per person [1].", [HUT.text])
    assert ui.verdict(good) == "The cited sentence matches its passage"
    assert ui.verdict(good * 2).startswith("Both cited") and ui.verdict(good * 3).startswith("All 3 cited")
    assert ui.verdict(bad) == "Check 1 of 2 cited sentences yourself"
    assert ui.verdict([c for c in bad if c.status != "supported"]) == "Check the cited sentence yourself"


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)

    def chat(self, **request):
        yield {"message": {"content": self.answers.pop(0)}, "done": True}


@pytest.fixture
def app(pipeline, monkeypatch):
    """app.py on a library of one document; call it with the model's answers in turn."""
    (pipeline.settings.docs_dir / "Hut.md").write_text("# Hut\n\n## Sleeping\nThere are 40 beds in the hut.\n\n## Meals\nThere is no lunch.\n", encoding="utf-8")
    pipeline.settings = dataclasses.replace(pipeline.settings, second_search=False)
    monkeypatch.setattr("rag.pipeline.RAGPipeline", lambda settings: pipeline)
    monkeypatch.setattr(pipeline, "warm_up", lambda: [], raising=False)
    monkeypatch.setattr(pipeline, "installed_models", lambda: [pipeline.settings.llm_model], raising=False)

    def start(*answers, ingest=True):
        if ingest:
            pipeline.ingest()
        pipeline._llm = FakeLLM(*answers)
        st.cache_resource.clear()
        st.cache_data.clear()
        page = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=30).run()
        assert not page.exception
        return page
    return start


def text_of(page):
    return " ".join([h.proto.body for h in page.get("html")] + [m.value for m in page.markdown])


def test_the_start_page_shows_the_library_and_asks_an_example(app):
    page = app("There are 40 beds [1].")
    assert "Ask your documents" in text_of(page) and 'class="spine' in text_of(page)
    page.button(key="starter-0").click().run()
    assert not page.exception
    shown = text_of(page)
    assert 'class="question"' in shown and "[1](#t0-1)" in shown and 'id="t0-1"' in shown and "Ask your documents" not in shown


def test_a_second_question_keeps_the_first(app):
    page = app("There are 40 beds [1].", "What about lunch in the hut?", "There is no lunch [1].")
    page.chat_input[0].set_value("How many beds are there?").run()
    page.chat_input[0].set_value("What about lunch in the hut?").run()
    assert not page.exception
    assert "How many beds are there?" in text_of(page) and 'id="t2-1"' in text_of(page)
    next(b for b in page.button if b.label == "New conversation").click().run()
    assert "Ask your documents" in text_of(page)


def test_a_refusal_shows_no_proof(app):
    page = app("The passages do not mention a price [1, 2].")
    page.chat_input[0].set_value("What does a night cost?").run()
    shown = text_of(page)
    assert "do not mention a price." in shown and 'class="proof"' not in shown and "to check" not in shown and "it read</summary>" in shown


def test_an_empty_library_says_what_to_do(app):
    page = app(ingest=False)
    assert "Put your first document on the shelf" in text_of(page) and page.chat_input[0].disabled
