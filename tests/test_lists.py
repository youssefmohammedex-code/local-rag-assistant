"""List questions ("describe every module") get one extra passage per sub-section."""

import dataclasses
import json
from pathlib import Path

import pytest

from rag.bm25 import tokenize
from rag.lists import candidate_lists, describe_list, is_list_question
from rag.store import Hit, children_in_outline


@pytest.mark.parametrize("question,expected", [
    ("Describe every module and its owner.", True),
    ("List the decisions.", True),
    ("What are all the end-to-end flows?", True),
    ("Summarize each section.", True),
    ("Who owns the Backend API module?", False),
    ("What did decision D13 decide?", False),
    ("Is the overall plan realistic?", False),  # "overall" is not "all"
    ("Why do the bars overlap each other?", False),
    ("How do I keep short loops from showing a bar at all?", False),
    ("Why does it ask for a password every time?", False),
    ("Do all modules depend on each other?", False),
    ("Does it work on all platforms?", False),
    ("It fails on Windows. Is every platform supported?", False),
    ("Can you describe every module?", True),
    ("Can I see all the options?", True),
    ("Is there a list of all the flags?", True),
    ("Is it documented? List every flag.", True),
    ("What GPA do I need for the Dean's Honor List?", False),
    ("Where can I find the list of changes between releases?", False),
    ("Can I pass a list to dumps?", False),
    ("How do I add a line break at the end of each record?", False),
    ("How does it sort a list?", False),
    ("How do I see all the options for each type?", True),
    ("Please list the modules.", True),
    ("Can you list the decisions?", True),
    ("Give me a list of the modules.", True),
    ("Which releases does the changelog list?", True),
    ("How does each module work?", True),
    ("In st.grid, how do I make all cards equally high?", False),
    ("How to run it on all cores?", False),
    ("Which flag silences all output?", False),
    ("Which option does each command accept?", True),
    ("What happens if every request fails?", False),
    ("Tell me if each feature is stable.", True),
    ("Why do all my requests time out?", False),
    ("Where can I find all the options?", True),
    ("How do I rename all files? List every way.", True),  # only that sentence
    ("How much can I spend on courses each year?", False),
    ("How often is the filter changed every month?", False),
    ("How many books were sold in each year?", True),
    ("How much do all plans cost each month?", True),
    ("How many changes are in each release?", True),
    ("What do all pupils pay for the coach together?", False),  # one amount
    ("What do we pay for all the rooms for one night?", False),
    ("How much do all the deposits come to?", False),
    ("What did the library books cost in total for each year?", True),
    ("What do all the plans cost?", True),
    ("What does all the food cost?", False),
    ("By what date does every household get a visit?", False),  # one date
    ("Until when do all residents have to answer?", False),
    ("On which date was each release published?", True),
    ("When was every release published?", True),
])
def test_list_question_detection(question, expected):
    assert is_list_question(question) is expected


# Ordinary questions the rule still reads as list questions; shorten this list when it learns to tell them apart.
STILL_TAKEN_FOR_LISTS = {
    "When do all the lights in the library go off?",
    "I want all my bars in the same place.",
    "What is the default timeout for all operations?",
    "Who approves the budget for all departments?",
    "How can one hook run before all the others?",
    "Who signs every contract?",
}


def test_fresh_wordings_are_told_apart():
    path = Path(__file__).parent.parent / "eval" / "q_list_wordings.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["question"] for r in rows if r["list"] and not is_list_question(r["question"])] == []
    assert {r["question"] for r in rows if not r["list"] and is_list_question(r["question"])} == STILL_TAKEN_FOR_LISTS


OUTLINE = [  # (chunk id, section) in document order
    ("g::s1::c0", "Guide"),
    ("g::s2::c0", "Guide > Modules"),
    ("g::s3::c0", "Guide > Modules > Module A"), ("g::s3::c1", "Guide > Modules > Module A"),
    ("g::s4::c0", "Guide > Modules > Module B > Details"),
    ("g::s5::c0", "Guide > Testing"),
]


def test_children_in_outline_are_direct_and_ordered():
    assert children_in_outline(OUTLINE, "Guide > Modules") == [("Module A", "g::s3::c0"),
                                                              ("Module B", "g::s4::c0")]
    assert [n for n, _ in children_in_outline(OUTLINE, "Guide")] == ["Modules", "Testing"]


def test_top_level_of_a_document_without_a_title():
    outline = [("r::s1::c0", "Installation"), ("r::s2::c0", "Usage > Basics"), ("r::s3::c0", "License")]
    assert [n for n, _ in children_in_outline(outline, "")] == ["Installation", "Usage", "License"]


def test_candidate_lists_include_own_section_ancestors_and_top_level():
    hits = [Hit("t", "g.md", 1, 0.5, section="Guide > Modules > Module A")]
    keys = set(candidate_lists(hits, {"g.md": OUTLINE}))
    # "Guide > Modules" (2 kids) and "Guide" (2 kids) qualify; "Module A" has none; top level has 1 ("Guide").
    assert keys == {("g.md", "Guide > Modules"), ("g.md", "Guide")}


def test_summary_uses_full_path_so_the_document_name_does_not_decide():
    kids = [("dataclass", "x"), ("datetime", "y")]
    assert describe_list("orjson.md", "orjson > Types", kids) == "orjson > Types: dataclass; datetime"
    assert describe_list("notes/README 0123456789abcdef0123456789abcdef.md", "", kids).startswith("README: ")


def overlap_scorer(question, texts):
    """Stand-in for embedding similarity in tests: how often the question's words occur."""
    q = set(tokenize(question))
    return [sum(t in q for t in tokenize(text)) for text in texts]


GUIDE = "# Guide\n\n## Intro\nOverview text.\n\n## Modules\n" + "".join(
    f"\n### Module {c} — Part {c}\nModule {c} owns component {c}. " + "Detail. " * 40 + "\n" for c in "ABCDEFGH")


def _setup(pipeline, **settings):
    pipeline.settings = dataclasses.replace(pipeline.settings, **settings)
    pipeline.list_scorer = overlap_scorer
    (pipeline.settings.docs_dir / "guide.md").write_text(GUIDE, encoding="utf-8")
    pipeline.ingest()


def test_list_question_gets_every_sub_section_in_document_order(pipeline):
    _setup(pipeline)
    hits = pipeline.retrieve("Describe every module", k=4)
    sections = {h.section for h in hits}
    assert {f"Guide > Modules > Module {c} — Part {c}" for c in "ABCDEFGH"} <= sections
    modules = [h.section for h in hits if h.via == "section" and h.section.startswith("Guide > Modules > ")]
    assert modules == sorted(modules)  # within a list: document order (A..H)


def test_expansion_is_additive_never_drops_normal_results(pipeline):
    _setup(pipeline)
    normal = pipeline.store.search("Describe every module", 4, "hybrid")
    expanded = pipeline.retrieve("Describe every module", k=4)
    assert [h.id for h in expanded[:4]] == [h.id for h in normal]


def test_expansion_respects_the_character_budget(pipeline):
    _setup(pipeline, list_char_budget=2000)
    hits = pipeline.retrieve("Describe every module", k=2)
    assert sum(len(h.text) for h in hits) <= 2000
    items = [h for h in hits if h.via == "section"]
    assert items and all(h.text.endswith(" …") for h in items)  # trimmed to fit


def test_precise_questions_are_unchanged(pipeline):
    _setup(pipeline)
    assert all(h.via != "section" for h in pipeline.retrieve("Who owns component C?", k=4))


def test_ancestor_and_nesting():
    from rag.lists import _is_ancestor, _nested
    root, cards, card_a, other = ("g", "", []), ("g", "G > Cards", []), ("g", "G > Cards > A", []), ("h", "H", [])
    assert _is_ancestor(root, cards) and _is_ancestor(cards, card_a) and not _is_ancestor(card_a, cards)
    assert not _nested(cards, other) and _nested(card_a, root)


TWO_LISTS = ("# Doc\n\n## Modules\n" + "".join(f"\n### Module {c}\nModule {c} text. " + "Detail. " * 30 + "\n"
                                               for c in "ABC")
             + "\n## Releases\n" + "".join(f"\n### Release {n}\nRelease {n} notes. " + "Note. " * 30 + "\n"
                                           for n in "123"))


def test_top2_expands_both_best_lists_without_duplicates(pipeline):
    pipeline.settings = dataclasses.replace(pipeline.settings, list_char_budget=50_000)
    pipeline.list_scorer = overlap_scorer
    (pipeline.settings.docs_dir / "doc.md").write_text(TWO_LISTS, encoding="utf-8")
    pipeline.ingest()
    hits = pipeline.retrieve("List every module and every release", k=2)
    sections = {h.section for h in hits}
    assert {f"Doc > Modules > Module {c}" for c in "ABC"} <= sections
    assert {f"Doc > Releases > Release {n}" for n in "123"} <= sections
    assert len({h.id for h in hits}) == len(hits)


PANDAS = ("# Pandas\n\n## Install\nInstall pandas with pip: pip install pandas.\n\n"
          "## Releases\nThe list of changes to pandas between each pandas release is on GitHub.\n")


def test_lists_come_only_from_documents_the_search_found(pipeline, monkeypatch):
    # "Where can I find the list of changes between pandas releases?" expanded httpcore's changelog:
    # the normal results were all pandas, but "list" made it a list question.
    from rag import lists as pl
    _setup(pipeline, list_char_budget=50_000)
    (pipeline.settings.docs_dir / "pandas.md").write_text(PANDAS, encoding="utf-8")
    pipeline.ingest()
    question = "List the changes between pandas releases."  # the question above no longer counts as one
    assert {h.source for h in pipeline.store.search(question, 2, "hybrid")} == {"pandas.md"}
    assert {h.source for h in pipeline.retrieve(question, k=2)} == {"pandas.md"}
    monkeypatch.setattr(pl, "LISTS_FROM_FOUND_DOCUMENTS", False)  # before: the guide's modules came along
    monkeypatch.setattr(pl, "LISTS_NAMED_ELSEWHERE_DROPPED", False)  # (this one catches it too: no "pandas")
    assert "guide.md" in {h.source for h in pipeline.retrieve(question, k=2)}


FSSPEC = ("# fsspec\n\nfsspec gives one filesystem interface for local, cloud and remote storage. "
          "Each fsspec release is published on PyPI.\n")
CHANGELOG = "# HTTP Core\n\n## Changelog\n" + "".join(
    f"\n### {v}\nRelease {v} fixes the connection pool. " + "Note. " * 20 + "\n" for v in ("1.0.0", "0.9.0", "0.8.0"))


def _two_documents(pipeline, files):
    pipeline.settings = dataclasses.replace(pipeline.settings, list_char_budget=50_000)
    pipeline.list_scorer = overlap_scorer
    for name, text in files.items():
        (pipeline.settings.docs_dir / name).write_text(text, encoding="utf-8")
    pipeline.ingest()


def test_a_list_from_a_document_that_never_names_what_was_asked_about_is_dropped(pipeline, monkeypatch):
    # "List every fsspec release": the search also found httpcore's changelog, and the answer listed
    # httpcore's releases as fsspec's. The httpcore guide never says "fsspec".
    from rag import lists as pl
    _two_documents(pipeline, {"fsspec.md": FSSPEC, "httpcore.md": CHANGELOG})
    search = pipeline.store.search  # the test vectors are random: rank fsspec first, as the real search did
    monkeypatch.setattr(pipeline.store, "search", lambda *a, **kw: sorted(search(*a, **kw),
                                                                          key=lambda h: h.source != "fsspec.md"))
    question = "List every fsspec release."
    normal = pipeline.store.search(question, 2, "hybrid")
    assert normal[0].source == "fsspec.md" and "httpcore.md" in {h.source for h in normal}
    assert pipeline.named_elsewhere(question, "httpcore.md", {"fsspec.md", "httpcore.md"}) == {"fsspec"}
    assert all(h.via != "section" for h in pipeline.retrieve(question, k=2))
    monkeypatch.setattr(pl, "LISTS_NAMED_ELSEWHERE_DROPPED", False)  # before: the changelog was expanded
    assert any(h.via == "section" for h in pipeline.retrieve(question, k=2))


HANDBOOK_MD = "# Handbook\n\n## Exams\n" + "".join(
    f"\n### Exam {n}\nExam {n}: students bring their ID card to every exam. " + "Note. " * 20 + "\n" for n in "123")
LAB_RULES = "# Lab Rules\n\n## Wear goggles\nGoggles at all times.\n\n## No food\nNo food in the lab.\n"


def test_the_top_results_document_keeps_its_list_even_if_a_word_names_another(pipeline):
    # "rules" names lab-rules.md and the handbook never says "rule", but the search ranks the
    # handbook first: when the names and the search disagree, the search decides.
    _two_documents(pipeline, {"handbook.md": HANDBOOK_MD, "lab-rules.md": LAB_RULES})
    question = "What are all the rules for exams?"
    normal = pipeline.store.search(question, 4, "hybrid")
    assert normal[0].source == "handbook.md" and "lab-rules.md" in {h.source for h in normal}
    assert pipeline.named_elsewhere(question, "handbook.md", {"handbook.md", "lab-rules.md"}) == {"rule"}
    sections = {h.section for h in pipeline.retrieve(question, k=4)}
    assert {f"Handbook > Exams > Exam {n}" for n in "123"} <= sections


def test_expansion_can_be_switched_off(pipeline):
    _setup(pipeline, expand_lists=False)
    assert len(pipeline.retrieve("Describe every module", k=4)) == 4
