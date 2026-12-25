"""What changed between two versions of a document, compared by code (rag.changes)."""

import pytest

from rag.changes import asks_what_changed, find_changes, topic, versions_compared
from rag.prompts import MODES
from rag.versions import Version


@pytest.mark.parametrize("question", [
    "List all differences between the employee handbooks of 2022 and 2025.", "What changed?", "What has changed since 2020?", "What's changed in the terms?",
    "Did the rules for sick leave change?", "Has the notice period changed?", "How did the library rules change between 2016 and 2020?",
    "Which rules were changed in 2024?", "What is new in the garden rules?", "What's new since May 2024?", "Give me all changes since 2020.",
    "Is burning waste still allowed, or has that changed?", "How is the new version different from the old one?", "Compare the two versions of the kitchen rules.",
    "Has the ferry become more expensive for dogs since 2020?", "Did the rent go up?", "Have the opening times been extended?", "What did they change in the new handbook?", "Have the opening times been changed?",
])
def test_questions_about_what_changed(question):
    assert asks_what_changed(question)


@pytest.mark.parametrize("question", [
    "What is the difference between a monthly and a yearly contract?", "What happens if my address has changed?", "How do I change my contract?",
    "What must be changed every 90 days?", "Which filter has to be changed first?", "Does the price change for students?", "Can I change the date of my trip?",
    "Compare the prices for students and pensioners.", "What should I change to save water?", "Who changed the rules?", "What is the new price?",
    "How much is a changing room?", "What happens if prices have increased?", "How high may the temperature rise?", "Did you drop the fee?", "Do I have to tell you when my address changes?", "How do the two contracts differ?", "Which changes need an agreement?",
])
def test_other_questions(question):
    assert not asks_what_changed(question)


A, B, C = Version("", (2016, 5), (), "May 2016"), Version("", (2020, 9), (), "September 2020"), Version("", (2026, 1), (), "January 2026")


@pytest.mark.parametrize("question, pair", [
    ("What changed?", ("b", "c")), ("What changed since 2020?", ("b", "c")), ("What changed since 2016?", ("a", "c")), ("What changed between 2016 and 2020?", ("a", "b")),
    ("What changed from January 2026 to May 2016?", ("a", "c")), ("What is new in the rules of 2026?", ("b", "c")), ("What changed since 2010?", ("b", "c")),
])
def test_the_versions_compared(question, pair):
    assert versions_compared(question, {"c": C, "a": A, "b": B}) == pair


def test_versions_without_dates_keep_the_order_they_were_found_in():
    assert versions_compared("What changed?", {"x": Version(""), "y": Version("")}) == ("x", "y")


def test_find_changes():
    old = {"": ("T", ["Welcome."]), "Pay": ("T > Pay", ["Pay by card.", "It costs 5 euros.", "Keep the bill."]), "Pets": ("T > Pets", ["Dogs are fine.", "Cats too."]),
           "Bags": ("T > Bags", ["Two bags."]), "Order": ("T > Order", ["First.", "Second.", "Third."])}
    new = {"": ("T", ["Welcome."]), "Pay": ("T > Pay", ["Pay by card.", "It costs 8 euros.", "Keep the bill.", "No cash."]), "Animals": ("T > Animals", ["Dogs are fine.", "No cats."]),
           "Wifi": ("T > Wifi", ["Free wifi."]), "Order": ("T > Order", ["Third.", "First.", "Second."])}
    assert [(c.part, c.old, c.new) for c in find_changes(old, new)] == [
        ("Pay", ("It costs 5 euros.",), ("It costs 8 euros.",)), ("Pay", (), ("No cash.",)), ("Animals (before: Pets)", ("Cats too.",), ("No cats.",)),
        ("Wifi", (), ("Free wifi.",)), ("Bags", ("Two bags.",), ())]


def test_topic():
    assert topic("Did the rules for sick leave change in the handbook since May 2020?", ["Employee handbook"]) == {"sick", "leave"}
    assert topic("List all differences between the two versions of the garden rules.", ["Garden rules 2019", "Garden rules 2024"]) == set()


REST = "Everybody who works here knows this part by heart, because it has been the same for years and years. It holds for guests and for members of the team as well. "


def handbook(dated, hotel, train, extra="", title="# Handbook\n\n", h="## "):
    def head(name):
        return f"{h}{name}\n\n" if h else ""
    return (f"{title}{dated} {REST}\n\n{head('Hotels')}A hotel costs up to {hotel} euros. {REST}\n\n{head('Trains')}The train leaves at 9:30. {train} {REST}\n\n"
            f"{head('Lunch')}Lunch is at noon in the hall. {REST}\n\n{extra}")


def ask(pipeline, question, **texts):
    for name, text in texts.items():
        (pipeline.settings.docs_dir / f"{name}.md").write_text(text, encoding="utf-8")
    pipeline.ingest()

    class NoModel:
        def chat(self, **_):
            raise AssertionError("no model needed")
    pipeline._llm = NoModel()
    hits = pipeline.retrieve(question)
    return pipeline.generate(question, hits), hits


OLD, NEW = "Valid from 1 January 2022.", "Valid from 1 March 2025."


def test_an_answer_without_the_model(pipeline):
    answer, hits = ask(pipeline, "What has changed in the handbook?", old=handbook(OLD, 110, "Second class only."), new=handbook(NEW, 140, "First class is fine."))
    assert answer == """Compared sentence by sentence: old (1 January 2022) and new (1 March 2025).

### Hotels
- **1 January 2022**: “A hotel costs up to 110 euros.” [1]
- **1 March 2025**: “A hotel costs up to 140 euros.” [2]

### Trains
- **1 January 2022**: “Second class only.” [3]
- **1 March 2025**: “First class is fine.” [4]"""
    assert [(h.source, h.edition) for h in hits] == [("old.md", "older"), ("new.md", "newest")] * 2
    assert all(c.status == "supported" for c in pipeline.check_citations(answer, hits, meaning=False))


@pytest.mark.parametrize("mode", list(MODES))
def test_only_the_part_that_is_asked_about(pipeline, mode):
    answer, _ = ask(pipeline, "Did the price of a hotel change?", old=handbook(OLD, 110, "Second class."), new=handbook(NEW, 140, "First class."))
    assert "110" in answer and "class" not in answer and answer.endswith("Other parts that differ: Trains.")


def test_a_part_that_did_not_change(pipeline):
    answer, hits = ask(pipeline, "Has the time of lunch in the hall changed?", old=handbook(OLD, 110, "Second class."), new=handbook(NEW, 140, "First class."))
    assert "This is the same in both: “Lunch is at noon in the hall.” [1]" in answer and "110" not in answer
    assert hits[0].source == "new.md"


def test_a_word_that_is_not_in_the_documents(pipeline):
    answer, _ = ask(pipeline, "Has anything changed for elephants?", old=handbook(OLD, 110, "x"), new=handbook(NEW, 140, "x"))
    assert "Nothing in them mentions: elephants. These are all the differences:" in answer and "110" in answer


def test_the_same_text_twice(pipeline):
    answer, hits = ask(pipeline, "What changed in the handbook?", old=handbook(OLD, 110, "x"), new=handbook(NEW, 110, "x"))
    assert answer == "old (1 January 2022) and new (1 March 2025) say the same, sentence by sentence." and len(hits) == 2


def test_documents_without_headings_and_with_a_table(pipeline):
    def table(price):
        return f"| Room | Price |\n| --- | --- |\n| Garden | {price} |\n| Roof | 90 |\n"
    answer, _ = ask(pipeline, "What changed in the handbook?", old=handbook(OLD, 110, "x", table(70), title="", h=""), new=handbook(NEW, 110, "x", table(75), title="", h=""))
    assert "Garden | 70" in answer and "Garden | 75" in answer and "Roof" not in answer


def test_one_document_is_left_to_the_model(pipeline):
    for name, text in (("new", handbook(NEW, 140, "x")), ("fish", "# Fish\n\nFeed them daily.")):
        (pipeline.settings.docs_dir / f"{name}.md").write_text(text, encoding="utf-8")
    pipeline.ingest()
    pipeline.retrieve("What changed in the handbook?")
    assert not pipeline._comparisons
