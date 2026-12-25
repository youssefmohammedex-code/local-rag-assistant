"""A list question about a document with several versions is answered from one of them (rag.versions.version_to_list)."""

import pytest

from rag.lists import NOT_COVERED_HEADING
from rag.versions import OTHER_VERSIONS_HEADING, Version, other_versions_note, version_to_list

SAME = "The rest of this part has not changed for years, and everybody in the office at the harbour knows it by heart, from the first to the last word. "
PARTS = {"Hotels": "A hotel costs up to {} euros.", "Laptops": "Laptops are replaced after {} years.", "Lunch": "Lunch is at noon.{}"}
LIST = "List all rules of the handbook."


def handbook(dated, values, extra="", title="Handbook"):
    parts = "".join(f"## {name}\n\n{text.format(value)} {SAME * 3}\n\n" for (name, text), value in zip(PARTS.items(), values, strict=True))
    return f"# {title}\n\n{dated} {SAME * 3}\n\n{parts}{extra}"


OLD = handbook("Valid from 1 January 2022.", ("110", "three", ""), f"## Smoking\n\nOnly on the balcony. {SAME * 3}\n")
NEW = handbook("Valid from 1 March 2025.", ("140", "three", ""), f"## Parking\n\nParking is free. {SAME * 3}\n")


def index(pipeline, **texts):
    for name, text in texts.items():
        (pipeline.settings.docs_dir / f"{name}.md").write_text(text, encoding="utf-8")
    pipeline.ingest()
    pipeline.list_scorer = lambda question, lists: [float(len(text)) for text in lists]  # the whole document
    return pipeline


class Writes:
    """A model that writes one line for each section it is shown, and cites it."""
    def __init__(self):
        self.prompts = []

    def chat(self, messages, **_):
        import re
        self.prompts.append(messages[-1]["content"])
        shown = re.findall(r'<passage id="(\d+)" source="[^"]*" section="[^"]* > ([^">]+)"', self.prompts[-1])
        yield {"message": {"content": "\n\n".join(f"### {name}\n- The rules on {name.lower()} [{i}]." for i, name in shown)}, "done": True}


@pytest.mark.parametrize("question, source, edition", [
    (LIST, "new.md", "newest"),
    ("List all rules of the handbook of 2022.", "old.md", "older"),
    ("List all rules of the handbook of 2025.", "new.md", "newest"),
])
def test_only_one_version_is_listed(pipeline, question, source, edition):
    hits = index(pipeline, old=OLD, new=NEW).retrieve(question)
    assert {h.source for h in hits} == {source} and {h.edition for h in hits} == {edition}
    assert {plan[0] for plan in pipeline._list_plans[question]} == {source}


@pytest.mark.parametrize("question", ["List all differences between the handbooks.", "List every rule in both handbooks.", "List all rules that changed."])
def test_a_question_about_the_versions_themselves_sees_all_of_them(pipeline, question):
    assert {h.source for h in index(pipeline, old=OLD, new=NEW).retrieve(question)} == {"old.md", "new.md"}
    assert question not in pipeline._listed_versions


def test_the_answer_ends_with_what_the_other_version_says_differently(pipeline):
    index(pipeline, old=OLD, new=NEW)._llm = Writes()
    answer = pipeline.generate(LIST, pipeline.retrieve(LIST))
    assert answer.count(OTHER_VERSIONS_HEADING) == 1
    assert answer.endswith("This list follows new (1 March 2025), the newest version.\n"
                           "- old (1 January 2022) says something else about: Hotels. It does not have: Parking. It also has: Smoking.")
    assert "110" not in pipeline._llm.prompts[-1]


def test_the_list_of_a_version_is_answered_without_other_documents(pipeline):
    index(pipeline, old=OLD, new=NEW, fish=f"# Fish\n\nHow to feed fish in a tank. {SAME}")._llm = Writes()
    hits = pipeline.retrieve(LIST)
    pipeline._list_plans[LIST] = [plan for plan in pipeline._list_plans[LIST] if plan[1] == "Handbook"]
    pipeline.generate(LIST, hits)
    assert "fish.md" in {h.source for h in hits} and 'source="fish"' not in pipeline._llm.prompts[0]


def test_versions_without_a_date(pipeline):
    index(pipeline, a=OLD.replace("Valid from 1 January 2022.", ""), b=NEW.replace("Valid from 1 March 2025.", ""))._llm = Writes()
    answer = pipeline.generate(LIST, pipeline.retrieve(LIST))
    assert "The documents do not show which version is current." in answer and "says something else about: Hotels" in answer


def test_only_the_parts_that_the_answer_uses_are_compared(pipeline):
    index(pipeline, old=OLD, new=NEW)
    listed = version_to_list(LIST, pipeline.retrieve(LIST)[:1] + pipeline.store.search("Hotels", 20), pipeline.store)
    note = other_versions_note(listed, ["Handbook > Lunch"], pipeline.store)
    assert "Hotels" not in note and "It also has" not in note and "also has: Smoking" in note
    assert listed.versions["new.md"] == Version("Valid from 1 March 2025.", (2025, 3, 1), (), "1 March 2025")


def test_a_part_the_answer_names_is_compared_even_when_it_cites_another_passage(pipeline):
    index(pipeline, old=OLD, new=NEW)
    hits = pipeline.retrieve(LIST)
    pipeline._answered_lists[LIST] = pipeline._list_plans[LIST][0]
    title = next(i for i, h in enumerate(hits, 1) if h.section == "Handbook")
    assert pipeline._sections_used(LIST, hits, f"### Hotels\n- Up to 140 euros [{title}].") == ["Handbook > Hotels", "Handbook"]


def test_the_titles_may_hold_the_year(pipeline):
    index(pipeline, old=OLD.replace("# Handbook", "# Handbook 2022"), new=NEW.replace("# Handbook", "# Handbook 2025"))._llm = Writes()
    assert "says something else about: Hotels. It does not have: Parking" in pipeline.generate(LIST, pipeline.retrieve(LIST))


def test_one_document_or_two_different_ones_get_no_note(pipeline):
    index(pipeline, new=NEW, manual=NEW.replace("# Handbook", "# Boat manual"))._llm = Writes()
    assert OTHER_VERSIONS_HEADING not in pipeline.generate(LIST, pipeline.retrieve(LIST))
    assert not pipeline._listed_versions


def test_an_ordinary_question_after_a_list_question_gets_no_note(pipeline):
    index(pipeline, old=OLD, new=NEW)._llm = Writes()
    pipeline.retrieve(LIST)
    assert OTHER_VERSIONS_HEADING not in pipeline.generate("How much is a hotel?", pipeline.retrieve("How much is a hotel?"))


def test_added_sections_stay_before_both_closing_notes():
    from rag.citations import same_heading
    from rag.filler import insert_sections
    closing = (NOT_COVERED_HEADING, OTHER_VERSIONS_HEADING)
    answer = f"### A\n- a [1].\n\n### {OTHER_VERSIONS_HEADING}\nThis list follows b."
    fixed = insert_sections(answer, [("B", "- b [2].")], ["A", "B"], same_heading, before=closing)
    assert fixed.index("### B") < fixed.index("### Other")
