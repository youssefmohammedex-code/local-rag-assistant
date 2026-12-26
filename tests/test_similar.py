"""Of two documents of one kind, the question names one: the passages of the other are left out (rag.similar)."""

import pytest

from rag.prompts import build_prompt
from rag.similar import add_missing_sections, others_of_its_kind, own_name
from rag.subject import about_subject, not_used_note

MANUAL = "# {name} coffee machine\n\nThis manual is for the {name}.\n\n## Water tank\n\nThe tank holds {tank} litres.\n\n## Descaling\n\nDescale it every {days} days.\n"
MILK = "\n## Milk\n\nThe milk frother makes foam in 40 seconds.\n"
SERVICE = "# Service for all machines\n\nFor every owner.\n\n## Warranty\n\nA Brio 2 or any other machine has a warranty of 30 months.\n"


def index(pipeline, files):
    for name, text in files.items():
        (pipeline.settings.docs_dir / name).write_text(text, encoding="utf-8")
    pipeline.ingest()
    return pipeline.store


@pytest.fixture
def machines(pipeline):
    return index(pipeline, {"brio-2.md": MANUAL.format(name="Brio 2", tank="1.1", days=60), "brio-5.md": MANUAL.format(name="Brio 5", tank="1.8", days=90) + MILK,
                            "service.md": SERVICE})


def left_out(store, question):
    return others_of_its_kind(question, store.search("anything", 30, "vector"), store)


@pytest.mark.parametrize("question, names", [
    ("How often do I descale the Brio 2?", {"brio-5.md": "Brio 2"}),
    ("how do i clean the brio-5's frother", {"brio-2.md": "brio-5"}),
    # Several, none, or a comparison:
    ("How do the Brio 2 and 5 differ?", {}),
    ("Is the Brio 2 larger than the Brio 5?", {}),
    ("How large is the tank?", {}),
    ("Which Brio has a tank of 2 litres?", {}),
    ("Which other machine makes foam? I have the Brio 2.", {}),
    ("Is there one with a frother, or only the Brio 2?", {}),
    ("What does the Brio 25 cost?", {}),
])
def test_which_documents_are_left_out(machines, question, names):
    assert left_out(machines, question) == names


def test_a_document_that_mentions_the_one_named_is_kept(pipeline):
    store = index(pipeline, {"brio-2.md": MANUAL.format(name="Brio 2", tank="1.1", days=60),
                             "brio-5.md": MANUAL.format(name="Brio 5", tank="1.8", days=90) + "\n## Parts\n\nFilters of the Brio 2 fit.\n"})
    assert left_out(store, "Which filters fit the Brio 2?") == {}


@pytest.mark.parametrize("one, two, names", [
    ("# Kestrel Solo", "# Kestrel Team", (["kestrel", "solo"], ["kestrel", "team"])),
    ("# Solo plan", "# Team plan", (["solo", "plan"], ["team", "plan"])),
    ("# User manual", "# User manual", (["cam", "a"], ["cam", "b"])),  # the file names tell them apart
    ("# Alder swimming pool", "# Alder museum", None),
    ("# Gym rules", "# Gym terms", None),
    ("# The red gym of Alder", "# The blue gym of Birch", None),
])
def test_the_names_of_two_documents(pipeline, one, two, names):
    store = index(pipeline, {"cam-a.md": f"{one}\n\nSome text about it.\n", "cam-b.md": f"{two}\n\nOther words entirely here.\n"})
    assert own_name(store, "cam-a.md", "cam-b.md") == names


def test_two_topics_are_not_two_of_a_kind(pipeline):
    store = index(pipeline, {"a.md": "# Git branching\n\nA branch points at a commit.\n\n## Merging\n\nMerging joins two lines of work.\n",
                             "b.md": "# Git rebasing\n\nRebasing moves commits elsewhere.\n\n## Conflicts\n\nEdit every file listed, then continue.\n"})
    assert left_out(store, "How do I undo git rebasing?") == {}


def test_versions_of_a_document_are_left_to_the_version_rules(pipeline):
    text = "# Travel policy {y}\n\nValid from March {y}.\n\n## Hotels\n\nA hotel may cost {p} euros a night.\n\n## Trains\n\nBook trains early and keep the receipt.\n"
    store = index(pipeline, {"old.md": text.format(y=2022, p=110), "new.md": text.format(y=2025, p=140)})
    assert left_out(store, "What may a hotel cost under the policy 2022?") == {}


def test_the_whole_name_is_given(pipeline):
    text = "# Rental agreement Oak Road {n}\n\nWith the tenant.\n\n## Rent\n\nThe rent is {r} euros.\n\n## Animals\n\nAsk the landlord first.\n"
    store = index(pipeline, {"a.md": text.format(n=7, r=640), "b.md": text.format(n=9, r=780)})
    assert left_out(store, "What is the rent of Oak Road 7?") == {"b.md": "Oak Road 7"}


def test_a_refusal_quotes_the_other_document_by_name(machines):
    question = "How long does the milk frother of the Brio 2 take?"
    hits = sorted(machines.search("anything", 30, "vector"), key=lambda h: not h.section.endswith("Milk"))
    kept = about_subject(question, hits, machines)
    assert {h.source for h in kept} == {"brio-2.md", "service.md"}
    assert not_used_note(question, hits, kept, machines).split("\n")[2:] == [
        "Close, but from documents that never mention “Brio 2”:", "- *brio-5*: “The milk frother makes foam in 40 seconds.”"]


def test_the_prompt_says_which_sections_only_one_document_has(machines):
    hits = add_missing_sections("How do they differ?", machines.search("anything", 30, "vector"), machines)
    assert {(h.source, h.section.split(" > ")[-1]): h.not_in for h in hits if h.not_in} == {("brio-5.md", "Milk"): "brio-2"}
    prompt = build_prompt("How do they differ?", hits)
    assert prompt.count("- Milk: in brio-5, not in brio-2") == 1 and "Warranty: in" not in prompt
    assert "not in brio-2" not in build_prompt("How do they differ?", hits, instructions="Write one part of a list.")


def test_no_note_without_two_documents_of_a_kind(machines):
    hits = [h for h in machines.search("anything", 30, "vector") if h.source != "brio-2.md"]
    assert add_missing_sections("How do they differ?", hits, machines) == hits
    assert "similar things" not in build_prompt("How large is the tank?", hits)


def test_search_adds_the_note_only_when_both_documents_are_found(machines, pipeline):
    assert any(h.not_in for h in pipeline.retrieve("How do the Brio 2 and the Brio 5 differ?", k=30))
    named = pipeline.retrieve("How large is the tank of the Brio 5?", k=30)
    assert {h.source for h in named} == {"brio-5.md", "service.md"} and not any(h.not_in for h in named)


def test_what_only_one_has_is_not_shown_when_asked_what_they_have_in_common(machines):
    found = machines.search("anything", 30, "vector")
    assert any("Milk" in h.text and not h.section.endswith("Milk") for h in found)  # a short passage runs on into it
    hits = add_missing_sections("What do the two machines have in common?", found, machines)
    assert not any("ilk" in h.text for h in hits) and len(hits) == len(found) - 1
    assert "Descale it every 90 days." in " ".join(h.text for h in hits)
