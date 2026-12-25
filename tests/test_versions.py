"""Two versions of one document: which one is newer, by its own words (rag.versions)."""

import pytest

from rag.prompts import build_prompt
from rag.store import Hit
from rag.versions import (
    Version,
    add_versions,
    bare_title,
    first_date,
    newest,
    read_version,
    version_asked,
    versions_block,
)


@pytest.mark.parametrize("text, date", [
    ("valid from 1 March 2025", (2025, 3, 1)),
    ("on the 3rd of February 2026", (2026, 2, 3)),
    ("Last updated: Sept. 12, 2023", (2023, 9, 12)),
    ("Version 3, March 2025", (2025, 3)),
    ("date: 2024-11-05", (2024, 11, 5)),
    ("Stand 05.11.2024", (2024, 11, 5)),
    ("updated 03/04/2025", (2025,)),  # 3 April or 4 March
    ("Price list 2025", (2025,)),
    ("up to 2000.50 euros", ()),
    ("phone 030-2025-88", ()),
    ("no date here", ()),
])
def test_first_date(text, date):
    assert first_date(text) == date


@pytest.mark.parametrize("opening, line, date", [
    ("This edition is valid from 1 March 2025 and replaces all earlier ones. It holds the rules.",
     "This edition is valid from 1 March 2025 and replaces all earlier ones.", (2025, 3, 1)),
    ("Valid from 1 March 2025. It replaces the travel policy of 2023.", "Valid from 1 March 2025. It replaces the travel policy of 2023.", (2025, 3, 1)),
    ("Founded in 1987, we like rules.\n\nLast updated: 12 June 2023. More text.", "Last updated: 12 June 2023.", (2023, 6, 12)),
    ("Adopted on 8 April 2024. Meetings are on Tuesdays. The rules of 2019 no longer apply.",
     "Adopted on 8 April 2024. The rules of 2019 no longer apply.", (2024, 4, 8)),
    ("March 2025\n\nThe rules are short.", "March 2025", (2025, 3)),
    ("The company was founded in 1987 by two sisters.", "", ()),
    ("Replaces the edition of 2023. Effective 1 May 2025.", "Effective 1 May 2025. Replaces the edition of 2023.", (2025, 5, 1)),
])
def test_what_a_document_says_about_its_date(opening, line, date):
    version = read_version("Rules", opening)
    assert (version.line, version.date) == (line, date)


def test_the_date_can_be_at_the_end_in_the_title_or_in_the_file_name():
    assert read_version("Rules", "Be kind.", "Bring your own cup.\n\nVersion 3, March 2025").date == (2025, 3)
    assert read_version("Price list 2025", "All prices with tax.") == Version("Price list 2025", (2025,), words="2025")
    assert read_version("Rules", "Be kind.", name="travel-policy-2023") == Version("", (2023,), words="2023")


def test_newest():
    def of(**dates):
        return {name: Version("", date) for name, date in dates.items()}
    assert newest(of(a=(2022, 1, 1), b=(2025, 3, 1))) == "b"
    assert newest(of(a=(2025, 3, 1), b=(2025, 2), c=(2024,))) == "a"
    assert newest(of(a=(2025,), b=(2025, 3, 1))) is None  # the first may be from December
    assert newest(of(a=(2025, 3, 1), b=())) is None
    assert newest({"a": Version("", (), (1, 9)), "b": Version("", (), (1, 10))}) == "b"
    assert newest({"a": Version("", (), (2,)), "b": Version("", (), (2, 0))}) is None


@pytest.mark.parametrize("question, asked", [
    ("What did it cost under the rules of 2022?", "a"),
    ("What did it cost in 2023?", "a"),  # b is from 2025
    ("What does it cost in 2026?", "b"),
    ("What did it cost on 2 January 2025?", "a"),
    ("What did it cost on 2 March 2025?", "b"),
    ("What did it cost in 1999?", None),
    ("What did the previous version say about hotels?", "a"),
    ("What does it cost?", None),
    ("How old is the older building?", None),
])
def test_the_version_a_question_names(question, asked):
    versions = {"b": Version("", (2025, 3, 1)), "a": Version("", (2022, 1, 1))}
    assert version_asked(question, versions) == asked


def test_titles():
    assert bare_title("Travel policy 2023 (draft)") == bare_title("Travel Policy, valid from 1 March 2025")
    assert bare_title("Handbook v2") == bare_title("Handbook, version 3.1")
    assert bare_title("Brio 2 coffee machine") != bare_title("Brio 5 coffee machine")
    assert bare_title("Rental agreement Oak Road") != bare_title("Rental agreement Pier Street")


class Store:
    """The parts of the vector store that rag.versions uses, over {file: [(section, text)]}."""
    def __init__(self, files):
        self.files = files

    def outline(self, source):
        return [(f"{source}::{i}", section) for i, (section, _) in enumerate(self.files[source])]

    def _documents(self, ids):
        texts = {f"{s}::{i}": text for s, parts in self.files.items() for i, (_, text) in enumerate(parts)}
        return ids, [texts[i] for i in ids]

    def words(self, source):
        return {w.lower() for _, text in self.files[source] for w in text.split()}


REST = "Breakfast is part of this amount and is paid back when the receipts are handed in to the travel desk on time"


def files(title_a="Handbook", title_b="Handbook", a="Valid from 1 January 2022.", b="Valid from 1 March 2025."):
    return Store({"a.md": [(title_a, f"{title_a}\n\n{a}"), (f"{title_a} > Hotels", f"{title_a} > Hotels\n\nHotels cost up to 110 euros. {REST}")],
                  "b.md": [(title_b, f"{title_b}\n\n{b}"), (f"{title_b} > Hotels", f"{title_b} > Hotels\n\nHotels cost up to 140 euros. {REST}")],
                  "other.md": [("Handbook", "Handbook\n\nValid from 1 May 2026. How to feed fish and clean their tank every week")]})


def hits_of(store):
    return [Hit(parts[-1][1], source, 1, 0.5, parts[-1][0]) for source, parts in store.files.items()]


def test_passages_say_which_version_they_are_from():
    store = files()
    hits = add_versions("How much?", hits_of(store), store)
    assert [(h.edition, h.version) for h in hits] == [("older", "Valid from 1 January 2022."), ("newest", "Valid from 1 March 2025."), ("", "")]
    prompt = build_prompt("How much may a hotel cost?", hits)
    assert 'source="a" section="Handbook > Hotels" version="older"' in prompt
    assert prompt.index('- b: "Valid from 1 March 2025." (newest)') < prompt.index('- a: "Valid from 1 January 2022." (older)')
    assert "according to the newest version (1 March 2025). The older version (1 January 2022) says" in prompt
    assert "version" not in build_prompt("List all rules.", hits, instructions="Go through the items.")


def test_versions_without_dates_are_not_ranked():
    store = files(a="Welcome.", b="Hello.")
    hits = add_versions("How much?", hits_of(store), store)
    assert [h.edition for h in hits] == ["unknown", "unknown", ""]
    assert "do not show which one is current" in versions_block("How much?", hits) and 'version="' not in build_prompt("How much?", hits)


@pytest.mark.parametrize("titles", [("Brio 2 manual", "Brio 5 manual"), ("Rental agreement Oak Road", "Rental agreement Pier Street")])
def test_two_things_with_the_same_text_are_not_versions(titles):
    store = files(*titles)
    hits = hits_of(store)
    assert add_versions("How much?", hits, store) is hits and versions_block("How much?", hits) == ""


def test_the_date_of_a_version_can_be_cited_from_any_of_its_passages(pipeline):
    text = "Handbook > Hotels\n\nHotels cost up to 140 euros a night."
    answer = "Hotels cost up to 140 euros a night, valid from 1 March 2025 [1]."
    plain = Hit(text, "b.md", 1, 0.5, "Handbook > Hotels")
    dated = Hit(text, "b.md", 1, 0.5, "Handbook > Hotels", version="This edition is valid from 1 March 2025.", edition="newest")
    assert [c.status for c in pipeline.check_citations(answer, [plain], meaning=False)] == ["unsupported"]
    assert [c.status for c in pipeline.check_citations(answer, [dated], meaning=False)] == ["supported"]


def test_the_date_counts_when_the_passage_runs_on_into_the_next_section(pipeline):
    (pipeline.settings.docs_dir / "b.md").write_text("# Handbook\n\nHello.\n\n## Hotels\n\nHotels cost up to 140 euros a night.\n\n## Lunch\n\nAt noon.\n", encoding="utf-8")
    pipeline.ingest()
    hit = Hit("Handbook > Hotels\n\nHotels cost up to 140 euros a night.\n\nLunch\nAt noon.", "b.md", 1, 0.5, "Handbook > Hotels", version="Valid from 1 March 2025.")
    answer = "### Hotels\nHotels cost up to 140 euros a night, valid from 1 March 2025 [1]."
    assert [c.status for c in pipeline.check_citations(answer, [hit], meaning=False)] == ["supported"]


@pytest.mark.parametrize("question, ending", [
    ("What was the rent for the flat at Oak in 2025?", "Answer from the one that is about what the question names."),
    ("What was the rent for the flat in 2025?", 'The passages from Pier are that version: "Signed in 2024."'),
    ("What was the oak table in 2025?", 'The passages from Pier are that version: "Signed in 2024."'),  # not a name
    ("Oak wood is mentioned where?", "answer for each."),
    ("What was the rent in August 2024?", 'that version: "Signed in 2024."'),
])
def test_a_name_that_only_one_document_mentions_counts_more_than_the_year(question, ending):
    store = Store({f"{street}.md": [("Rent", f"Rent\n\nSigned in {year}."), ("Rent > Price", f"Rent > Price\n\nThe rent for the flat at {street} is {rent} euros. {REST}")]
                   for street, rent, year in (("Oak", 640, 2021), ("Pier", 815, 2024))})
    assert versions_block(question, add_versions(question, hits_of(store), store)).endswith(ending)


def test_two_pairs_of_versions_are_not_mixed():
    pair, other = files().files, files("Kitchen rules", "Kitchen rules").files
    store = Store({"a.md": pair["a.md"], "b.md": pair["b.md"], "k1.md": other["a.md"], "k2.md": other["b.md"]})
    hits = hits_of(store)
    assert [h.edition for h in add_versions("How much?", hits, store)] == ["older", "newest", "", ""]
    alone = hits_of(files())
    assert add_versions("How much?", alone[::-1], files()) == alone[::-1]  # the best passage is from another document
    assert [h.edition for h in add_versions("How much?", hits[2:] + hits[:2], store)] == ["older", "newest", "", ""]


def test_a_question_about_one_version_is_only_shown_that_version():
    store = files()
    hits = add_versions("How much?", hits_of(store), store)
    prompt = build_prompt("How much could a hotel cost under the rules of 2022?", hits, compact=True)
    assert "110 euros" in prompt and "140 euros" not in prompt
    assert '<passage id="1" source="a"' in prompt and '<passage id="3" source="other"' in prompt  # the numbers stay those of the sources
    assert "repeated from passage" not in prompt
    prompt = build_prompt("How much may a hotel cost?", hits, compact=True)
    assert "110 euros" in prompt and "140 euros" in prompt
