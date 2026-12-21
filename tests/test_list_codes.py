"""List questions that name a code ("every 2.14 release") ask for a subset of a long list."""

import dataclasses

import pytest
from test_lists import overlap_scorer

from rag.lists import (
    candidate_lists,
    filter_by_codes,
    named_item_lists,
    names_code,
    nested_pick,
    ordinal_item_lists,
    ordinal_pick,
    version_key,
)
from rag.store import Hit


@pytest.mark.parametrize("name,code,expected", [
    ("v2.14.4 (2026-11-19)", "2.14", True),
    ("v2.14.0b1 (2026-08-06)", "2.14", True),
    ("2.14", "2.14", True),
    ("v12.14.0", "2.14", False),   # different version
    ("v2.140", "2.14", False),     # longer number
    ("v2.14.0b1", "v2.14.0", False),  # a pre-release is not the release
    ("v2.14.0 (2026-10-08)", "v2.14.0", True),
    ("Release notes", "2.14", False),
])
def test_names_code_matches_whole_codes_and_prefixes_only(name, code, expected):
    assert names_code(name, code) is expected


KIDS = [("v2.14.1", "a"), ("v2.14.0", "b"), ("v2.13.1", "c"), ("v2.13.0", "d")]


def test_filter_keeps_only_named_items_when_two_or_more_match():
    assert filter_by_codes(KIDS, {"2.14"}) == KIDS[:2]


def test_filter_leaves_the_list_alone_for_a_single_match_or_no_codes():
    assert filter_by_codes(KIDS, {"v2.14.0"}) == KIDS  # one release: the question is about it, not a subset
    assert filter_by_codes(KIDS, set()) == KIDS


def test_candidate_lists_narrow_a_changelog():
    outline = [(f"c::s{i}::c0", f"Changelog > {name}") for i, (name, _) in enumerate(KIDS)]
    hits = [Hit("t", "c.md", 1, 0.5, section="Changelog > v2.14.0")]
    nodes = candidate_lists(hits, {"c.md": outline}, {"2.14"})
    assert [name for name, _ in nodes[("c.md", "Changelog")]] == ["v2.14.1", "v2.14.0"]


CHANGELOG = "# Changelog\n\n" + "\n\n".join(  # newest first, like most changelogs
    f"## v3.{minor}.{patch}\n\nThis release fixed parser bug {minor}{patch} in the tokenizer module."
    for minor in range(9, -1, -1) for patch in range(5, -1, -1)
)


def test_old_releases_in_a_long_changelog_are_retrieved(pipeline):
    """60 releases, more than the context budget holds; the question wants the 6 old 3.1 ones near
    the end. Expanding the whole changelog fills the budget in document order and never reaches them."""
    pipeline.settings = dataclasses.replace(pipeline.settings, list_char_budget=6000)
    pipeline.list_scorer = overlap_scorer
    (pipeline.settings.docs_dir / "changelog.md").write_text(CHANGELOG, encoding="utf-8")
    pipeline.ingest()
    sections = {h.section for h in pipeline.retrieve("List every 3.1 release.", k=2)}
    assert {f"Changelog > v3.1.{p}" for p in range(6)} <= sections


def test_a_links_address_does_not_name_a_release():
    assert names_code("[2.1.1](https://example.com/compare/2.1.0...2.1.1) (2022-08-19)", "2.1.0") is False
    assert names_code("[2.1.0](https://example.com/compare/2.0.12...2.1.0) (2022-06-19)", "2.1.0") is True


RELEASES = [("[2.1.1](u/2.1.0...2.1.1)", "a"), ("[2.1.0](u/2.0.12...2.1.0)", "b"), ("[2.0.7](u/2.0.6...2.0.7)", "c")]


def _outline(kinds):
    return [(f"c::s{i}::c{j}", f"Changelog > {name} > {kind}")
            for i, (name, _) in enumerate(RELEASES) for j, kind in enumerate(kinds[name[:6]])]


def test_the_list_of_the_one_release_a_question_names_is_found():
    outline = _outline({"[2.1.1": ["Fixed", "Added"], "[2.1.0": ["Added", "Changed", "Removed"],
                        "[2.0.7": ["Fixed", "Added"]})
    nodes = {("c.md", "Changelog"): RELEASES}
    [(source, path, kids)] = named_item_lists(nodes, {"c.md": outline}, {"2.1.0"})
    assert (source, path) == ("c.md", "Changelog > [2.1.0](u/2.0.12...2.1.0)")
    assert [name for name, _ in kids] == ["Added", "Changed", "Removed"]
    assert named_item_lists(nodes, {"c.md": outline}, {"2.1"}) == []  # names two releases: filter_by_codes' case
    assert named_item_lists(nodes, {"c.md": outline}, {"9.9.9"}) == []
    one_kind = _outline({"[2.1.1": ["Fixed", "Added"], "[2.1.0": ["Added"], "[2.0.7": ["Fixed", "Added"]})
    assert named_item_lists(nodes, {"c.md": one_kind}, {"2.1.0"}) == []  # nothing to list under it


def test_the_named_release_is_offered_first_however_it_scores(pipeline):
    text = "# Changelog\n\n" + "\n\n".join(
        f"## {version}\n\n" + "\n\n".join(f"### {kind}\n\n- {kind} item of the parser in {version}." for kind in kinds)
        for version, kinds in (("3.1.0", ["Added", "Fixed"]), ("3.0.0", ["Added", "Changed", "Fixed"]),
                               ("2.9.0", ["Added", "Fixed"])))
    (pipeline.settings.docs_dir / "changelog.md").write_text(text, encoding="utf-8")
    pipeline.ingest()
    pipeline.list_scorer = lambda question, texts: [0.0 if "3.0.0" in t else 1.0 for t in texts]  # ranks it last
    question = "List all the kinds of changes in 3.0.0."
    pipeline.retrieve(question, k=4)
    assert pipeline._list_plans[question][0][1] == "Changelog > 3.0.0"

def test_version_keys_put_a_final_release_above_its_pre_releases():
    assert version_key("v2.14.0b1 (2026-08-06)") < version_key("v2.14.0 (2026-10-08)") < version_key("v2.14.1")
    assert version_key("[2.1.1](u/compare/2.1.0...2.1.1) (2022-08-19)")[0] == (2, 1, 1)  # not the link's 2.1.0
    assert version_key("Version 0.10.0 (August 7th, 2020)")[0] == (0, 10, 0)
    assert version_key("Installation") is None and version_key("2022-06-19") is None
    assert version_key("Pydantic V1.10 vs. V2") is None  # compares versions, isn't one


NAMES = ["v2.14.0b1", "v2.13.1", "v2.13.0", "v2.12.0", "v2.11.0a1", "Changelog"]


@pytest.mark.parametrize("question,expected", [
    ("List all the kinds of changes in the latest release.", "v2.13.1"),  # a final release, not the beta above it
    ("What changed in the most recent pydantic release? List every kind.", "v2.13.1"),
    ("List each kind of change in the first version.", "v2.12.0"),
    ("List all the changes in the oldest pydantic release.", "v2.12.0"),
    ("List all the changes in the last 3 releases.", None),  # several releases
    ("List every release.", None),
])
def test_a_release_named_by_its_place_is_found_by_version_whatever_the_order(question, expected):
    assert ordinal_pick(question, NAMES) == expected
    assert ordinal_pick(question, list(reversed(NAMES))) == expected


def test_a_place_needs_a_list_of_versions():
    assert ordinal_pick("List the latest release's changes.", ["Install", "Usage", "v1.0.0"]) is None


def test_the_list_of_the_latest_release_is_found_and_wins_an_undecided_choice():
    outline = _outline({"[2.1.1": ["Fixed", "Added"], "[2.1.0": ["Added", "Changed", "Removed"],
                        "[2.0.7": ["Fixed", "Added"]})
    nodes = {("c.md", "Changelog"): RELEASES}
    [(_, path, _)] = ordinal_item_lists(nodes, {"c.md": outline}, "List all kinds of changes in the latest release.")
    assert path == "Changelog > [2.1.1](u/2.1.0...2.1.1)"
    assert ordinal_item_lists(nodes, {"c.md": outline}, "List every release.") == []
    whole, latest = ("c.md", "Changelog", RELEASES), ("c.md", path, [("Fixed", "x"), ("Added", "y")])
    assert nested_pick("List all kinds of changes in the latest release.", [whole, latest]) == 1
    assert nested_pick("List all kinds of changes in every release.", [whole, latest]) == 0
