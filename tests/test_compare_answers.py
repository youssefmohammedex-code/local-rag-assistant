from eval.compare_answers import section_sizes, shrinks

OLD = """Intro text [1].

### Changelog
- one [1]
- two [2]
- three [3]

### Usage
Call `detect()` on bytes and read the best match from the result it returns [4].
"""


def test_a_section_that_lost_list_items_is_flagged():
    new = OLD.replace("- two [2]\n- three [3]\n", "")
    assert [(s.heading, s.reason) for s in shrinks("q", OLD, new)] == [("changelog", "list items 3 -> 1")]


def test_a_missing_section_is_flagged_but_a_dropped_preamble_is_not():
    new = OLD.replace("Intro text [1].\n\n", "").split("### Usage")[0]
    assert [(s.heading, s.reason) for s in shrinks("q", OLD, new)] == [("usage", "section missing")]


def test_a_section_that_lost_most_of_its_words_is_flagged():
    new = OLD.replace("on bytes and read the best match from the result it returns ", "")
    assert [s.heading for s in shrinks("q", OLD, new)] == ["usage"]


def test_rewording_and_a_changed_citation_are_not_flagged():
    new = OLD.replace("[4]", "[5]").replace("read the best match", "take the best match")
    assert shrinks("q", OLD, new) == []


def test_headings_compare_without_case_or_citations():
    assert section_sizes("## Change log [2]\n- a\n") == {"change log": (1, 2)}
