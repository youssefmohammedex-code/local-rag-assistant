"""Shorter passages for list answers (rag.prompts.list_texts) and the passages of one list (rag.lists.in_list)."""
from rag.lists import in_list, outside_list, run_on_paths
from rag.prompts import build_prompt, list_texts
from rag.store import Hit

PATHS = {"Guide", "Guide > Install", "Guide > Usage", "Guide > License"}


def hit(section, text, source="guide.md", id=""):
    return Hit(text=f"{section}\n\n{text}", source=source, page=1, score=1.0, section=section, id=id)


INSTALL = hit("Guide > Install", "Run pip install guide.\n\nUsage\nImport it and call run().")
USAGE = hit("Guide > Usage", "Import it and call run().\nIt returns a dict.")


def test_the_borrowed_copy_is_removed_and_the_sections_own_text_stays():
    assert list_texts([INSTALL, USAGE], [1, 2], PATHS) == [
        "Run pip install guide.", "Import it and call run().\nIt returns a dict."]


def test_borrowed_text_stays_when_its_own_section_is_not_shown_or_shows_less():
    assert "Import it and call run()." in list_texts([INSTALL], [1], PATHS)[0]
    cut = hit("Guide > Usage", "Something else …")
    assert "Import it and call run()." in list_texts([INSTALL, cut], [1, 2], PATHS)[0]
    other_document = hit("Guide > Usage", "Import it and call run().", source="other.md")
    assert "Import it and call run()." in list_texts([INSTALL, other_document], [1, 2], PATHS)[0]


def test_a_borrowed_last_line_that_was_cut_short_still_counts_as_shown():
    cut = hit("Guide > Install", "Run pip install guide.\n\nUsage\nImport it and …")
    assert list_texts([cut, USAGE], [1, 2], PATHS)[0] == "Run pip install guide."


def test_text_repeated_between_chunks_of_one_section_becomes_a_note():
    line = "A long line of the usage section that two overlapping chunks of it both contain, word for word."
    texts = list_texts([hit("Guide > Usage", f"First part.\n{line}"), hit("Guide > Usage", f"{line}\nSecond part.")],
                       [4, 7], PATHS)
    assert line in texts[0]
    assert line not in texts[1] and "repeated from passage 4" in texts[1] and "Second part." in texts[1]


def test_build_prompt_uses_the_list_texts_only_when_compact():
    short = build_prompt("List all sections.", [INSTALL, USAGE], compact=True, list_paths=PATHS)
    full = build_prompt("List all sections.", [INSTALL, USAGE], compact=False, list_paths=PATHS)
    assert short.count("Import it and call run().") == 1 and full.count("Import it and call run().") == 2
    assert 'section="Guide > Install"' in short  # the heading is still given with the passage


LOG = "Changelog"
OUTLINE = [("c1", f"{LOG} > [2.1.0] > Added"), ("c2", f"{LOG} > [2.1.0] > Removed"),
           ("c3", f"{LOG} > [2.1.0] > Deprecated"), ("c4", f"{LOG} > [2.0.12] > Fixed"), ("c5", f"{LOG} > [2.0.12] > Added")]
LOG_PATHS = {section for _, section in OUTLINE}
REMOVED = Hit(text=f"{LOG} > [2.1.0] > Removed\n\n- Python 3.5\n\nDeprecated\n- unicodedata2\n\nFixed\n- ASCII miss-detection\n\n"
                   "Added\n- Python 3.11", source="log.md", page=1, score=1.0, section=f"{LOG} > [2.1.0] > Removed", id="c2")


def test_run_on_sections_are_placed_by_the_next_heading_in_document_order():
    # "Added" is also 2.1.0's first section, but it comes before the passage: the one after it is 2.0.12's.
    assert run_on_paths("c2", ["Deprecated", "Fixed", "Added"], OUTLINE) == [
        f"{LOG} > [2.1.0] > Deprecated", f"{LOG} > [2.0.12] > Fixed", f"{LOG} > [2.0.12] > Added"]
    assert run_on_paths("c2", ["Nowhere", "Fixed"], OUTLINE) == [None, None]
    assert run_on_paths("unknown", ["Fixed"], OUTLINE) == [None]


def test_text_another_release_ran_on_into_is_left_out_of_that_releases_list():
    release = ("log.md", f"{LOG} > [2.1.0]", [("Added", "c1"), ("Removed", "c2"), ("Deprecated", "c3")])
    text = list_texts([REMOVED], [1], LOG_PATHS, outside_list(release, OUTLINE))[0]
    assert "Python 3.5" in text and "unicodedata2" in text
    assert "ASCII" not in text and "3.11" not in text
    whole_log = ("log.md", LOG, [("[2.1.0]", "c1"), ("[2.0.12]", "c4")])
    assert "ASCII" in list_texts([REMOVED], [1], LOG_PATHS, outside_list(whole_log, OUTLINE))[0]
    assert "ASCII" in list_texts([REMOVED], [1], LOG_PATHS)[0]  # without a chosen list, as before


def test_in_list_keeps_the_items_and_the_text_under_the_lists_heading():
    node = ("guide.md", "Guide", [("Install", "a"), ("Usage", "b")])
    hits = [hit("Guide > Install", "x", id="a"), hit("Guide > Usage > Options", "x", id="c"),
            hit("Guide > License", "x", id="d"), hit("Guide", "x", id="e"),
            hit("Guide > Usage", "x", source="other.md", id="f")]
    assert in_list(node, hits, [1, 2, 3, 4, 5]) == [1, 2, 4]
    assert in_list(node, hits, [2, 3]) == [2]
