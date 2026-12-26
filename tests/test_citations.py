"""Citation checking by word overlap, with the cases found in real benchmark answers."""

import pytest

from rag.citations import check_citations, claims, issues, proof, summary, word_forms

PASSAGES = [
    "Guide > Requirements\n\nPython 3.8+ is required. The package depends on h11 and certifi.",
    "Guide > Installation\n\nInstall with pip install httpcore. Optional extras add HTTP/2 and SOCKS support.",
]


def _status(answer, passages=PASSAGES, **kw):
    return [(c.status, c.best) for c in check_citations(answer, passages, **kw)]


def test_claims_split_sentences_and_keep_every_cited_id():
    answer = "### Setup\n- Python 3.8+ is required [1]. Install it with pip [2][1].\n- See both [1, 2]."
    assert claims(answer) == [("Python 3.8+ is required", [1], "Setup"),
                              ("Install it with pip", [2, 1], "Setup"),
                              ("See both", [1, 2], "Setup")]


def test_a_citation_written_before_the_bullet_text_covers_it():
    # pydantic long list: "- [22] Latest V1.10.26 release" under 13 releases went unchecked.
    assert claims("### v2.14.4\n- [22] Latest V1.10.26 release.\n- [5] Supports Python 3.14.") == \
        [("Latest V1.10.26 release.", [22], "v2.14.4"), ("Supports Python 3.14.", [5], "v2.14.4")]


def test_citations_inside_code_move_to_the_sentence_before_the_block():
    from rag.citations import move_code_citations
    answer = ("1. **Install**: install it with pip.\n   ```shell\n   pip install python-dotenv [1]\n   ```\n"
              "2. **Load**: call `load_dotenv`:\n   ```python\n   load_dotenv()  # sets os.environ [6]\n"
              "   print(os.environ['A'])  # example [6]\n   ```")
    assert move_code_citations(answer, 10) == (
        "1. **Install**: install it with pip. [1]\n   ```shell\n   pip install python-dotenv\n   ```\n"
        "2. **Load**: call `load_dotenv` [6]:\n   ```python\n   load_dotenv()  # sets os.environ\n"
        "   print(os.environ['A'])  # example\n   ```")


def test_a_citation_line_after_a_block_moves_up_and_real_code_is_untouched():
    from rag.citations import move_code_citations
    after = "Read the values:\n```python\nconfig = dotenv_values()\n```\n\n   [5]\n\nNext step."
    assert move_code_citations(after, 10) == "Read the values [5]:\n```python\nconfig = dotenv_values()\n```\n\n\nNext step."
    several = "Use OPT_SORT_KEYS to sort the keys:\n```python\norjson.dumps(d)\n```\n\n[1] [4] [6]"
    assert move_code_citations(several, 10) == "Use OPT_SORT_KEYS to sort the keys [1, 4, 6]:\n```python\norjson.dumps(d)\n```\n"
    # A bare "Example:" line is too short to check, so the step it belongs to gets the citation.
    step = "- `load_dotenv()` adds each key to os.environ.\n\n   Example:\n   ```python\n   load_dotenv()\n   ```\n   [6]"
    assert move_code_citations(step, 10).startswith("- `load_dotenv()` adds each key to os.environ. [6]\n\n   Example:\n")
    for code in ["Make a list:\n```python\nx = [1]\nf(a, [2])\n```",  # code, not citations
                 "```python\nprint(x)  # [3]\n```",  # no sentence before the block: left as written
                 "Run it:\n```shell\ncmd [42]\n```"]:  # not a passage id
        assert move_code_citations(code, 10) == code


def test_links_to_the_passage_tag_become_citations():
    from rag.citations import fix_leaked_id_links
    answer = ('* Build wheels for GraalPy by [@msimacek](https://github.com/msimacek) in '
              '[#14136](https://id="12"). [12]\n* Add a schema in [#13873](https://id="16").\n'
              '* Not a passage: [#1](https://id="99").\n* Real link: [docs](https://example.com/id=3).')
    assert fix_leaked_id_links(answer, 20) == (
        '* Build wheels for GraalPy by [@msimacek](https://github.com/msimacek) in #14136 [12].\n'
        '* Add a schema in #13873 [16].\n* Not a passage: #1.\n* Real link: [docs](https://example.com/id=3).')


def test_a_link_replaced_by_its_passage_number_gets_its_url_back():
    # At temperature 0.1, one pydantic changelog answer wrote every pull-request link as
    # "(https://12)": the passage number where the URL should be.
    from rag.citations import fix_leaked_id_links
    pr = "https://github.com/pydantic/pydantic/pull/"
    passages = ["Changelog > v2.14.4\n\n* Bump jiter in [#14140](" + pr + "14140)",
                "Changelog > v2.14.3\n\n* Build wheels for GraalPy in [#14136](" + pr + "14136)"]
    answer = ("- Build wheels for GraalPy in [#14136](https://2). [2]\n"
              "- Bump jiter in [#14140](https://2).\n"           # wrong passage: found in the other one
              "- Something else in [#99](https://1).\n"          # no passage links it: text + citation
              "- A version: [v2](https://12/) and a real [link](https://example.com/12).")
    assert fix_leaked_id_links(answer, 2, passages) == (
        f"- Build wheels for GraalPy in [#14136]({pr}14136) [2].\n"
        f"- Bump jiter in [#14140]({pr}14140) [2].\n"
        "- Something else in #99 [1].\n"
        "- A version: v2 and a real [link](https://example.com/12).")


def test_a_link_two_passages_disagree_on_is_not_guessed():
    from rag.citations import source_link
    passages = ["see [docs](https://a.example)", "see [docs](https://b.example)", "see [docs](https://a.example)"]
    assert source_link("docs", 2, passages) == "https://b.example"  # the cited passage decides
    assert source_link("docs", 9, passages) is None  # no cited passage, and the others disagree


HANDBOOK = ["Handbook > 5. Attendance\n\nAttendance is mandatory for all lectures and laboratory sessions.",
            "Handbook > 6. Examinations\n\nThe final exam counts for 40% of the course grade.",
            "Handbook > 1. Registration\n\nStudents register during a two-week window.",
            "Handbook > 6. Examinations\n\nThe final exam counts for 40% of the course grade, stated again.",
            "Handbook > 3. Grading\n\nGrades use a 4.0 scale."]
HB_SECTIONS = [p.split("\n")[0] for p in HANDBOOK]


def _fix(answer, passages=HANDBOOK, sections=HB_SECTIONS):
    from rag.citations import correct_citations
    return correct_citations(answer, check_citations(answer, passages, sections, set(sections)))


def test_a_citation_is_corrected_when_one_passage_of_that_section_says_it_all():
    # The handbook answer cited section 5's position, [5], instead of the passage that says it.
    fixed, n = _fix("### Attendance\n- Attendance is mandatory for all lectures and laboratory sessions [5].\n"
                    "- Students register during a two-week window [3].")
    assert n == 1 and fixed == ("### Attendance\n- Attendance is mandatory for all lectures and laboratory sessions "
                                "[1].\n- Students register during a two-week window [3].")
    lead, _ = _fix("### 5. Attendance\n- [5] Attendance is mandatory for all lectures and laboratory sessions.")
    assert lead == "### 5. Attendance\n- [1] Attendance is mandatory for all lectures and laboratory sessions."
    several, _ = _fix("### Attendance\nAttendance is mandatory for all lectures and laboratory sessions [5][3].")
    assert several == "### Attendance\nAttendance is mandatory for all lectures and laboratory sessions [1]."


def test_no_correction_when_the_fact_is_under_another_section_or_the_choice_is_not_unique():
    # A fact written under the wrong heading keeps its flag: the error is where it is, not its number.
    misplaced = "### Registration\n- Attendance is mandatory for all lectures and laboratory sessions [3]."
    two_passages = "### Examinations\n- The final exam counts for 40% of the course grade [5]."  # [2] and [4]
    partial = "### Attendance\n- Attendance is mandatory for every seminar and workshop and lecture [5]."
    for answer in (misplaced, two_passages, partial):
        assert _fix(answer) == (answer, 0), answer


def test_without_a_heading_only_a_single_supporting_passage_is_used():
    assert _fix("Attendance is mandatory for all lectures and laboratory sessions [5].")[0].endswith("[1].")
    exam = "The final exam counts for 40% of the course grade [5]."
    assert _fix(exam) == (exam, 0)


def test_a_lone_supporting_passage_may_miss_an_ordinary_word_but_not_a_number():
    # "To qualify for the Dean's Honor List, a student must ..." cited [6]; only [1] says it, without "qualify".
    said = "Remember that attendance is mandatory for all lectures and laboratory sessions [5]."
    assert _fix(said) == (said.replace("[5]", "[1]"), 1)
    for kept in ("Attendance is mandatory for every seminar and workshop and lecture [5].",
                 "Attendance is mandatory for all 12 lectures and laboratory sessions [5].",
                 "### Registration\n- " + said):
        assert _fix(kept) == (kept, 0), kept


def test_a_refusal_after_a_cited_answer_is_dropped():
    from rag.citations import tidy_citations
    refusal = "I don't know based on the provided documents."
    assert tidy_citations(f"The dependencies are:\n- `h11`\n- `certifi` [1]\n\n{refusal}", 2) == (
        "The dependencies are:\n- `h11`\n- `certifi` [1]")
    for kept in (refusal, f"The passages list no releases.\n\n{refusal}", "Python 3.8 is required [1]. I don't know the rest."):
        assert tidy_citations(kept, 2) == kept


def test_supported_miscited_and_unsupported():
    assert _status("The package depends on h11 and certifi [1].") == [("supported", None)]
    assert _status("Optional extras add HTTP/2 and SOCKS support [1].") == [("miscited", 2)]
    assert _status("It supports GET, POST, PUT and DELETE requests [2].") == [("unsupported", None)]


def test_numbers_must_match():
    # The benchmark answer that said 3.6 shared every other word with the passage that says 3.8.
    assert _status("Python 3.6+ is required by the package [1].") == [("unsupported", None)]


def test_single_letter_and_digit_codes_must_match():
    passages = ["Guide > Modules\n\nModule D owns component D and ships within 3 weeks."]
    assert _status("Module C owns component C [1].", passages) == [("unsupported", None)]
    assert _status("Module D ships within 2 weeks [1].", passages) == [("unsupported", None)]
    assert _status("Module D owns component D [1].", passages) == [("supported", None)]
    assert _status("A module owns a component within weeks [1].", passages) == [("supported", None)]


def test_digits_inside_a_longer_number_are_not_extra_codes():
    from rag.citations import content_words
    assert content_words("a GPA below 2.0 and 3,000 credits in 2 years.") == {"gpa", "2.0", "3,000", "credits",
                                                                            "years", "2"}


def test_short_claims_are_not_judged():
    assert check_citations("Yes [1].", PASSAGES) == []


@pytest.mark.parametrize("a, b", [
    ("fail", "failure"), ("dismissed", "dismissal"), ("change", "changes"), ("changes", "changing"),
    ("changed", "change"), ("fixes", "fixed"), ("added", "add"), ("values", "value"), ("connection", "connect"),
    ("required", "requirement"), ("configure", "configuration"), ("dependencies", "dependency"),
    ("stopped", "stop"), ("used", "use"), ("removal", "removed"), ("validate", "validation"), ("available", "avail"),
])
def test_other_forms_of_a_word_match(a, b):
    assert not word_forms(a).isdisjoint(word_forms(b))


@pytest.mark.parametrize("a, b", [
    ("optional", "option"), ("additional", "addition"), ("comment", "command"), ("changelog", "change"),
    ("3.6", "3.8"), ("v2", "v20"), ("h11", "h1"),
])
def test_different_words_and_codes_do_not_match(a, b):
    assert word_forms(a).isdisjoint(word_forms(b))


def test_a_paraphrase_in_other_word_forms_is_supported():
    # A flagged answer sentence from the app and its handbook passage: 1 of 3 words matched before.
    passages = ["Handbook > Probation\n\nA student on probation must raise their cumulative GPA to 2.0 within two "
                "consecutive regular semesters. Failure to do so results in academic dismissal. Dismissed students may "
                "appeal to the Academic Affairs Committee within 14 days of the dismissal notice."]
    assert _status("If you fail to do so, you will be academically dismissed [1].", passages) == [("supported", None)]
    assert _status("Students who fail are expelled and banned from the campus housing [1].",
                   passages) == [("unsupported", None)]


RELEASES = [
    "Changelog > 0.14.6\n\n- Fix SOCKS support for http URLs. (#492)\n\n0.14.5\n- SOCKS proxy support. (#478)",
    "Changelog > 0.14.5\n\n- SOCKS proxy support. (#478)\n- Add proxy_auth argument. (#481)",
]
SECTIONS = ["Changelog > 0.14.6", "Changelog > 0.14.5"]
PATHS = {"Changelog", "Changelog > 0.14.6", "Changelog > 0.14.5"}


def test_a_change_moved_to_the_neighbouring_release_is_caught():
    # Passage 1 runs on into 0.14.5's changes; citing them for 0.14.6 is the model's typical mistake.
    answer = "### 0.14.6\n- SOCKS proxy support (#478) [1]."
    assert _status(answer, RELEASES, sections=SECTIONS, paths=PATHS) == [("miscited", 2)]
    assert _status(answer, RELEASES) == [("supported", None)]  # without section info it can't tell


def test_run_on_text_counts_for_the_section_it_belongs_to():
    under_its_heading = "### 0.14.5\n- SOCKS proxy support (#478) [1]."
    naming_its_version = "### Changes\n- 0.14.5: SOCKS proxy support (#478) [1]."
    for answer in (under_its_heading, naming_its_version):
        assert _status(answer, RELEASES, sections=SECTIONS, paths=PATHS) == [("supported", None)]


def test_a_passage_is_not_cut_at_its_own_sub_sections():
    passage = ["Changelog > 2.0\n\nFixed\n- Repair the parser for quoted values. (#12)"]
    paths = {"Changelog > 2.0", "Changelog > 2.0 > Fixed", "Changelog > 1.0 > Fixed"}
    answer = "### 2.0\n- Repair the parser for quoted values (#12) [1]."
    assert _status(answer, passage, sections=["Changelog > 2.0"], paths=paths) == [("supported", None)]


def test_summary_and_issue_lines():
    checks = check_citations("Python 3.8+ is required [1]. Optional extras add SOCKS support [1].", PASSAGES)
    assert summary(checks) == "1 of 2 cited sentences match their passage · 1 to check"
    assert issues(checks) == ["“Optional extras add SOCKS support” cites [1], but passage [2] matches it"]
    assert summary([]) == "" and issues([]) == []


def test_pipeline_checks_against_the_hits_it_answered_from(pipeline):
    from test_lists import GUIDE

    (pipeline.settings.docs_dir / "guide.md").write_text(GUIDE, encoding="utf-8")
    pipeline.ingest()
    hits = pipeline.store.search("Which part does Module C own?", 4, "hybrid")
    right = next(i for i, h in enumerate(hits, 1) if "owns component C" in h.text)
    wrong = next(i for i, h in enumerate(hits, 1) if "owns component C" not in h.text)
    checks = pipeline.check_citations(f"Module C owns component C [{right}]. Module C owns component C [{wrong}].", hits)
    assert [(c.status, c.best) for c in checks] == [("supported", None), ("miscited", right)]


def test_a_dotted_name_matches_when_the_passage_has_its_parts():
    page = ["orjson > Deserialize\n`loads()` raises `JSONDecodeError` if given invalid JSON. Since 3.8.1 it is a subclass."]
    assert _status("`orjson.loads()` raises `orjson.JSONDecodeError` [1].", page) == [("supported", None)]
    assert _status("`simplejson.loads()` raises `simplejson.EncodeError` [1].", page) == [("unsupported", None)]
    assert _status("`loads()` raises `JSONDecodeError` since 3.8.2 [1].", page) == [("unsupported", None)]  # a version matches whole or not at all


def test_a_sentence_that_only_points_to_a_passage_is_not_judged():
    for pointer in ("Here is the relevant code snippet [1]:", "These steps are detailed in passage 1 [1].",
                    "This can be seen in the example provided [1]."):
        assert _status(pointer) == []
    assert len(_status("Here is the code of conduct every student must sign [1].")) == 1
    assert len(_status("This is described in the passage as unsafe for threads [1].")) == 1


def test_an_opening_about_the_documents_is_not_part_of_the_claim():
    page = ["Work > Rules\nNever repair live circuits alone."]
    assert _status("Based on the provided documents, never repair circuits [1].", page) == [("supported", None)]
    assert _status("According to passage 1, never repair circuits [1].", page) == [("supported", None)]


def test_only_the_lines_that_prove_a_sentence_are_its_proof():
    ferry = ("Dogs\nDogs are allowed on the outer deck only, and must be kept on a lead at all times.\nDelays\n"
             "If the ferry leaves more than 60 minutes late, half of the fare is paid back within 14 days.")
    assert proof("You may take your dog on the ferry Aurora, but it must be on the outer deck and kept on a lead at all times", ferry) == [
        "Dogs are allowed on the outer deck only, and must be kept on a lead at all times."]
    # A line that holds a fact of the sentence stays, however few words it adds
    price = "Members borrow up to ten books at the same time from the main library.\nThe loan period is 21 days."
    assert proof("Members borrow up to ten books at the same time from the main library for 21 days", price) == price.split("\n")
