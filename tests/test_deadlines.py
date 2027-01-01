"""Dates that have to be worked out from the passages (rag/deadlines.py), and how they are marked."""

from datetime import date

import pytest

from rag.citations import check_citations
from rag.deadlines import (
    BETWEEN_PROMPT,
    WEEKDAY_PROMPT,
    counted,
    counted_note,
    counted_words,
    date_prompt,
    known_dates,
    known_periods,
    left_out,
    may_count,
    moved,
)
from rag.prompts import CITATION_RULE, MODES
from rag.store import Hit
from rag.sums import mistakes
from rag.unsourced import loosely_cited, unsourced

COURSE = ("Course\nThe first evening is on 8 September 2026. The course takes place once a week. The exam is on January 15, 2027, the results come three weeks "
          "later. Registration closes 10 days before the first evening. The fee is due within one month. Two working days are needed. The hall is hired for a year.")
HITS = [Hit(id="a", text=COURSE, source="a.md", page=1, score=1.0)]


@pytest.mark.parametrize("reply, result", [
    ("8 September 2026 (first evening) - 10 days (registration)", "8 September 2026 (first evening) - 10 days (registration) = Saturday, 29 August 2026."),
    ("`2026-09-08 - 10 days = 30 August 2026`", "= Saturday, 29 August 2026."), ("January 15, 2027 + 3 weeks", "= Friday, 5 February 2027."),
    ("8 September 2026 (start) + 10 days (closing)", "8 September 2026 (start) - 10 days (closing) = Saturday, 29 August 2026."),  # "10 days before"
    ("10 days before 8 September 2026 - 10 days", "question: 8 September 2026 - 10 days = Saturday, 29 August 2026."), ("January 15, 2027 - 3 weeks", "January 15, 2027 + 3 weeks = Friday, 5 February 2027."), ("8 September 2026 + 1 week", "= Tuesday, 15 September 2026."), ("8 September 2026 + one month", "= Thursday, 8 October 2026."), ("8 September 2026 + 1 year + 3 weeks", "= Wednesday, 29 September 2027."),
    ("8 September 2026 + 3 weeks (later) - 10 days (before)", "= Saturday, 19 September 2026."),  # the passages say "3 weeks later" and "10 days before"
])
def test_a_date_and_a_period_from_the_passages_are_counted(reply, result):
    assert result in counted_note(reply, "By when do I have to do it?", HITS)


@pytest.mark.parametrize("reply", [
    "", "NONE", "The passages do not say it.", "10 days", "8 September 2026", "8 September 2025 - 10 days", "8 September 2026 - 11 days", "8 September 2026 + 2 working days", "8 September 2026 * 3 weeks",
    "8 September 2026 to 15 January 2027", "8 September 2026 - 10 days - 15 January 2027", "31 February 2026 - 10 days", "8 September 2026 - 10 days or so",
    "8 September 2026 + 1 year - 10 days",  # forward and back again, and nobody says after what the year is
])
def test_other_replies_are_not_used(reply):
    assert counted_note(reply, "By when do I have to register?", HITS) == ""


LOAN = ("Loan\nThe exhibition is handed over on 14 October 2026. It can be extended up to 3 weeks before the exhibition closes. The invoice follows 9 days after the return.\n"
        "The exhibition opens on 23 October 2026 and closes on 8 January 2027. The catalogue is printed 5 days before the opening. Send photos 2 days after that.")


TRIPS = ("Trips\nTrips of more than four days have to be booked 2 months ahead, shorter ones 10 days ahead.\n\nThe boat trip is on 5 July 2027. Members can sign up "
         "until 3 weeks before the trip, others until 8 days before it. The list is printed 6 days before the trip and is sent 4 days after it.\n\n"
         "The photos come 5 weeks after the trip. If you ordered a book, it comes 9 weeks after the trip. The bus is paid 7 days after the trip.\n\n"
         "The club pays for 3 years a week. A trial, which lasts 6 weeks, is free.")


@pytest.mark.parametrize("reply, question, results", [
    ("1 September - 10 days (booking)", "I leave on 1 September. By when do I have to book?",
     ['"Trips of more than four days have to be booked 2 months ahead": 1 September - 2 months = 1 July.\n', '"shorter ones 10 days ahead": 1 September - 10 days = 22 August.\n']),
    ("5 July 2027 (trip) + 8 days", "Until when can I sign up?",  # "before", whatever the model wrote
     ['"Members can sign up until 3 weeks before the trip": 5 July 2027 - 3 weeks = Monday, 14 June 2027.\n', '"others until 8 days before it": 5 July 2027 - 8 days = Sunday, 27 June 2027.\n']),
    ("5 July 2027 + 5 weeks", "When do the photos come?", ["5 July 2027 + 5 weeks = Monday, 9 August 2027.\n", '"If you ordered a book, it comes 9 weeks after the trip": 5 July 2027 + 9 weeks = Monday, 6 September 2027.\n']),
    ("5 July 2027 - 8 days", "Can I still sign up on 20 June?", ["20 June 2027 is 6 days after that, so too late", "20 June 2027 is 7 days before that, so still in time"]),
])
def test_each_rule_is_counted_when_there_is_one_for_each_case(reply, question, results):
    note = counted_note(reply, question, [Hit(id="a", text=TRIPS, source="a.md", page=1, score=1.0)])
    assert note.count("\n- ") == 2 and all(r in note for r in results), note


@pytest.mark.parametrize("question, result", [
    ("I leave on 1 September for a week. By when do I have to book?", "1 September - 2 months = 1 July."),
    ("I leave on 1 September for three days. By when do I have to book?", "1 September - 10 days = 22 August."),
    ("I leave on 1 September for a month. By when do I have to book?", "1 September - 2 months = 1 July."),
])
def test_a_length_in_the_question_decides_the_rule(question, result):
    def ask(messages):
        raise AssertionError("no model needed")
    note = counted_note("1 September - 10 days", question, [Hit(id="a", text=TRIPS, source="a.md", page=1, score=1.0)], ask)
    assert result in note and "\n- " not in note


@pytest.mark.parametrize("reply, result", [("signs up as a member => 1", "14 June 2027"), ("signs up, not a member => 2.", "27 June 2027"), ("not said => 0", None), ("signs up => 7", None), ("sign up", None),
                                           ("a member => 1", None)])
def test_the_model_says_which_case_it_is(reply, result):
    asked = []
    note = counted_note("5 July 2027 - 8 days", "Until when can I sign up?", [Hit(id="a", text=TRIPS, source="a.md", page=1, score=1.0)],
                        lambda messages: asked.append(messages) or reply)
    assert "1. Members can sign up until 3 weeks before the trip.\n2. others until 8 days before it.\nQuestion: Until when can I sign up?" == asked[0][-1]["content"]
    assert (result in note and "\n- " not in note) if result else note.count("\n- ") == 2


STAFF = ("Staff\nIn the first year, the notice period is 4 weeks. After that, it is 3 months.\n\nLong holidays are requested 3 months ahead. "
         "A trial ends 6 weeks after notice.\n\nThe notice period of the garage is 5 months. Trips are planned 5 months ahead.")


@pytest.mark.parametrize("question, reply, result", [
    ("I have been here for five months and give notice on 4 May 2026. When does it end?", "4 May 2026 - 3 months", "4 May 2026 + 4 weeks = Monday, 1 June 2026."),
    ("I have been here for six years and give notice on 4 May. When does it end?", "4 May - 3 months (notice)", "4 May + 3 months = 4 August."),
    ("If notice for the garage is given on 4 May 2026, when does the rent end?", "Count from 4 May 2026, - 5 months (notice)", "+ 5 months (notice) = Sunday, 4 October 2026."),
    ("I want to leave on 4 May 2026 after six years. When do I have to give notice?", "4 May 2026 - 3 months", "4 May 2026 - 3 months = Wednesday, 4 February 2026."),
])
def test_a_notice_is_counted_from_the_day_it_is_given(question, reply, result):
    assert result in counted_note(reply, question, [Hit(id="a", text=STAFF, source="a.md", page=1, score=1.0)])


@pytest.mark.parametrize("reply", ["5 July 2027 - 6 days", "5 July 2027 + 4 days", "5 July 2027 + 7 days", "5 July 2027 + 6 weeks"])
def test_rules_for_other_things_are_left_out(reply):
    note = counted_note(reply, "When?", [Hit(id="a", text=TRIPS, source="a.md", page=1, score=1.0)])
    assert note and "\n- " not in note


def test_the_rules_nearest_to_the_question_are_taken():
    other = "Boats\n\nBoats are cleaned 8 days before the season, sails 5 weeks before it."
    hits = [Hit(id=i, text=t, source="a.md", page=1, score=1.0) for i, t in (("b", other), ("a", TRIPS))]
    assert "others until" in counted_note("5 July 2027 - 8 days", "Until when can others sign up for the trip?", hits)
    assert "sails" in counted_note("5 July 2027 - 8 days", "When are boats and sails cleaned?", hits)


@pytest.mark.parametrize("reply, question, result", [
    ("14 October 2026 (handover) - 3 weeks (extension)", "Until when?", "question: 8 January 2027 (the exhibition closes) - 3 weeks = Friday, 18 December 2026."),
    ("8 January 2027 (closing) - 3 weeks", "Until when?", "8 January 2027 (closing) - 3 weeks = Friday, 18 December 2026."),
    ("8 January 2027 + 5 days", "Until when?", "23 October 2026 (the opening) - 5 days = Sunday, 18 October 2026."),
    ("14 October 2026 + 9 days", "Until when?", "14 October 2026 + 9 days = Friday, 23 October 2026."),  # no date for the return
    ("14 October 2026 + 2 days", "Until when?", "14 October 2026 + 2 days = Friday, 16 October 2026."),
    ("14 October 2026 - 3 weeks", "It closes on 14 October 2026 for us. Until when?", "14 October 2026 - 3 weeks = Wednesday, 23 September 2026."),
])
def test_the_event_that_the_rule_names_is_counted_from(reply, question, result):
    assert result in counted_note(reply, question, [Hit(id="a", text=LOAN, source="a.md", page=1, score=1.0)])


@pytest.mark.parametrize("reply, question, result", [
    ("10 March 2027 (arrival) - 3 weeks", "I arrive on 10 March 2027. Until when can I cancel?", "= Wednesday, 17 February 2027."),
    ("14 October 2026 (handover) + 3 weeks", "I arrive on 10 March 2027. Until when can I cancel?", ""),
    ("14 October 2026 + 9 days", "I arrive on 10 March. Until when can I cancel?", ""),
    ("1 September - 3 weeks (request)", "I leave on 1 September. When do I have to ask?", "question: 1 September - 3 weeks (request) = 11 August."),
    ("1 September 2026 + 3 weeks (request)", "I leave on 1 September. When do I have to ask?", "question: 1 September - 3 weeks (request) = 11 August."),
    ("1 September", "I leave on 1 September. When do I have to ask?", ""), ("1 September - 4 weeks", "I leave on 1 September. When do I have to ask?", ""),
    ("10 March - 3 weeks", "I leave on 10 March. When do I have to ask?", ""),  # 17 or 18 February
    ("10 March - 9 days", "I leave on 10 March. When do I have to ask?", "10 March - 9 days = 1 March."), ("15 March - 3 weeks", "I leave on 15 March. When do I have to ask?", ""),  # 22 or 23 February
])
def test_the_date_that_the_question_gives_is_counted_from(reply, question, result):
    text = LOAN.replace("9 days after the return", "9 days before the return")
    note = counted_note(reply, question, [Hit(id="a", text=text, source="a.md", page=1, score=1.0)])
    assert result in note if result else note == ""


def test_the_request_names_the_date_of_the_question():
    prompt = f"passages\n\n{MODES['concise'].instructions} {CITATION_RULE}"
    assert date_prompt(prompt, "concise", "I arrive on 10 March. Until when can I cancel?").endswith("Count from 10 March, the date in the question.")
    assert date_prompt(prompt, "concise", "Can I still cancel on 10 March?").endswith("What is asked: Can I still cancel on 10 March?")


def test_weekdays_and_the_days_between_two_dates():
    assert "15 January 2027 is a Friday." in counted_note("15 January 2027 (exam)", "On which weekday is the exam?", HITS)
    note = counted_note("8 September 2026 (first evening) to 15 January 2027 (exam)", "How many days are there between them?", HITS)
    assert "from 8 September 2026 to 15 January 2027 it is 129 days, which is 18 weeks and 3 days." in note


@pytest.mark.parametrize("question, how", [
    ("Can I still register on 20 August?", "20 August 2026 is 9 days before that, so still in time if that is the last day."), ("Is August 29 in time?", "29 August 2026 is that day, so still in time if that is the last day."), ("Is it too late on 1 September 2026?", "1 September 2026 is 3 days after that, so too late if that is the last day."), ("Is it done on 28 August?", "28 August 2026 is 1 day before that."),
    ("Is it 20 August or 21 August?", ""),
])
def test_a_date_of_the_question_is_compared(question, how):
    note = counted_note("8 September 2026 - 10 days", question, HITS)
    assert how in note if how else " that" not in note.partition("29 August 2026.")[2].partition("Use it")[0]


def test_the_nearest_year_is_meant():
    hits = [Hit(id="a", text="Handed over on 5 January 2027. Tell us 2 weeks before.", source="a.md", page=1, score=1.0)]
    assert "2 January 2027 is 11 days after that, so too late" in counted_note("5 January 2027 - 2 weeks", "Is 2 January still in time?", hits)


@pytest.mark.parametrize("start, n, unit, end", [
    ((2026, 1, 31), 1, "month", (2026, 2, 28)), ((2024, 2, 29), 1, "year", (2025, 2, 28)), ((2026, 3, 31), -1, "month", (2026, 2, 28)), ((2026, 12, 15), 1, "month", (2027, 1, 15)),
    ((2026, 1, 15), -1, "month", (2025, 12, 15)), ((2026, 12, 30), 3, "day", (2027, 1, 2)), ((9999, 12, 30), 3, "day", None), ((2026, 1, 1), 99999, "year", None),
])
def test_counting(start, n, unit, end):
    assert moved(date(*start), n, unit) == (date(*end) if end else None)


def test_dates_and_periods_that_are_read():
    assert known_dates("1 May 2026, May 2nd, 2026, 3rd of May 2026, 2026-05-04, 5.5.2026, Sept 6, 2026, 31 June 2026, May 2026, 7 May") == {
        *(date(2026, 5, d) for d in range(1, 6)), date(2026, 9, 6)}
    assert known_periods("10 days, a 14-day limit, two weeks, a fortnight, once a month, yearly, 3 working days, 90 minutes") == {(10, "day"), (14, "day"), (2, "week"), (1, "month"), (1, "year")}
    assert known_periods("8 weeks") == {(8, "week"), (56, "day")}


def test_only_questions_for_a_date():
    assert may_count("By what date do I have to register?", HITS) and may_count("Can I still register on 20 August?", HITS) and may_count("On which weekday is the exam?", HITS)
    assert not may_count("What does the course cost?", HITS) and not may_count("Who teaches the course?", HITS)
    assert not may_count("When is the exam?", [Hit(id="a", text="The exam is on 15 January 2027.", source="a.md", page=1, score=1.0)])  # nothing to count
    assert not may_count("When do I have to register?", [Hit(id="a", text="10 days before the first evening.", source="a.md", page=1, score=1.0)])
    assert not may_count("When was the last exam?", [*HITS, Hit(id="b", text="t", source="b.md", page=1, score=1.0, note="worked out")])  # a table: done already


def test_the_request_for_the_date():
    rules = f"{MODES['concise'].instructions} {CITATION_RULE}"
    prompt = f"passages\n\nQuestion: q\n\n{rules}"
    asked = date_prompt(prompt, "concise", "By when?")
    assert asked.startswith("passages\n\nQuestion: q\n\nDo not answer") and asked.endswith("\n\nWhat is asked: By when?")
    assert date_prompt(prompt, "concise", "On which weekday is it?").endswith(WEEKDAY_PROMPT)
    assert date_prompt(prompt, "concise", "How many days are there between them?").endswith(BETWEEN_PROMPT)


@pytest.mark.parametrize("line, wrong", [
    ("- 14 September 2026 + 10 weeks = 28 November 2026 [1]", ["14 September 2026 + 10 weeks = 23 November 2026, not 28 November 2026"]),
    ("8 September 2026 (first evening) - 10 days (registration) = Friday, August 28, 2026.", ["8 September 2026 - 10 days = 29 August 2026, not 28 August 2026"]),
    ("17 March 2026 + 10 weeks + 5 years = 26 May 2030", ["17 March 2026 + 10 weeks + 5 years = 26 May 2031, not 26 May 2030"]),
    ("14 September 2026 + 10 weeks = 23 November 2026", []), ("8 September 2026 (first evening) - 10 days (registration) = Saturday, 29 August 2026", []),
    ("On 1 May 2026: 2 + 2 = 5", ["2 + 2 = 4, not 5"]), ("From 14 September 2026 - 10 people = 3 groups", []),
])
def test_written_calculations_with_dates_are_done_again(line, wrong):
    assert mistakes(line) == wrong


@pytest.mark.parametrize("answer, words", [
    ("Register by 29 August 2026, 10 days before 8 September 2026.", {"29", "august", "2026"}),
    ("Register by Saturday, 29 August 2026, 10 days before 8 September 2026.", {"29", "august", "2026", "saturday"}),
    ("Register by Friday, 29 August 2026, 10 days before 8 September 2026.", {"29", "august", "2026"}),  # it is a Saturday
    ("Register by 28 August 2026, 10 days before 8 September 2026.", set()), ("Register by 29 August 2026.", set()), ("The exam is on 15 January 2027.", set()),
    ("The exam is on a Friday, 15 January 2027.", {"friday"}),
    ("The results come on 5 February, three weeks after 15 January.", set()),  # the passages say 15 January 2027
    ("From 8 September 2026 to 15 January 2027 it is 129 days, or 18 weeks and 3 days.", {"129", "18", "3"}), ("From 8 September 2026 to 15 January 2027 it is 128 days.", set()),
])
def test_counted_dates_in_an_answer(answer, words):
    assert counted(answer, COURSE) == words


def test_counted_dates_without_a_year():
    assert counted("Ask by 1 June, 3 months before 1 September.", "Ask 3 months ahead.", "I leave on 1 September.") == {"1", "june"}
    assert counted("Ask by 2 June, 3 months before 1 September.", "Ask 3 months ahead.", "I leave on 1 September.") == set()


def test_the_pipeline_counts_first_and_ends_the_request_with_the_date(pipeline, monkeypatch):
    prompts = []

    def call(request):
        prompts.append(request["messages"][1]["content"])
        yield "8 September 2026 (start) + 10 days (closing)" if "Do not answer the question yet" in prompts[-1] else "By 29 August 2026 [1]."

    monkeypatch.setattr(pipeline, "_stream_call", call)
    assert "".join(pipeline.stream("By what date do I have to register?", HITS, "detailed")) == "By 29 August 2026 [1]."
    assert len(prompts) == 2 and "8 September 2026 (start) - 10 days (closing) = Saturday, 29 August 2026." in prompts[1].splitlines()[-1]
    shared = prompts[0].index("Question:")
    assert prompts[0][:shared] == prompts[1][:shared]  # Ollama reads the passages once
    prompts.clear()
    list(pipeline.stream("Who teaches the course?", HITS, "detailed"))
    assert len(prompts) == 1


@pytest.mark.parametrize("case, shown", [("sign up as a member => 1", ["14 June 2027"]), ("not said => 0", ["14 June 2027", "27 June 2027"])])
def test_the_pipeline_asks_which_case_the_question_is_about(pipeline, monkeypatch, case, shown):
    requests = []

    def call(request):
        requests.append(request["messages"])
        last = request["messages"][-1]["content"]
        yield "5 July 2027 - 8 days" if "Do not answer the question yet" in last else case if last.startswith("1. ") else "By then [1]."

    monkeypatch.setattr(pipeline, "_stream_call", call)
    list(pipeline.stream("Until when can I sign up for the trip?", [Hit(id="a", text=TRIPS, source="a.md", page=1, score=1.0)], "detailed"))
    note = requests[-1][-1]["content"].partition("A program counted this")[2]
    assert len(requests) == 3 and [d for d in ("14 June 2027", "27 June 2027") if d in note] == shown


def test_a_right_date_is_to_be_compared_and_not_unsupported(pipeline):
    def mark(answer):
        check, = pipeline.check_citations(answer, HITS, question="By what date do I have to register?")
        return check.status, check.loose

    assert mark("Registration closes on 29 August 2026, 10 days before the first evening on 8 September 2026 [1].") == ("supported", True)
    assert mark("Registration closes on 28 August 2026, 10 days before the first evening on 8 September 2026 [1].")[0] == "unsupported"


TOURNAMENT = ["Summer tournament\nThe tournament takes place on 12 June 2027.",
              "Registration\nMembers can register until 10 days before the tournament, guests until 4 weeks before it.",
              "Leave\nHolidays have to be requested 3 months ahead."]


def _marks(answer, question):
    source = "\n".join(TOURNAMENT)
    words = counted_words(answer, source, question)
    checks = check_citations(answer, TOURNAMENT, calculated=words)
    loosely_cited(checks, TOURNAMENT, calculated=words)
    return [c.status + (" (loose)" if c.loose else "") for c in checks] + ["no source"] * len(unsourced(answer, TOURNAMENT, calculated=words))


@pytest.mark.parametrize(("answer", "question"), [
    ("Members can register until Wednesday, 2 June 2027 [2].", "Until when can members register?"),  # nothing says what it is counted from
    ("You can register until 2 June 2027, which is 10 days before the tournament on 12 June 2027 [2].", "Until when can I register?"),
    ("- Guests can register until Saturday, 15 May 2027 [2].", "Until when can guests register?"),
    ("You need to ask by Monday, 5 July 2027 [3].", "My holiday starts on 5 October 2027. By when do I have to ask?"),
    ("You need to ask by 5 July [3].", "My holiday starts on 5 October. By when do I have to ask?"),
])
def test_a_date_that_is_counted_right_is_to_be_compared_not_unsupported(answer, question):
    assert _marks(answer, question) == ["supported (loose)"]


@pytest.mark.parametrize(("answer", "question"), [
    ("Members can register until Wednesday, 3 June 2027 [2].", "Until when can members register?"),  # a day off
    ("Members can register until Friday, 2 June 2027 [2].", "Until when can members register?"),  # it is a Wednesday
    ("You can register until 15 May 2027, which is 10 days before the tournament [2].", "Until when can I register?"),  # that is 4 weeks
    ("You need to ask by 5 August 2027 [3].", "My holiday starts on 5 October 2027. By when do I have to ask?"),
    ("You need to ask by 12 March 2027 [3].", "My holiday starts on 5 October 2027. By when do I have to ask?"),  # right from the tournament only
    ("You need to ask by 5 July 2027 [3].", "My holiday starts on 5 October. By when do I have to ask?"),  # which year, nobody said
    ("You can still register on 5 June 2027 [2].", "Can I still register on 5 June 2027?"),
])
def test_other_dates_stay_unsupported(answer, question):
    assert _marks(answer, question) == ["unsupported"]


def test_a_sentence_on_how_a_date_is_counted_needs_no_source_when_it_leads_to_it():
    question = "I pick up the car on 14 August. Until when can I register?"
    right = "Register by 4 August [2]. This is calculated by subtracting 10 days from the pick-up date of 14 August."
    assert "no source" not in _marks(right, question)
    assert "no source" in _marks(right.replace("subtracting 10 days", "subtracting 12 days"), question)
    assert "no source" in _marks(right.replace("Register by 4 August", "Register in time"), question)


def test_a_plain_date_of_a_passage_is_checked_as_before():
    words = counted_words("The tournament takes place on 12 June 2027 [1].", "\n".join(TOURNAMENT), "When is the tournament?")
    assert words("The tournament takes place on 12 June 2027") == set()
    assert _marks("The tournament takes place on 12 June 2027 [1].", "When is the tournament?") == ["supported"]


def _tour(reply, question, text="The choir leaves on 3 June 2027 and comes back on 9 June 2027.\n\nThe second half is due 15 days before departure."):
    return counted_note(reply, question, [Hit(id="a", text=text, source="a.md", page=1, score=1.0)])


def test_a_misread_month_is_put_right():
    question = "When is the second half due?"
    assert "3 June 2027 (departure) - 15 days (before departure) = Wednesday, 19 May 2027" in _tour("3 March 2027 (departure) + 15 days (before departure)", question)
    assert _tour("4 March 2027 (departure) - 15 days", question) == ""  # no such day
    assert _tour("3 March 2026 (departure) - 15 days", question) == ""  # nor such a year
    two = "The choir leaves on 3 June 2027. The second tour starts on 3 October 2027. The second half is due 15 days before departure."
    assert _tour("3 March 2027 (departure) - 15 days", question, two) == ""
    # 3 months before 3 June: counted already, not misread
    assert _tour("3 March 2027 (reminder) - 15 days", question, "The choir leaves on 3 June 2027. The reminder is sent 3 months before. It is due 15 days before that.") == ""


def test_two_periods_in_one_reply_are_the_rules_for_two_cases():
    lease = "Deposit\nThe deposit is paid back 2 months after the lease ends. If there is damage, it is paid back 6 months after the lease ends."
    note = _tour("30 April 2027 (lease end) + 2 months (deposit return) or + 6 months (damage)", "My lease ends on 30 April 2027. When do I get the deposit back?", lease)
    assert "30 June 2027" in note and "30 October 2027" in note


GARDEN = ("Plot 14 is handed over on 22 March 2027. The summer party is on 3 July 2027.\n\nThe deposit is due 5 days before the handover. "
          "The grill is lent out 2 days before the summer party. The key is handed back 3 days before departure.")


def _asked_for_the_day(reply, question, says, text=GARDEN):
    """(the note, the requests) when the model answers `says` to the question on which day the event happens."""
    asked = []
    note = counted_note(reply, question, [Hit(id="a", text=text, source="a.md", page=1, score=1.0)], lambda messages: asked.append(messages[-1]["content"]) or says)
    return note, asked


@pytest.mark.parametrize("reply", ["5 days before the handover (handover) - 5 days (deposit)", "the handover - 5 days", "5 days before the handover",
                                   "3 July 2027 (handover) - 5 days (deposit)", "1 May 2027 (handover) - 5 days"])
def test_a_missing_or_doubtful_start_is_asked_for(reply):
    note, asked = _asked_for_the_day(reply, "When is the deposit due?", "the handover, Plot 14 is handed over => 22 March 2027")
    assert "22 March 2027 (the handover) - 5 days = Wednesday, 17 March 2027" in note
    assert len(asked) == 1 and "The deposit is due some time before the handover" in asked[0] and "5 days" not in asked[0]


@pytest.mark.parametrize("says", ["the handover => none", "the handover => 23 March 2027", "the handover => 22 March 2027 or 3 July 2027", ""])
def test_no_start_is_made_up(says):
    assert _asked_for_the_day("5 days before the handover", "When is the deposit due?", says)[0] == ""


@pytest.mark.parametrize(("reply", "question"), [
    ("3 July 2027 (summer party) - 2 days", "When is the grill lent out?"),  # the day is found in the words of the rule
    ("3 July 2027", "When is the summer party?"),
    ("3 July 2027 (party) - 3 days", "When is the key handed back?"),  # its sentence says what the model calls the day
    ("22 March 2027 - 5 days + 2 days", "When is the deposit due?"),
    ("3 August 2027 - 5 days", "The handover is on 3 August 2027. When is the deposit due?"),
])
def test_the_start_is_not_asked_for_without_need(reply, question):
    assert _asked_for_the_day(reply, question, "the handover => 22 March 2027")[1] == []


def test_a_counted_date_that_the_answer_leaves_out_is_added():
    note, _ = _asked_for_the_day("3 July 2027 (summer party) - 2 days", "When is the grill lent out?", "")
    added = left_out("The grill is lent out 2 days before the party, which is 3 July 2027 [1].", note)
    assert added == "\n\n*(Counted from the passages: 3 July 2027 (summer party) - 2 days = Thursday, 1 July 2027.)*"
    assert unsourced("The grill is lent out 2 days before the summer party [1]." + added, [GARDEN]) == [] and mistakes(added) == []
    assert left_out("It is lent out on 1 July 2027 [1].", note) == left_out("It is lent out on July 1 [1].", note) == ""
    assert left_out("Members until 2 June 2027.", "A program counted this for the question. The passages have a rule for each case") == ""
    assert left_out("It is a Friday.", "") == ""


@pytest.mark.parametrize(("says", "added"), [("Registration closes 10 days before the first evening [1].", True), ("By 29 August 2026 [1].", False),
                                             ("I don't know based on the provided documents.", False)])
def test_the_pipeline_adds_the_date_that_the_answer_leaves_out(pipeline, monkeypatch, says, added):
    def call(request):
        yield "8 September 2026 (first evening) - 10 days (closing)" if "Do not answer the question yet" in request["messages"][-1]["content"] else says

    monkeypatch.setattr(pipeline, "_stream_call", call)
    answer = "".join(pipeline.stream("By what date do I have to register?", HITS, "detailed"))
    assert answer.startswith(says) and ("= Saturday, 29 August 2026.)*" in answer) == added


def test_a_day_that_is_called_something_else_is_doubtful():
    tour = "The choir leaves on 3 June 2027.\n\nIt comes back on 9 June 2027.\n\nThe last rehearsal takes place 3 days before departure."
    note, asked = _asked_for_the_day("9 June 2027 (departure) - 3 days", "When is the last rehearsal?", "departure, the choir leaves => 3 June 2027", tour)
    assert len(asked) == 1 and "= Monday, 31 May 2027" in note
    note, asked = _asked_for_the_day("9 June 2027 (departure) - 3 days", "When is the last rehearsal?", "departure => none", tour)
    assert len(asked) == 1 and "= Sunday, 6 June 2027" in note  # nothing better is known


def test_a_day_that_is_in_no_passage_is_asked_for_before_its_month_is_put_right():
    puppy = "Balu was born on 2 February 2027 and came to our home on 5 April 2027.\n\nThe vet sees him again 10 days after his arrival."
    reply, question = "2 April 2027 (arrival) + 10 days", "When does the vet see Balu again?"
    assert "= Thursday, 15 April 2027" in _asked_for_the_day(reply, question, "his arrival, he came to our home => 5 April 2027", puppy)[0]
