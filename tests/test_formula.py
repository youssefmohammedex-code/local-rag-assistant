"""Amounts that have to be calculated from the passages (rag/formula.py), and how their results are marked."""

import dataclasses

import pytest

from rag.formula import PROMPT, may_calculate, with_note, worked_out_note
from rag.store import Hit
from rag.sums import calculated, halfway, mistakes

PRICES = "Prices\nDinner costs 46 euros per guest and drinks 21 euros per guest. A deposit of 20% is due. The hall costs 1,450 euros."
HITS = [Hit(id="a", text=PRICES, source="a.md", page=1, score=1.0)]


@pytest.mark.parametrize("reply, result", [
    ("46 + 21", "46 + 21 = 67."), ("46 euros + 21 euros = 68", "46 euros + 21 euros = 67."), ("20% * 1,450", " = 290."), ("1450 * 0.2", "1450 * 0.2 = 290."), ("1450 * 0.8", "1450 * 0.8 = 1,160."),
    ("(1 - 20%) * 1450", "= 1,160."), ("(46 + 21) * 60", "= 67 * 60 = 4,020."), ("(46 + 21) * 2", "= 134."), ("`46 × 12`", "46 × 12 = 552."),
])
def test_a_calculation_with_numbers_from_the_passages_is_done(reply, result):
    assert result in worked_out_note(reply, "What do dinner and drinks cost for two guests, or for 60?", HITS)


@pytest.mark.parametrize("reply, result", [
    ("240 (euros a year) / 2", "240 (euros a year) / 2 = 120."), ("(240 (yearly rent without water)) * 0.5", "= 120."), ("15 (euros per hour) * 4 (hours missing)", "15 (euros per hour) * 4 (hours missing) = 60."),
    ("24 (euros, for the first 3 days) * 3 (days) + 16 (from day 4 on) * 2 (days)", "16 (from day 4 on) * 2 (days) = 72 + 32 = 104."), ("15 * 9", ""), ("240 (yearly rent)", ""),
])
def test_numbers_can_be_named_or_follow_from_the_question(reply, result):
    text = "The rent is 240 euros a year. The deposit is half a year's rent. 12 hours of work a year, 15 euros for each missing one. Skis 24, from day 4 on 16. 3 days."
    note = worked_out_note(reply, "I worked 8 hours. What do 5 days cost for 2 people?", [dataclasses.replace(HITS[0], text=text)])
    assert result in note if result else note == ""


@pytest.mark.parametrize("reply", ["NONE", "None.", "", "46", "46 + 99", "1450 * 0.3", "1450 - 20%", "46 / 0", "The passages do not say it.", "46 + x", "21 - 46", "__import__('os')"])
def test_other_replies_are_not_used(reply):
    assert worked_out_note(reply, "What do dinner and drinks cost?", HITS) == ""


def test_names_can_start_with_a_number():
    assert "0.8 (20% discount) = 1,160." in worked_out_note("1450 (euros for the hall) * 0.8 (20% discount)", "What does the hall cost?", HITS)


def test_a_difference_the_wrong_way_round():
    assert "21 (drinks) - 46 (dinner) = -25, so the difference is 25." in worked_out_note("21 (drinks) - 46 (dinner)", "How much cheaper are the drinks?", HITS)
    assert "21 - 2 * 46 = 21 - 92 = -71, so the difference is 71." in worked_out_note("21 - 2 * 46", "What do I save with drinks instead of 2 dinners?", HITS)
    assert worked_out_note("21 - 46", "What do dinner and drinks cost?", HITS) == ""


def test_long_names_are_left_out():
    assert "question: 46 + 21 = 67." in worked_out_note(f"46 ({'very ' * 80}nice dinner) + 21 (drinks)", "What do dinner and drinks cost?", HITS)


@pytest.mark.parametrize("steps, parts", [
    ("18 * 75 + 600 - (1120 + 240 + 315 + 45)", "1,350 + 600 - 1,720"), ("(54 + 38) - 60", "92 - 60"), ("(24 + 3) * 2", "27 * 2"), ("20% * 1450 + 1", "290 + 1"),
    ("24 + 3", ""), ("19 * 24", ""), ("(38 + 96)", ""), ("46", ""), ("", ""), ("1 + (2", ""), ("1 + 2 / 0", ""),
    ("23 + 19 / 24", ""),  # 0.79 would be rounded
])
def test_the_step_before_the_result(steps, parts):
    assert halfway(steps) == parts


def test_only_questions_for_an_amount():
    assert may_calculate("What do dinner and drinks cost per guest?", HITS) and may_calculate("How much is left?", HITS)
    assert not may_calculate("Who is the landlord?", HITS) and not may_calculate("When is dinner?", HITS)
    assert not may_calculate("What is the total cost?", [*HITS, dataclasses.replace(HITS[0], note="worked out")])  # a table: done already
    assert not may_calculate("How much is dinner?", [dataclasses.replace(HITS[0], text="Dinner is included.")])


def test_the_note_stands_before_the_question():
    assert with_note("passages\n\nQuestion: q\n\nrules", "note", "Question: q") == "passages\n\nnote\n\nQuestion: q\n\nrules"
    assert with_note("passages\n\nQuestion: q", "", "Question: q") == "passages\n\nQuestion: q"


def test_the_pipeline_asks_for_the_calculation_first(pipeline, monkeypatch):
    prompts = []

    def call(request):
        prompts.append(request["messages"][1]["content"])
        yield "46 + 21" if prompts[-1].endswith(PROMPT) else "Together 67 euros [1]."

    monkeypatch.setattr(pipeline, "_stream_call", call)
    question = "What do dinner and drinks cost per guest?"
    assert "".join(pipeline.stream(question, HITS, "detailed")) == "Together 67 euros [1]."
    assert len(prompts) == 2 and "46 + 21 = 67." in prompts[1] and prompts[1].index("46 + 21 = 67.") < prompts[1].index(f"Question: {question}")
    shared = prompts[0].index("Question:")
    assert prompts[0][:shared] == prompts[1][:shared]  # Ollama reads the passages once
    prompts.clear()
    list(pipeline.stream("Who cooks dinner?", HITS, "detailed"))
    assert len(prompts) == 1


def test_right_results_are_known():
    assert calculated("- 46 * 60 = 2,760 euros [1].", PRICES, "What does dinner cost for 60 guests?") == {"60", "2,760"}
    assert calculated("The hall costs 1,450 euros, dinner 46 euros. Together, that is 1,496 euros [1].", PRICES) == {"1,496"}
    assert calculated("- Dinner: 46 euros\n- Drinks: 21 euros\n\nThat is 67 euros.", PRICES) == {"67"}
    assert calculated("46 + 21 = 67. 67 * 60 = 4,020", PRICES, "for 60 guests") == {"67", "60", "4,020"}
    assert calculated("46 + 21 = 68 euros [1].", PRICES) == set()
    assert calculated("46 + 30 = 76 euros [1].", PRICES) == set()  # where is the 30 from?
    assert calculated("Dinner costs 47 euros.", PRICES) == set()


@pytest.mark.parametrize("answer, results", [
    ("Dinner costs 575 euros. This is calculated by dividing the 46 euros by 2.", set()),
    ("The hall costs 120.83 euros a month. This is calculated by dividing the price (1,450 euros) by the 12 months.", {"120.83"}),
    ("It is 725 euros a year, 1,450 euros divided by 2 [1].", {"725"}),
    ("It is 552 euros, calculated by multiplying the 46 euros by 12.", {"552"}),
    ("They pay 25 euros. This is calculated by subtracting the 21 euros for drinks from the 46 euros [1].", {"25"}),
    ("The deposit is 290 euros, which is 20% of the price of 1,450 euros [1].", {"290"}),
    ("There are 1,475 euros left. This is calculated by adding 1,450 euros and 46 euros, and then subtracting 21 euros.", {"1,475"}),
    ("It is 67 euros, calculated by adding 46 euros and 21 euros.", {"67"}),
    ("It is 97 euros, calculated by adding 46 euros, 21 euros and 30 euros.", set()),
])
def test_results_explained_in_words(answer, results):
    assert {n for n in calculated(answer, PRICES, "over 12 months, for 2")} - {"12"} == results


def test_adding_and_subtracting_is_not_one_long_sum():
    line = "There are 1,475 euros left. This is calculated by adding 1,450 euros and 46 euros, and then subtracting 21 euros."
    assert mistakes(line) == []


def test_a_right_result_is_to_be_compared_and_not_unsupported(pipeline):
    def mark(answer):
        check, = pipeline.check_citations(answer, HITS, question="What do dinner and drinks cost per guest?")
        return check.status, check.loose

    assert mark("Dinner and drinks cost 46 + 21 = 67 euros per guest [1].") == ("supported", True)
    assert mark("Dinner and drinks cost 46 + 21 = 68 euros per guest [1].")[0] == "unsupported"
    assert mark("Dinner costs 46 euros per guest [1].") == ("supported", False)
