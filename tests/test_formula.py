"""Amounts that have to be calculated from the passages (rag/formula.py), and how their results are marked."""

import dataclasses

import pytest

from rag.formula import PROMPT, SETTLED, may_calculate, shown_below, with_note, worked_out_note
from rag.store import Hit
from rag.sums import TWICE, calculated, calculated_again, halfway, mistakes
from rag.unsourced import note, summed, unsourced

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
    assert "".join(pipeline.stream(question, HITS, "detailed")) == "Together 67 euros [1].\n\n*(Calculated from the passages: 46 + 21 = 67.)*"
    assert len(prompts) == 2 and "46 + 21 = 67." in prompts[1] and prompts[1].index("46 + 21 = 67.") < prompts[1].index(f"Question: {question}")
    shared = prompts[0].index("Question:")
    assert prompts[0][:shared] == prompts[1][:shared]  # Ollama reads the passages once
    prompts.clear()
    list(pipeline.stream("Who cooks dinner?", HITS, "detailed"))
    assert len(prompts) == 1


def test_right_results_are_known():
    assert calculated("- 46 * 60 = 2,760 euros [1].", PRICES, "What does dinner cost for 60 guests?") == {"60", "2760"}
    assert calculated("The hall costs 1,450 euros, dinner 46 euros. Together, that is 1,496 euros [1].", PRICES) == {"1496"}
    assert calculated("- Dinner: 46 euros\n- Drinks: 21 euros\n\nThat is 67 euros.", PRICES) == {"67"}
    assert calculated("46 + 21 = 67. 67 * 60 = 4,020", PRICES, "for 60 guests") == {"67", "60", "4020"}
    assert calculated("46 + 21 = 68 euros [1].", PRICES) == set()
    assert calculated("46 + 30 = 76 euros [1].", PRICES) == set()  # where is the 30 from?
    assert calculated("Dinner costs 47 euros.", PRICES) == set()


@pytest.mark.parametrize("answer, results", [
    ("Dinner costs 575 euros. This is calculated by dividing the 46 euros by 2.", set()),
    ("The hall costs 120.83 euros a month. This is calculated by dividing the price (1,450 euros) by the 12 months.", {"120.83"}),
    ("It is 725 euros a year, 1,450 euros divided by 2 [1].", {"725", "2"}),
    ("It is 552 euros, calculated by multiplying the 46 euros by 12.", {"552"}),
    ("They pay 25 euros. This is calculated by subtracting the 21 euros for drinks from the 46 euros [1].", {"25"}),
    ("The deposit is 290 euros, which is 20% of the price of 1,450 euros [1].", {"290"}),
    ("There are 1,475 euros left. This is calculated by adding 1,450 euros and 46 euros, and then subtracting 21 euros.", {"1475"}),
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


@pytest.mark.parametrize("answer, results", [
    ("Therefore, 46 + 21 = 67 euros.", {"67"}), ("Net price = 1,450 - 46 = 1,404 euros", {"1404"}), ("46 + 21 = 67, 46 * 21 = 900", {"67"}),
    (r"\[ \frac{1,450 \text{ euros}}{2 \text{ halls}} = 725 \text{ euros} \]", {"725", "2"}),
    ("46 (per guest) * 60 (guests) * 0.8 (20% off for groups of 8) = 2,208", {"60", "0.8", "80", "2208"}),
    ("With 20% off: 1,450 * 0.8 = 1,160 euros", {"0.8", "80", "1160"}),
    ("46 * 21 + 20 = 966 + 20 = 986", {"966", "986"}), ("1450 + 46 - 21 = 1496 - 21 = 1475", {"1496", "1475"}), ("46 + 21 = 67 + 20 = 87", set()),
    ("The hall costs 1450 euros.", set()),  # 1,450 in the passages
])
def test_other_ways_to_write_a_calculation(answer, results):
    assert calculated(answer, PRICES, "for 2, or 60") - {"2"} == results - {"2"}


QUESTION = "What do dinner and drinks cost for 60 guests?"
NOTED = worked_out_note("(46 (dinner) + 21 (drinks)) * 60 (guests)", QUESTION, HITS)


def test_the_calculation_is_shown_below_an_answer_that_gives_only_the_result():
    added = shown_below("They cost 4,020 euros [1].", NOTED, QUESTION, HITS)
    assert added == "\n\n*(Calculated from the passages: (46 (dinner) + 21 (drinks)) × 60 (guests) = 67 × 60 = 4,020.)*"
    answer = "They cost 4,020 euros [1]." + added
    assert calculated(answer, PRICES, QUESTION) >= {"4020", "60"} and calculated_again(answer) == answer
    assert unsourced(answer, [PRICES]) == []  # the program's own line isn't judged
    assert shown_below("46 + 21 = 67, and 67 * 60 = 4,020 euros [1].", NOTED, QUESTION, HITS) == ""  # shown already
    assert shown_below("They cost 2,760 euros [1].", NOTED, QUESTION, HITS) == ""  # the model decided that the calculation doesn't fit
    assert shown_below("They cost 4,020 euros [1].", "", QUESTION, HITS) == ""
    assert "4,020" in shown_below("They cost 4020.00 euros.", NOTED, QUESTION, HITS)
    assert "4,020" in shown_below("They cost 3,000 + 1,020 = 4,020 euros.", NOTED, QUESTION, HITS)  # where is the 3,000 from?
    elsewhere = [dataclasses.replace(HITS[0], text=f"{PRICES} The band costs 67 euros.")]  # the same number, for something else
    noted = worked_out_note("46 + 21", "What do dinner and drinks cost?", elsewhere)
    assert shown_below("They cost 67 euros.", noted, "What do dinner and drinks cost?", elsewhere) == "\n\n*(Calculated from the passages: 46 + 21 = 67.)*"
    assert shown_below("46 + 21 = 67 euros.", noted, "What do dinner and drinks cost?", elsewhere) == ""


def test_a_right_sum_without_a_source_is_not_called_made_up():
    def kinds(answer):
        own = unsourced(answer, [PRICES])
        return own, summed(own, [PRICES], QUESTION, calculated(answer, PRICES, QUESTION))

    right = "So 60 guests pay 67 * 60 = 4,020 euros for dinner and drinks together."
    assert kinds(f"46 + 21 = 67 [1]. {right}") == ([right], [right])
    wrong = right.replace("4,020", "4,200")
    assert kinds(f"46 + 21 = 67 [1]. {wrong}") == ([wrong], [])
    invented = "The 67 euros include flowers, music, a photographer and parking."
    assert kinds(f"46 + 21 = 67 [1]. {invented}") == ([invented], [])


def test_what_is_said_about_sums():
    assert "made it up" in note(["a"]) and "calculated" not in note(["a"])
    assert "made" not in note(["a", "b"], ["a", "b"]) and "Check that they are the right ones" in note(["a"], ["a"])
    assert note(["a", "b"], ["b"]).startswith("One sentence names no source") and "calculated" in note(["a", "b"], ["b"])


def test_a_sum_from_two_passages_cites_no_wrong_one(pipeline):
    hits = [dataclasses.replace(HITS[0], text="Prices\nDinner costs 46 euros per guest."), dataclasses.replace(HITS[0], id="b", text="Bar\nDrinks cost 21 euros per guest.")]
    check, = pipeline.check_citations("Together, dinner and drinks cost 46 + 21 = 67 euros per guest [1].", hits, question="What do dinner and drinks cost per guest?")
    assert (check.status, check.loose) == ("supported", True)
    check, = pipeline.check_citations("Together, dinner and drinks cost 46 + 21 = 76 euros per guest [1].", hits, question="What do dinner and drinks cost per guest?")
    assert check.status != "supported"


@pytest.mark.parametrize("answer, twice", [
    ("They cost 67 euros. With service, 67 + 5 = 72 euros.", False),  # it goes on from the result
    ("They cost 67 euros [1]. But drinks are free, so 46 + 0 = 46.", False), ("They cost 67 euros [1]. But two drink, so 46 + 21 * 2 = 88.", True),
    ("They cost 67 euros [1]. But two drink, so 46 + 21 * 2 = 89.", False),  # wrong, and marked as that
    ("They cost 88 euros [1]: 46 + 21 * 2 = 88.", False),  # the model found that the calculation doesn't fit
])
def test_an_answer_with_two_results_says_so(answer, twice):
    added = shown_below(answer, worked_out_note("46 + 21", "What do dinner and drinks cost?", HITS), "What do dinner and drinks cost?", HITS)
    assert added.endswith(TWICE) == twice
    if twice:
        assert "46 + 21 = 67.)*" in added and unsourced(added.strip(), [h.text for h in HITS]) == [] and calculated_again(answer + added) == answer + added


def test_a_price_is_not_taken_for_the_result():
    noted = worked_out_note("46 + 0 (child)", "What do two dinners cost?", HITS)
    assert shown_below("Dinner costs 46 euros, so 46 + 46 = 92 euros [1].", noted, "What do two dinners cost?", HITS) == ""


def test_an_answer_against_checked_conditions_gets_the_calculation_below():
    question = "What do two adults and a child pay for dinner?"
    note, other = worked_out_note("46 * 2 + 0 (child, free)", question, HITS), "They pay 46 + 46 + 7 = 99 euros [1]."
    assert shown_below(other, note, question, HITS) == ""
    assert shown_below(other, note + SETTLED, question, HITS) == f"\n\n*(Calculated from the passages: 46 × 2 + 0 (child, free) = 92 + 0 = 92.)*\n\n{TWICE}"
    assert shown_below("The passages do not say it.", note + SETTLED, question, HITS) == ""
