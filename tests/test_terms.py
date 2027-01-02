"""Conditions of a price that a calculation leaves out (rag/terms.py)."""

import pytest

from rag.formula import PROMPT, worked_out_note
from rag.store import Hit
from rag.sums import months_charged
from rag.terms import (
    applying,
    by_period,
    conditions,
    minded,
    reasons,
    settled,
    without_discount_of_others,
    without_free_child,
    without_free_months,
)

POOL = """Prices

A ticket costs 8 euros for adults and 5 euros for children. Children under 4 get in for free. Groups of ten or more get 10% off the tickets.

Towels cost 3 euros a day. From the third day on, towels cost 1 euro a day. Students get 2 euros off.

The course costs 40 euros a month. No fee is charged in July and August."""
HITS = [Hit(id="a", text=POOL, source="pool.md", page=1, score=1.0), Hit(id="b", text="Dogs\nDogs are free on Sundays. A dog costs 8 euros.", source="dogs.md", page=1, score=0.9)]


def test_conditions_near_the_numbers_are_found():
    found = conditions("8 (adults) * 2 + 5 (child)", "What do two adults and a 3-year-old child pay for tickets?", HITS)
    assert found == ["Children under 4 get in for free."]  # no dogs: another document
    assert conditions("99 + 98", "What do tickets cost?", HITS) == [] and conditions("8 + 5", "What do tickets cost?", []) == []


@pytest.mark.parametrize("calculation, question, rule, asked", [
    ("3 * 5", "What do towels cost for five days?", "From the third day on", False),  # code divides the days
    ("3 * 2", "What do towels cost for two days?", "From the third day on", False),
    ("3 * 2 + 1 * 3", "What do towels cost for five days?", "From the third day on", False),  # it is in the calculation
    ("3 * 2", "What do towels cost a student?", "Students", True), ("3 * 2", "What do two towels cost?", "Students", False),
    ("8 * 12 * 0.9", "What do tickets cost for 12 people?", "Groups", False),
    ("3 * 2 - 2", "What do towels cost a student for two days?", "Students", False),  # taken off already
    ("40 * 12", "What does the course cost in a whole year?", "No fee", False),  # code takes the months off
    ("40 * 2", "What does the course cost in June and July?", "No fee", True),
])
def test_what_code_can_decide_is_not_asked(calculation, question, rule, asked):
    assert any(r.startswith(rule) for r in conditions(calculation, question, HITS)) == asked


@pytest.mark.parametrize("calculation, question, result", [
    ("40 (euros) * 12 (months)", "What does the course cost in a whole year?", "40 (euros) * 10 (months)"), ("40 * 12", "What does it cost a year?", "40 * 10"),
    ("12 (months) * 40 + 8", "What do the course for 12 months and a ticket cost?", "10 (months) * 40 + 8"),
    ("40 * 12", "What does the course cost for 12 people?", "40 * 12"), ("40 * 12 (people)", "What does it cost a year?", "40 * 12 (people)"),
    ("40 * 12", "What does a year from May on cost?", "40 * 12"),  # a month is named: the model's own calculation stays
])
def test_months_without_a_fee_are_taken_off_a_year(calculation, question, result):
    assert without_free_months(calculation, question, HITS) == result


@pytest.mark.parametrize("question, asked", [
    ("What does a ticket cost for my daughter?", True), ("What do a mother and her 3-year-old pay?", True), ("My son is 3, what does he pay?", True), ("What do two adults pay?", False),
    ("What does a 30-year-old pay?", False),
])
def test_who_is_a_child(question, asked):
    assert ("Children under 4 get in for free." in conditions("8 * 2", question, HITS)) == asked


@pytest.mark.parametrize("sentence, result", [
    ("Towels are free in May.", "40 * 12"), ("No fee is charged for the sauna in May.", "40 * 12"), ("The course is free in May.", "40 * 11"), ("No monthly fee is charged in May.", "40 * 11"),
])
def test_a_month_without_a_fee_for_something_else(sentence, result):
    hits = [Hit(id="a", text=f"The course costs 40 euros a month. {sentence}", source="a.md", page=1, score=1.0)]
    assert without_free_months("40 * 12", "What does the course cost in a whole year?", hits) == result


@pytest.mark.parametrize("question, asked", [
    ("What do tickets cost for twelve people?", True), ("What do tickets cost for 9 people?", False), ("What do tickets cost for 7 adults and 4 children?", True), ("What do tickets cost for our class?", True),
    ("What do two tickets cost?", False),
])
def test_a_group_has_to_be_large_enough(question, asked):
    assert ("Groups of ten or more get 10% off the tickets." in conditions("8 * 2", question, HITS)) == asked


def test_only_months_that_are_named_one_by_one():
    assert months_charged("No fee is charged in July and August.") == {10.0} and months_charged("Lessons are free in May.") == {11.0}
    for text in ("No fee is charged from June to August.", "The fee is due in July.", "No fee is charged until May.", "No fee is charged."):
        assert months_charged(text) == set()


def test_the_model_says_which_conditions_apply():
    asked = []

    def ask(messages):
        asked.append(messages)
        return "1: yes, a member is named\n2: no, not ten\n7: yes"

    assert applying("What does a member pay?", ["Members get in for free.", "Groups get 10% off."], ask) == ["Members get in for free."]
    assert asked[0][0]["role"] == "system" and asked[0][-1]["content"].endswith("1. Members get in for free.\n2. Groups get 10% off.")


def test_ages_are_compared_by_code():
    asked = []
    young, old, both = "Children under 4 get in for free.", "People over 65 pay 6 euros.", "Children between 4 and 15 pay 5 euros, younger children are free."

    def ask(messages):
        asked.append(messages[-1]["content"])
        return "1: yes"

    assert applying("What does a 3-year-old pay?", [young, old], ask) == [young] and applying("What does my mother pay? She is 70.", [young, old], ask) == [old] and not asked
    assert applying("What does a 4-year-old pay?", [young], ask) == []  # 4 is not under 4
    assert applying("What does a 3-year-old pay?", [young, "Members pay half."], ask) == [young, "Members pay half."] and "Children" not in asked[0]
    assert applying("What does a 3-year-old pay?", [both], ask) == [both] and len(asked) == 2  # the rule has a part for younger children


def test_the_calculation_is_written_again_only_if_one_applies():
    more = []

    def again(text):
        more.append(text)
        return "8 * 2"

    question = "What do two adults and my daughter pay for tickets?"  # of what age?
    assert minded("8 * 2 + 5", question, HITS, lambda messages: "1: yes\n2: no", again) == "8 * 2" and "Children under 4 get in for free." in more[0]
    assert minded("8 * 2 + 5", question, HITS, lambda messages: "1: no\n2: no", again) == "8 * 2 + 5" and len(more) == 1
    assert minded("8 * 2 + 5", question, HITS, lambda messages: "1: yes", lambda text: "") == "8 * 2 + 5"


@pytest.mark.parametrize("calculation, question, said", [
    ("3 * 5", "What do towels cost for five days?", "So of the 5 days, 2 have the first price and 3 have the price of this rule."),
    ("3 * 3 + 1 * 2", "What do towels cost for 5 days?", "So of the 5 days, 2 have"), ("3 * 3", "What do towels cost for three days?", "2 have the first price and 1 has the price"),
    ("3 (euros) * 2 (days) + 1 * 3 (days)", "What do towels cost for five days?", ""), ("3 * 2", "What do towels cost for two days?", ""),
    ("8 * 5", "What do tickets cost for five days?", ""), ("3 * 5", "What do towels cost?", ""),
])
def test_days_are_divided_by_a_price_that_changes(calculation, question, said):
    asked = []

    def again(text):
        asked.append(text)
        return "3 * 2 + 1 * 3 + 8" if "5 days" in text else "3 * 2 + 1 * 1 + 8"

    more = question.replace("?", " with a ticket?")  # so that code can't write all of it
    new = minded(calculation, more, HITS, lambda messages: "", again)
    assert (new != calculation) == bool(said) == bool(asked) and said in "".join(asked)
    assert minded(calculation, more, HITS, lambda messages: "", lambda text: "3 * 5 + 1") == calculation  # still not divided: the first one stays


@pytest.mark.parametrize("calculation, question, written", [
    ("3 * 5", "What do towels cost for five days?", "3 (per day at first) * 2 (days) + 1 (per day from then on) * 3 (days)"), ("3 * 2 + 1", "How much is it to hire towels for two days?", "3 (per day) * 2 (days)"),
])
def test_code_writes_the_calculation_of_one_thing(calculation, question, written):
    def never(text):
        raise AssertionError("the model is not asked")

    assert minded(calculation, question, HITS, lambda messages: "", never) == written


@pytest.mark.parametrize("text, first", [
    ("Skis cost 24 euros a day, boots cost 11 euros a day. From the fourth day on, skis cost 16 euros a day.", "24 (per day at first) * 3 (days) + 16 (per day from then on) * 2 (days)"),
    ("Skis cost 24 euros a day, 16 euros a day from the fourth day on.", ""), ("Skis cost 24 euros or 28 euros a day. From the fourth day on, skis cost 16 euros a day.", ""),
    ("Skis cost 24 euros a day. Skis cost 28 euros a day in winter. From the fourth day on, skis cost 16 euros a day.", ""),
])
def test_the_first_price_has_to_be_clear(text, first):
    hits = [Hit(id="a", text=text, source="a.md", page=1, score=1.0)]
    assert by_period("24 * 4 + 16", "What do skis cost for five days?", hits, lambda said: "") == (first or "24 * 4 + 16")


@pytest.mark.parametrize("calculation, question, rule, result", [
    ("14 (adult) * 2 + 9 (child)", "What do two adults and a 4-year-old pay?", "Children under 6 climb for free.", "14 (adult) * 2 + 0 (child, free)"),
    ("14 (adult) * 2 + 9 (child)", "What do two adults and a 7-year-old pay?", "Children under 6 climb for free.", "14 (adult) * 2 + 9 (child)"),
    ("14 (adult) * 2 + 9 (child)", "What do two adults and a 4-year-old pay?", "Children under 6 pay half.", "14 (adult) * 2 + 9 (child)"),
    ("14 (adult) * 2 + 9 * 2", "What do two adults, a 4-year-old and a 9-year-old pay?", "Children under 6 climb for free.", "14 (adult) * 2 + 9 * 2"),
    ("14 (adult) + 5 (hat, for the child + adult) + 9 (child)", "What do I and my son pay? He is 4.", "Entry is free for children under 6.", "14 (adult) + 5 (hat, for the child + adult) + 0 (child, free)"),
])
def test_a_child_that_is_free(calculation, question, rule, result):
    assert without_free_child(calculation, question, [rule]) == result


ROOMS = [Hit(id="a", text="A small room costs 60 euros a month. From the seventh month on, a small room costs 45 euros a month. A large room costs 110 euros a month.", source="a.md", page=1,
             score=1.0)]


@pytest.mark.parametrize("calculation, question, said, new, used", [
    ("110 * 7 + 45", "What does a large room cost for eight months?", "does not apply", "110 * 8", True), ("110 * 7 + 45", "What does a large room cost for eight months?", "does not apply", "110 + 45", False),
    ("60 * 4 + 45", "What do a small room and a van cost for five months?", "does not apply", "60 * 5", True), ("60 * 5", "What does a small room cost for five months?", "", "", False),
    ("60 * 7 + 45 * 1", "What do a small room and a van cost for eight months?", "6 have the first price and 2 have", "60 * 6 + 45 * 2", True), ("110 * 8", "What does a large room cost for eight months?", "", "", False),
    ("60 * 7 + 45 * 1", "What does a room cost for eight months?", "", "", False),  # which room?
])
def test_a_later_price_is_used_only_for_what_it_is_for(calculation, question, said, new, used):
    asked = []
    result = by_period(calculation, question, ROOMS, lambda text: asked.append(text) or new)
    assert result == (new if used else calculation) and bool(asked) == bool(said) and said in "".join(asked)


def test_a_rule_in_one_sentence_with_the_first_price():
    hits = [Hit(id="a", text="A rowing boat costs 32 euros a day, from the fourth day on 20 euros a day.", source="a.md", page=1, score=1.0)]
    assert by_period("32 * 4 + 20 * 1", "What does a rowing boat cost for five days?", hits, lambda text: "") == "32 (per day at first) * 3 (days) + 20 (per day from then on) * 2 (days)"


def test_days_that_are_free_from_some_day_on():
    hits = [Hit(id="a", text="A bike costs 9 euros a day. From the fourth day on, the bike is free.", source="a.md", page=1, score=1.0)]
    assert minded("9 * 6", "What does a bike cost for six days?", hits, lambda messages: "", lambda text: "") == "9 (per day at first) * 3 (days)"


def test_the_pipeline_answers_with_the_better_calculation(pipeline, monkeypatch):
    requests = []

    def call(request):
        last = request["messages"][-1]["content"]
        requests.append(last)
        if last.endswith(PROMPT):
            yield "8 (adult) * 2 + 5 (child)"
        else:
            yield "They pay 16 euros [1]."

    monkeypatch.setattr(pipeline, "_stream_call", call)
    answer = "".join(pipeline.stream("What do two adults and a 3-year-old child pay for tickets?", HITS[:1], "detailed"))
    assert answer == "They pay 16 euros [1].\n\n*(Calculated from the passages: 8 (adult) × 2 + 0 (child, free) = 16 + 0 = 16.)*"
    assert len(requests) == 2 and "8 (adult) * 2 + 0 (child, free) = 16 + 0 = 16. Compare" in requests[-1] and "= 21" not in requests[-1]
    assert requests[-1].endswith("\n\nChildren under 4 get in for free (3 is under 4).")


CLUB = [Hit(id="a", text="Parking costs 3 euros an hour. The first hour is free.\nCourses cost 74 euros a month. The second child of a family pays half.\nVisitors aged 65 or older pay 6 euros, "
            "children between 6 and 12 pay 4 euros, adults 9 euros.\nBags of 10 or more kilos cost 3 euros. Skates cost 6 euros a day. From the third day on, skates cost 4 euros a day.",
            source="a.md", page=1, score=1.0)]


@pytest.mark.parametrize("calculation, question, said", [
    ("3 * 3", "What does it cost to park for four hours?", "The first hour is free (so 3 of the 4 hours are charged)."), ("3 * 4", "What does it cost to park for four hours?", ""),
    ("6 * 2 + 4 * 3", "What do skates cost for five days?", ""),
    ("9 + 4", "What do an adult and an 8-year-old pay?", "(8 is between 6 and 12)."), ("9 + 6", "What do an adult and a 65-year-old visitor pay?", "(65 is 65 or older)"),
    ("9 + 9", "What do two adults pay?", ""), ("99", "What does an 8-year-old pay?", ""),
])
def test_what_code_compared_is_said_in_the_request(calculation, question, said):
    found = reasons(calculation, question, CLUB)
    assert said in found if said else found == ""


def test_a_rule_that_does_not_apply_says_so_first():
    assert reasons("8 * 2 + 5", "What do two adults and a 4-year-old pay?", HITS) == '4 is not under 4, so this is not for them: "Children under 4 get in for free."'


@pytest.mark.parametrize("calculation, question, result", [
    ("3 (towel) * 2 - 2 (student discount)", "What do towels cost for two days?", "3 (towel) * 2"), ("3 (towel) - 2 (student discount) + 8 (ticket)", "What do a towel and a ticket cost?", "3 (towel) + 8 (ticket)"),
    ("3 (towel) - 2 (student discount)", "What does a towel cost a student?", "3 (towel) - 2 (student discount)"), ("8 (ticket) - 2 (voucher)", "What does a ticket cost with my voucher?", "8 (ticket) - 2 (voucher)"),
    ("3 (towel) - 2 (student discount) * 2", "What do towels cost?", "3 (towel) - 2 (student discount) * 2"),
])
def test_a_discount_for_others_is_left_out(calculation, question, result):
    assert without_discount_of_others(calculation, question, HITS) == result


@pytest.mark.parametrize("calculation, question, sure", [
    ("8 * 2 + 0 (child, free)", "What do two adults and a 3-year-old pay?", True), ("8 * 2 + 5 (child)", "What do two adults and a 3-year-old pay?", False),
    ("8 * 2 + 5 (child)", "What do two adults and a 4-year-old pay?", True), ("8 * 2 + 0", "What do two adults and a 4-year-old pay?", False), ("8 * 2 + 5", "What do two adults and a child pay?", False),
    ("3 * 2 + 1 * 3", "What do towels cost for five days?", True), ("3 * 4 + 1", "What do towels cost for five days?", False), ("3 * 2 + 1 * 3 + 5", "What do towels for five days and a ticket cost a 3-year-old?", False),
])
def test_when_code_is_sure_of_the_conditions(calculation, question, sure):
    assert settled(calculation, question, HITS) == sure


@pytest.mark.parametrize("rule, fits", [
    ("Riders under 16 pay 19 euros.", True), ("Groups under 20 pay 19 euros.", None), ("Parcels under 16 kilos cost 4 euros.", None), ("Orders over 10 euros are free.", None), ("Seniors over 60 pay less.", False),
])
def test_whose_age_a_rule_is_about(rule, fits):
    def ask(messages):
        raise AssertionError("asked")

    if fits is None:
        with pytest.raises(AssertionError, match="asked"):
            applying("What does a 14-year-old pay?", [rule], ask)
    else:
        assert applying("What does a 14-year-old pay?", [rule], ask) == ([rule] if fits else [])


def test_a_price_for_an_age_is_looked_up_without_another_sign():
    hall = [Hit(id="a", text="An hour costs 12 euros for adults and 8 euros for children. Children under 7 jump for 5 euros an hour.", source="a.md", page=1, score=1.0)]
    assert conditions("8 * 2", "What do two hours cost for a 5-year-old?", hall) == ["Children under 7 jump for 5 euros an hour."]
    assert conditions("8 * 2", "What do two hours cost for a 7-year-old?", hall) == [] and not settled("8 * 2", "What do two hours cost for a 5-year-old?", hall)
    assert settled("5 * 2", "What do two hours cost for a 5-year-old?", hall) and settled("8 * 2", "What do two hours cost for a 7-year-old?", hall)


def test_the_second_child_pays_half():
    more = []
    minded("74 * 2 / 2", "What do two children of a family pay for the courses per month?", CLUB, lambda messages: "1: yes", lambda text: more.append(text) or "")
    assert "pays half (so of these two, one pays the full price and one pays half)." in more[0]


def test_a_year_with_fewer_months_is_a_known_number():
    assert "40 * 10 = 400." in worked_out_note("40 * 10", "What does the course cost in a whole year?", HITS)
    assert "8 * 7 = 56." in worked_out_note("8 * 7", "What does a ticket a day cost in a week?", HITS) and worked_out_note("8 * 7", "What do tickets cost?", HITS) == ""
