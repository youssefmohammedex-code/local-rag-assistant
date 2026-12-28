"""Two groups of a table compared: "How many more trips went to Oslo than to Lima?" (rag.compared)."""

import pytest

from rag.compared import compared_shown, may_compare
from rag.extremes import FullTable

TRIPS = FullTable("trips.md", 1, "Business trips", ["Trip", "City", "Transport", "Cost", "Days", "Year"], [
    ["T1", "Oslo", "Train", "$100", "2", "2021"], ["T2", "Oslo", "Plane", "$300", "4", "2021"], ["T3", "Lima", "Plane", "$400", "9", "2022"],
    ["T4", "Lima", "Plane", "$700", "8", "2022"], ["T5", "Cairo", "Plane", "$500", "3", "2022"], ["T6", "Oslo", "Train", "$200", "1", "2022"],
    ["T7", "Lima", "Train", "$600", "7", "2021"], ["T8", "Oslo", "Plane", "$200", "5", "2022"]])
PLANS = FullTable("plans.md", 1, "Plans", ["Plan", "Price"], [["Basic", "$5"], ["Pro", "$12"], ["Team", "$30"], ["Max", "$60"], ["Edu", "$2"]])


def note(table, question):
    found = compared_shown(table, question)
    assert len(found) == 1
    return found[0][0]


@pytest.mark.parametrize("question, start", [
    ("How many more trips went to Oslo than to Lima?", "The answer is: 1 more. Oslo: 4. Lima: 3."),
    ("How many more trips went to Lima than to Oslo?", "The answer is: not more but 1 fewer."),
    ("How many fewer trips went to Cairo than to Oslo?", "The answer is: 3 fewer."),
    ("How much more did we spend in 2022 than in 2021?", "The answer is: $1,000 more. 2022: $2,000. 2021: $1,000."),
    ("How many more days did we spend in Lima than in Oslo?", "The answer is: 12 more. Lima: 24. Oslo: 12."),
    ("How much higher was the average cost of trips by plane than by train?", "The answer is: $120 more."),
    ("How many percent more trips were there in 2022 than in 2021?", "The answer is: 66.7% (rounded) more."),
    ("What is the difference in total cost between Oslo and Lima?", "The answer is: $900. The number for Lima is higher"),
    ("By how much did the total cost change from 2021 to 2022?", "The answer is: it rose by $1,000. 2021: $1,000."),
    ("By what percentage did the total cost fall from 2021 to 2022?", "The answer is: it rose by 100%, so it did not fall."),
    ("Were there more trips by train or by plane?", "The answer is: Plane. It has 2 more than Train."),
    ("Which city had fewer trips, Oslo or Cairo?", "The answer is: Cairo. It has 3 fewer than Oslo."),
    ("Compared with Cairo, how many more trips went to Lima?", "The answer is: 2 more."),
    ("How many more trips to Lima than to Oslo cost over $300?", "The answer is: 3 more. Lima: 3. Oslo: 0."),
    ("How many more trips to Oslo than to Cairo were there in 2022?", "The answer is: 1 more. Oslo: 2. Cairo: 1."),
    ("Were there more trips to Oslo or to Lima in 2022?", "The answer is: neither, both have the same number."),
])
def test_two_groups(question, start):
    assert note(TRIPS, question).startswith(start)


def test_two_rows():
    assert note(PLANS, "How much more does the Pro plan cost than the Basic plan?").startswith("The answer is: $7 more.")


@pytest.mark.parametrize("question", [
    "How much more does a trip to Oslo cost than a trip to Lima?",  # an average, or any trip?
    "How much higher was the cost in 2022 than in 2021?",  # the total or the average?
    "How many more trips went to Oslo than to Paris?",
    "How many more trips went to Oslo in 2022 than to Lima in 2021?",
    "How many more trips went to Oslo than to Lima or Cairo?",
    "How many times more trips went to Oslo than to Lima?",
    "How many more business class trips went to Oslo than to Lima?",
    "How much higher is the budget for Oslo than for Lima?",
    "What was the percentage difference in total cost between 2021 and 2022?",  # of which of them?
    "What is the difference between Oslo and Lima?",
    "Why were there more trips to Oslo than to Lima?",
])
def test_an_unclear_comparison_is_left_to_the_model(question):
    assert compared_shown(TRIPS, question) == []


def test_kinds_or_what_is_in_stock():
    parts = FullTable("parts.md", 1, "Spare parts", ["Code", "Kind", "Stock"], [[f"K{n}", "Valve" if n < 3 else "Seal", str(n * 7)] for n in range(9)])
    assert compared_shown(parts, "How many more seals than valves do we have?") == []


def test_only_comparisons_are_looked_at():
    assert may_compare("How many more trips went to Oslo than to Lima?")
    assert not may_compare("How do I book a trip to Oslo?")
