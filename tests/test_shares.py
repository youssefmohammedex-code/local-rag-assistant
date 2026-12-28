"""Shares of a table: "What percentage of the trips were by train?" (rag.shares)."""

import pytest

from rag.extremes import FullTable
from rag.shares import may_share, share_shown

TRIPS = FullTable("trips.md", 1, "Business trips", ["Trip", "City", "Transport", "Cost", "Year"], [
    ["T1", "Oslo", "Train", "$100", "2021"], ["T2", "Oslo", "Plane", "$300", "2021"], ["T3", "Lima", "Plane", "$400", "2022"], ["T4", "Lima", "Plane", "$700", "2022"],
    ["T5", "Cairo", "Plane", "$500", "2022"], ["T6", "Oslo", "Train", "$200", "2022"], ["T7", "Lima", "Train", "$600", "2021"], ["T8", "Oslo", "Plane", "$200", "2022"]])

def note(found):
    assert len(found) == 1
    return found[0][0]


@pytest.mark.parametrize("question, start", [
    ("What percentage of the trips were by train?", "The answer is: 37.5%. That is 3 of 8."),
    ("How many percent of the trips went to Oslo?", "The answer is: 50%. That is 4 of 8."),
    ("What share of the total cost was for trips to Lima?", "The answer is: 56.7% (rounded). That is $1,700 of $3,000."),
    ("What is Oslo's share of the total cost?", "The answer is: 26.7% (rounded). That is $800 of $3,000."),
    ("What percentage of the trips to Lima were by plane?", "The answer is: 66.7% (rounded). That is 2 of 3."),
    ("What percentage of the trips in 2022 cost more than $300?", "The answer is: 60%. That is 3 of 5."),
    ("What percentage of the trips took place in 2021?", "The answer is: 37.5%. That is 3 of 8."),
    ("What is the percentage of trips by train?", "The answer is: 37.5%. That is 3 of 8."),
    ("What is the share of Cairo in the total cost?", "The answer is: 16.7% (rounded). That is $500 of $3,000."),
    ("What percentage of the total cost did Oslo make up?", "The answer is: 26.7% (rounded). That is $800 of $3,000."),
])
def test_one_share(question, start):
    assert note(share_shown(TRIPS, question)).startswith(start)


def test_a_share_for_each_group_adds_up():
    assert note(share_shown(TRIPS, "What percentage of the trips went to each city?")).split("\n")[1:] == [
        "Oslo: 50%, 4 of 8", "Lima: 37.5%, 3 of 8", "Cairo: 12.5%, 1 of 8"]
    assert "Lima: 56.7% (rounded), $1,700 of $3,000" in note(share_shown(TRIPS, "What is each city's share of the total cost?"))


@pytest.mark.parametrize("question", [
    "What percentage of the trips were cancelled?",  # the table doesn't say
    "What percentage of the trips to Oslo were cheap?",
    "What percentage of the budget was spent on trips to Oslo?",
    "What percentage of the trips to Oslo and Lima were by train?",
    "What is the average share of Oslo?",
    "What is the share of trips?",
    "What percentage of the trips have a transport?",  # names a column, chooses no rows
])
def test_an_unclear_share_is_left_to_the_model(question):
    assert share_shown(TRIPS, question) == []


def test_no_share_of_a_column_with_losses_or_of_a_table_with_percentages():
    losses = FullTable("p.md", 1, "Results", ["Month", "Region", "Profit"], [[f"M{n}", "North" if n % 2 else "South", str(n - 3)] for n in range(8)])
    assert share_shown(losses, "What share of the profit came from the North?") == []
    teams = FullTable("t.md", 1, "Teams", ["Team", "League", "Win percentage"], [[f"T{n}", "A" if n % 2 else "B", str(n)] for n in range(8)])
    assert share_shown(teams, "What percentage of the teams are in league A?") == []


def test_only_questions_for_a_share_are_looked_at():
    assert may_share("What percentage of the trips were by train?")
    assert not may_share("How do I share a document?")


def test_a_share_of_the_rows_that_say_yes():
    orders = FullTable("orders.md", 1, "Orders", ["Order", "Paid"], [[f"O{n}", "Yes" if n > 5 or n == 1 else "No"] for n in range(9)])
    assert note(share_shown(orders, "What percentage of the orders were not paid?")).startswith("The answer is: 55.6% (rounded). That is 5 of 9.")
