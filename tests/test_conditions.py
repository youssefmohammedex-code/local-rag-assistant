"""Results over some of the rows: "the average cost of trips over 5 days" (rag/conditions.py)."""

import pytest

from rag.conditions import may_have_condition, worked_out
from rag.extremes import FullTable

TRIPS = FullTable("trips.md", 1, "Business trips", ["Trip", "City", "Transport", "Cost", "Days", "Year"], [
    ["T1", "Oslo", "Train", "$100", "3", "2021"],
    ["T2", "Lima", "Plane", "$900", "12", "2022"],
    ["T3", "Oslo", "Plane", "$400", "5", "2021"],
    ["T4", "Cairo", "Plane", "$700", "9", "2022"],
    ["T5", "Oslo", "Train", "$200", "2", "2022"],
    ["T6", "Lima", "Train", "$300", "7", "2021"],
    ["T7", "Cairo", "Train", "$650", "4", "2021"],
    ["T8", "Lima", "Plane", "$500", "", "2023"],
    ["Total", "", "$3,750", "", "42", ""],
])
HOMES = FullTable("homes.md", 1, "Homes", ["Home", "City", "Rent", "Deposit", "Area", "Rooms"], [
    ["R1", "Ghent", "900", "1800", "50", "2"],
    ["R2", "Ghent", "1200", "1500", "80", "3"],
    ["R3", "Bruges", "700", "1400", "45", "1"],
    ["R4", "Bruges", "2000", "4000", "150", "5"],
    ["R5", "Leuven", "1500", "2500", "90", "3"],
])


def note(question, table=TRIPS):
    return "\n".join(n for n, _ in worked_out(table, question))


@pytest.mark.parametrize("question,said", [
    ("What is the average cost of trips over 5 days?", "The average Cost of the 3 rows with Days above 5 (1 without a value left out) of the table \"Business trips\" is $633.33 (rounded)."),
    ("For trips over 5 days, what is the average cost?", "is $633.33 (rounded)."),
    ("What are the average and median cost of trips over 4 days?", "is $575, and the median is $550."),
    ("What did plane trips over 5 days cost on average?", "the 2 rows where Transport is Plane with Days above 5"),
    ("What is the average cost of trips over 4 days and under 10 days?", "is $466.67 (rounded)."),
    ("What is the average number of days of trips cheaper than $500?", "The average Days of the 4 rows with Cost below $500"),
    ("How many trips cost more than $100 and took less than 5 days?", "The answer is: 2."),
    ("How many trips over 4 days, over $300 and by plane were there?", "The answer is: 3."),
    ("How many days did trips over $500 take in total?", "The total Days of the 3 rows with Cost above $500 of the table \"Business trips\" is 25."),
    ("How many trips were there in 2022?", "The answer is: 3. That is the number of different entries under Trip in the 3 rows with Year 2022"),
    ("How many trips were there from 2022 onwards?", "The answer is: 4."),
    ("What is the average cost since 2022?", "The average Cost of the 4 rows with Year of at least 2022"),
    ("What is the median cost of the trips after 2021?", "Year after 2021 of the table \"Business trips\" is $600."),
    ("What is the total cost between 2021 and 2022?", "is $3,250."),
    ("Which city had the most trips in 2021?", "The answer is: Oslo."),
    ("What are the 2 cheapest trips over 4 days?", "The answer is these 2 rows. Of the 4 rows with Days above 4"),
    ("Which trip over 4 days has the second highest cost?", "this one, Trip T4, has the second highest Cost"),
])
def test_results_over_some_of_the_rows(question, said):
    assert said in note(question)


@pytest.mark.parametrize("question,lines", [
    ("Which trips over 5 days cost less than $800?", ["T4 (Cost: $700)", "T6 (Cost: $300)"]),
    ("Which trips were longer than 5 days and cheaper than $800?", ["T4 (Cost: $700)", "T6 (Cost: $300)"]),
    ("Which cities have an average cost above $400 for trips over 4 days?", ["Lima: $600", "Cairo: $700"]),
    ("What is the total cost per city for trips over 5 days?", ["Lima: $1,200", "Cairo: $700"]),
])
def test_lists_over_some_of_the_rows(question, lines):
    assert note(question).split("\n")[1:] == lines


@pytest.mark.parametrize("question", [
    "What is the average cost of cities with more than 5 days?",  # the days of all their trips?
    "What was the total cost over 5 days?",
    "What is the average cost per city with more than 5 days?",
    "Which city has the most trips and more than 5 days?",
    "Is the total cost of trips over 5 days more than $1,000?",  # no limit on the trips
    "What is the total cost of the trips that did not take more than 5 days?",
    "What is the total cost of the trips over 5 days or over $500?",
    "What is the total cost of trips over 5 days except those to Lima?",
    "How many trips cost more than $900 and less than $100?",
    "What is the total cost in 2021 and 2022?",
    "How much more did we spend in 2022 than in 2021?",
    "What was the cost in 2021?",
    "What is the cost between 2021 and 2022?",  # dollars or years?
    "What is the average cost of trips over 5 weeks?",
    "What is the average cost of trips over \u20ac500?",
    "What is the average cost of trips to Berlin over 5 days?",
    "What is the average cost of trips with more than 2 cities?",
    "What is the average cost of trips over 5 days compared to shorter trips?",
    "How many days did trips over $500 take?",  # each, or together?
    "What is the average cost per day of trips over 5 days?",
])
def test_nothing_is_worked_out_when_the_condition_is_not_clear(question):
    assert worked_out(TRIPS, question) == []


def test_no_row_that_meets_the_condition_is_an_answer_too():
    assert note("What is the average cost of trips over 100 days?") == (
        'The answer is: none. Not one of all 8 rows of the table "Business trips" is with Days above 100 (1 without a value left out).')
    assert note("How many trips to Oslo over 20 days cost over $50?").startswith("The answer is: 0. Not one of the 3 rows where City is Oslo of the table")


def test_a_group_without_such_rows_counts_none():
    assert "The answer is: Oslo." in note("Which city had the fewest trips over 6 days?") and "0, over the 3 rows" in note("Which city had the fewest trips over 6 days?")


def test_columns_without_a_unit():
    assert "is 1,566.67 (rounded)." in note("What is the average rent of homes with a number of rooms above 2?", HOMES)
    assert "Rent above 1,000 and Area above 85" in note("What is the total area of homes with rent over 1000 and an area over 85?", HOMES)
    assert [line[:8] for line in note("What are the 2 largest homes by area with a rent under 1600?", HOMES).split("\n")[1:]] == ["Home: R5", "Home: R2"]
    assert "The answer is: Bruges." in note("Which city has the lowest average rent among homes with fewer than 4 rooms?", HOMES)
    assert worked_out(HOMES, "How many homes have a rent or deposit over 1600?") == []
    assert worked_out(HOMES, "What is the total number of rooms in homes over 60?") == []  # not the homes with over 60 rooms


def test_only_such_questions_are_looked_at():
    assert may_have_condition("What is the average cost of trips over 5 days?")
    assert not may_have_condition("What is the average cost of a trip?") and not may_have_condition("Can I take more than 5 days off?")


def test_the_model_is_shown_the_result(pipeline):
    rows = "\n".join(f"| T{n} | ${n} | {n % 10} |" for n in range(100, 200))
    (pipeline.settings.docs_dir / "trips.md").write_text(f"# Business trips\n\n| Trip | Cost | Days |\n|---|---|---|\n{rows}\n", encoding="utf-8")
    pipeline.ingest()
    hits = pipeline.retrieve("What is the average cost of trips over 5 days?", 3)
    assert hits[0].via == "table" and hits[0].note == 'The average Cost of the 40 rows with Days above 5 of the table "Business trips" is $152.50.'
