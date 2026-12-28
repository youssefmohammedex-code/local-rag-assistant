"""First and latest dates of a table (docs/EVALUATION.md, "First and latest dates")."""

import pytest

from rag.citations import tidy_citations
from rag.conditions import worked_out
from rag.dates import day, days
from rag.extremes import FullTable

VISITS = FullTable("service.md", 1, "Service visits", ["Visit", "Machine", "Engineer", "Date", "Cost", "Next visit"], [
    ["V1", "Press A", "Ito", "2024-03-05", "€200", "2097-03-05"],
    ["V2", "Lathe", "Berg", "2025-01-20", "€450", "2098-01-20"],
    ["V3", "Press A", "Berg", "2025-06-11", "€120", "2097-06-11"],
    ["V4", "Drill", "Ito", "2023-11-30", "€90", "2097-11-30"],
    ["V5", "Lathe", "Ito", "2024-08-02", "€310", "2097-08-02"],
    ["V6", "Press B", "Moss", "2025-06-02", "€75", "2097-06-02"],
])
STAFF = FullTable("staff.md", 1, "Handbook > Staff", ["Employee ID", "Name", "Team", "Start date"], [
    ["1", "Ann Lee", "Support", "1 March 2019"], ["2", "Bo Berg", "Sales", "15 July 2021"], ["3", "Cy Dahl", "Support", "10 January 2018"], ["4", "Di Moss", "Legal", ""]])
PLAYERS = FullTable("p.md", 1, "Players", ["Name", "Birth date", "Goals"], [["A Bo", "1990-02-01", "3"], ["C Du", "1985-07-21", "9"], ["E Fi", "2001-12-01", "4"]])
BRIDGES = FullTable("b.md", 1, "Bridges", ["Bridge", "City", "Built in year"], [["Old", "Ghent", "1890"], ["New", "Ghent", "2004"], ["Mid", "Lima", "1950"]])
INVOICES = FullTable("a.md", 1, "Invoices", ["Invoice", "Customer", "Sent", "Paid"], [
    ["I1", "Oslo Ltd", "05/03/2024", "20/03/2024"], ["I2", "Lima Inc", "07/04/2024", ""], ["I3", "Oslo Ltd", "01/05/2024", "02/06/2024"]])


def found(question, table):
    shown = worked_out(table, question)
    return [line.split("; ")[0].partition(": ")[2] for line in shown[0][0].split("\n")[1:]] if shown else []


@pytest.mark.parametrize("question,table,rows", [
    ("How much did the most recent visit cost?", VISITS, ["V3"]),
    ("When was the Lathe last visited?", VISITS, ["V2"]),
    ("When did Ito first visit?", VISITS, ["V4"]),
    ("What are the last three visits?", VISITS, ["V3", "V6", "V2"]),
    ("What were the 2 most recent visits by Ito?", VISITS, ["V5", "V1"]),
    ("What was the last visit in 2024?", VISITS, ["V5"]),
    ("What was the latest visit that cost more than €300?", VISITS, ["V2"]),
    ("Who is the newest employee?", STAFF, ["2"]),
    ("Who is the oldest player?", PLAYERS, ["C Du"]),
    ("What is the newest bridge in Ghent?", BRIDGES, ["New"]),
    ("Which invoice was sent last?", INVOICES, ["I3"]),
    ("Which invoice was paid first?", INVOICES, ["I1"]),
])
def test_first_and_latest(question, table, rows):
    assert found(question, table) == rows


def test_the_result_says_what_was_compared():
    [(note, _)] = worked_out(STAFF, "Who is the newest employee?")
    assert note.startswith('The answer is this row. Of all 4 rows of the table "Handbook > Staff" (1 without a date left out), this one, Name Bo Berg, has the latest Start date:')


@pytest.mark.parametrize("question,table", [
    ("When is the next visit?", VISITS),
    ("What is the latest next visit?", VISITS),
    ("What was the last visit to each machine?", VISITS),
    ("What was the second most recent visit?", VISITS),
    ("What was the first visit of the Mill?", VISITS),
    ("What happens first during a visit?", VISITS),
    ("What is the total cost of the last 3 visits?", VISITS),
    ("What were the visits last month?", VISITS),
    ("Who is the oldest employee?", STAFF),  # not the one who started first
    ("What is the last name of Ann?", STAFF),
    ("Who is the newest player?", PLAYERS),  # not the youngest one
    ("What is the last invoice?", INVOICES),  # sent or paid?
    ("Who is the newest customer?", INVOICES),
])
def test_nothing_when_it_is_not_clear(question, table):
    assert found(question, table) == []


def test_a_planned_date_is_not_the_last_one():
    table = FullTable("a.md", 1, "Inspections", ["Inspection", "Date"], [["A", "2024-01-05"], ["B", "2025-02-01"], ["C", "2097-01-01"]])
    assert found("When was the last inspection?", table) == []
    assert found("What was the first inspection?", table) == ["A"]


def test_reading_dates():
    assert day("14 April 1205") == (1205, 4, 14, "") and day("June 1205") == (1205, 6, 0, "") and day("Sept. 3, 2024") == (2024, 9, 3, "")
    assert day("2024-02-30") is None and day("05/03/2024") is None and day("5.3.2024") == (2024, 3, 5, "")
    assert days(["05/03/2024", "20/03/2024"]) == [(2024, 3, 5, ""), (2024, 3, 20, "")]
    assert days(["05/03/2024", "03/20/2024"]) == [(2024, 5, 3, ""), (2024, 3, 20, "")]
    assert days(["05/03/2024", "06/03/2024"]) is None  # March or May?
    assert days(["2024-01-01", "spring"]) is None


def test_order_of_dates_that_say_different_things():
    table = FullTable("a.md", 1, "Battles", ["Battle", "Date"], [["A", "14 June 1205"], ["B", "June 1205"], ["C", "3 March 1206"], ["D", "May 1207"]])
    assert found("What was the first battle?", table) == []


def test_citations_in_round_brackets():
    answer = "In order: Robert Craft (1), Antal Brown (1), Colin Davis (1). [1]"
    assert tidy_citations(answer, 2) == "In order: Robert Craft [1], Antal Brown [1], Colin Davis [1]."
    for kept in (answer.replace(" [1]", ""), "a (1), b (2), c (3) [1]", "a (7), b (7), c (7) [1]", "a (1), b (1) [1]"):
        assert tidy_citations(kept, 2) == kept
    assert tidy_citations(answer, 2, ["Robert Craft (1)", ""]) == answer
