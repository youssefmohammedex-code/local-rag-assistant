"""Limits that don't name their column: "nurses over 50", "earned more than €15,000" (rag.unnamed)."""

import pytest

from rag.compared import compared_shown
from rag.conditions import worked_out
from rag.extremes import FullTable
from rag.unnamed import limits_named

STAFF = FullTable("staff.md", 1, "Employees", ["Employee", "Department", "Age", "Salary", "Weekly hours"], [
    ["P1", "Sales", "25", "$30,000", "40"], ["P2", "Sales", "52", "$61,000", "20"], ["P3", "Support", "61", "$45,000", "55"], ["P4", "Support", "30", "$38,000", "38"],
    ["P5", "Sales", "58", "$72,000", "60"], ["P6", "Support", "44", "$52,000", "12"], ["P7", "Sales", "19", "$24,000", "36"]])
CLIENTS = FullTable("clients.md", 1, "Clients", ["Client", "Income", "Rent"], [[f"C{n}", f"€{n * 900 + 100}", f"€{n * 100}"] for n in range(1, 9)])


@pytest.mark.parametrize("question, start", [
    ("How many employees are over 50?", "The answer is: 3."),
    ("How many employees in sales over 50 are there?", "The answer is: 2."),
    ("How many employees are 30 or younger?", "The answer is: 3."),
    ("How many employees are at least 58 years old?", "The answer is: 2."),
    ("How many employees aged 20 to 30 are there?", "The answer is: 2."),
    ("How many employees are over the age of 60?", "The answer is: 1."),
    ("What is the total salary of employees aged 58 and over?", "The total Salary of the 2 rows"),
    ("How many employees over 50 earn more than $60,000?", "The answer is: 2."),
    ("How many employees in sales are paid less than $40,000?", "The answer is: 2."),
])
def test_ages_and_pay(question, start):
    [(note, _)] = worked_out(STAFF, question)
    assert note.startswith(start)


@pytest.mark.parametrize("question", [
    "Which departments have employees over 50?",
    "What are the different departments with employees over 50?",
    "List all distinct departments of employees over 50.",
])
def test_the_kind_that_is_asked_for_is_named(question):
    [(note, _)] = worked_out(STAFF, question)
    assert note.startswith("The answer is: Sales and Support.")


def test_the_verb_chooses_the_column():
    assert "with Income above €5,000" in worked_out(CLIENTS, "How many clients earn more than €5,000?")[0][0]
    assert "with Rent above €500" in worked_out(CLIENTS, "How many clients pay more than €500?")[0][0]


def test_in_a_comparison():
    [(note, _)] = compared_shown(STAFF, "How many more employees over 50 are in sales than in support?")
    assert note.startswith("The answer is: 1 more. Sales: 2. Support: 1.")


@pytest.mark.parametrize("question", [
    "How many employees work over 50 hours?",
    "How many employees have weekly hours over 50?",  # names its column already
    "How many departments have over 50 employees?",
    "How many employees were over 50 minutes late?",
    "How many employees over 50% are there?",
    "How many employees spend more than $60,000?",  # is no salary
    "How many employees earn more than €60,000?",  # another currency
])
def test_other_numbers_are_left_as_they_are(question):
    assert limits_named(question, STAFF) == question


def test_an_order_over_50_is_not_50_years_old():
    orders = FullTable("orders.md", 1, "Orders", ["Order", "Age", "Amount"], [[f"O{n}", str(n * 9), f"${n * 11}"] for n in range(9)])
    assert worked_out(orders, "How many orders are over 50?") == []
    members = FullTable("members.md", 1, "Members", ["Member", "Points"], [[f"M{n}", str(n * 9)] for n in range(9)])
    assert worked_out(members, "How many members are over 50?") == []
