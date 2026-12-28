"""Lists of rows that code chooses and sorts (docs/EVALUATION.md, "Lists of rows")."""

import pytest

from rag.conditions import worked_out
from rag.extremes import FullTable

HOMES = FullTable("homes.md", 1, "Homes to rent", ["Home", "City", "Type", "Rent", "Rooms", "Year", "Garden"], [
    ["R1", "Ghent", "Loft", "€900", "2", "2019", "yes"],
    ["R2", "Bruges", "House", "€1,500", "4", "2021", "no"],
    ["R3", "Ghent", "Studio", "€650", "1", "2021", "no"],
    ["R4", "Leuven", "House", "€1,900", "5", "2020", ""],
    ["R5", "Leuven", "Loft", "€1,200", "3", "2022", "yes"],
    ["R6", "Ghent", "House", "€1,750", "4", "2018", "yes"],
])
STAFF = FullTable("staff.md", 1, "Handbook > Staff", ["Employee ID", "Name", "Team", "Start date", "Salary", "Office"], [
    ["1", "Ann Lee", "Support", "2019-03-01", "41000", "Oslo"],
    ["2", "Bo Berg", "Sales", "2021-07-15", "39000", "Lima"],
    ["3", "Cy Dahl", "Support", "2018-01-10", "52000", "Oslo"],
    ["4", "Di Moss", "Field Sales", "2020-11-02", "47000", ""],
    ["5", "Ed Finn", "Legal", "2022-05-20", "60000", "Cairo"],
])
ORDERS = FullTable("orders.md", 1, "Orders", ["Order ID", "Customer ID", "Created", "Total weight"], [
    ["7", "2", "2024-01-05 10:00:00", "4"], ["8", "1", "2024-01-06 11:30:00", "9"], ["9", "2", "2024-02-01 09:15:00", "2"]])
OPTIONS = FullTable("tool.md", 1, "Options", ["Option", "Default", "Description"], [
    ["--delay", "0.1", "Seconds to wait"], ["--quiet", "off", "Show no output"], ["--color", "auto", "Use colours or not"]])


def lines(question, table):
    found = worked_out(table, question)
    return found[0][0].split("\n")[1:] if found else None


def names(question, table):
    return [line.partition(" (")[0] for line in lines(question, table) or []]


@pytest.mark.parametrize("question,table,first_to_last", [
    ("List the homes sorted by rent, highest first.", HOMES, ["R4", "R6", "R2", "R5", "R1", "R3"]),
    ("List the homes by rent.", HOMES, ["R3", "R1", "R5", "R2", "R6", "R4"]),
    ("Show the homes in Ghent in descending order of rent.", HOMES, ["R6", "R1", "R3"]),
    ("List the homes sorted by year, newest first.", HOMES, ["R5", "R2", "R3", "R4", "R1", "R6"]),
    ("List the homes ordered by year from the oldest to the newest.", HOMES, ["R6", "R1", "R4", "R2", "R3", "R5"]),
    ("List the cities in alphabetical order.", HOMES, ["Bruges", "Ghent", "Leuven"]),
    ("List the staff by start date.", STAFF, ["Cy Dahl", "Ann Lee", "Di Moss", "Bo Berg", "Ed Finn"]),
    ("Sort the staff names in reverse alphabetical order.", STAFF, ["Ed Finn", "Di Moss", "Cy Dahl", "Bo Berg", "Ann Lee"]),
])
def test_lists_in_order(question, table, first_to_last):
    assert names(question, table) == first_to_last


@pytest.mark.parametrize("question,table,found", [
    ("Which homes are not in Ghent?", HOMES, ["R2", "R4", "R5"]),
    ("Which homes are in Ghent or Bruges?", HOMES, ["R1", "R2", "R3", "R6"]),
    ("Which homes have 3 or 4 rooms?", HOMES, ["R2", "R5", "R6"]),
    ("Which homes do not have 4 rooms?", HOMES, ["R1", "R3", "R4", "R5"]),
    ("Which homes are from 2021 or 2022?", HOMES, ["R2", "R3", "R5"]),
    ("Which homes aren't houses or lofts?", HOMES, ["R3"]),
    ("Which homes except lofts have 4 rooms?", HOMES, ["R2", "R6"]),
    ("Which staff are in Support or Legal?", STAFF, ["Ann Lee", "Cy Dahl", "Ed Finn"]),
])
def test_rows_with_one_of_several_values_or_without_one(question, table, found):
    assert names(question, table) == found


@pytest.mark.parametrize("question,said", [
    ("How many homes are not houses?", "The answer is: 3."),
    ("How many homes have 4 rooms?", "The answer is: 2."),
    ("What is the average rent of homes in Ghent or Leuven?", "is €1,280"),
    ("What is the lowest rent of the homes with 4 rooms?", "Home R2, has the lowest Rent"),
    ("How many homes in Oslo or Ghent have 9 rooms?", ""),  # Oslo is not in the table
])
def test_results_over_the_rows_chosen(question, said):
    found = worked_out(HOMES, question)
    assert said in found[0][0] if said else found == []


def test_columns_asked_for():
    assert lines("What are the names of the staff and their offices?", STAFF)[3] == "Di Moss (Office: -)"
    assert lines("What are the salaries of the staff not in Oslo?", STAFF) == ["Bo Berg (Salary: 39000)", "Ed Finn (Salary: 60000)"]
    assert "1 without a value left out" in worked_out(STAFF, "What are the salaries of the staff not in Oslo?")[0][0]
    assert lines("List the order ids and customer ids of all orders.", ORDERS)[0] == "7 (Customer ID: 2)"  # a time is no name
    assert lines("What are the types?", HOMES) == ["Loft", "House", "Studio"]


def test_a_long_list_says_that_it_is_cut():
    table = FullTable("a.md", 1, "Parts", ["Part", "Price"], [[f"P{i:02}", str(i)] for i in range(1, 41)])
    [(note, _)] = worked_out(table, "List the parts sorted by price in descending order.")
    assert "all 40 rows" in note and "only the first 25 are shown" in note and "complete" not in note
    assert note.split("\n")[1] == "P40 (Price: 40)" and len(note.split("\n")) == 26


@pytest.mark.parametrize("question,table", [
    ("What does each option do?", OPTIONS),
    ("What are the options?", OPTIONS),  # their names alone are no answer
    ("Which cities do not have a loft?", HOMES),  # not the cities of the homes that are no lofts
    ("Which types are not available in Leuven?", HOMES),
    ("Which homes have 4 rooms or cost less than 700?", HOMES),
    ("Which homes have 2 rooms or a garden?", HOMES),
    ("How many homes have about 4 rooms?", HOMES),
    ("Rank the cities by rent.", HOMES),  # the rent of which home?
    ("Rank the cities by average rent.", HOMES),
    ("Sort the homes by city and rent.", HOMES),
    ("What is the rent in Ghent?", HOMES),  # of which of the three?
    ("Is home R2 in Ghent or Bruges?", HOMES),
    ("Which homes should I not rent?", HOMES),
    ("List the homes by R2.", HOMES),
    ("Which staff are not in Sales?", STAFF),  # what about Field Sales?
    ("List the staff from the longest to the shortest start date.", STAFF),
    ("List the names of the customers in alphabetical order.", ORDERS),  # there are only IDs
    ("Sort the employee names by age.", HOMES),
])
def test_no_list_when_it_may_be_wrong(question, table):
    assert worked_out(table, question) == []


def test_dates_in_words_are_sorted_as_dates():
    table = FullTable("a.md", 1, "Battles", ["Battle", "Date"], [["A", "14 April 1205"], ["B", "June 1204"], ["C", "March 3, 1206"], ["D", "31 January 1205"]])
    assert names("List the battles ordered by date.", table) == ["B", "D", "A", "C"]
    table.rows[0][1] = "spring 1205"
    assert worked_out(table, "List the battles ordered by date.") == []
