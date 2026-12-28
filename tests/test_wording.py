"""Other wordings of questions about a table (docs/EVALUATION.md, "Table questions by other people")."""

import pytest

from rag.conditions import worked_out
from rag.extremes import FullTable

STAFF = FullTable("e.md", 1, "Handbook > Employees", ["Employee ID", "Name", "Office", "Team", "Manager", "Salary"], [
    ["1", "Ann", "Oslo", "Sales", "Bo", "100"], ["2", "Bea", "Oslo", "Sales", "Bo", "200"], ["3", "Cy", "Lima", "Support", "Di", "150"],
    ["4", "Dan", "Oslo", "Support", "Di", "300"], ["5", "Eve", "Rome", "Sales", "Bo", "90"], ["6", "Fay", "Lima", "Legal", "Di", "80"]])
COURSES = FullTable("c.md", 1, "Courses", ["Course", "Teacher", "Room", "Students"], [
    ["Math", "Kay", "R1", "20"], ["Art", "Kay", "R2", "30"], ["Bio", "Lee", "R1", "25"], ["Gym", "Moe", "R3", "40"]])
DOGS = FullTable("d.md", 1, "Dogs", ["Dog ID", "Breed code", "Age"], [["1", "BUL", "3"], ["2", "BUL", "5"], ["3", "HUS", "2"], ["4", "ESK", "9"]])
PUPILS = FullTable("h.md", 1, "Highschooler", ["ID", "Name", "Grade"], [["1", "Jo", "9"], ["2", "Al", "10"], ["3", "Cy", "10"], ["4", "Di", "11"]])


def note(question, table):
    shown = worked_out(table, question)
    return shown[0][0] if shown else ""


@pytest.mark.parametrize("question,lines", [
    ("Show all offices and the number of employees in each.", ["Oslo: 3", "Lima: 2", "Rome: 1"]),
    ("What are the different offices, and how many employees are there in each office?", ["Oslo: 3", "Lima: 2", "Rome: 1"]),
    ("Which offices have more than 1 employee?", ["Oslo: 3", "Lima: 2"]),
    ("Which offices have 2 or more employees?", ["Oslo: 3", "Lima: 2"]),
    ("List the offices with at most two employees.", ["Lima: 2", "Rome: 1"]),
    ("Which offices have between one and two employees?", ["Lima: 2", "Rome: 1"]),
    ("Which offices have fewer than 2 employees?", ["Rome: 1"]),
    ("Which offices have 10 or more employees?", []),
])
def test_rows_for_each_entry(question, lines):
    said = note(question, STAFF).split("\n")
    assert said[0].startswith("The answer is") and said[1:] == lines


@pytest.mark.parametrize("question,answer", [
    ("Which office has the greatest number of employees?", "The answer is: Oslo. "),
    ("Which office has the fewest employees?", "The answer is: Rome. "),
    ("Which manager has the most employees?", "The answer is: Bo and Di. "),
])
def test_most_rows(question, answer):
    assert note(question, STAFF).startswith(answer)


@pytest.mark.parametrize("question", [
    "Which offices have more than 100 desks?", "Which teams have more than 2 vacation days?", "Which managers have more than 2 team members?",
    "List all teams and the number of offices.", "Show all employees and the number of days off for each.", "Which offices don't have more than 1 employee?",
    "Which offices have between 2 employees?", "What office has more employees than Lima?", "Which offices with at least two employees are in Norway?",
    "What is the phone number of the employee with the highest salary?", "What is the salary of the manager with the most employees?",
])
def test_nothing_when_a_word_is_not_accounted_for(question):
    assert note(question, STAFF) == ""


def test_one_column_of_the_row_with_the_highest_number():
    assert "Name: Dan; Office: Oslo; Team: Support" in note("What is the team of the employee with the highest salary?", STAFF)
    assert "Course: Gym; Teacher: Moe" in note("What are the room and teacher of the course with the most students?", COURSES)


def test_the_most_of_an_entry_in_several_rows():
    assert note("Which teacher has the most students?", COURSES) == ""  # Kay's 50 in two courses, not Moe's 40 in one
    assert "Course: Gym" in note("Which course has the most students?", COURSES)
    assert note("How many students does each teacher have?", COURSES) == ""


def test_codes_are_no_names():
    assert note("Which breed code has the most dogs?", DOGS).startswith("The answer is: BUL.")
    assert note("Which breed do the most dogs have? Give me the breed name.", DOGS) == ""


def test_a_heading_written_as_one_word():
    assert note("How many high schoolers are there?", PUPILS).startswith("The answer is: 4.")
    assert note("Which grades have more than one high schooler?", PUPILS).split("\n")[1:] == ["10: 2"]


def test_things_made_in_a_year():
    cars = FullTable("c.md", 1, "Cars", ["ID", "Cylinders", "Weight", "Year"], [["1", "8", "4100", "1974"], ["2", "8", "3900", "1974"], ["3", "4", "2200", "1974"], ["4", "8", "3500", "1980"]])
    assert note("How many cars were produced in 1974?", cars).startswith("The answer is: 3.")
    assert "ID: 2;" in note("What is the minimum weight of the car with 8 cylinders produced in 1974?", cars)
