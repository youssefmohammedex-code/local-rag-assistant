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


CARTOONS = FullTable("c.md", 1, "Cartoons", ["ID", "Title", "Directed by", "Written by"], [
    ["1", "Beetle", "Ben Jones", "Joe Kuhr"], ["2", "Knight", "Ben Jones", "Al Burnett"], ["3", "Dino", "Bo Vietti", "Joe Kuhr"], ["4", "Rogues", "Mike Chang", "Matt Wayne"]])
MATCHES = FullTable("m.md", 1, "Matches", ["Match num", "Tourney", "Best of", "Loser rank"], [["300", "Doha", "3", "4"], ["299", "Doha", "3", "16"], ["298", "Rome", "5", "8"]])
HOMES = FullTable("h.md", 1, "Homes", ["Home", "Kind", "Rooms", "City"], [["park", "House", "3", "Ghent"], ["cole", "House", "1", "Lima"], ["vogue", "Apartment", "4", "Ghent"], ["low", "Apartment", "1", "Lima"], ["hut", "Cabin", "2", "Lima"]])


def test_a_column_that_is_given_is_not_what_is_asked_for():
    for question in ("List all cartoons directed by Ben Jones.", "What are the titles of all cartoons directed by Ben Jones?"):
        assert note(question, CARTOONS).split("\n")[1:] == ["Beetle", "Knight"]
    assert "Joe Kuhr" not in note("What is the number of cartoones written by Joe Kuhr?", CARTOONS)


def test_an_id_of_something_longer():
    enrolment = FullTable("e.md", 1, "Student enrolment", ["Enrolment ID", "Degree program ID"], [["1", "9"], ["2", "8"], ["3", "9"]])
    assert note("How many different degrees are offered?", enrolment) == ""
    assert note("How many degree programs are there?", enrolment).startswith("The answer is: 2.")


def test_numbers_that_are_names():
    assert "897" not in note("Find the total number of matches.", MATCHES)
    assert note("What is the best rank of losers across all matches?", MATCHES) == ""


def test_a_name_of_one_letter():
    sections = FullTable("s.md", 1, "Sections", ["Section ID", "Section name", "Section description"], [["1", "g", "first"], ["2", "h", "et"], ["3", "k", "last"]])
    assert note("What is the description for the section named h?", sections) == ""


def test_one_of_two_kinds_with_a_limit():
    assert note("What are the names of homes that are either houses or apartments with more than 2 rooms?", HOMES) == ""
    assert note("Which homes in Ghent or Lima have more than 2 rooms?", HOMES).split("\n")[1:] == ["park (Rooms: 3)", "vogue (Rooms: 4)"]


def test_names_that_occur_twice_stand_beside_the_id():
    pupils = FullTable("h.md", 1, "Pupils", ["ID", "Name", "Grade"], [["1", "Jo", "9"], ["2", "Al", "10"], ["3", "Jo", "11"]])
    assert note("What is the grade of each pupil?", pupils).split("\n")[1:] == ["1 (Name: Jo; Grade: 9)", "2 (Name: Al; Grade: 10)", "3 (Name: Jo; Grade: 11)"]
