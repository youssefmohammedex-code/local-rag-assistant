"""Tables as people really keep them: ID columns, several tables in one document, names of more than one word (docs/EVALUATION.md, "Table
questions by other people")."""

import pytest

from rag.conditions import worked_out
from rag.extremes import FullTable

PLAYERS = FullTable("club.md", 1, "Chess club > Players", ["Player ID", "Name", "Age", "Country", "Rating"], [
    ["11", "Ann Lee", "31", "New Zealand", "2100"],
    ["12", "Bo Berg", "24", "Norway", "1900"],
    ["13", "Cy Dahl", "45", "Norway", "null"],
    ["14", "Di Moss", "38", "New Caledonia", "1750"],
    ["15", "Ed Finn", "24", "New Zealand", "2050"],
])
GAMES = FullTable("club.md", 1, "Chess club > Games", ["Game ID", "Player ID", "Year", "Moves"], [
    ["1", "11", "2023", "40"], ["2", "12", "2024", "61"], ["3", "11", "2024", "28"], ["4", "15", "2022", "35"], ["5", "12", "2024", "52"]])
KINDS = FullTable("club.md", 1, "Chess club > Opening types", ["Code", "Opening"], [["A", "Flank"], ["B", "Open"], ["C", "Closed"]])
STATES = FullTable("lands.md", 1, "Countries", ["Code", "Name", "Continent", "Region", "Population", "Life expectancy", "Government"], [
    ["FR", "France", "Europe", "Western Europe", "59000000", "78", "Republic"],
    ["BR", "Brazil", "South America", "South America", "170000000", "63", "Federal Republic"],
    ["PE", "Peru", "South America", "South America", "25000000", "70", "Republic"],
    ["CZ", "Czech Republic", "Europe", "Eastern Europe", "10000000", "74", "Republic"],
    ["CA", "Canada", "North America", "North America", "31000000", "79", "Monarchy"],
    ["CU", "Cuba", "North America", "Caribbean", "11000000", "76", "Republic"],
    ["AQ", "Base One", "Antarctica", "Antarctica", "0", "", "None yet"],
])


def note(question, table):
    return "\n".join(n for n, _ in worked_out(table, question))


@pytest.mark.parametrize("question,table,said", [
    ("How many players are there?", PLAYERS, "The answer is: 5."),  # the IDs are names, not numbers
    ("What is the count of players?", PLAYERS, "The answer is: 5."),
    ("Count the number of players for each country.", PLAYERS, "Norway: 2"),
    ("Who is the youngest player from New Zealand?", PLAYERS, "Name Ed Finn, has the lowest Age"),
    ("Which players are older than 30?", PLAYERS, "Ann Lee (Age: 31)\nCy Dahl (Age: 45)\nDi Moss (Age: 38)"),
    ("What is the average rating of the players?", PLAYERS, "(1 without a value left out) is 1,950."),
    ("What are the average, minimum and maximum age of the players?", PLAYERS, "is 32.40, and the lowest is 24, and the highest is 45."),
    ("What is the year that had the most games?", GAMES, "The answer is: 2024."),
    ("How many countries are in North America?", STATES, "this counts the 2 rows where Continent is North America"),
    ("How many countries are in Europe?", STATES, "the 2 rows where Continent is Europe"),  # "Western Europe" is one of them
    ("Return the names of the 2 most populated countries.", STATES, "Name: Brazil; Continent: South America"),
    ("Which countries have a population over 50 million?", STATES, "France (Population: 59000000)\nBrazil (Population: 170000000)"),
    ("Which continent has the highest average life expectancy?", STATES, "The answer is: North America."),
    ("Which continent has the highest average life expectancy?", STATES, "(no value for Antarctica)"),
])
def test_what_is_worked_out(question, table, said):
    assert said in note(question, table)


@pytest.mark.parametrize("question,table", [
    ("How many players had a game?", KINDS),  # not the 3 types of opening
    ("How many chess players are there?", KINDS),
    ("What is the total number of players?", KINDS),
    ("What is the sum of the player IDs?", PLAYERS),
    ("What is the highest player ID?", PLAYERS),
    ("Who is the oldest player?", GAMES),
    ("Which year had the most openings?", GAMES),  # not the highest year
    ("Who is the tallest player?", PLAYERS),
    ("How many countries are republics?", STATES),  # and Federal Republic, and Czech Republic?
    ("How many countries are in South or North America?", STATES),
])
def test_nothing_is_worked_out_when_it_may_be_wrong(question, table):
    assert worked_out(table, question) == []


def test_millions_of_a_column_in_millions():
    table = FullTable("a.md", 1, "Firms", ["Firm", "Sales (millions)"], [["A", "5"], ["B", "30"], ["C", "12"]])
    assert "above 20" in note("Which firms have sales above 20?", table)
    assert worked_out(table, "Which firms have sales above 20 billion?") == []


def test_the_table_that_the_question_names_is_used(pipeline):
    def part(t):
        return f"\n## {t.section.split(' > ')[1]}\n\n| {' | '.join(t.names)} |\n|{'---|' * len(t.names)}\n" + "".join(f"| {' | '.join(r)} |\n" for r in t.rows)
    (pipeline.settings.docs_dir / "club.md").write_text("# Chess club\n" + part(PLAYERS) + part(GAMES), encoding="utf-8")
    pipeline.ingest()
    [hit] = [h for h in pipeline.retrieve("How many players are there?", 4) if h.note]
    assert "The answer is: 5." in hit.note and 'Chess club > Players"' in hit.note  # 3 of them have played
