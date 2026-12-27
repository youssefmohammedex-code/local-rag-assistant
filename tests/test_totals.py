"""Totals, averages, counts and rows above a limit are worked out by code (rag/totals.py)."""

import pytest

from rag.extremes import FullTable, compare
from rag.prompts import build_prompt
from rag.totals import MAX_LISTED, work_out

TRIPS = FullTable("trips.md", 1, "Business trips", ["Trip", "City", "Cost", "Days", "Rating"], [
    ["T1", "Oslo", "$1,200.10", "3", "80%"],
    ["T2", "Lima", "$900.20", "12", "95%"],
    ["T3", "Oslo", "$0.10", "5", "60%"],
    ["T4", "Cairo", "$2,000.00", "", "70%"],
    ["**Total**", "", "$4,100.40", "20", ""],
])
PARTS = FullTable("parts.md", 1, "Spare parts", ["Code", "Kind", "Stock"],
                  [["K1", "Valve", "5"], ["K2", "Seal", "7"], ["K3", "Valve", "0"], ["K4", "Pump", "50"]])


def result(question, table=TRIPS):
    found = work_out(question, table)
    return found and found[0]


@pytest.mark.parametrize("question,ending", [
    ("What is the total cost of all business trips?", "is $4,100.40."),  # exact, and without the total row
    ("How much did the trips to Oslo cost in total?", "The total Cost of the 2 rows where City is Oslo"),
    ("What was the average cost of a trip?", "is $1,025.10."),
    ("What is the average number of days of a trip?", "(1 without a value left out) is 6.67 (rounded)."),
    ("What is the average rating of the trips to Oslo?", "is 70%."),
    ("How many days did the trips take in total?", "is 20."),
    ("How many trips are there in total?", "The answer is: 4. That is the number of different entries under Trip"),
    ("How many cities are in the table of business trips?", "The answer is: 3. That is the number of different entries under City"),
    ("How many trips went to Oslo?", "The answer is: 2. That is the number of different entries under Trip in the 2 rows where City is Oslo"),
    ("How many trips cost more than $1,000?", "The answer is: 2. That is the number of different entries under Trip"),
    ("What is the total number of trips that cost at least 900.20?", "The answer is: 3. That is the number of different entries under Trip"),
    ("How many trips cost over $5,000?", "The answer is: 0. That is the number of different entries under Trip"),
])
def test_what_is_worked_out(question, ending):
    assert ending in result(question)


@pytest.mark.parametrize("question", [
    "How many trips went to Berlin?",  # not in the table: that is not a 0
    "How many days did T1 take?",  # a lookup
    "How many trips did not go to Oslo?",
    "How many trips cost between $100 and \u20ac900?",
    "How many trips cost more than $100 and more than $900?",
    "How many trips cost more than $900 and less than $100?",
    "How many trips cost more than $100 or less than $900?",
    "How many trips cost more than $100 and took less than 5 days?",  # two columns
    "How many trips were there between Oslo and Lima?",
    "How many trips cost between $100 and $900 and more than $500?",
    "What is the average cost of the trips that took between 3 and 5 days?",
    "How many trips cost more than \u20ac100?",  # another currency
    "How many trips cost more than $1.200,50?",
    "How many trips cost more than $5k?",
    "How many trips cost more than 5 million?",
    "Which trips have a cost over 50%?",
    "What is the total rating?",  # percentages don't add up
    "What is the average cost per day?",  # a rate, not a group
    "What is the average cost per country?",
    "What is the total cost by department?",
    "What is the total cost per trip?",  # those are the rows
    "How many days did each trip take?",
    "What is the total cost per city and rating?",
    "What is the total rating per city?",
    "What is the total cost for each city and trip?",
    "How many trips are there per city, rating?",
    "What is the highest cost per country?",
    "What is the highest total cost?",
    "Which trip has the most cities?",
    "Which city is visited the most?",
    "Which city has the most expensive trips?",
    "Which city has the third highest cost and the most trips?",
    "Which country has at most 2 trips?",
    "Which city has at most 2 employees?",
    "Which city has at most $2 trips?",
    "What are the top 4 cities by total cost?",  # there are 3
    "What are the top 3 cities by total rating?",
    "What is the second highest cost of each city?",
    "What is the median cost of the top 3 trips?",
    "What is the most common reason for a trip?",
    "What is the median of the total cost?",
    "What is the median cost per country?",
    "What are the top 2 cities by average cost and number of trips?",
    "What is the average cost and the number of trips?",
    "What are the average and the median cost per city?",
    "What is the average cost and how many trips were there?",
    "Which trips have a median cost above $5?",
    "Which countries have an average cost above $1,000?",
    "Which cities have an average cost above \u20ac1,000?",
    "What average cost is above $1,000?",
    "What is the average cost above $1,000?",
    "What is the total cost for each city and what is the average?",
    "What is the total cost for each city and the average cost?",
    "What is the total cost for each city, trip and rating?",
    "Which city and rating have the highest total cost?",
    "How many trips went by train and plane?",
    "Is the total cost above $5,000?",  # not the total of those above
    "Is the average cost of a trip more than $1,000?",
    "What is the total cost of the most expensive trips?",
    "What is the total cost and the average number of days?",
    "What is the total cost in 2024?",
    "How many employees are there?",
    "How many trips are there every year?",
    "What share of the trips cost more than $1,000?",
    "Which trip cost $900.20?",
    "How do I sum up the cost?",
    "Why is the total cost so high?",
    "",
])
def test_nothing_is_worked_out_when_the_question_may_mean_something_else(question):
    assert result(question) is None


@pytest.mark.parametrize("question,name,lines", [
    ("What is the total cost per city?", "the total Cost for each City", ["Oslo: $1,200.20", "Lima: $900.20", "Cairo: $2,000.00"]),
    ("What was the average cost of the trips to every city?", "the average Cost for each City", ["Oslo: $600.10", "Lima: $900.20", "Cairo: $2,000"]),
    ("List the average cost by city.", "the average Cost for each City", ["Oslo: $600.10", "Lima: $900.20", "Cairo: $2,000"]),
    ("How many trips went to each city?", "the number of rows for each City", ["Oslo: 2", "Lima: 1", "Cairo: 1"]),
    ("What is the highest cost in each city?", "the highest Cost for each City", ["Oslo: $1,200.10 (T1)", "Lima: $900.20 (T2)", "Cairo: $2,000.00 (T4)"]),
    ("Which trip had the lowest cost for every city?", "the lowest Cost for each City", ["Oslo: $0.10 (T3)", "Lima: $900.20 (T2)", "Cairo: $2,000.00 (T4)"]),
    ("How many trips cost more than $1,000 per city?", "the number of rows for each City", ["Oslo: 1", "Lima: 0", "Cairo: 1"]),
])
def test_a_result_for_each_group(question, name, lines):
    text, rows = work_out(question, TRIPS)
    assert text.startswith(f'The answer is this list: {name}, over all 4 rows of the table "Business trips"') and rows == lines


@pytest.mark.parametrize("question,answer", [
    ("Which city has the highest total cost?", "Cairo. Of the 3 entries under City, it has the highest total Cost: $2,000.00,"),
    ("In which city is the average cost the lowest?", "Oslo. Of the 3 entries under City, it has the lowest average Cost: $600.10,"),
    ("Which city had the most trips?", "Oslo. Of the 3 entries under City, it has the highest number of rows: 2,"),
    ("To which city did the fewest trips go?", "Lima and Cairo. Of the 3 entries under City, they have the lowest number of rows: 1,"),
    ("What is the most common city?", "Oslo. Of the 3 entries under City, it has the highest number of rows: 2,"),
])
def test_the_group_with_the_highest_or_lowest_result(question, answer):
    assert result(question).startswith(f"The answer is: {answer} over all 4 rows")


BOOKS = FullTable("a.md", 1, "Books", ["Book", "Author", "Genre", "Pages"], [
    ["A", "Ada", "Novel", "10"], ["B", "Ada", "Atlas", "40"], ["C", "Bo", "Novel", "21"], ["D", "Bo", "Novel", "30"], ["E", "Ada", "Novel", "15"],
    ["F", "Cy", "Atlas", "7"]])


@pytest.mark.parametrize("question,ending", [
    ("What is the median number of pages of the books?", "The median Pages of all 6 rows of the table \"Books\" is 18."),
    ("What is the median number of pages of a novel?", "The median Pages of the 4 rows where Genre is Novel of the table \"Books\" is 18."),
    ("What are the average and the median number of pages?", "is 20.50, and the median is 18."),
    ("What are the total, average and median number of pages?", "The total Pages of all 6 rows of the table \"Books\" is 123, and the average is 20.50, "
                                                               "and the median is 18."),
])
def test_medians_and_more_than_one_result(question, ending):
    assert result(question, BOOKS).endswith(ending)


@pytest.mark.parametrize("question,start,lines", [
    ("What is the median number of pages per author?", "The answer is this list: the median Pages for each Author", ["Ada: 15", "Bo: 25.50", "Cy: 7"]),
    ("How many books are there per author and genre?", "The answer is this list: the number of rows for each Author and Genre",
     ["Ada, Novel: 2", "Ada, Atlas: 1", "Bo, Novel: 2", "Cy, Atlas: 1"]),
    ("What is the total number of pages by genre and by author?", "The answer is this list: the total Pages for each Genre and Author",
     ["Novel, Ada: 25", "Atlas, Ada: 40", "Novel, Bo: 51", "Atlas, Cy: 7"]),
    ("What are the top 2 authors by total number of pages?", "The answer is this list: of the 3 entries under Author, these 2 have the highest total Pages",
     ["Ada: 65", "Bo: 51"]),
    ("Which author has the second highest total number of pages?", "The answer is: Bo. Of the 3 entries under Author, it has the second highest total Pages: 51", []),
    ("What is the second most common author?", "The answer is: Bo. Of the 3 entries under Author, it has the second highest number of rows: 2", []),
    ("Which authors have an average number of pages above 20?",
     "The answer is: Ada and Bo. Of the 3 entries under Author, only these 2 have an average Pages above 20", ["Ada: 21.67", "Bo: 25.50"]),
    ("Which authors have a total number of pages below 51?", "The answer is: Cy. Of the 3 entries under Author, only this one has a total Pages below 51", ["Cy: 7"]),
    ("Which authors have an average number of pages above 50?", "The answer is: none. Not one of the 3 entries under Author has an average Pages above 50", []),
    ("Which author has more than 2 books?", "The answer is: Ada. Of the 3 entries under Author, only this one has a number of rows above 2", ["Ada: 3"]),
])
def test_two_groups_places_and_limits_on_the_results(question, start, lines):
    text, rows = work_out(question, BOOKS)
    assert text.startswith(start) and rows == lines


def test_two_things_with_the_last_of_the_top_places_give_none():
    table = FullTable("a.md", 1, "Books", BOOKS.names, [*BOOKS.rows, ["G", "Cy", "Novel", "44"]])
    assert work_out("Which 2 authors have the highest total number of pages?", table) is None  # Bo and Cy both have 51


def test_averages_per_group_have_two_decimals():
    table = FullTable("a.md", 1, "Books", ["Book", "Author", "Pages"], [["A", "Ada", "10"], ["B", "Ada", "11"], ["C", "Ada", "11"], ["D", "Bo", "7"]])
    text, rows = work_out("What is the average number of pages per author?", table)
    assert "the average Pages, to two decimals, for each Author" in text and rows == ["Ada: 10.67", "Bo: 7"]


def test_groups_that_are_years_and_things_counted_in_groups():
    table = FullTable("a.md", 1, "Books", ["Book", "Author", "Year", "Pages"],
                      [["A", "Ada", "2020", "10"], ["B", "Ada", "2021", "20"], ["C", "Bo", "2021", "30"], ["D", "Bo", "2021", "5"]])
    assert work_out("How many pages do the books have in total per year?", table)[1] == ["2020: 10", "2021: 55"]
    assert work_out("How many authors are there for each year?", table)[1] == ["2020: 1", "2021: 2"]
    assert "with Year between 2020 and 2021 (both included)" in work_out("How many books have a year between 2020 and 2021?", table)[0]
    assert work_out("How many books by Ada are there?", table)[0].startswith("The answer is: 2.")
    assert work_out("What is the average number of pages per book?", table)[0].endswith("is 16.25.")  # each row is a book
    unnamed = FullTable("a.md", 1, "Books", ["Book", "Author", "Pages"], [["A", "Ada", "1"], ["B", "", "2"], ["C", "Ada", "3"], ["D", "Bo", "3"]])
    assert work_out("What is the total number of pages per author?", unnamed) is None  # whose is B?


def test_years_and_other_columns_with_a_limit():
    names = ["Trip", "City", "Days", "Year"]
    table = FullTable("a.md", 1, "Trips", names, [["T1", "Oslo", "3", "2021"], ["T2", "Oslo", "9", "2021"], ["T3", "Lima", "8", "2021"], ["T4", "Oslo", "7", "2022"]])
    assert work_out("Which year had more than 2 trips?", table)[1] == ["2021: 3"]  # not the years above 2
    assert work_out("Which trips have a year above 2021?", table)[1] == ["T4 (Year: 2022)"]
    assert work_out("What is the average year?", table) is None
    text, rows = work_out("Which cities have trips of more than 5 days?", table)
    assert text.startswith("The answer is: Oslo and Lima. Of all 4 rows of the table \"Trips\", 3 are the ones with Days above 5")
    assert rows == ["Oslo (Trip: T2; Days: 9)", "Lima (Trip: T3; Days: 8)", "Oslo (Trip: T4; Days: 7)"]
    assert compare("What are the top 2 cities by days?", table)[0][1] == [table.rows[1], table.rows[2]]
    assert compare("What are the top 3 cities by days?", table) == []  # Oslo twice


def test_between_two_limits():
    text, rows = work_out("Which trips cost between $2,000 and $900.20?", TRIPS)
    assert text == ('The answer is: these 3. Of all 4 rows of the table "Business trips", they are the ones with Cost between $900.20 and $2,000 '
                    "(both included):")
    assert rows == ["T1 (Cost: $1,200.10)", "T2 (Cost: $900.20)", "T4 (Cost: $2,000.00)"]
    text, rows = work_out("Which trips cost more than $900.20 but less than $2,000?", TRIPS)
    assert "the ones with Cost above $900.20 and below $2,000:" in text and rows == ["T1 (Cost: $1,200.10)"]
    assert result("How many trips to Oslo cost from 1 to 5?").startswith("The answer is: 0.")


def test_things_in_stock_are_not_rows():
    assert result("How many valves do we have?", PARTS) is None
    assert result("How many valves are listed?", PARTS) == (
        'The answer is: 2. The table "Spare parts" has 4 rows, and this counts the 2 rows where Kind is Valve.')
    assert result("How many parts have a stock below 6?", PARTS) == (
        'The answer is: 2. That is how many of all 4 rows of the table "Spare parts" are with Stock below 6.')


def test_a_question_that_names_its_table_is_not_rewritten(pipeline, monkeypatch):
    """In a conversation about the rain in Bergen, the model tied "the North station" to the document about Bergen."""
    for name, column in (("Bergen", "Rain"), ("North station", "Reading")):
        rows = "\n".join(f"| {d} | {d * 3} |" for d in range(1, 8))
        (pipeline.settings.docs_dir / f"{name.split()[0].lower()}.md").write_text(f"# {name}\n\n| Day | {column} |\n|---|---|\n{rows}\n", encoding="utf-8")
    pipeline.ingest()
    monkeypatch.setattr(pipeline, "_stream_call", lambda request: iter(["REWRITTEN " + request["messages"][0]["content"].split("Latest question: ")[1].split("\n")[0]]))
    history = ["What was the total rain in Bergen?"]
    question = "What was the average reading at the North station?"
    assert pipeline.standalone_question(question, history) == question
    for pointing in ("What was the average reading?", "What was the average reading there?", "And the highest reading at the North station?",
                     "What is the North station?"):
        assert pipeline.standalone_question(pointing, history) == f"REWRITTEN {pointing}"


def test_rows_that_repeat_a_name_are_not_counted_as_things():
    table = FullTable("a.md", 1, "Pumps", ["Station", "Speed"], [["A", "1"], ["A", "2"], ["B", "3"]])
    assert result("How many pumps are there?", table) is None
    assert "The answer is: 2. That is the number of different entries under Station" in result("How many stations are there?", table)


def test_a_column_that_is_a_total_itself_is_left_to_the_model():
    table = FullTable("a.md", 1, "Orders", ["Order", "Total cost"], [["A", "1"], ["B", "2"], ["C", "3"]])
    assert result("What is the total cost of order B?", table) is None


def test_the_rows_above_a_limit():
    text, rows = work_out("Which trips cost more than $1,000?", TRIPS)
    assert text == 'The answer is: these 2. Of all 4 rows of the table "Business trips", they are the ones with Cost above $1,000:'
    assert rows == ["T1 (Cost: $1,200.10)", "T4 (Cost: $2,000.00)"]
    assert work_out("Which trips cost less than $0.10?", TRIPS) == (
        'The answer is: none. Not one of all 4 rows of the table "Business trips" is with Cost below $0.10.', [])
    many = FullTable("a.md", 1, "Pumps", ["Pump", "Speed"], [[f"P{i}", str(i)] for i in range(40)])
    text, rows = work_out("Which pumps have a speed of at least 10?", many)
    assert "these 30. Of all 40 rows of the table \"Pumps\", they are the ones with Speed of at least 10; the first 15 are:" in text and rows[0] == "P10 (Speed: 10)" and len(rows) == MAX_LISTED


def test_cost_and_price_stand_for_each_other_unless_both_are_there():
    rows = [["A", "5", "1"], ["B", "7", "2"], ["C", "9", "3"]]
    one = FullTable("a.md", 1, "Parts", ["Part", "Price", "Stock"], rows)
    both = FullTable("a.md", 1, "Parts", ["Part", "Price", "Cost"], rows)
    question = "Which parts cost more than 6?"
    assert work_out(question, one)[1] == ["B (Price: 7)", "C (Price: 9)"]
    assert work_out(question, both)[1] == []  # their cost is 1 to 3
    assert compare("Which part has the lowest cost?", one)[0][1] == [rows[0]]


def test_dates_are_not_numbers():
    table = FullTable("a.md", 1, "Levels", ["Day", "Level"], [[f"{d} May", str(d * 7)] for d in range(1, 9)])
    assert work_out("On which days was the level above 50?", table)[1] == ["8 May (Level: 56)"]
    assert compare("What is the highest day?", table) == []


def test_the_whole_table_is_used_also_for_a_question_that_says_all(pipeline):
    stock = [(n * 37) % 500 for n in range(200)]
    rows = "\n".join(f"| KX-{n} | {s} |" for n, s in enumerate(stock, 100))
    (pipeline.settings.docs_dir / "parts.md").write_text(f"# Spare parts\n\n| Code | Stock |\n|---|---|\n{rows}\n", encoding="utf-8")
    pipeline.ingest()
    question = "What is the total stock of all spare parts?"  # "all" makes it a list question otherwise
    hits = pipeline.retrieve(question, 3)
    said = f'The total Stock of all 200 rows of the table "Spare parts" is {sum(stock):,}.'
    assert hits[0].via == "table" and hits[0].text == f"Spare parts\n\n{said}" and not any("| KX-" in h.text for h in hits[1:])
    assert f"the result is passage 1. {said}" in build_prompt(question, hits)
    assert not any(h.note for h in pipeline.retrieve("List all the spare parts.", 3))
