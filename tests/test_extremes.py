"""Highest and lowest values of a table are compared by code (rag/extremes.py)."""

import random

import pytest

from rag.chunking import with_lookahead, without_lookahead
from rag.extremes import FullTable, asked_extremes, compare, extremes_shown, split_row, tables_in, whole_tables
from rag.loaders import Page
from rag.prompts import build_prompt
from rag.ranks import ranked

MONTHS = ("January", "February", "March", "April")
PARTS = FullTable("parts.md", 1, "Spare parts", ["Code", "Kind", "Net price", "Gross price", "Stock", "Since"], [
    ["KX-1", "Valve", "$1,200.50", "$1,428.60", "7", "2019"],
    ["KX-2", "Seal", "$80.00", "$95.20", "", "2021"],
    ["KX-3", "Valve", "$310.00", "$368.90", "45", "2020"],
    ["KX-4", "Bearing", "$2,040.00", "$2,427.60", "12", "2021"],
    ["KX-5", "Seal", "$95.00", "$113.05", "7", "2018"],
])


def found(question, table=PARTS):
    return [[row[0] for row in rows] for _, rows in compare(question, table)]


@pytest.mark.parametrize("question,codes", [
    ("Which part has the highest stock?", [["KX-3"]]),
    ("What is the lowest net price?", [["KX-2"]]),  # 80 is less than 1,200.50, and "$1,200.50" is a number
    ("Which valve has the highest gross price?", [["KX-1"]]),  # of the valves only
    ("Which part listed under the kind valve has the lowest stock?", [["KX-1"]]),
    ("Which part has the least stock?", [["KX-1", "KX-5"]]),  # both, and the empty cell is not 0
    ("What are the highest and the lowest stock of the spare parts?", [["KX-3"], ["KX-1", "KX-5"]]),
])
def test_the_row_a_question_asks_for(question, codes):
    assert found(question) == codes


@pytest.mark.parametrize("question,codes,said", [
    ("Which part has the second highest stock?", ["KX-4"], "this one, Code KX-4, has the second highest Stock"),
    ("What is the third-lowest gross price?", ["KX-3"], "this one, Code KX-3, has the third lowest Gross price"),
    ("Which part has the 2nd lowest stock?", ["KX-4"], "this one, Code KX-4, has the second lowest Stock (equal numbers share a place)"),  # 7, 7, 12
    ("What are the top 2 parts by stock?", ["KX-3", "KX-4"], "these 2 have the highest Stock, in this order"),
    ("Name the three parts with the highest net price.", ["KX-4", "KX-1", "KX-3"], "these 3 have the highest Net price, in this order"),
    ("Which 3 parts have the highest stock?", ["KX-3", "KX-4", "KX-1", "KX-5"], "in this order (the last 2 are equal)"),
    ("What are the two lowest gross prices of the valves?", ["KX-3", "KX-1"], "Of the 2 rows where Kind is Valve"),
])
def test_places_of_an_order(question, codes, said):
    [(what, rows)] = compare(question, PARTS)
    assert [r[0] for r in rows] == codes and said in what


def test_a_place_is_said_in_the_passage_too():
    [(note, text)] = extremes_shown(PARTS, "Which part has the second highest stock?")
    said = 'The answer is this row. Of all 5 rows of the table "Spare parts", this one, Code KX-4, has the second highest Stock:'
    assert note.startswith(f"{said}\nCode: KX-4;") and text.startswith(f"{said}\n\n| Code |") and text.count("| KX-") == 1
    assert extremes_shown(PARTS, "Which part has the highest stock?")[0][1].startswith("| Code |")


@pytest.mark.parametrize("question,plain,places", [
    ("What are the three cheapest trips?", "What are the cheapest trips?", (1, 3)),
    ("What are the top 5 most expensive trips?", "What are the most expensive trips?", (1, 5)),
    ("What are the bottom two shops by sales?", "Which shops have the lowest sales?", (1, 2)),
    ("What was the 12th highest reading?", "What was the highest reading?", (12, 12)),
    ("Which 2 year plan has the lowest price?", None, None),  # not two plans
    ("Which 2 runners had the best time?", None, None),
    ("Who are the top 3 runners by time?", None, None),  # the lowest ones
    ("What are the top 10% of the sales?", None, None),
    ("How long is the second most important step?", "How long is the most important step?", (2, 2)),  # which no table accounts for
    ("Which is the second step?", None, None),
])
def test_ranked(question, plain, places):
    assert ranked(question) == (plain or question, places)


@pytest.mark.parametrize("question", [
    "What is the highest price?",  # net or gross?
    "Which part has the second highest and the lowest stock?",
    "Which part has the sixth highest stock?",  # there are 3 different ones
    "What are the top 5 parts by stock?",  # one has none
    "What are the top 3 parts by city?",
    "What are the top 50 parts by stock?",
    "Which second part has the highest stock?",
    "What is the second highest price?",
    "What is the highest stock in Cairo?",  # nothing in the table is about Cairo
    "Which part has the highest stock except KX-3?",
    "Which part not made in 2021 has the highest stock?",
    "Which part under 100 dollars has the highest stock?",
    "Which part under the limit has the highest stock?",
    "Which part has at least 7 in stock?",
    "Is most of the stock valves?",
    "What is the average of the highest stock?",
    "Which pump has the highest stock?",  # no pumps here
    "What is the maximum length of a password?",
    "What is the stock of KX-3?",
    "Which part is the heaviest?",
    "",
])
def test_no_comparison_when_a_word_is_not_accounted_for(question):
    assert found(question) == []


def test_a_total_is_not_the_highest_row():
    rows = [["Oslo", "Coast", "50"], ["Bergen", "Coast", "70"], ["Hamar", "Inland", "20"]]
    table = FullTable("sales.md", 1, "Sales", ["City", "Region", "Sales"], [*rows, ["**Total**", "", "140"]])
    assert found("Which city had the highest sales?", table) == [["Bergen"]]
    unsure = FullTable("sales.md", 1, "Sales", ["City", "Region", "Sales"], [*rows, ["Total coast", "", "120"]])
    assert found("Which city had the highest sales?", unsure) == []


def test_no_comparison_when_a_word_may_mean_all_rows_or_some():
    table = FullTable("a.md", 1, "Valve and seal prices", PARTS.names, PARTS.rows)
    assert found("What is the highest gross price of a valve?", table) == []
    assert found("What is the highest gross price?", table) == [["KX-4"]]


@pytest.mark.parametrize("cells", [
    ["5 kg", "300 g", "2 kg"],  # different units
    ["1.234,56", "2.000,00", "3.100,10"],  # another way to write numbers
    ["12", "about 15", "9"],
    ["2025-01-02", "2025-01-03", "2025-01-04"],
    ["", "-", "7"],  # too few to compare
])
def test_columns_that_are_not_plain_numbers_are_not_compared(cells):
    table = FullTable("a.md", 1, "Bags", ["Bag", "Weight"], [[f"b{i}", c] for i, c in enumerate(cells)])
    assert found("Which bag has the highest weight?", table) == []


def test_numbers_in_one_unit_are():
    table = FullTable("a.md", 1, "Bags", ["Bag", "Weight"], [["a", "5 kg"], ["b", "**12 kg**"], ["c", "-3 kg"]])
    assert found("What are the highest and lowest weight?", table) == [["b"], ["c"]]


def test_asked_extremes():
    assert [(best, word) for best, word, _ in asked_extremes("What is the cheapest trip?")] == [(min, "cheapest")]
    assert asked_extremes("What does at most 3 mean?") == [] == asked_extremes("How do I sort a table?")


def test_tables_are_read_with_escaped_bars_and_broken_ones_are_not():
    assert tables_in("| A | B |\n|---|---|\n| x \\| y | 1 |\n\ntext") == [(["A", "B"], [["x | y", "1"]])]
    assert tables_in("| A | B |\n|---|---|\n| 1 | 2 |\n| 3 |") == []


def test_a_table_that_goes_on_on_the_next_page_is_one():
    head = "| A | B |\n|---|---|\n"
    texts = [(1, f"Text\n\n{head}| 1 | 2 |"), (2, f"{head}| 3 | 4 |\n\nEnd"), (3, f"{head}| 5 | 6 |")]
    assert whole_tables(texts) == [(1, ["A", "B"], [["1", "2"], ["3", "4"]]), (3, ["A", "B"], [["5", "6"]])]
    two_sections = [(1, f"{head}| 1 | 2 |"), (1, f"{head}| 3 | 4 |")]  # with the same name, in one Markdown file
    assert len(whole_tables(two_sections)) == 2


def big_table(pipeline):
    rng = random.Random(4)
    stock = rng.sample(range(100, 9000), 200)
    rows = [f"| KX-{n} | {s} | {rng.randint(100, 999)} |" for n, s in enumerate(stock, 100)]
    text = "# Parts\n\nCounted in May.\n\n| Code | Stock | Weight |\n|---|---|---|\n" + "\n".join(rows) + "\n\nEnd of the list.\n"
    (pipeline.settings.docs_dir / "parts.md").write_text(text, encoding="utf-8")
    pipeline.ingest()
    return rows, rows[stock.index(max(stock))]


def test_the_whole_table_is_compared_not_only_the_passages_found(pipeline):
    rows, best = big_table(pipeline)
    [(_, text)] = pipeline.store.section_texts("parts.md", "Parts")
    assert [r for r in text.split("\n") if r.startswith("| KX-")] == rows  # put together without gaps or repeats
    question = "Which code has the highest stock?"
    hits = pipeline.retrieve(question, 3)
    assert hits[0].via == "table" and hits[0].text.split("\n")[-1] == best
    assert not any("| KX-" in h.text for h in hits[1:])  # the rows it was compared with are not needed any more
    code, stock, weight = split_row(best)
    assert (f'the result is passage 1. Of all 200 rows of the table "Parts", this one, Code KX-114, has the highest Stock:\n'
            f"Code: {code}; Stock: {stock}; Weight: {weight}") in build_prompt(question, hits)
    assert pipeline.retrieve("What is the stock of code KX-150?", 3)[0].note == ""


def test_two_tables_that_both_answer_give_none(pipeline):
    for name in ("north", "south"):
        table = "\n".join(f"| {d} May | {d * 7} |" for d in range(1, 9))
        (pipeline.settings.docs_dir / f"{name}.md").write_text(f"# Readings\n\n| Day | Level |\n|---|---|\n{table}\n", encoding="utf-8")
    pipeline.ingest()
    assert not any(h.note for h in pipeline.retrieve("What was the highest level?", 4))
    assert [h.source for h in pipeline.retrieve("What was the highest level in the north?", 4) if h.note] == ["north.md"]


def test_a_small_table_is_not_mixed_up_with_the_next_sections(pipeline):
    """A tiny section's passage also holds the text after it (rag.chunking.with_lookahead)."""
    def shop(name, sales):
        return f"## {name} shop\n\n| Month | Sales |\n|---|---|\n" + "".join(f"| {m} | {s} |\n" for m, s in zip(MONTHS, sales, strict=True))

    text = "# Bakery\n\n" + shop("Mill", [10, 30, 20, 25]) + "\n" + shop("Market", [70, 50, 90, 60]) + "\n## Kiosk\n\nClosed.\n"
    (pipeline.settings.docs_dir / "bakery.md").write_text(text, encoding="utf-8")
    pipeline.ingest()
    store = pipeline.store
    assert any("90" in h.text for h in store.search("Mill shop", 9) if h.section.endswith("Mill shop"))  # it does borrow
    [(_, mill)] = store.section_texts("bakery.md", "Bakery > Mill shop")
    assert mill.split("\n")[-1] == "| April | 25 |"
    for name, month in (("Mill", "February"), ("Market", "March")):
        [note] = [h.note for h in pipeline.retrieve(f"Which month had the highest sales at the {name} shop?", 4) if h.note]
        assert f"{name} shop" in note and f"Month: {month};" in note


@pytest.mark.parametrize("own,section,following,limit", [
    ("Short.", "A > Next", "Line one of the next.\n\nMore.", 900),
    ("Short.\n\n| A | B |\n|---|---|\n| 1 | 2 |", "Next", "| A | B |\n|---|---|\n" + "| 3 | 4 |\n" * 40 + "| 5 | 6 |", 200),  # cut off
    ("No heading follows.", "", "Text on the next page, which goes on for a while.", 900),
])
def test_borrowed_text_can_be_taken_out_again(own, section, following, limit):
    pages = [Page("a.md", 1, own, "First", 0), Page("a.md", 1, following, section, 1)]
    text = with_lookahead(pages, 0, 300, limit)
    assert text != own and without_lookahead(text, section, following) == own
    assert without_lookahead(own, section, following) == own
