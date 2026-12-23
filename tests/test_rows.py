"""The table rows a question asks about are shown again next to it (rag/rows.py)."""

import pytest

from rag.prompts import build_prompt
from rag.rows import matching_rows
from rag.store import Hit


def station(n):
    rows = "\n".join(f"| 2025-{m:02d}-{d:02d} | {n * 100 + m * 10 + d} |" for m in (1, 2, 3) for d in (3, 9, 14))
    return Hit(f"Water station {n} > Readings\n\n| Date | Meter |\n|---|---|\n{rows}", "stations.md", 1, 0.9,
               f"Water station {n} > Readings")


PRICES = Hit("| Item | Code | Price |\n|:--|:-:|--:|\n| Relief valve, small | B32608 | 210.50 |\n| Relief valve, large | A85992 | 340.00 |\n"
             "| Shaft seal, small | C11870 | 95.25 |\n| Shaft seal, large | D40021 | 120.75 |", "prices.md", 1, 0.8)
LEDGER = Hit("Sheet 1\nInvoice Net VAT Total\nINV-100201 1000.00 140.00 1140.00\nINV-100202 2000.00 280.00 2280.00\n"
             "INV-100203 3000.00 420.00 3420.00\nINV-100204 4000.00 560.00 4560.00\n\nPayment is due in 30 days.", "ledger.txt", 1, 0.7)
HITS = [station(1), station(2), station(3), PRICES, LEDGER]


def rows(question, hits=HITS):
    return [r.text for r in matching_rows(question, hits)]


@pytest.mark.parametrize("question,row", [
    ("What was the meter reading of water station 3 on 2025-03-09?", "| 2025-03-09 | 339 |"),  # not 03-03, nor station 1
    ("What does the small relief valve cost?", "| Relief valve, small | B32608 | 210.50 |"),
    ("Which item has the code D40021?", "| Shaft seal, large | D40021 | 120.75 |"),
    ("What is the total of invoice INV-100203?", "INV-100203 3000.00 420.00 3420.00"),
])
def test_the_row_a_question_asks_about(question, row):
    assert rows(question) == [row]


def test_a_comparison_gets_both_rows():
    assert rows("Compare the small and the large relief valve.") == [
        "| Relief valve, small | B32608 | 210.50 |", "| Relief valve, large | A85992 | 340.00 |"]


@pytest.mark.parametrize("question", [
    "What was the highest reading of water station 2?",  # about every row of the station
    "When is payment due?",
    "How do I install it?",
    "",
])
def test_no_rows_when_none_stands_out(question):
    assert rows(question) == []


def test_short_tables_and_prose_hold_no_rows():
    short = Hit("| Size | Price |\n|---|---|\n| small | 10 |\n| large | 20 |", "a.md", 1, 0.9)
    prose = Hit("In 2024 there were 300 students.\nThe fee is 200.", "b.md", 1, 0.9)
    assert rows("What is the price of the small size in 2024?", [short, prose]) == []


def test_a_row_repeated_by_an_overlapping_passage_is_shown_once():
    assert rows("Which item has the code D40021?", [PRICES, PRICES]) == ["| Shaft seal, large | D40021 | 120.75 |"]


def test_the_prompt_shows_the_row_with_its_columns_and_passage():
    prompt = build_prompt("What is the total of invoice INV-100203?", HITS, ids=[11, 12, 13, 14, 15])
    block = prompt[prompt.index("The table rows that match"):]
    assert block.startswith("The table rows that match the question best, copied from the passages:\n"
                            "Passage 15:\nInvoice Net VAT Total\nINV-100203 3000.00 420.00 3420.00\n\nQuestion: ")
    assert "Passage 3, Water station 3 > Readings:\n| Date | Meter |\n" in build_prompt(
        "What was the reading of water station 3 on 2025-03-09?", HITS)


def test_list_answers_and_repairs_are_not_shown_rows():
    question = "What is the total of invoice INV-100203?"
    assert "The table rows" not in build_prompt(question, HITS, instructions="List each one.")
