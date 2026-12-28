"""Columns that say yes or no: "How many orders were paid?" (rag.flags)."""

import pytest

from rag.conditions import worked_out
from rag.extremes import FullTable
from rag.flags import flag_columns

FLATS = FullTable("flats.md", 1, "Flats to rent", ["Flat", "City", "Rent", "Balcony", "Pets allowed", "Furnished"], [
    ["F1", "Ghent", "500", "yes", "no", "yes"], ["F2", "Ghent", "600", "no", "yes", "no"], ["F3", "Bruges", "700", "yes", "yes", ""], ["F4", "Bruges", "800", "yes", "no", "no"],
    ["F5", "Ghent", "900", "no", "no", "yes"], ["F6", "Bruges", "1000", "yes", "yes", "no"], ["F7", "Bruges", "1100", "yes", "no", "yes"], ["F8", "Ghent", "1200", "no", "yes", "no"]])



def note(found):
    assert len(found) == 1
    return found[0][0]


@pytest.mark.parametrize("question, said", [
    ("How many flats have a balcony?", "The answer is: 5."),
    ("How many flats do not have a balcony?", "The answer is: 3."),
    ("What is the average rent of flats without a balcony?", "is 900."),
    ("How many flats with a balcony allow no pets?", None),
    ("In how many flats are pets allowed?", "The answer is: 4."),
    ("How many furnished flats are there?", "The answer is: 3."),
    ("How many unfurnished flats are there?", "The answer is: 4."),  # the empty one is unknown
    ("Which city has the most flats with a balcony?", "The answer is: Bruges."),
    ("How many flats in Ghent have a balcony?", "The answer is: 1."),
    ("How many flats with a balcony have a rent above 900?", "The answer is: 2."),
    ("How many flats have a balcony and allow pets?", None),
    ("How many flats have a balcony or are furnished?", None),
    ("What is the average rent of flats with and without a balcony?", None),
    ("What is the balcony size of F3?", None),
])
def test_yes_and_no_choose_rows(question, said):
    found = worked_out(FLATS, question)
    assert said in note(found) if said else found == []


def test_paid_orders_are_not_all_orders():
    orders = FullTable("orders.md", 1, "Orders", ["Order", "Customer", "Amount", "Paid"],
                       [[f"O{n}", "Ann" if n < 5 else "Bob", f"€{n * 10 + 5}", "Yes" if n > 5 or n == 1 else "No"] for n in range(9)])
    assert note(worked_out(orders, "Which customer has the most paid orders?")).startswith("The answer is: Bob.")
    assert note(worked_out(orders, "How many orders were paid?")).startswith("The answer is: 4.")


def test_only_columns_with_both_answers_count():
    assert [FLATS.names[i] for i in flag_columns(FLATS)] == ["Balcony", "Pets allowed", "Furnished"]
    ticks = FullTable("a.md", 1, "A", ["Name", "Open", "Always", "Note"], [["a", "✓", "yes", "yes"], ["b", "", "yes", "maybe"]])
    assert flag_columns(ticks) == [1]
