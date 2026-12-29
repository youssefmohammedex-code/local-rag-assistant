"""Calculations in an answer are done again by code (rag/sums.py)."""

import pytest

from rag.store import Hit
from rag.sums import calculated_again, mistakes, notes
from rag.unsourced import uncited


@pytest.mark.parametrize("line, right", [
    ("The total stock is 565 + 639 + 694 = 1,900 [1].", "565 + 639 + 694 = 1,898, not 1,900"),
    ("- 18 euros (for the pitch) + 4 euros (for electricity) = 23 euros per night", "18 + 4 = 22, not 23"),
    ("It is €114,254 / 322 = $355.34.", "114,254 / 322 = 354.83, not $355.34"),
    ("Without heating it is 3 * (980 - 140) = 2,940 euros.", "3 × (980 - 140) = 2,520, not 2,940"),
    ("The share is (68,184 / 214,440) * 100 = 31.87%.", "(68,184 / 214,440) × 100 = 31.8%, not 31.87%"),
    ("You pay 20 x 0.65 = 14 euros.", "20 x 0.65 = 13, not 14"),
    ("The total is 1,675 euros. This is calculated by adding the rent of 980 euros, the heating of 140 euros and the parking space of 55 euros [1].",
     "980 + 140 + 55 = 1,175, not 1,675"),
    ("The sum of 3 euros and 4 euros is 8 euros.", "3 + 4 = 7, not 8"),
    ("Adding 12 euros and 9 euros gives 22 euros.", "12 + 9 = 21, not 22"),
    ("A student pays 20 euros a month [1]. This is calculated by subtracting the 7 euros discount from the 23 euros monthly cost mentioned in passage 2.",
     "23 - 7 = 16, not 20"),
    ("Over 12 months, this is \\(23 \\times 12 = 286\\) euros [1].", "23 × 12 = 276, not 286"),
    ("It costs 5.60 euros (0.12 * 45 = 5.60).", "0.12 × 45 = 5.4, not 5.60"),
])
def test_a_wrong_result_is_found(line, right):
    assert mistakes(line) == [right]


@pytest.mark.parametrize("line", [
    "2,400 euros (budget) - 650 euros (fence) - 390 euros (pump) = 1,360 euros [1, 2].",
    "10 / 26 = 38.46%", "10/26 * 100 = 38.46%", "1,693 / 5 = 338.6", "3,323 / 7 ≈ 474.71", "2 / 3 = 0.66", "2 / 3 = 0.67", "35% * 20 = 7 euros",
    "1,234 * 3 = about 3,700",
    "seq 10 | tqdm # 1 + 2 + ... + 10 = 55",  # not all of it is there
    "18 + 4 = 22 * 3 = 66",  # two steps in one
    "100 - 20% = 80",
    "The sum is 1,675 euros. It is calculated by adding the rent of 980 euros for 24 months and 55 euros.",
    "The total is 20 euros, the sum of 4 euros per person and 2 euros.",
    "Adding 3 eggs and 200 grams of flour gives a dough of 5 pancakes.",
    "The rent went up by adding 20 euros.",
    "A student pays 16 euros. This is calculated by subtracting the 7 euros discount from the 23 euros monthly cost.",
    "Subtracting 3 days from 14 May gives 11 May.",
    "Set x = 4 and y = 3 + 2.", "Version 1.2 - 1.4 = supported", "2020 - 2024", "10 / 0 = 5",
])
def test_what_is_right_or_unclear_is_left_alone(line):
    assert mistakes(line) == []


@pytest.mark.parametrize("line, wrong", [
    (r"This totals to \(18 \times 75 + 600 = 1800 + 600 = 2400\) euros [2].", ["18 × 75 + 600 = 1,950, not 2400"]),
    ("2 * 28 euros + 2 * 9 euros = 56 euros + 18 euros = 75 euros", ["2 × 28 + 2 × 9 = 74, not 75"]),
    ("3 * (980 - 140) = 3 * 840 = 2,940", ["3 × (980 - 140) = 2,520, not 2,940"]),
    ("18 * 75 + 600 = 1350 + 600 = 1,950", []),
    ("100 / 3 * 2 = 33.33 * 2 = 66.66", []),
    ("38 + 96 = 134 + 54 = 188", []),  # running totals: careless signs, right results
    ("12 * 30 = 360 * 2 = 720", []),
    ("18 * 75 = 1350 + 600 = 1950", []),
])
def test_a_calculation_with_a_step_in_the_middle(line, wrong):
    assert mistakes(line) == wrong


def test_the_right_result_stands_behind_the_wrong_one():
    answer = "## Costs\n- Two nights: 85 + 85 = 160 euros [1].\n- Three nights: 255 euros [1].\n```\n1 + 1 = 3\n```\n| 1 + 1 = 3 |"
    fixed = calculated_again(answer)
    assert fixed.split("\n")[1] == "- Two nights: 85 + 85 = 160 euros [1]. *(Calculated again: 85 + 85 = 170, not 160.)*"
    assert fixed.replace(" *(Calculated again: 85 + 85 = 170, not 160.)*", "") == answer
    assert calculated_again(fixed) == fixed  # a saved answer
    assert notes(fixed) == ["85 + 85 = 170, not 160."] and not notes(answer)
    assert not uncited(fixed)  # the note isn't the model's claim
    long = calculated_again("It is " + " + ".join(["1,100"] * 20) + " = 21,000.")
    assert long.endswith("*(Calculated again: the 20 numbers come to 22,000, not 21,000.)*")


def test_a_later_step_goes_on_with_the_right_result():
    fixed = calculated_again("- Costs: 38 + 96 + 54 + 17 + 8 = 193 euros [2].\n- Deposit: 60 euros.\n- Left: 193 - 60 = 133 euros.")
    assert notes(fixed) == ["38 + 96 + 54 + 17 + 8 = 213, not 193.", "213 - 60 = 153, not 133."]
    fixed = calculated_again("- 3 * (980 - 140) = 2,940.\n- 2,940 + 60 = 3,000.")  # the steps are wrong here, not the result
    assert notes(fixed) == ["3 × (980 - 140) = 2,520, not 2,940."]


def test_every_answer_goes_through_it(pipeline):
    hit = Hit(id="a", text="A night costs 85 euros.", source="a.md", page=1, score=1.0)
    text, corrected = pipeline.fix_citations("Two nights cost 85 + 85 = 160 euros [1].", [hit])
    assert text.endswith("*(Calculated again: 85 + 85 = 170, not 160.)*") and not corrected
