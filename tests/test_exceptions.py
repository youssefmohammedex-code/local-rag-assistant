"""The rule with an exception that is shown under an answer to a yes/no question (rag.exceptions)."""

import pytest

from rag.cli import report_rules
from rag.exceptions import rules_to_check
from rag.store import Hit

TRAVEL = Hit("Rules > Flights\n\nFlights are allowed for distances over 800 km. For shorter distances you take the train, unless the train takes more than eight hours.",
             "travel.md", 1, 0.5, "Rules > Flights")
RECEIPTS = Hit("Rules > Receipts\n\nReceipts are handed in by 18:00. Later ones are not paid, except when you were ill. The desk is open daily.", "travel.md", 1, 0.5,
               "Rules > Receipts")
TRAIN = "For shorter distances you take the train, unless the train takes more than eight hours."


@pytest.mark.parametrize("question, rules", [
    ("The train takes ten hours. May I fly?", [(1, TRAIN)]),
    ("If the train takes ten hours, may I fly?", [(1, TRAIN)]),
    ("How long may the train take?", []),  # not a yes/no question
    ("Can you tell me how long the train takes?", []),
    ("May I take my dog?", []),  # shares one word only
    ("I was ill. Are my receipts paid?", [(2, "Receipts are handed in by 18:00. Later ones are not paid, except when you were ill.")]),
    ("Are flights over 800 km allowed?", []),  # a rule without an exception
])
def test_the_rule_that_fits_the_question(question, rules):
    assert rules_to_check(question, "", [TRAVEL, RECEIPTS]) == rules


def test_a_rule_further_down_is_only_shown_when_the_answer_cites_it():
    other = Hit("The canteen is open.", "a.md", 1, 0.5)
    hits = [other, other, other, TRAVEL]
    question = "The train takes ten hours. May I fly?"
    assert rules_to_check(question, "You may not fly.", hits) == []
    assert rules_to_check(question, "You may not fly [2, 4].", hits) == [(4, TRAIN)]


def test_sentences_end_after_a_time_and_a_rule_is_shown_once():
    gate = Hit("Late arrival is possible before 18:00. The gate stays closed at night, except for emergencies.", "camp.md", 1, 0.5)
    assert rules_to_check("Is the gate closed at night?", "", [gate, gate]) == [(1, "The gate stays closed at night, except for emergencies.")]


def test_code_and_tables_are_not_rules():
    text = "```\n# the train runs unless the train takes hours\n```\n| train | hours, except nights |\n# Train hours, unless late"
    assert rules_to_check("May the train take ten hours?", "", [Hit(text, "a.md", 1, 0.5)]) == []


def test_the_command_line_shows_the_rule(capsys):
    report_rules("The train takes ten hours. May I fly?", "No [1].", [TRAVEL])
    assert f"“{TRAIN}” [1]" in capsys.readouterr().out
    report_rules("How long may the train take?", "Eight hours [1].", [TRAVEL])
    assert capsys.readouterr().out == ""
