"""Items that an answer lists in a sentence (rag.series), and follow-ups that point at one of them."""

import pytest

from rag.followup import referred_item, rewrite_prompt
from rag.series import sentence_items


@pytest.mark.parametrize("text, items", [
    ("pandas requires NumPy, python-dateutil and tzdata.", ["NumPy", "python-dateutil", "tzdata"]),
    ("There are projectors in the Oak Room, the Library, and the Attic.", ["Oak Room", "Library", "Attic"]),
    ("The night bus serves Leeds, York or Hull. It runs on Fridays only.", ["Leeds", "York", "Hull"]),
    ("Research and Development, Legal, and Human Resources moved to the new building.", ["Research and Development", "Legal", "Human Resources"]),
    ("Three tours start here: the seal safari (2 hours), the lighthouse walk (90 minutes) and the sunset cruise.", ["seal safari", "lighthouse walk", "sunset cruise"]),
    ("Dr. Ana Reyes, Prof. Li Wei and Sam O'Neill open the conference.", ["Dr. Ana Reyes", "Prof. Li Wei", "Sam O'Neill"]),
    ("The largest homes are R391 in Bruges, R303 in Ghent and R312 in Ghent.", ["R391 in Bruges", "R303 in Ghent", "R312 in Ghent"]),
    ("Before your first ride, check the tyre pressure, the brake pads and the lights.", ["tyre pressure", "brake pads", "lights"]),
    ("In the first week you get your laptop, meet your mentor and visit the warehouse.", ["laptop", "meet your mentor", "visit the warehouse"]),
    ("Typer needs rich to show formatted errors, shellingham to detect the shell, and colorama on Windows.",
     ["rich to show formatted errors", "shellingham to detect the shell", "colorama on Windows"]),
    ("pandas depends on NumPy, python-dateutil and tzdata, which is only required on Windows.", ["NumPy", "python-dateutil", "tzdata"]),
    ("Requests can be approved by your line manager, the head of finance or the director.", ["line manager", "head of finance", "director"]),
    ("Two contracts end this year: Northgate Cleaning and Bluebird Catering.", ["Northgate Cleaning", "Bluebird Catering"]),
    ("The paints Aqua Matt, Nursery Gloss and Clearcoat are safe. They dry in 2, 4 and 6 hours.", ["Aqua Matt", "Nursery Gloss", "Clearcoat"]),
])
def test_items_of_a_sentence(text, items):
    assert sentence_items(text) == items


@pytest.mark.parametrize("text", [
    "Rain barrels are welcome and may hold up to 500 litres.",
    "The release is a rework of httpcore, addressing issues in the pool and redesigning the API.",
    "In 2022, a late return cost 30 cents, with no exceptions for books or films.",
    "Chess has 13 members, Judo has 14 members, and Rowing has 7 members.",
    "I don't know based on the documents. They discuss tables, progress bars and markdown.",
    "In Hyde Park, Battersea Park, Greenwich Park and Richmond Park dogs are allowed.",  # what is the first one?
    "It works with Leeds, York and Hull. It also needs Python, Rust and Docker.",  # which of the two lists?
    "The numbers are 2, 4 and 6.",
])
def test_no_items_when_it_is_not_clear(text):
    assert sentence_items(text) == []


def test_one_of_two_only_when_the_question_says_so():
    answer = "You can pay by bank transfer or by credit card [2]."
    assert referred_item("Is there a fee for the latter?", answer) == ("latter", "by credit card")
    assert referred_item("Is there a fee for the second one?", answer) is None


def test_another_first_thing_is_no_item():
    answer = "The soup contains celery, mustard and sesame [1]."
    assert referred_item("What is the first train to the airport?", answer) is None
    assert referred_item("Can you leave the third one out?", answer) == ("third", "sesame")


def test_the_prompt_names_the_item():
    prompt = rewrite_prompt("Can you leave the third one out?", ["What is in the soup?"], "It contains celery, mustard and sesame [1].")
    assert 'In this answer, "the third one" is: sesame' in prompt


def test_an_older_answer_only_when_the_question_points_back():
    asked = ["What is in the soup?", "Who cooks it?"]
    older = "It contains celery, mustard and sesame [1]."
    assert "In this answer" not in rewrite_prompt("When does the second one work?", asked, "Ana cooks it [1].", [older])
    assert 'the second one" is: mustard' in rewrite_prompt("Is the second one you mentioned earlier spicy?", asked, "Ana cooks it [1].", [older])
