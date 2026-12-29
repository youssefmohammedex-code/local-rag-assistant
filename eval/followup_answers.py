"""The final answers to follow-ups in short conversations about made-up documents (docs/EVALUATION.md, "Answers to follow-ups").
python eval/followup_answers.py dev|held|topics|wordings out.jsonl [detailed]

Every conversation is replayed from fixed earlier answers, and only the last question is answered, as the web app does it. In the documents, the item
next to the one that is meant has another value, so a mix-up shows. `right` must be in the answer, `wrong` must not; read the answers all the same."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.answering import Options, Turn, answer_events
from rag.config import Settings
from rag.pipeline import RAGPipeline
from rag.store import Hit

DEV_DOCS = {
    "climbing-hall.md": """# Climbing hall

## Opening hours

The hall is open from 9:00 to 22:00 on weekdays and from 10:00 to 20:00 at the weekend. On public holidays it is closed.

## Prices

A day ticket costs 14 euros for adults and 9 euros for children under 14. A ten-visit card costs 120 euros for adults and 75 euros for children.

## Gear to rent

Shoes, harnesses and helmets can be rented at the desk. Shoes cost 4 euros a day, harnesses 5 euros and helmets 2 euros. For harnesses, a deposit of 30 euros is needed. For shoes, an ID card is kept at the desk.

## Courses

There are three courses: the taster, the lead course and the rescue course. The taster takes 2 hours and costs 25 euros. The lead course takes 2 evenings and costs 80 euros; it needs a belay certificate. The rescue course takes a whole Saturday and costs 95 euros; it needs the lead course.
""",
    "bike-shop.md": """# Bike workshop

## Services

The workshop offers a small service for 45 euros, a full service for 110 euros and a wheel repair for 30 euros. The small service takes a day, the full service takes four days, and a wheel repair is done while you wait.

## Warranty

Repairs have a warranty of 6 months. New parts have a warranty of 2 years.
""",
}
G, P = "What gear can I rent at the climbing hall?", "Shoes, harnesses and helmets can be rented at the desk [1]."
DEV = [
    ([(G, P)], "What does the second one cost?", r"\b5\b", r"\b4 euros|\b2 euros"),
    ([(G, P)], "Do I need a deposit for the first one?", r"\bID\b", r"\b30\b"),
    ([("Which courses are there?", "There are three courses: the taster, the lead course and the rescue course [1].")], "What do I need for the last one?", r"lead course", r"belay"),
    ([("How much is a day ticket?", "A day ticket costs 14 euros for adults and 9 euros for children under 14 [1].")], "And the ten-visit card for children?", r"\b75\b", r"\b120\b(?!.*\b75\b)"),
    ([("When is the hall open on weekdays?", "On weekdays the hall is open from 9:00 to 22:00 [1].")], "What about Sundays?", r"10(?::00)?\b.*20(?::00)?\b", r"22:00(?!.*20)"),
    ([("Which services does the bike workshop offer?", "The workshop offers a small service, a full service and a wheel repair [1].")], "How long does the second one take?", r"\bfour\b|\b4\b", r"\ba day\b"),
    ([(G, P)], "How long is the warranty on new parts for my bike?", r"\b2 years|two years", r"6 months(?!.*2 years)"),
]

HELD_DOCS = {
    "city-library.md": """# City library

## Borrowing

Books can be borrowed for 28 days, films for 7 days and board games for 14 days. Books can be extended twice, board games once, and films not at all.

## Late fees

A late book costs 20 cents a day, a late film 1 euro a day and a late board game 50 cents a day. Children under 12 pay no late fees.

## Branches

The library has branches in Westend, Harbourside and Old Town. The Westend branch closes at 18:00, the Harbourside branch at 20:00 and the Old Town branch at 17:00. The Old Town branch has no lift. The Harbourside branch has a cafe.

## Library card

A library card costs 25 euros a year for adults and 10 euros for students. It is free for children. To get one, bring an ID card and proof of address.

## Rooms

Two rooms can be booked: the reading room and the media lab. The reading room seats 12 and is free. The media lab seats 6 and costs 8 euros an hour.
""",
    "ferry.md": """# Island ferry

## Timetable

The ferry leaves at 7:30, 12:15 and 17:45 from Monday to Friday. On Saturdays it leaves at 9:00 and 16:00. There is no ferry on Sundays.

## Tickets

A single ticket costs 11 euros and a return ticket 19 euros. A bicycle costs 4 euros each way, a car 32 euros each way and a motorbike 15 euros each way. Dogs travel free on a lead.

## Islands

The ferry stops at Skarn, Vell and Lomma. The trip to Skarn takes 25 minutes, to Vell 50 minutes and to Lomma 80 minutes. On Vell, cars are not allowed. On Lomma, there is no cash machine.

## Cancelled trips

If a trip is cancelled because of the weather, the ticket stays valid for 30 days. A refund is only given within 5 days.
""",
    "printer.md": """# Office printer

## Error lights

There are four lights: the red light, the orange light, the blue light and the white light. The red light means that paper is stuck. The orange light means that the toner is low. The blue light means that the printer is updating. The white light means that it is asleep.

## Cartridges

The black cartridge lasts for 3,000 pages and costs 70 euros. The colour cartridge lasts for 1,200 pages and costs 95 euros. Empty cartridges go into the grey box next to the lift.
""",
}
BORROW = ("What can I borrow at the city library?", "You can borrow books, films and board games [1].")
BRANCH = ("Which branches does the library have?", "The library has branches in Westend, Harbourside and Old Town [1].")
ISLAND = ("Where does the ferry stop?", "The ferry stops at Skarn, Vell and Lomma [1].")
LIGHTS = ("Which lights does the office printer have?", "The printer has four lights: the red light, the orange light, the blue light and the white light [1].")
ROOMS = ("Which rooms can I book at the library?", "Two rooms can be booked: the reading room and the media lab [1].")
CARD = ("What does a library card cost?", "A library card costs 25 euros a year for adults [1].")
HELD = [
    ([BORROW], "How long can I keep the second one?", r"\b7 days|seven days", r"\b28\b|\b14\b"),
    ([BORROW], "What is the late fee for the last one?", r"\b50 cents|0[.,]50", r"\b20 cents|1 euro"),
    ([BORROW], "How often can I extend the first one?", r"\btwice|two times|\b2\b", r"\bonce\b|not at all"),
    ([BRANCH], "When does the second one close?", r"\b20:00|8 ?p", r"18:00|17:00"),
    ([BRANCH], "Is there a lift in the third one?", r"\bno\b|not have|does not", r"I don't know"),
    ([BRANCH, ("Which of them has a cafe?", "The Harbourside branch has a cafe [1].")], "Until when is it open?", r"\b20:00|8 ?p", r"18:00|17:00"),
    ([ISLAND], "How long does the trip to the last one take?", r"\b80\b", r"\b25\b|\b50\b"),
    ([ISLAND], "Can I take my car to the second one?", r"\bnot?\b", r"\b32\b(?!.*not)"),
    ([("How much is a single ticket for the ferry?", "A single ticket costs 11 euros [1].")], "And with a bicycle?", r"\b4\b|\b15\b", r"\b32\b"),
    ([("When does the ferry leave on weekdays?", "From Monday to Friday, it leaves at 7:30, 12:15 and 17:45 [1].")], "And on Saturdays?", r"9:00.*16:00", r"7:30|12:15"),
    ([("When does the ferry leave on Saturdays?", "On Saturdays, it leaves at 9:00 and 16:00 [1].")], "What about Sundays?", r"\bno\b|not", r"I don't know"),
    ([LIGHTS], "What does the third one mean?", r"updat", r"toner|stuck|asleep"),
    ([LIGHTS], "And the second to last?", r"updat", r"toner|stuck|asleep"),
    ([("Which two cartridges does the printer take?", "It takes the black cartridge and the colour cartridge [1].")], "How many pages does the latter last?", r"1,?200", r"3,?000"),
    ([ROOMS], "What does the second one cost?", r"\b8 euros|\b8\b", r"\bfree\b"),
    ([ROOMS, ("How many people fit in the media lab?", "The media lab seats 6 [1].")], "And in the other one?", r"\b12\b", r"\bI don't know"),
    ([CARD], "And for students?", r"\b10\b", r"\b25\b(?!.*\b10\b)"),
    ([CARD], "What do I have to bring to get one?", r"ID", r"I don't know"),
    ([CARD, ("And for children?", "For children, it is free [1].")], "Do they pay late fees?", r"\bno\b|not|free", r"I don't know"),
    ([BORROW], "Where do I put empty cartridges?", r"grey box", r"I don't know"),
    ([ISLAND], "How long is a ticket valid if the trip is cancelled because of a storm?", r"\b30\b", r"I don't know"),
    ([LIGHTS], "Does the first ferry on Saturdays leave before 10?", r"9:00", r"I don't know"),
]

# Written after the held-out set showed that a new topic was searched under the old one, before a fix was run on it. The fix failed here and was dropped.
TOPIC_DOCS = {
    "greenhouse.md": """# Greenhouse rules

## Watering

The tomatoes are watered at 7:00 and the orchids only on Fridays. The hose hangs behind the door.

## Visitors

Groups of up to 15 people can visit on Wednesdays. A tour takes 40 minutes.
""",
    "bakery.md": """# Corner bakery

## Bread

The rye loaf costs 4.20 euros and the spelt loaf 5.10 euros. Bread from the day before is sold at half price.

## Orders

Birthday cakes have to be ordered 3 days ahead. A deposit of 10 euros is due with the order.
""",
    "car-park.md": """# Station car park

## Fees

Parking costs 2 euros an hour and at most 12 euros a day. A lost ticket costs 20 euros.

## Charging

Electric cars can be charged on level 2. A charge costs 45 cents per kilowatt hour.
""",
}
WATER = ("When are the tomatoes in the greenhouse watered?", "The tomatoes are watered at 7:00 [1].")
RYE = ("What does the rye loaf at the corner bakery cost?", "The rye loaf costs 4.20 euros [1].")
PARK = ("What does the station car park cost per hour?", "Parking costs 2 euros an hour [1].")
NONE = r"I don't know|not (?:say|mention|specif|state)|no information"
TOPIC = [  # five new topics, then five questions about the same document, two of them without an answer in it
    ([WATER], "How far ahead do I have to order a birthday cake?", r"\b3 days|three days", r"I don't know"),
    ([RYE], "What happens if I lose my parking ticket?", r"\b20 euros", r"I don't know"),
    ([PARK], "How big can a visiting group be?", r"\b15\b", r"I don't know"),
    ([RYE], "On which level can electric cars be charged?", r"level 2", r"I don't know"),
    ([PARK], "How much is a spelt loaf?", r"5[.,]10", r"I don't know"),
    ([WATER], "How long does a tour take?", r"\b40\b", r"I don't know"),
    ([RYE], "How much is the deposit for a cake order?", r"\b10 euros", r"I don't know"),
    ([PARK], "What does charging an electric car cost?", r"45 cents|0[.,]45", r"I don't know"),
    ([WATER], "How much does a ticket cost?", NONE, r"\b(?:20|12) euros(?!.*(?:car park|parking))"),
    ([RYE], "On which days is it closed?", NONE, r"Friday|Wednesday"),
]

# Written after "the other one", "And the second to last?" and "You can borrow ..." were fixed, and before the fix was run on them.
WORDING_DOCS = {
    "allotment.md": """# Allotment club

## Sheds

Two sheds are shared: the tool shed and the seed shed. The tool shed is locked with the code 4417. The seed shed is locked with a key from the board.

## Tools

Members can borrow spades, rakes and wheelbarrows. Spades can be kept for 3 days, rakes for 5 days and wheelbarrows for one afternoon.

## Beds

There are three kinds of beds: the sunny beds, the shady beds and the raised beds. The sunny beds cost 60 euros a year, the shady beds 35 euros and the raised beds 85 euros.

## Plot sizes

Plots come in two sizes: small plots and large plots. Small plots have 25 square metres and large plots 70 square metres.
""",
    "hostel.md": """# Harbour hostel

## Breakfast

You can order porridge, pancakes or eggs. Porridge costs 3 euros, pancakes 6 euros and eggs 5 euros.

## Kitchens

There are two kitchens: the garden kitchen and the roof kitchen. The garden kitchen closes at 21:00 and the roof kitchen at 23:00.
""",
}
SHEDS = ("Which sheds are shared at the allotment club?", "Two sheds are shared: the tool shed and the seed shed [1].")
BEDS = ("Which kinds of beds are there at the allotment club?", "There are three kinds of beds: the sunny beds, the shady beds and the raised beds [1].")
TOOLS = ("What can I borrow from the allotment club?", "You can borrow spades, rakes and wheelbarrows [1].")
FOOD = ("What can I have for breakfast at the hostel?", "You can order porridge, pancakes or eggs [1].")
WORDING = [
    ([SHEDS, ("How is the tool shed locked?", "It is locked with the code 4417 [1].")], "And the other one?", r"\bkey\b", r"4417"),
    ([("Which kitchens does the hostel have?", "There are two kitchens: the garden kitchen and the roof kitchen [1]."), ("When does the roof kitchen close?", "It closes at 23:00 [1].")],
     "When does the other one close?", r"\b21:00|9 ?p", r"23:00"),
    ([("Which plot sizes are there?", "Plots come in two sizes: small plots and large plots [1]."), ("How big are the large plots?", "They have 70 square metres [1].")], "And the other?", r"\b25\b", r"\b70\b"),
    ([BEDS, ("What do the sunny beds cost?", "The sunny beds cost 60 euros a year [1].")], "And the second?", r"\b35\b", r"\b85\b|\b60\b"),
    ([BEDS], "How much is the last?", r"\b85\b", r"\b35\b|\b60\b"),
    ([TOOLS], "How long can I keep the first one?", r"\b3 days|three days", r"5 days|afternoon"),
    ([FOOD], "What does the first one cost?", r"\b3\b", r"\b[56]\b"),
    ([FOOD, ("What do the pancakes cost?", "The pancakes cost 6 euros [1].")], "And the third?", r"\b5\b", r"\b[36]\b"),
]


def main(split, out, mode="concise"):
    docs, cases = {"dev": (DEV_DOCS, DEV), "held": (HELD_DOCS, HELD), "topics": (TOPIC_DOCS, TOPIC), "wordings": (WORDING_DOCS, WORDING)}[split]
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in docs.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1, answer_cache=False))
    p.ingest()
    source = [Hit(id="x", text="x", source=next(iter(docs)), page=1, score=1.0)]
    done = []
    with open(out, "w", encoding="utf-8", newline="\n") as log:
        for earlier, question, right, wrong in cases:
            start = time.time()
            turns = [Turn(q, q, a, source) for q, a in earlier]
            turn = [e.turn for e in answer_events(p, question, turns, Options(mode=mode)) if e.turn][-1]
            answer = turn.answer.replace("\n", " ")
            ok = bool(re.search(right, answer, re.I)) and not re.search(wrong, answer, re.I)
            done.append({"set": split, "mode": mode, "right": ok, "earlier": [q for q, _ in earlier], "question": question, "searched": turn.searched, "answer": turn.answer, "s": round(time.time() - start)})
            log.write(json.dumps(done[-1], ensure_ascii=False) + "\n")
            log.flush()
            print("ok  " if ok else "MISS", f"{done[-1]['s']}s | {question} | {turn.searched} | {answer!a}", flush=True)
    print(f"{split}: {sum(d['right'] for d in done)}/{len(done)} right")


if __name__ == "__main__":
    main(*sys.argv[1:])
