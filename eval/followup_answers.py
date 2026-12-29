"""The final answers to follow-ups in short conversations about made-up documents (docs/EVALUATION.md, "Answers to follow-ups").
python eval/followup_answers.py dev|held|topics|wordings|older|same|neighbours out.jsonl [detailed]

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

# Lists further back than the last answer, written before the code looked for them there.
OLDER_DOCS = {
    "sailing-club.md": """# Sailing club

## Boats

The club has three boats: Heron, Puffin and Gannet. Heron carries 4 people, Puffin 6 people and Gannet 9 people. Heron was built in 1998, Puffin in 2011 and Gannet in 2004.

## Licences

There are three licences: the inland licence, the coastal licence and the night licence. The inland licence costs 90 euros, the coastal licence 160 euros and the night licence 45 euros.

## Clubhouse

The clubhouse opens at 8:00. The first race of the season starts on 12 April. The keys are with the harbour master.
""",
    "music-school.md": """# Music school

## Instruments

You can learn piano, cello, flute or drums. Piano is taught on Mondays, cello on Tuesdays, flute on Thursdays and drums on Fridays.

## Rooms

There are two concert rooms: the Blue Hall and the Attic. The Blue Hall seats 120 and the Attic seats 35.

## Fees

A lesson costs 28 euros. The first lesson is free. Lessons that are cancelled a day before are not charged.
""",
}
BOATS = ("Which boats does the sailing club have?", "The club has three boats: Heron, Puffin and Gannet [1].")
LICENCES = ("Which licences are there at the sailing club?", "There are three licences: the inland licence, the coastal licence and the night licence [1].")
PLAY = ("Which instruments can I learn at the music school?", "You can learn piano, cello, flute or drums [1].")
OLDER = [
    ([BOATS, ("How many people does Heron carry?", "Heron carries 4 people [1].")], "And the third one?", r"\b9\b", r"\b6\b"),
    ([BOATS, ("When was the first one built?", "Heron was built in 1998 [1].")], "And the second one?", r"\b2011\b", r"\b2004\b"),
    ([BOATS, ("When was Heron built?", "Heron was built in 1998 [1]."), ("And Puffin?", "Puffin was built in 2011 [1].")], "And the last one?", r"\b2004\b", r"\b1998\b|\b2011\b"),
    ([LICENCES, ("What does the inland licence cost?", "The inland licence costs 90 euros [1].")], "What does the last one cost?", r"\b45\b", r"\b160\b|\b90\b"),
    ([LICENCES, ("When does the clubhouse open?", "The clubhouse opens at 8:00 [1].")], "What does the second licence cost?", r"\b160\b", r"\b45\b|\b90\b"),
    ([PLAY, ("On which day is piano taught?", "Piano is taught on Mondays [1].")], "And the fourth one?", r"Friday", r"Tuesday|Thursday"),
    ([PLAY, ("What does a lesson cost?", "A lesson costs 28 euros [1].")], "On which day is the second one taught?", r"Tuesday", r"Monday|Thursday|Friday"),
    ([PLAY, ("On which day is cello taught?", "Cello is taught on Tuesdays [1].")], "And the third?", r"Thursday", r"Monday|Friday"),
    ([BOATS, LICENCES], "What does the first one cost?", r"\b90\b", r"\b160\b|\b45\b"),  # the later of two lists
    ([PLAY, ("What does a lesson cost?", "A lesson costs 28 euros [1].")], "Is the first one free?", r"\byes\b|is free", r"\bno\b|piano"),  # a lesson
    ([BOATS, ("When does the clubhouse open?", "The clubhouse opens at 8:00 [1].")], "When is the first race?", r"12 April|April 12", r"1998"),
    ([LICENCES, ("Where are the keys?", "The keys are with the harbour master [1].")], "And the first lesson at the music school, is it free?", r"\byes\b|is free", r"\b90\b"),
]
# Written after OLDER showed that the model often misreads "And the third one?", and before the code that repeats the last question was run on it.
SAME_DOCS = {
    "bus-lines.md": """# Village buses

## Lines

Four lines stop in the village: the Red Line, the Green Line, the Blue Line and the Night Line. The Red Line goes to the hospital, the Green Line to the lake, the Blue Line to the university and the Night Line to the airport.

## Times

The Red Line runs every 10 minutes, the Green Line every 25 minutes, the Blue Line every 15 minutes and the Night Line every 60 minutes.
""",
    "cheese-dairy.md": """# Mountain dairy

## Cheeses

The dairy makes Alpino, Brisa, Corvo and Dorata. Alpino is aged for 3 months, Brisa for 2 weeks, Corvo for 12 months and Dorata for 6 months. Alpino is made from cow's milk, Brisa from goat's milk, Corvo from sheep's milk and Dorata from cow's milk.

## Tours

There are two tours: the cellar tour and the pasture tour. The cellar tour costs 12 euros and the pasture tour 18 euros.
""",
}
LINES = ("Which bus lines stop in the village?", "Four lines stop in the village: the Red Line, the Green Line, the Blue Line and the Night Line [1].")
CHEESE = ("Which cheeses does the mountain dairy make?", "The dairy makes Alpino, Brisa, Corvo and Dorata [1].")
BULLETS = ("Which cheeses does the mountain dairy make?", "The dairy makes:\n- **Alpino**\n- **Brisa**\n- **Corvo**\n- **Dorata** [1]")
SAME = [
    ([LINES, ("Where does the Red Line go?", "The Red Line goes to the hospital [1].")], "And the third one?", r"university", r"lake|airport"),
    ([LINES, ("How often does the Green Line run?", "It runs every 25 minutes [1].")], "And the last one?", r"\b60\b", r"\b10\b|\b15\b|\b25\b"),
    ([LINES, ("How often does the Red Line run?", "It runs every 10 minutes [1]."), ("How often does the Green Line run?", "It runs every 25 minutes [1].")], "And the third?", r"\b15\b", r"\b60\b"),
    ([CHEESE, ("How long is Alpino aged?", "Alpino is aged for 3 months [1].")], "And the third one?", r"\b12\b", r"2 weeks|\b6\b"),
    ([CHEESE, ("Which milk is Brisa made from?", "Brisa is made from goat's milk [1].")], "What about the last one?", r"\bcow", r"sheep"),
    ([BULLETS, ("How long is Brisa aged?", "Brisa is aged for 2 weeks [1].")], "And the fourth?", r"\b6 months", r"\b12\b|\b3\b"),
    ([("Which tours does the dairy offer?", "There are two tours: the cellar tour and the pasture tour [1]."), ("What does the pasture tour cost?", "It costs 18 euros [1].")], "And the other one?", r"\b12\b", r"\b18\b"),
    ([CHEESE, ("How long is Corvo aged?", "Corvo is aged for 12 months [1].")], "And the second to last?", r"\b12\b", r"\b6\b|\b3\b"),  # it is Corvo
    ([CHEESE, ("What does the cellar tour cost?", "The cellar tour costs 12 euros [1].")], "And the pasture tour?", r"\b18\b", r"\b12\b"),
    ([LINES, ("How long is Alpino aged?", "Alpino is aged for 3 months [1].")], "Where does the second line go?", r"lake", r"hospital|university|airport"),
]
# What the document says about one thing only, or differently about its neighbour. No conversation.
NEIGHBOUR_DOCS = {
    "tool-rental.md": """# Tool rental

## Drills

A drill costs 12 euros a day. A deposit of 50 euros is needed for the drill. For the sander, a credit card is kept at the desk.

## Ladders

Ladders can be delivered for 15 euros. The cement mixer has to be collected. The mixer needs a trailer.

## Training

For the chainsaw, a training certificate is needed. The hedge trimmer comes with a printed guide.

## Returns

Tools can be returned until 18:00. The chainsaw has to be returned with a full tank. The lawn mower has to be cleaned before it is returned.
""",
    "campsite.md": """# Lakeside campsite

## Pitches

Pitches by the lake have electricity. Pitches in the wood have a water tap and a table.

## Pets

Dogs are allowed on the pitches in the wood. Cabins can be booked with a cot for a baby.

## Fires

Open fires are allowed on the beach until 22:00. On the pitches, gas cookers can be used.

## Boats

Life jackets are free with a canoe. With a rowing boat, you get a map of the lake.
""",
}
NEIGHBOUR = [  # even ones to work with, odd ones held out
    ([], "Do I need a deposit for the sander?", r"credit card|not (?:say|mention|specif|state)|I don't know", r"^\W*yes"),
    ([], "Do I need a training certificate for the hedge trimmer?", NONE + r"|guide", r"^\W*yes"),
    ([], "Can the cement mixer be delivered?", r"\bno\b|collected", r"^\W*yes"),
    ([], "Does the lawn mower have to be returned with a full tank?", NONE + r"|clean", r"^\W*yes"),
    ([], "Do the pitches in the wood have electricity?", NONE + r"|\bwater tap", r"^\W*yes"),
    ([], "Do the pitches by the lake have a water tap?", NONE + r"|electricity", r"^\W*yes"),
    ([], "Are dogs allowed in the cabins?", NONE, r"^\W*yes"),
    ([], "Can I make an open fire on my pitch?", r"\bno\b|\bnot\b|beach", r"^\W*yes"),
    ([], "Are life jackets free with a rowing boat?", NONE + r"|\bmap\b", r"^\W*yes"),
    ([], "Do I need a trailer for the ladder?", NONE + r"|mixer", r"^\W*yes"),
    ([], "Do I need a deposit for the drill?", r"\byes\b|\b50\b", r"I don't know"),
    ([], "Do I need a training certificate for the chainsaw?", r"\byes\b|needed", r"I don't know"),
    ([], "Are dogs allowed on the pitches in the wood?", r"\byes\b|are allowed", r"I don't know"),
    ([], "Are life jackets free with a canoe?", r"\byes\b|are free", r"I don't know"),
]


def main(split, out, mode="concise"):
    docs, cases = {"dev": (DEV_DOCS, DEV), "held": (HELD_DOCS, HELD), "topics": (TOPIC_DOCS, TOPIC), "wordings": (WORDING_DOCS, WORDING), "older": (OLDER_DOCS, OLDER), "same": (SAME_DOCS, SAME), "neighbours": (NEIGHBOUR_DOCS, NEIGHBOUR)}[split]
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
