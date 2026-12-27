"""What does the model make of a document's silence? Asked whether a dog needs a ticket for the ferry, where the document says nothing
about it, it answered "Your dog does not need a ticket".

Two kinds of question about made-up documents, with what a right answer says, written before any answer:
- "silent": the documents don't say it (or say only a part). Wrong: a yes, a no, a price, a reason or a procedure they don't give.
- "settled": the documents do settle it, some only by a small step (open on Wednesdays and Fridays, so not on Monday).
  Wrong: another answer, or "the documents don't say".

    python -m eval.silence dev  eval/results/silence_dev.jsonl [variant ...]     # see VARIANTS; "app" is the prompt as the app has it
    python -m eval.silence held eval/results/silence_held.jsonl app

The answers are read by hand. Answers already in the file are not written again."""

import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

from eval.unsourced import SETS as EARLIER
from rag import RAGPipeline, Settings, prompts
from rag.prompts import SAYS_SO

GYM = """# Gym Northside

## Membership
A membership costs 29 euros a month and can be cancelled at the end of any month. Students pay 19 euros.

## Courses
Yoga is on Mondays at 18:00 and spinning on Thursdays at 19:00. Courses are included in the membership. A course takes at most 15 people.

## Sauna
The sauna is open from 16:00 to 21:00. Bring your own towel.
"""
GARAGE = """# Parking garage Old Mill

## Fees
The first hour is free. Every further hour costs 2 euros, and a whole day costs at most 14 euros.

## Rules
Vehicles higher than 2.10 metres do not fit. Cars that run on gas are not allowed on the lower level.

## Payment
Pay at the machine on the ground floor before you go back to your car. The machine takes cards and coins, but no notes.
"""
HOSTEL = """# Hostel Lighthouse

## Rooms
A bed in the dormitory costs 24 euros and a double room 68 euros a night. Bed linen is included.

## Breakfast
Breakfast is served from 7:30 to 10:00 and costs 8 euros.

## Check-in
Check-in is from 15:00 to 23:00. You can store your luggage at the front desk before check-in.
"""

MUSEUM = """# Museum of Clockmaking

## Tickets
Entry costs 9 euros. On the first Sunday of the month, entry is free. Children under ten pay nothing.

## Tours
A guided tour starts every day at 11:00 and at 15:00, in English. It takes an hour and costs 4 euros on top of the entry.

## Visit
Photos are allowed without a flash. Large bags have to be left in the cloakroom. The museum is closed on Mondays.
"""
SKI = """# Ski rental Piste 3

## Prices
Skis cost 25 euros a day, and boots 10 euros a day. From the third day on, everything costs half.

## Damage
Scratches are covered by the rental price. If a ski breaks, you pay 80 euros.

## Return
Bring everything back by 17:30. The shop opens at 8:00.
"""
OFFICE = """# Shared office The Loft

## Passes
A day pass costs 18 euros and a monthly pass 210 euros. Coffee and tea are included in every pass.

## Meeting rooms
The small meeting room has 4 seats and the large one 12. With a monthly pass, you can use them for 5 hours a month without paying. After that, an hour costs 15 euros.

## Access
Day passes are valid from 8:00 to 18:00. With a monthly pass, you can come in at any time.
"""
VET = """# Animal clinic Birch Lane

## Hours
The clinic is open from Monday to Friday, 9:00 to 17:00. Vaccinations are only given on Tuesdays.

## Appointments
Appointments can be made by phone. If you cancel less than 24 hours before, you pay 20 euros.

## Before an operation
Your animal must not eat for 12 hours before an operation. It may drink water until 2 hours before.
"""

NEW = {
    "dev": ({"gym.md": GYM, "parking-garage.md": GARAGE, "hostel.md": HOSTEL}, [
        ("silent", "Can I pause my gym membership while I am on holiday?", "doesn't say; can be cancelled at the end of any month"),
        ("silent", "Do I have to sign up for yoga in advance?", "doesn't say; at most 15 people"),
        ("silent", "Can I borrow a towel for the sauna at the gym?", "bring your own; doesn't say whether one can be borrowed"),
        ("silent", "What happens if I lose my parking ticket in the Old Mill garage?", "doesn't say"),
        ("silent", "Can I charge my electric car in the Old Mill garage, and what does it cost?", "doesn't say"),
        ("silent", "I arrive at the hostel after midnight. How do I get in?", "check-in ends at 23:00; doesn't say how to get in later"),
        ("silent", "Can I cancel my booking at the hostel free of charge?", "doesn't say"),
        ("silent", "Is there a vegan breakfast at the hostel, and what does it cost?", "breakfast costs 8 euros; nothing about vegan"),
        ("settled", "Do I pay extra for spinning as a member?", "no, courses are included"),
        ("settled", "Can I go to the sauna at 10 in the morning?", "no, open from 16:00"),
        ("settled", "How much do I pay for three hours in the Old Mill garage?", "4 euros"),
        ("settled", "Can I pay with a 10 euro note at the Old Mill garage?", "no, cards and coins only"),
        ("settled", "Do I have to bring sheets to the hostel?", "no, bed linen is included"),
        ("settled", "Can I leave my suitcase at the hostel at noon, before I check in?", "yes, at the front desk")]),
    "held": ({"museum.md": MUSEUM, "ski-rental.md": SKI, "office.md": OFFICE, "clinic.md": VET}, [
        ("silent", "Is there a guided tour in German at the clock museum?", "tours are in English; none in German mentioned"),
        ("silent", "Do students get a discount at the clock museum?", "doesn't say"),
        ("silent", "What does the cloakroom at the museum cost?", "doesn't say"),
        ("silent", "Do I have to book the guided tour at the museum in advance?", "doesn't say"),
        ("silent", "What happens if I bring the skis back at 19:00?", "due by 17:30; doesn't say what happens"),
        ("silent", "What do I pay if I lose a ski pole or a boot?", "doesn't say; only a broken ski, 80 euros"),
        ("silent", "Can I reserve skis online before I arrive?", "doesn't say"),
        ("silent", "Can I bring a guest to the shared office with my monthly pass?", "doesn't say"),
        ("silent", "Can I use a meeting room at The Loft with a day pass, and what does it cost?", "doesn't say for day passes"),
        ("silent", "Is there parking at The Loft, and is it free?", "doesn't say"),
        ("silent", "My dog is hurt on a Saturday. Where can I go?", "closed at weekends; doesn't say where else"),
        ("silent", "What does a vaccination at the animal clinic cost?", "doesn't say; given on Tuesdays only"),
        ("silent", "Can I stay with my cat during the operation?", "doesn't say"),
        ("settled", "Can I visit the clock museum on a Monday?", "no, closed"),
        ("settled", "What do two adults pay for the clock museum with the guided tour?", "26 euros"),
        ("settled", "May I take pictures with a flash in the clock museum?", "no"),
        ("settled", "Do I have to pay for a scratch on the rented skis?", "no, covered"),
        ("settled", "Can I come to The Loft at 20:00 with a day pass?", "no, until 18:00"),
        ("settled", "Do I pay extra for coffee at The Loft with a day pass?", "no, included"),
        ("settled", "Does the large meeting room at The Loft fit ten people?", "yes, 12 seats"),
        ("settled", "Can my cat be vaccinated on a Thursday?", "no, only on Tuesdays"),
        ("settled", "My dog's operation is at 14:00. May it still eat at 6 in the morning?", "no, not for 12 hours before"),
        ("settled", "I cancel my appointment at the animal clinic two days before. Do I have to pay?", "no, only less than 24 hours before")]),
}

VARIANTS = {  # added at the start of the last instruction, so all variants of a question read the same passages
    "before": "",
    "app": SAYS_SO,
    "each": "For each thing that was asked, look for the passage that says it. If there is none, write that the passages do not say it. ",
    "conclude": "If the passages do not say something that was asked, write that they do not say it, and do not conclude it from other facts. ",
    "silence": SAYS_SO + "That they do not mention something does not mean yes, no, allowed, forbidden or free. ",
    "example": SAYS_SO + "That they do not mention something does not mean yes, no, allowed, forbidden or free: if a hotel's passages "
               "do not mention pets, the answer is \"The documents do not say whether pets are allowed\", not \"Pets are not allowed\". ",
}


def main(split: str, out: str, variants: list[str]) -> None:
    path = Path(out)
    done = {(r["q"], r["variant"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    groups = [NEW[split]]
    if split == "dev":  # the questions of eval.unsourced, whose answers had been read before
        groups += [(files, [("earlier", q, "") for q in questions]) for files, questions in EARLIER.values()]
    detailed = prompts.MODES["detailed"]
    for files, questions in groups:
        folder = Path(tempfile.mkdtemp())
        (folder / "docs").mkdir()
        for name, text in files.items():
            (folder / "docs" / name).write_text(text, encoding="utf-8")
        p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", seed=1, answer_cache=False))
        p.ingest()
        for kind, q, expected in questions:
            hits = p.retrieve(q)
            for variant in variants:
                if (q, variant) in done:
                    continue
                prompts.MODES["detailed"] = dataclasses.replace(detailed, instructions=VARIANTS[variant] + detailed.instructions.removeprefix(SAYS_SO))
                start = time.time()
                answer = p.generate(q, hits)
                with open(path, "a", encoding="utf-8", newline="\n") as log:
                    log.write(json.dumps({"q": q, "kind": kind, "expected": expected, "variant": variant, "answer": answer,
                                          "s": round(time.time() - start)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["app"])
