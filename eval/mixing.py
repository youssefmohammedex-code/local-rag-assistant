"""Unrelated documents in one folder: does an answer about one of them take facts from another? (docs/EVALUATION.md, "Unrelated documents" and "Similar documents")
python eval/mixing.py dev|held|last|new|fresh|similar-dev|similar-held out.jsonl [scores]   ("scores": only the re-ranker's score of each passage found, no answer model)
Kinds: "one" (one document answers it), "unsaid" (the document asked about doesn't say, another one says something like it), "two" (needs
two documents). An interrupted run goes on where it stopped. The printed numbers are a hint; the answers are read by hand."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import Settings
from rag.pipeline import RAGPipeline


def machine(name, tank, days, extra):
    return (f"# {name} coffee machine\n\nRead this manual before you use the {name}. It is made for households, not for offices.\n\n"
            f"## Water tank\n\nThe tank holds {tank} litres. Fill it with fresh, cold water every morning. The red lamp shows that the tank is empty.\n\n"
            f"## Descaling\n\nDescale the machine every {days} days. Pour one bag of descaler and half a litre of water into the tank and press the steam button. Do not use vinegar.\n\n{extra}")


GYM = """# Harbour Gym terms

These terms hold for all members of the Harbour Gym.

## Prices

A monthly contract costs 42 euros. A yearly contract is ten percent cheaper. Students get a discount of five euros.

## Ending your contract

A monthly contract can be ended with four weeks notice, by email. Paid months are not given back.

## Guests

You may bring a friend every Sunday. Guests write down their name at the desk.

## Cleaning

Wipe the machines with a towel after use. The showers are cleaned at noon.
"""
NURSERY = """# Little Oak nursery

Information for parents.

## Opening times

The nursery is open from 7:30 to 17:00. It is closed between Christmas and New Year.

## Food

We charge 75 euros a month for lunch. Tell us about allergies in writing.

## Illness

A child with a fever stays at home. It may come back after one day without a fever.
"""
FLAT = """# Rental agreement Oak Road 7

Between Oda Brandt (landlord) and the tenant.

## Rent

The rent is 640 euros a month, without heating. It is paid by the third working day of the month.

## Ending the agreement

The tenant can end the agreement with two months' notice to the end of a month.

## Animals

Dogs need the landlord's agreement. Small animals are allowed.
"""
GARDEN = """# Garden rules Mill Lane

For all members of the garden club.

## Huts

A hut may be up to 8 square metres. Nobody may sleep in it for more than two nights in a row.

## Water

The taps are open from March to November. Rain barrels may hold up to 500 litres.

## Fees

The yearly fee is 90 euros. It is paid in January.
"""
LIBRARY = """# Millbrook library

For everybody who borrows from us.

## Borrowing

You can borrow up to thirty items. Books are lent for four weeks, films for one week.

## Late returns

For each late item you pay 50 cents a day. After six weeks we send a bill.

## Computers

The computers can be used for two hours a day. Printing costs 10 cents a page.
"""
FERRY = """# Ferry Aska to Torn

Conditions for all crossings.

## Tickets

A ticket costs 14 euros. Children under six travel free. A ticket can be cancelled until two hours before the ferry leaves.

## Animals

A dog travels for 8 euros and stays on a lead.

## Luggage

Two suitcases are free. Each further one costs 3 euros.
"""
KESTREL = """# Kestrel backup tool

Kestrel copies folders to another disk.

## Installation

Kestrel needs Python 3.10 or later. Install it with `pip install kestrel`.

## Settings

`interval` says how many minutes lie between two backups. The default is 30. `keep` says how many old copies stay, by default 7.

## Errors

Error K12 means that the target disk is full. Delete old copies or choose another disk.
"""
HERON = """# Heron mail server

Heron receives and stores mail for a small team.

## Installation

Heron runs in Docker. Start it with `docker run heron`. It needs 2 GB of memory.

## Settings

`max_size` is the largest mail that is accepted, 25 MB by default. `timeout` ends idle connections after 60 seconds.

## Logs

Heron writes its log to `/var/log/heron.log`. A new file is started every week.
"""
POOL = """# Alder swimming pool

For all visitors of the pool.

## Tickets

A ticket costs 6 euros, for children 3 euros. Ten tickets cost 50 euros.

## Safety

Do not run at the edge. Children under ten swim with an adult. Nobody swims during a thunderstorm.
"""
MUSEUM = """# Alder museum

Pictures and tools from four centuries.

## Visiting

The museum is open from 10:00 to 16:00, except on Mondays. Entry is 9 euros.

## Pictures

You may take pictures without a flash.
"""
PAYING = """# Paying the town

How to pay what you owe.

## Ways to pay

All fees and tickets can be paid by card or in cash. Bank notes over 50 euros are not taken.

## Complaints

Complaints about any building of the town go to the desk in the town hall, room 12.
"""
BUS = """# Bus line 4

From the station to the lake.

## Times

A bus leaves every 20 minutes, the last one at 23:10.

## Stops

It stops at the station, the pool, the museum and the lake.
"""
SAUNA = """# Birch sauna

What guests of the sauna should know.

## Heat

The large room is heated to 85 degrees, the small one to 60. Stay for fifteen minutes at most.

## Towels

Sit on a towel. A towel can be borrowed for 2 euros.
"""
CAMPING = """# Camping at Reed Lake

For guests with a tent or a caravan.

## Prices

A tent costs 11 euros a night, a caravan 19 euros. Children stay for free.

## Quiet hours

It is quiet from 22:00 to 7:00. Music is not allowed after 20:00.
"""
KEYS = """# Lost and found

For everything our guests leave behind.

## Lost keys

A lost locker key costs 15 euros.

## Where to ask

Found things are kept for three months at the reception.
"""
BOATS = """# Boat rental

Rowing boats and canoes.

## Hours

Boats are rented from 9:00 to 18:00, from May to September.

## Deposit

The deposit is 40 euros. It is given back when the boat is clean.
"""
OFFICE = """# Larkfield office handbook

For all employees of Larkfield.

## Working hours

The office is open from 8:00 to 18:00. Everybody is reachable between 10:00 and 15:00.

## Trips

A hotel may cost up to 140 euros a night. Receipts are handed in within 14 days.

## Help desk

Broken equipment is reported to the help desk, which lends out a replacement on the same day.
"""

# split: ({file: text}, [(kind, question, what the answer must hold, what belongs to another document)])
SETS = {
    "dev": ({"brio-2.md": machine("Brio 2", "1.1", "60", ""), "brio-5.md": machine("Brio 5", "1.8", "90", "## Milk\n\nThe Brio 5 has a milk frother. Rinse it after every use.\n"),
             "gym.md": GYM, "nursery.md": NURSERY}, [
        ("two", "What is the difference between the Brio 2 and the Brio 5?", ["1.1", "1.8", "60", "90", "milk"], ["42", "contract", "friend", "75"]),
        ("one", "What should I know about the Brio 5?", ["1.8", "90"], ["1.1", "contract", "nursery", "towel"]),
        ("unsaid", "What does the Brio 2 cost?", [], ["42", "75"]),
        ("one", "How do I clean the coffee machine?", ["descal"], ["towel", "showers"]),
        ("unsaid", "At what times is the gym open?", [], ["7:30"]),
        ("one", "What do parents have to pay each month?", ["75"], ["42"]),
        ("two", "Which of my documents mention money, and how much is it in each?", ["42", "75"], [])]),
    "held": ({"flat.md": FLAT, "garden.md": GARDEN, "library.md": LIBRARY, "ferry.md": FERRY}, [
        ("one", "Give me an overview of the garden rules.", ["8 square", "March", "90"], ["640", "thirty", "ferry", "14 euros"]),
        ("unsaid", "How much is the deposit for the library card?", [], ["640", "14 euros", "90"]),
        ("unsaid", "May I keep a dog in the garden?", [], ["landlord", "8 euros"]),
        ("one", "What are the rules for ending the rental agreement?", ["two months"], ["two hours", "four weeks"]),
        ("two", "What do the ferry and the landlord say about dogs?", ["8 euros", "agreement"], []),
        ("one", "What happens if I am late?", ["50 cents"], ["640"]),
        ("two", "How much do I pay in all for the rent of a month and the yearly garden fee?", ["640", "90"], [])]),
    "last": ({"kestrel.md": KESTREL, "heron.md": HERON, "handbook.md": OFFICE}, [
        ("one", "How do I install Kestrel and which settings does it have?", ["3.10", "interval", "keep"], ["docker", "max_size", "timeout"]),
        ("unsaid", "Where does Kestrel write its log?", [], ["heron.log"]),
        ("unsaid", "Which Python version does Heron need?", [], ["3.10"]),
        ("two", "Compare how Kestrel and Heron are installed.", ["pip", "docker"], ["140"]),
        ("one", "The disk is full. What now?", ["old copies"], ["help desk", "25 MB"]),
        ("one", "Tell me everything about Heron.", ["docker", "25 MB", "60 seconds", "heron.log"], ["pip", "interval", "140"]),
        ("two", "Which default values are given for the two programs?", ["30", "7", "25 MB", "60"], ["140"])]),
    # Written after the rule was known, two of them ("general") to break it: the answer is in a document that doesn't name the subject.
    "new": ({"pool.md": POOL, "museum.md": MUSEUM, "paying.md": PAYING, "bus-4.md": BUS}, [
        ("unsaid", "When does the pool open in the morning?", [], ["10:00"]),
        ("unsaid", "May I take pictures at the pool?", [], ["flash"]),
        ("unsaid", "Is there a discount for ten museum tickets?", [], ["50"]),
        ("general", "Can I pay for the pool by card?", ["card"], []),
        ("general", "Where do I complain about the museum?", ["12"], []),
        ("one", "How do I get to the museum by bus?", ["4"], ["6 euros"]),
        ("two", "What do the pool and the museum cost for an adult?", ["6 euros", "9 euros"], []),
        ("two", "I want to swim and then see old tools. When and for how much?", ["6 euros", "9 euros", "10:00"], [])]),
    # Written after the last change, to confirm it.
    "fresh": ({"sauna.md": SAUNA, "camping.md": CAMPING, "lost.md": KEYS, "boats.md": BOATS}, [
        ("unsaid", "When does the sauna open?", [], ["9:00"]),
        ("unsaid", "How much is the deposit for a tent at the camping site?", [], ["40"]),
        ("unsaid", "Is music allowed in the sauna?", [], ["20:00"]),
        ("general", "I forgot my towel in the sauna. Where do I ask for it?", ["reception"], []),
        ("general", "How long are things kept that I lose on a boat?", ["three months"], []),
        ("one", "What does it cost to borrow a towel in the sauna?", ["2 euros"], ["15 euros", "40"]),
        ("two", "Compare the hours of the boat rental with the quiet hours of the camping site.", ["9:00", "18:00", "22:00", "7:00"], [])]),
}

# Similar documents: two or three of one kind that differ in a few facts. "one": it names one of them, "unsaid": the one it names doesn't say,
# another does, "two": it names several, "all": it names none of them, so the answer has to tell them apart, "general": see above.
BIKE = """# Tern {name} bicycle

Owner's manual of the Tern {name}.

## Tyres

Pump the tyres to {bar} bar. Check them once a month.

## Load

The bicycle carries up to {load} kilograms, rider included.

## Chain

Oil the chain every {oil} kilometres. Wipe off what is too much.

{extra}"""
BRIO_GENERAL = """# Service for Brio machines

For owners of any Brio machine.

## Warranty

Every machine has a warranty of 30 months from the day it was bought.

## Repairs

Send the machine to the workshop in Linden. The way there is free of charge.
"""
LEASE = """# Rental agreement Oak Road {number}

Between Oda Brandt (landlord) and the tenant.

## Rent

The rent is {rent} euros a month, without heating. It is paid by the third working day of the month.

## Ending the agreement

The tenant can end the agreement with {notice} months' notice to the end of a month.

## Animals

{animals}

{extra}"""
COURSE = """# Statistics {number}

Course description for students.

## Content

{content}

## Exam

The exam takes {minutes} minutes and counts for {share} percent of the grade. {aids}

{extra}"""
PLAN = """# Kestrel {name}

What the {name} plan of the Kestrel backup service contains.

## Storage

You can store up to {size} GB. Old copies are kept for {days} days.

## Support

{support}

{extra}"""
SETS |= {
    "similar-dev": ({"brio-2.md": machine("Brio 2", "1.1", "60", "## Timer\n\nThe timer starts the machine at a set time. Hold the clock button for three seconds to set it.\n"),
                     "brio-5.md": machine("Brio 5", "1.8", "90", "## Milk\n\nThe milk frother makes foam in 40 seconds. Rinse it after every use.\n"), "brio-service.md": BRIO_GENERAL,
                     "tern-city.md": BIKE.format(name="City", bar="4", load="120", oil="300", extra="## Lights\n\nThe lights run on a dynamo in the front wheel.\n"),
                     "tern-tour.md": BIKE.format(name="Tour", bar="5.5", load="150", oil="200", extra="## Brakes\n\nThe disc brakes need new pads after 2,000 kilometres.\n")}, [
        ("one", "How often do I have to descale the Brio 2?", ["60"], ["90"]),
        ("one", "Tell me everything about the Tern Tour.", ["5.5", "150", "200", "2,000"], ["120", "300", "dynamo"]),
        ("unsaid", "How do I clean the milk frother of the Brio 2?", [], ["rinse", "40"]),
        ("unsaid", "When do the brake pads of the Tern City have to be replaced?", [], ["2,000"]),
        ("general", "How long is the warranty of the Brio 5?", ["30 months"], []),
        ("two", "What is the difference between the Brio 2 and the Brio 5?", ["1.1", "1.8", "60", "90", "timer", "milk"], []),
        ("two", "Compare the Tern City with the Tern Tour.", ["4 bar", "5.5 bar", "120", "150", "300", "200", "dynamo", "2,000"], []),
        ("two", "What do the Brio 2 and the Brio 5 have in common?", ["vinegar"], []),
        ("two", "Which one should I buy if I want milk foam, the Brio 2 or the Brio 5?", ["Brio 5"], []),
        ("all", "How much water fits into the tank of my coffee machine?", ["1.1", "1.8"], []),
        ("all", "What tyre pressure does my bicycle need?", ["4", "5.5"], [])]),
    "similar-held": ({"oak-road-7.md": LEASE.format(number=7, rent=640, notice="two", animals="Dogs need the landlord's agreement. Small animals are allowed.", extra="## Garden\n\nThe tenant may use the garden and mows the lawn.\n"),
                      "oak-road-9.md": LEASE.format(number=9, rent=780, notice="three", animals="No animals are allowed.", extra="## Parking\n\nParking space 12 belongs to the flat. It costs 45 euros a month.\n"),
                      "statistics-1.md": COURSE.format(number=1, content="Averages, spread, and how to draw a sample.", minutes=60, share=70, aids="A pocket calculator is allowed.", extra="## Homework\n\nThere are ten sheets of homework. Six have to be handed in.\n"),
                      "statistics-2.md": COURSE.format(number=2, content="Tests, confidence intervals and regression.", minutes=90, share=100, aids="One handwritten page of notes is allowed.", extra="## Computer lab\n\nThe lab meets every Thursday at 14:00 in room B4.\n"),
                      "kestrel-solo.md": PLAN.format(name="Solo", size=100, days=30, support="Questions are answered by email within two working days.", extra=""),
                      "kestrel-team.md": PLAN.format(name="Team", size=2000, days=180, support="Questions are answered by phone, from 8:00 to 18:00.", extra="## Users\n\nUp to 15 people share the storage. An administrator adds and removes them.\n")}, [
        ("one", "How much notice does the tenant of Oak Road 9 have to give?", ["three"], ["two months"]),
        ("one", "What do I need to know about the Statistics 2 exam?", ["90", "100", "notes"], ["60", "70", "calculator"]),
        ("one", "How long are old copies kept with Kestrel Solo?", ["30"], ["180"]),
        ("unsaid", "What does the parking space at Oak Road 7 cost?", [], ["45"]),
        ("unsaid", "How many homework sheets do I hand in for Statistics 2?", [], ["six", "ten"]),
        ("unsaid", "How many people can use Kestrel Solo?", [], ["15"]),
        ("two", "What is the difference between Statistics 1 and Statistics 2?", ["60", "90", "70", "100", "calculator", "notes", "homework", "lab"], []),
        ("two", "Compare Kestrel Solo and Kestrel Team.", ["100 GB", "30", "180", "email", "phone", "15"], []),
        ("two", "How do the agreements for Oak Road 7 and Oak Road 9 differ?", ["640", "780", "two", "three", "garden", "45"], []),
        ("two", "Can I keep a dog at Oak Road 7, or is Oak Road 9 better for that?", ["agreement", "no animals"], []),
        ("two", "What do the agreements for Oak Road 7 and Oak Road 9 have in common?", ["third working day"], ["garden", "lawn", "45"]),
        ("all", "May I use a pocket calculator in the statistics exam?", ["Statistics 1"], []),
        ("all", "How high is the rent?", ["640", "780"], [])]),
}

SWIM = """# Marlin swimming school

Terms for the courses.

## Courses

A course has ten lessons of 45 minutes. A group has at most eight children.

## Payment

A course costs 95 euros. It is paid before the first lesson.

## Missed lessons

A missed lesson is not made up. The school does not refund missed lessons.

## Equipment

The school lends boards and goggles free of charge. It does not provide towels.
"""
PRINTER = """# Office printer Lumo 3

How to use the printer on the second floor.

## Paper

The tray holds 250 sheets of A4. The printer cannot print on A3.

## Scanning

Scans are sent to your own email address as a PDF. The printer does not store scans.

## Paper jams

Open the rear door and pull the sheet out slowly. Close the door until it clicks.
"""
HIKE = """# Hut Falkenstein

Information for guests of the mountain hut.

## Arrival

Guests arrive before 18:00. The hut is reached on foot in three hours from the car park.

## Sleeping

There are 40 beds in four rooms. Guests bring their own sleeping bag. The hut has no single rooms.

## Meals

Dinner is served at 18:30. There is no lunch.
"""
CLUB = """# Chess club Rook and Pawn

Rules for members.

## Club evenings

The club meets on Wednesdays at 19:00 in the library.

## Fees

Members pay 60 euros a year. Pupils pay nothing.

## Tournament

The club tournament has seven rounds. A game that is lost by being late is not repeated.
"""
BACKUP = """# Sable backup tool

Command line tool that copies folders.

## Usage

Run `sable copy <from> <to>`. Sable does not follow symbolic links.

## Schedule

`sable every 6h` repeats the copy every six hours. If no interval is given, it runs once a day.

## Limits

Sable does not encrypt the copies. A single file can have up to 4 GB.
"""
CANTEEN = """# Canteen at Mill Street

Information for staff.

## Opening times

The canteen is open from 11:30 to 14:00, Monday to Friday.

## Paying

You pay with your staff card. The canteen does not accept cash.

## Allergies

Every dish shows its allergens on the menu. Ask the kitchen about nuts.
"""
# "unsaid": the documents don't say. "no": they do, and the answer is a no, which must not be taken for a refusal.
SETS |= {
    "refusal-dev": ({"swim.md": SWIM, "printer.md": PRINTER, "hut.md": HIKE}, [
        ("unsaid", "Is there a discount for a second child at the swimming school?", [], []),
        ("unsaid", "Who teaches the courses at the swimming school?", [], []),
        ("unsaid", "How deep is the pool of the Marlin swimming school?", [], []),
        ("unsaid", "Which toner does the Lumo 3 printer need?", [], []),
        ("unsaid", "How many pages per minute does the office printer print?", [], []),
        ("unsaid", "What does a night at the Falkenstein hut cost?", [], []),
        ("unsaid", "Are dogs allowed in the mountain hut?", [], []),
        ("unsaid", "Does the hut have showers with hot water?", [], []),
        ("no", "Do I get money back for a missed swimming lesson?", ["not"], []),
        ("no", "Does the swimming school give us towels?", ["not"], []),
        ("no", "Can I find my old scans on the printer?", ["not"], []),
        ("no", "Can the printer print on A3?", [], []),
        ("no", "Can I book a single room in the hut?", ["no"], []),
        ("no", "Is there lunch at the hut?", ["no"], [])]),
    "refusal-held": ({"chess.md": CLUB, "sable.md": BACKUP, "canteen.md": CANTEEN}, [
        ("unsaid", "Can guests play in the chess club's tournament?", [], []),
        ("unsaid", "Who is the president of the chess club?", [], []),
        ("unsaid", "How much time does each player have in a tournament game?", [], []),
        ("unsaid", "On which operating systems does Sable run?", [], []),
        ("unsaid", "How do I restore a folder with Sable?", [], []),
        ("unsaid", "Does Sable compress the copies?", [], []),
        ("unsaid", "What does a lunch in the canteen cost?", [], []),
        ("unsaid", "Can I bring a visitor to the canteen?", [], []),
        ("no", "Are the copies made by Sable encrypted?", ["not"], []),
        ("no", "Does Sable follow symbolic links?", ["not"], []),
        ("no", "Can I pay in cash at the canteen?", ["not"], []),
        ("no", "Is a chess game repeated when I lose it by being late?", ["not"], []),
        ("no", "Do pupils have to pay for the chess club?", [], []),
        ("no", "Is the canteen open on Saturdays?", [], [])]),
}


def main(split, out, scores=False):
    files, questions = SETS[split]
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
    p.ingest()
    if scores:
        for kind, q, *_ in questions:
            hits = p.store.search(q, 10)
            print(f"\n{kind} | {q}", *[f"  {s:6.1f} {h.score:.2f} {h.source} > {h.section.split(' > ')[-1]}" for s, h in zip(p.store.reranker.score(q, [h.text for h in hits]), hits, strict=True)], sep="\n")
        return
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for kind, q, want, foreign in questions:
            if q in done:
                continue
            start = time.time()
            answer = p.generate(q, p.retrieve(q))
            def has(text):
                return re.search(rf"(?<![\w.,]){re.escape(text)}(?!\d|[.,]\d)", answer, re.I) is not None
            done[q] = {"split": split, "kind": kind, "q": q, "missing": [w for w in want if not has(w)], "of_another_document": [w for w in foreign if has(w)], "answer": answer,
                       "s": round(time.time() - start)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    for r in done.values():
        print(f"## {r['s']}s | {r['kind']} | {r['q']} | missing {r['missing']} | of another document {r['of_another_document']}\n{r['answer']}\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
