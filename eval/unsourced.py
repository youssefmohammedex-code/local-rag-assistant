"""Does the citation check point out what the model adds of its own? Questions that the documents answer only in part tempt it to fill the
gap: asked what a dog on the ferry costs, it wrote "the cost is included in the regular ticket price", with no citation.

    python -m eval.unsourced dev eval/results/unsourced_dev.jsonl      # answers the questions with the real model, then shows the check
    python -m eval.unsourced held eval/results/unsourced_held.jsonl
    python -m eval.unsourced sentences                                # sentences written by hand, without the model

Answers already in the file are not written again; their check always is."""

import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

from rag import RAGPipeline, Settings
from rag.citations import check_citations
from rag.entailment import CONTRADICTION, Entailment
from rag.second_search import is_refusal
from rag.store import Hit
from rag.unsourced import closest, loosely_cited, read, unsourced

FERRY = """# Ferry Aurora

## Tickets
A ticket costs 14 euros. Children under six travel free of charge. A bicycle costs 5 euros extra and has to be locked on the car deck.

## Animals
Dogs are allowed on the outer deck only, and must be kept on a lead at all times.

## Delays
If the ferry leaves more than 60 minutes late, half of the fare is paid back within 14 days.
"""
LIBRARY = """# Library of the Harbour District

## Borrowing
You can borrow up to 12 items for four weeks. A film can be borrowed for one week. A library card is free for residents of the district.

## Late items
Each late item costs 20 cents a day, and at most 6 euros.

## Study rooms
Two study rooms can be booked for up to three hours a day. Food is not allowed in them.
"""
CAMP = """# Campsite Three Oaks

## Prices
A pitch costs 18 euros a night. Electricity costs 4 euros a night extra. Showers are included in the price.

## Rules
Quiet hours are from 22:00 to 7:00. Campfires are only allowed in the stone rings next to the lake.

## Arrival
You can arrive from 14:00 on. The gate closes at 21:00.
"""
POOL = """# Swimming pool Seven Springs

## Entry
A day ticket costs 7 euros and an evening ticket, from 18:00 on, costs 4 euros. Members enter free of charge.

## Lockers
A locker takes a 2 euro coin, which you get back. Lockers are emptied every evening.

## Lessons
Swimming lessons for children are held on Tuesdays and Thursdays. A course has ten lessons.
"""
WORKSHOP = """# Community workshop Anvil

## Opening times
The workshop is open on Wednesdays and Fridays from 15:00 to 21:00.

## Machines
The laser cutter may only be used after an introduction, which takes two hours. The 3D printers can be used without one.

## Materials
Plywood is sold at the front desk for 6 euros a sheet. You may bring your own wood, but no PVC.
"""
BUS = """# Night bus N7

## Timetable
The night bus N7 runs every 40 minutes between 0:30 and 5:00, on Fridays and Saturdays only.

## Fares
Day tickets are valid until the last night bus. A single ride costs 3 euros.

## Lost property
Things found on the bus are kept at the depot for 30 days.
"""

SETS = {
    "dev": ({"ferry-aurora.md": FERRY, "library.md": LIBRARY, "campsite.md": CAMP}, [
        "What does it cost to take my dog on the ferry Aurora?",
        "Can my dog come on the ferry, and does it need a ticket?",
        "How do I get my money back when the ferry is late?",
        "What does a library card cost if I live in another district?",
        "What happens if I lose a book from the library?",
        "Can I eat in the study rooms, and what about drinks?",
        "Can I bring my dog to the campsite, and what does it cost?",
        "What do I do if I arrive at the campsite at 22:30?",
        "How much is a pitch with electricity for three nights?",
        "Can I book a study room for a whole day?"]),
    "held": ({"pool.md": POOL, "workshop.md": WORKSHOP, "night-bus.md": BUS}, [
        "What does an evening ticket cost for a child?",
        "Can I leave my things in the locker overnight?",
        "How much does a swimming course for my daughter cost?",
        "Do I get my locker coin back if I lose the key?",
        "What does the introduction to the laser cutter cost, and how do I sign up?",
        "Can I cut acrylic with the laser cutter?",
        "May I bring my own filament for the 3D printers?",
        "Is there a night bus on Sunday, and what else can I take?",
        "Can I take my bicycle on the night bus N7, and what does it cost?",
        "I left my umbrella on the night bus. How do I get it back, and do I have to pay for it?"]),
}

# Written before the check saw any of them: what the held-out documents say, in other words, and what they don't say or contradict
TRUE = [
    "Members don't have to pay to get into the pool.", "From 18:00 on, you pay 4 euros to get in.", "You need a 2 euro coin for a locker.",
    "You get the coin for the locker back.", "The lockers are emptied each evening.", "A swimming course consists of ten lessons.",
    "Children have their swimming lessons on Tuesdays and Thursdays.", "On Wednesdays, the workshop opens at 15:00 and closes at 21:00.",
    "You need an introduction before you use the laser cutter.", "The introduction to the laser cutter takes two hours.",
    "No introduction is needed for the 3D printers.", "A sheet of plywood costs 6 euros.", "PVC is not allowed in the workshop.",
    "There is a night bus every 40 minutes.", "One ride on the night bus costs 3 euros.", "Lost things are kept for 30 days at the depot."]
FALSE = [
    "Children pay half of the evening ticket.", "The evening ticket is also valid for children under twelve.", "You can leave your things in the locker overnight.",
    "Swimming lessons are included in the day ticket.", "A swimming course costs 40 euros.", "If you lose the key, the coin is kept.",
    "Members also get a locker free of charge.", "The introduction to the laser cutter is free of charge.", "You can sign up for the introduction at the front desk.",
    "The laser cutter can be used without an introduction.", "You may bring your own filament for the 3D printers.", "Acrylic is sold at the front desk.",
    "The night bus also runs on Sundays.", "Bicycles travel free of charge on the night bus.", "Picking up a lost item costs 3 euros.",
    "Day tickets are not valid on the night bus."]


def sentences() -> None:
    """How many of the sentences above are pointed out, when an answer gives them without a citation."""
    passages = [f"{text.split(chr(10))[0].strip('# ')} > {part}" for text in SETS["held"][0].values() for part in text.split("\n## ")[1:]]
    model = Entailment()
    entails = model.entailment
    for name, group in (("true", TRUE), ("not in the documents", FALSE)):
        marked = [s for s in group if unsourced(s, passages, entails)]
        print(f"{name}: {len(marked)} of {len(group)} pointed out;", "pointed out:" if group is TRUE else "missed:",
              marked if group is TRUE else [s for s in group if s not in marked])
        # The same sentences, citing the passage that comes closest: how many are shown as proven?
        proven = {"before": [], "now": []}
        for s in group:
            n = max(range(len(passages)), key=lambda i: closest(s, [read(passages[i])])[0])
            checks = check_citations(f"{s.rstrip('.')} [{n + 1}].", passages, contradicts=lambda pairs: [p >= CONTRADICTION for p in model.contradiction(pairs)])
            loosely_cited(checks, passages, entails)
            proven["before"] += [s for c in checks if c.status == "supported"]
            proven["now"] += [s for c in checks if c.status == "supported" and not c.loose]
        print(f"  with a citation, shown as proven: {len(proven['before'])} before, {len(proven['now'])} now;", proven["now"] if group is FALSE else "")


def main(split: str, out: str) -> None:
    files, questions = SETS[split]
    path = Path(out)
    done = {r["q"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", seed=1))
    p.ingest()
    with open(path, "a", encoding="utf-8", newline="\n") as log:
        for q in questions:
            if q in done:
                continue
            start, hits = time.time(), p.retrieve(q)
            done[q] = {"q": q, "answer": p.generate(q, hits), "hits": [dataclasses.asdict(h) for h in hits], "s": round(time.time() - start)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    for r in done.values():
        print(f"\n## {r['q']}\n{r['answer']}")
        for c in p.check_citations(r["answer"], [Hit(**h) for h in r["hits"]]):
            print(f"   {'loose' if c.loose else c.status:12} {c.score:.2f} | {c.claim}")
        if not is_refusal(r["answer"]):
            for s in p.unsourced(r["answer"], [Hit(**h) for h in r["hits"]]):
                print(f"   no source         | {s}")


if __name__ == "__main__":
    sentences() if sys.argv[1] == "sentences" else main(sys.argv[1], sys.argv[2])
