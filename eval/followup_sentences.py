"""Follow-ups that point at an item which the answer lists in a sentence ("It needs NumPy, python-dateutil and tzdata"): does the rewritten question
name the right one? (docs/EVALUATION.md, "Items listed in a sentence")
python eval/followup_sentences.py dev|held out.jsonl [prompt]   ("prompt": only show which item the code finds)

Each case: the first question, its answer, the follow-up, the item it means ("" when the follow-up points at none and must stay as it is), and the
other items, which the rewrite may not name."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import Settings
from rag.followup import referred_item
from rag.pipeline import RAGPipeline

DEV = [
    ("What are the required dependencies of pandas?", "pandas requires NumPy, python-dateutil and tzdata [1].", "What is the second one for?", "python-dateutil", ["NumPy", "tzdata"]),
    ("Which cities does the night bus serve?", "The night bus serves Leeds, York, Hull, and Selby [2]. It runs on Fridays only [2].", "When does it leave from the third one?", "Hull", ["Leeds", "York", "Selby"]),
    ("Who works at the front desk?", "The front desk is run by Maria Lopez, Tom Baker and Aisha Khan [1].", "What is the phone number of the first one?", "Maria Lopez", ["Tom Baker", "Aisha Khan"]),
    ("What do I need to bring to the interview?", "Bring your passport, a recent payslip and two references [1][2].", "How recent does the second one have to be?", "payslip", ["passport", "references"]),
    ("Which formats can I export to?", "You can export to `CSV`, `JSON` or `Parquet` [3].", "Does the last one keep the column types?", "Parquet", ["CSV", "JSON"]),
    ("Which two plans include support?", "Support is included in the Team plan and the Business plan [1].", "How much does the latter cost?", "Business", ["Team"]),
    ("How do I clean the coffee machine?", "Rinse the tank, run a descaling cycle and wipe the steam pipe [4].", "How long does the second step take?", "descaling", ["Rinse the tank", "steam pipe"]),
    ("What are the required dependencies of pandas?", "pandas requires NumPy, python-dateutil and tzdata [1].", "In which year was the first version of orjson released?", "", ["NumPy", "python-dateutil", "tzdata"]),
]
HELD = [
    ("Which allergens are in the lentil soup?", "The lentil soup contains celery, mustard and sesame [1].", "Can you leave the third one out?", "sesame", ["celery", "mustard"]),
    ("Which rooms have a projector?", "There are projectors in the Oak Room, the Library, and the Attic [2].", "How many people fit in the second one?", "Library", ["Oak", "Attic"]),
    ("Who can approve travel requests?", "Travel requests can be approved by your line manager, the head of finance or the director [1].", "What is the limit for the second one?", "head of finance", ["line manager", "director"]),
    ("What does the gym membership include?", "The membership includes unlimited classes, a monthly body scan, sauna access and one guest pass per month [1].", "How do I book the second one?", "body scan", ["classes", "sauna", "guest"]),
    ("Which languages does the hotline speak?", "The hotline answers in English, Polish, Turkish and Arabic [3].", "At what times is the last one available?", "Arabic", ["English", "Polish", "Turkish"]),
    ("What are the required dependencies of httpx?", "httpx depends on `httpcore`, `certifi`, `idna` and `anyio` [1].", "What does the third one do?", "idna", ["httpcore", "certifi", "anyio"]),
    ("What should I check before the first ride?", "Before your first ride, check the tyre pressure, the brake pads, the chain tension and the lights [2].", "What is the right value for the first one?", "tyre pressure",
     ["brake", "chain", "lights"]),
    ("Which parks allow dogs?", "Dogs are allowed in Hyde Park, Battersea Park and Greenwich Park [1]. In the others, they are not [1].", "Do they have to be on a lead in the second one?", "Battersea", ["Hyde", "Greenwich"]),
    ("What are the two ways to pay?", "You can pay by bank transfer or by credit card [2].", "Is there a fee for the latter?", "credit card", ["bank transfer"]),
    ("Which contracts end this year?", "Two contracts end this year: Northgate Cleaning and Bluebird Catering [1].", "Who signed the first one?", "Northgate", ["Bluebird"]),
    ("Which departments moved to the new building?", "Research and Development, Legal, and Human Resources moved to the new building in May [1].", "On which floor is the first one?", "Research and Development", ["Legal", "Human Resources"]),
    ("Which tours start at the harbour?", "Three tours start at the harbour: the seal safari (2 hours), the lighthouse walk (90 minutes) and the sunset cruise (3 hours) [1].", "Is lunch included in the third one?", "sunset cruise",
     ["seal", "lighthouse"]),
    ("What are the opening bids?", "The opening bids are €1,200 for the clock, €900 for the mirror and €450 for the vase [2].", "Who made the second one?", "mirror", ["clock", "vase"]),
    ("What happens in the first week?", "In the first week you get your laptop, meet your mentor and visit the warehouse [1].", "Who arranges the last one?", "warehouse", ["laptop", "mentor"]),
    ("Which paints are safe for toys?", "Yes, there are some: Aqua Matt, Nursery Gloss, and Clearcoat 20 are safe for toys [1]. They dry in 2, 4 and 6 hours [1].", "Can I wash the second one off?", "Nursery Gloss", ["Aqua Matt", "Clearcoat"]),
    ("Which benefits do interns get?", "Interns get free lunch, a travel card, and access to the gym, but no bonus and no company car [2].", "Is there a limit on the second one?", "travel card", ["lunch", "gym", "bonus", "company car"]),
    ("Which speakers open the conference?", "Dr. Ana Reyes, Prof. Li Wei and Sam O'Neill open the conference [1].", "What is the talk of the second one about?", "Li Wei", ["Reyes", "Neill"]),
    ("Which reports are due in March?", "The safety report, the budget report, the staff survey and the energy audit are due in March [3].", "Who writes the second to last one?", "staff survey", ["safety", "budget", "energy"]),
    ("Which extras does Typer have?", "Typer can be used with rich, shellingham and colorama, but only the first two come with the standard install [1].", "What is the third one good for?", "colorama", ["rich", "shellingham"]),
    ("Which allergens are in the lentil soup?", "The lentil soup contains celery, mustard and sesame [1].", "What is the first train to the airport?", "", ["celery", "mustard", "sesame"]),
    ("Which rooms have a projector?", "There are projectors in the Oak Room, the Library, and the Attic [2].", "When is the last day to hand in an expense claim?", "", ["Oak", "Library", "Attic"]),
    ("Which languages does the hotline speak?", "The hotline answers in English, Polish, Turkish and Arabic [3].", "Who won the second prize in the 2019 photo contest?", "", ["English", "Polish", "Turkish", "Arabic"]),
]


def right(question, searched, item, others):
    if not item:
        return searched == question
    return item.lower() in searched.lower() and not any(re.search(rf"\b{re.escape(o)}", searched, re.I) for o in others)


def main(split, out, only_code=False):
    cases = {"dev": DEV, "held": HELD}[split]
    if only_code:
        for _, answer, question, item, _ in cases:
            print(question, "| means", item or "none", "|", referred_item(question, answer))
        return
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1, answer_cache=False))
    done = []
    with open(out, "w", encoding="utf-8", newline="\n") as log:
        for first, answer, question, item, others in cases:
            start = time.time()
            searched = p.standalone_question(question, [first], answer)
            done.append({"set": split, "right": right(question, searched, item, others), "question": question, "means": item, "searched": searched, "s": round(time.time() - start, 1)})
            log.write(json.dumps(done[-1], ensure_ascii=False) + "\n")
            log.flush()
            print("ok  " if done[-1]["right"] else "MISS", question, "| means", item or "none", "|", searched, flush=True)
    print(f"{split}: {sum(d['right'] for d in done)}/{len(done)} right")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
