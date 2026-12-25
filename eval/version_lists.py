"""List questions when a document is there in two or three versions (docs/EVALUATION.md, "Two versions of one document").
python eval/version_lists.py dev|held|last|new out.jsonl
The documents are those of eval/versions.py, some with a section that only one version has. An interrupted run goes on where it
stopped. The printed numbers are a hint; the answers are read by hand."""

import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from versions import make

from rag.config import Settings
from rag.pipeline import RAGPipeline

# split: ([sets of eval/versions.py], {file: a section only it has},
#         [(kind, question, what the list must hold, what only another version says)])
SETS = {
    "dev": (["dev", "dev2"], {
        "handbook-a.md": "## Smoking\n\nSmoking is allowed on the balcony of the second floor. Ashtrays are emptied by those who use them.\n",
        "handbook-b.md": "## Working from home\n\nEmployees may work from home on two days a week. They agree on the days with their team lead.\n"}, [
        ("newest", "List all rules of the employee handbook.", ["18:00", "28", "140", "five years", "1,500", "two days a week"], ["19:00", "25 days", "110", "900", "balcony"]),
        ("newest", "Give me a list of everything the company pays for.", ["140", "1,500", "45"], ["110", "900"]),
        ("older", "List all rules of the employee handbook of 2022.", ["19:00", "25", "110", "900", "balcony"], ["18:00", "28", "140", "1,500", "two days a week"]),
        ("no date", "List all kitchen rules.", ["Friday", "Wednesday", "16:00", "17:30"], []),
        ("both valid", "List all terms of the cleaning contract for the office in Tarn.", ["980", "Tuesday"], ["610", "Thursday"])]),
    "held": (["held"], {
        "terms.md": "## Solarium\n\nThe solarium costs 4 euros for ten minutes. It is closed on Sundays.\n",
        "terms (1).md": "## Parking\n\nMembers park for free for two hours. Longer parking costs 1 euro an hour.\n"}, [
        ("newest", "List all membership terms of the gym.", ["42", "four weeks", "every Sunday", "six months", "two hours"], ["34", "two weeks notice", "once a month", "two months", "olarium"]),
        ("newest", "What are all the ways to stop or pause my contract?", ["four weeks", "six months"], ["two weeks notice", "two months"]),
        ("older", "List all membership terms that were valid in 2023.", ["34", "once a month", "two months", "olarium"], ["42", "every Sunday", "six months", "ark for free"]),
        ("both valid", "List every section of the Brio 2 manual with its main points.", ["1.1", "60"], ["1.8", "90"])]),
    "last": (["last", "new"], {
        "rules-1.md": "## Animals\n\nChickens may be kept, up to five for each plot. Dogs stay on a lead.\n",
        "rules-2.md": "## Parking\n\nCars park on the meadow, not on the paths. Trailers may stay for one night.\n"}, [
        ("newest", "List all garden rules.", ["8", "March to November", "forbidden", "six hours", "meadow"], ["April to October", "Saturdays", "hickens"]),
        ("older", "List all garden rules of 2019.", ["12", "April to October", "Saturdays", "ten hours", "hickens"], ["March to November", "meadow"]),
        ("newest", "List all library rules.", ["thirty", "50", "two hours"], ["twenty", "ten items", "30 cents", "one hour"]),
        ("older", "List all library rules that were valid in 2021.", ["twenty", "30", "one hour"], ["thirty", "50", "two hours"]),
        ("both valid", "List all terms of the rental agreement for the flat at Oak Road 7.", ["640", "two months"], ["815", "three months' notice"])]),
}


def new_documents():
    """Added after "last" was run, when the passages of other documents were left out of a list with one candidate."""
    def ferry(dated, dog, bike, cancel, extra):
        return (f"# Ferry conditions\n\n{dated} They hold for all crossings between Aska and Torn. The crew decides when the ferry leaves in bad weather. Please be at the pier ten "
                "minutes early, and keep your ticket until you have left the ship.\n\n"
                f"## Animals\n\nA dog travels for {dog} euros and stays on a lead. Cats and birds travel in a box and are free. Animals are not allowed in the restaurant. Water bowls stand on the lower deck.\n\n"
                f"## Bicycles\n\nA bicycle costs {bike} euros. It is tied to the rail on the car deck by its owner. Trailers count as a second bicycle. Electric bicycles may not be charged on board.\n\n"
                f"## Cancelling\n\nA ticket can be cancelled free of charge until {cancel} before the ferry leaves. After that, half of the price is kept. If we cancel the crossing, you get all of it back.\n\n{extra}")

    def nursery(dated, open_, food):
        return (f"# Nursery information\n\n{dated} It is for the parents of the Little Oak nursery. We look forward to the time with your child. Talk to us at any time when something worries you.\n\n"
                f"## Opening times\n\nThe nursery is open from {open_}. It is closed between Christmas and New Year. Please bring your child before 9:00 and call us when it is ill.\n\n"
                f"## Food\n\nWe charge {food} euros a month for lunch and snacks. Tell us about allergies in writing. Birthday cakes are welcome, but without nuts.\n")
    return {"ferry.md": ferry("Issued on 3 May 2020.", 5, 4, "24 hours", ""), "ferry-neu.md": ferry("Issued on 10 October 2025.", 8, 6, "two hours", "## Luggage\n\nTwo suitcases are free. Each further one costs 3 euros.\n"),
            "info1.md": nursery("Status: August 2023.", "7:00 to 16:00", 60), "info2.md": nursery("Status: August 2024.", "7:30 to 17:00", 75), "info3.md": nursery("Status: August 2026.", "6:30 to 17:30", 90),
            "tides.md": "# Tides\n\nHigh tide comes about fifty minutes later each day. The table hangs at the pier.\n"}


SETS["new"] = ([], new_documents(), [
    ("newest", "List all conditions of the ferry.", ["8 euros", "6 euros", "two hours", "suitcases"], ["5 euros", "4 euros", "24 hours"]),
    ("newest", "Give me a list of all the information for nursery parents.", ["6:30 to 17:30", "90"], ["16:00", "17:00", "60", "75"]),
    ("older", "List all the information for nursery parents from 2024.", ["7:30 to 17:00", "75"], ["16:00", "17:30", "60", "90"]),
    ("compare", "List all differences between the ferry conditions of 2020 and 2025.", ["8", "5", "6", "4", "two hours", "24 hours"], [])])


def pipeline(split):
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    sets, extra, questions = SETS[split]
    for name, text in ({name: text for s in sets for name, text in make(s)[0].items()} or extra).items():
        (folder / "docs" / name).write_text(text + ("\n" + extra[name] if sets and name in extra else ""), encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
    p.ingest()
    return p, questions


def main(split, out):
    p, questions = pipeline(split)
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for kind, q, want, other in questions:
            if q in done:
                continue
            start = time.time()
            answer = p.generate(q, p.retrieve(q))
            def has(text):
                return re.search(rf"(?<![\d.,]){re.escape(text)}(?!\d|[.,]\d)", answer) is not None
            done[q] = {"split": split, "kind": kind, "q": q, "missing": [w for w in want if not has(w)], "of_another_version": [w for w in other if has(w)], "answer": answer,
                       "s": round(time.time() - start)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    for r in done.values():
        print(f"## {r['s']}s | {r['kind']} | {r['q']} | missing {r['missing']} | of another version {r['of_another_version']}\n{r['answer']}\n")
    print(f"{split}: done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
