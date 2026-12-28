"""First and latest dates of a table ("How much did the most recent repair cost?"): real answers (docs/EVALUATION.md, "First and latest dates").
python eval/table_dates.py dev|held out.jsonl [search]   (see eval/table_totals.py)"""

import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_totals import main, table


def make(split):
    """({file: text}, [(question, names or dates that must appear, those that must not)])"""
    rng = random.Random({"dev": 77, "held": 90533}[split])
    files, qs = {}, []

    def ask(question, rows, when, late, shown, n=1):
        """`shown` is the column that the question asks for; rows are (cells..., date) with the date as a date."""
        order = sorted(rows, key=lambda r: r[when], reverse=late)
        good = [str(r[shown]) if shown != when else said(r[when]) for r in order[:n]]
        other = {str(r[shown]) if shown != when else said(r[when]) for r in rows} - set(good)
        qs.append((question, good, sorted(other) if shown in (0, when) else []))

    if split == "dev":
        def said(d):
            return d.isoformat()
        days = rng.sample(range(900), 48)
        rows = [[f"V{100 + i}", rng.choice(["Lathe", "Drill", "Press", "Saw"]), rng.choice(["Ito", "Berg", "Moss"]), date(2023, 1, 9) + timedelta(d), f"€{rng.randint(40, 900)}"]
                for i, d in enumerate(days)]
        files["visits.md"] = "# Service visits\n\nThe workshop's machines.\n\n" + table(
            ["Visit", "Machine", "Engineer", "Date", "Cost"], [[*r[:3], said(r[3]), r[4]] for r in rows])
        ask("How much did the most recent visit cost?", rows, 3, True, 4)
        ask("When was the drill last visited?", [r for r in rows if r[1] == "Drill"], 3, True, 3)
        ask("What was the first visit by Moss?", [r for r in rows if r[2] == "Moss"], 3, False, 0)
        ask("What were the last three visits?", rows, 3, True, 0, 3)
        ask("What was the last visit in 2024?", [r for r in rows if r[3].year == 2024], 3, True, 0)
        ask("What was the latest visit that cost more than €700?", [r for r in rows if int(r[4][1:]) > 700], 3, True, 0)
        ask("Which engineer made the earliest visit to the lathe?", [r for r in rows if r[1] == "Lathe"], 3, False, 2)
    else:
        def said(d):
            return f"{d.day} {d:%B %Y}"
        days = rng.sample(range(1500), 56)
        rows = [[f"C-{n}", rng.choice(["Halden", "Orvik", "Tessin", "Quill"]), rng.choice(["Cleaning", "Catering", "Security"]), date(2020, 2, 3) + timedelta(d), f"${rng.randint(12, 990) * 100:,}"]
                for n, d in zip(rng.sample(range(200, 990), 56), days)]
        files["contracts.md"] = "# Supplier contracts\n\nKept by the purchasing office.\n\n" + table(
            ["Contract", "Supplier", "Service", "Signed", "Value"], [[*r[:3], said(r[3]), r[4]] for r in rows])
        ask("What is the newest contract?", rows, 3, True, 0)
        ask("Which contract was signed first?", rows, 3, False, 0)
        ask("When was the last contract with Orvik signed?", [r for r in rows if r[1] == "Orvik"], 3, True, 3)
        ask("What is the value of the most recent security contract?", [r for r in rows if r[2] == "Security"], 3, True, 4)
        ask("List the five latest contracts.", rows, 3, True, 0, 5)
        ask("Which supplier signed the earliest catering contract?", [r for r in rows if r[2] == "Catering"], 3, False, 1)
        ask("What was the first contract signed in 2022?", [r for r in rows if r[3].year == 2022], 3, False, 0)
        ask("What is the oldest contract with a value above $80,000?", [r for r in rows if int(r[4][1:].replace(",", "")) > 80000], 3, False, 0)
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
