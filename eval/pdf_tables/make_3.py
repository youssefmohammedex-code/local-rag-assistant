"""Unseen tables: other layouts, fonts and contents than make.py."""
import random
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(31337)


def table(cols, rows, style=""):
    head = "<tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" if cols else ""
    return f"<table style='{style}'>" + (f"<thead>{head}</thead>" if head else "") + "<tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"


def money():
    return f"{rng.randint(1, 9)},{rng.randint(100, 999)}.{rng.randint(10, 99)}"
names = "Mona Adel|Peter van der Berg|Li Wei|Sara Costa|John Smith|Amira Hassan|Olga Petrova|Tom Baker|Ines Moreau|Raj Patel".split("|")


def some(f, p=0.35):
    return "" if rng.random() < p else f()
P = {
    "exams": ("Georgia", "left", "<h1>Exams</h1><p>All dates may change.</p><h2>Timetable</h2>" + table(["Course", "Room", "Start", "Seats", "Teacher", "Notes"],
        [[rng.choice(["Mathematics", "History of art", "Introduction to machine learning and statistics", "Physics"]), some(lambda: f"R{rng.randint(1, 60)}"), f"{rng.randint(8, 17)}:00", some(lambda: str(rng.randint(10, 200)), .2), rng.choice(names), some(lambda: rng.choice(["Bring a calculator", "Open book", "Moved from Monday to Thursday because of the holiday"]), .6)] for _ in range(70)], "width:100%")),
    "three": ("Tahoma", "center", "<h1>Station</h1><h2>Trains</h2>" + table(["Line", "From", "To", "Km"], [[f"S{i}", rng.choice(["Bern", "Basel"]), rng.choice(["Como", "Lugano"]), str(rng.randint(10, 300))] for i in range(1, 7)], "width:60%") + "<p>Lines run daily.</p>"
        + table(["Stop", "Jan", "Feb", "Mar", "Apr", "May", "Jun"], [[f"Stop {i}", *[str(rng.randint(100, 9999)) for _ in range(6)]] for i in range(1, 12)], "width:100%") + "<p>Counts are estimates.</p>" + table(["Fault", "Date", "Hours"], [[w, f"2024-0{i}-11", str(i * 3)] for i, w in enumerate(["Signal", "Door", "Brake", "Heating"], 1)], "width:40%")),
    "scores": ("Arial", "right", "<h1>Scores</h1>" + table(["Player", "Won", "Lost", "Drawn", "Points"], [[f"{rng.choice(names)} {chr(65 + i % 26)}", *[str(rng.randint(0, 120)) for _ in range(3)], some(money, .5)] for i in range(110)], "width:90%")),
    "notes": ("Cambria", "justify", "<h1>Notes</h1>" + "".join(f"<h2>{y}</h2><p>In {y} we sold {rng.randint(100, 999)} boats, {rng.randint(100, 999)} sails and {rng.randint(10, 99)} engines, which was {rng.choice(['more', 'less'])} than expected; the office moved to the harbour in week {rng.randint(1, 50)}.</p>" for y in range(1990, 2015)) + "<p>1 2 3 4 5</p><p>x = 1, y = 2, z = 3</p>"),
}
for name, (font, align, body) in P.items():
    css = f"<style>body{{font-family:'{font}';font-size:10.5pt;text-align:{align}}}table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:2px 6px;text-align:{align}}}</style>"
    (out / f"{name}.html").write_text(f"<html><head><meta charset='utf-8'>{css}</head><body>{body}</body></html>", encoding="utf-8")
