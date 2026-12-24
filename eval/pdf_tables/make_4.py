"""Unseen tables: other layouts, fonts and contents than make.py."""
import random
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(2718)


def table(cols, rows, style=""):
    head = "<tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" if cols else ""
    return f"<table style='{style}'>" + (f"<thead>{head}</thead>" if head else "") + "<tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"


def money():
    return f"{rng.randint(1, 9)},{rng.randint(100, 999)}.{rng.randint(10, 99)}"
names = "Mona Adel|Peter van der Berg|Li Wei|Sara Costa|John Smith|Amira Hassan|Olga Petrova|Tom Baker|Ines Moreau|Raj Patel".split("|")


def some(f, p=0.35):
    return "" if rng.random() < p else f()
P = {
    "menu": ("Segoe UI", "left", "<h1>Kitchen</h1><h2>Dishes</h2><p>Ask for the day's soup.</p>" + table(["Dish", "Contains", "Price", "Chef", "Remarks"],
        [[rng.choice(["Lentil soup", "Grilled fish with lemon, rice and vegetables", "Bread", "Apple cake"]) + f" {i}", some(lambda: ", ".join(rng.sample(["milk", "nuts", "gluten", "egg", "soy", "fish", "celery"], rng.randint(1, 6)))), money(), some(lambda: rng.choice(names)), some(lambda: rng.choice(["New", "Only on Fridays, while there is enough of it", "Smaller portion possible"]), .5)] for i in range(60)], "width:100%")),
    "risks": ("Times New Roman", "center", "<h1>Plan</h1><h2>Risks</h2>" + table(["Id", "Risk", "Answer", "Owner"],
        [[f"T-{i}", rng.choice(["The supplier delivers late", "The server room gets too warm in August and machines switch themselves off", "Staff leave"]), rng.choice(["Order four weeks earlier than planned and keep a second supplier informed about the dates", "Call the technician"]), rng.choice(names)] for i in range(40, 66)], "width:100%") + "<p>The list is read once a month by the team, and new risks are added at the end of it.</p><p>Next meeting: Monday.</p>"),
    "sensor": ("Courier New", "right", "<h1>Sensors</h1>" + table(["Sensor", "Min", "Max", "Mean", "Errors"], [[f"S{i:03d}", some(lambda: str(rng.randint(-40, 0)), .2), str(rng.randint(1, 99)), f"{rng.randint(0, 50)}.{rng.randint(0, 9)}", some(lambda: str(rng.randint(1, 5000)), .5)] for i in range(100)], "width:75%")),
    "letter": ("Calibri", "justify", "<h1>Letter</h1>" + "<p>Dear all, thank you for the 12 boxes, the 3 lamps and the 40 chairs which arrived on 2024-05-06 in good condition; two of them, however, were not the ones we had ordered.</p>" * 9 + "<p>Tel 123 &nbsp; Fax 456 &nbsp; Web www.example.org</p><p>Mon &nbsp;&nbsp; Tue &nbsp;&nbsp; Wed</p><p>Yours</p>"),
}
for name, (font, align, body) in P.items():
    css = f"<style>body{{font-family:'{font}';font-size:10.5pt;text-align:{align}}}table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:2px 6px;text-align:{align}}}</style>"
    (out / f"{name}.html").write_text(f"<html><head><meta charset='utf-8'>{css}</head><body>{body}</body></html>", encoding="utf-8")
