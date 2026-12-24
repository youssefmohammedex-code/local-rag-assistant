"""Unseen tables: other layouts, fonts and contents than make.py."""
import random
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(99)


def table(cols, rows, style=""):
    head = "<tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" if cols else ""
    return f"<table style='{style}'>" + (f"<thead>{head}</thead>" if head else "") + "<tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"


def money():
    return f"{rng.randint(1, 9)},{rng.randint(100, 999)}.{rng.randint(10, 99)}"
names = "Mona Adel|Peter van der Berg|Li Wei|Sara Costa|John Smith|Amira Hassan|Olga Petrova|Tom Baker|Ines Moreau|Raj Patel".split("|")


def some(f, p=0.35):
    return "" if rng.random() < p else f()
P = {
    # centred, serif, dates and money, three pages of rows with different empty cells
    "ledger": ("Times New Roman", "center", "<h1>Accounts</h1><h2>Payments</h2>" + table(["Date", "Payer", "Amount", "Refund", "Method"],
               [[f"2025-{m:02d}-{d:02d}", rng.choice(names), some(money), some(money), some(lambda: rng.choice(["Card", "Cash", "Bank transfer"]))] for m in range(1, 6) for d in range(1, 26)], "width:100%")),
    # two tables on a page with a line between, the first with an empty corner cell
    "two": ("Calibri", "left", "<h1>Yearly figures</h1><h2>Regions</h2>" + table(["", "2022", "2023", "2024"], [[r, money(), money(), money()] for r in ["North", "South", "East coast", "West", "Islands"]], "width:80%")
            + "<p>Figures are in thousands of euros and were checked by the board.</p>" + table(["Team", "Lead", "Members", "Office", "Founded", "Budget"], [[t, rng.choice(names), str(rng.randint(3, 40)), rng.choice(["B2", "C14"]), str(rng.randint(1980, 2020)), money()] for t in ["Sales", "Legal", "IT", "Design", "Press", "Travel"]], "width:100%")),
    # narrow table, no names at all
    "bare": ("Verdana", "left", "<h1>Log</h1><p>Values of the night, time first.</p>" + table([], [[f"{h:02d}:30", str(rng.randint(10, 99)), f"{rng.randint(0, 9)}.{rng.randint(0, 9)}", str(rng.randint(1000, 9999))] for h in range(24)])),
    # some names are too long for their column
    "long": ("Arial", "left", "<h1>Members</h1><h2>List</h2>" + table(["Full name", "City", "Since", "Fee"], [[rng.choice(names + ["Maria del Carmen Fernandez Rodriguez", "Alexander Konstantinopoulos the Younger"]), rng.choice(["Cairo", "Lisbon", "Rio de Janeiro"]), str(rng.randint(1990, 2024)), money()] for _ in range(30)], "width:55%")),
    # not tables
    "columns3": ("Arial", "left", "<h1>News</h1><div style='column-count:3'>" + "".join(f"<p>Item {i}: the {rng.choice(['bridge', 'school', 'harbour'])} opens again in {rng.randint(2, 12)} weeks, and visitors are welcome from 9 to 17 every day.</p>" for i in range(40)) + "</div>"),
    "form": ("Arial", "justify", "<h1>Form</h1><p>Name: ____________ Date: ________ Signature: ____________</p><p>" + "Please fill in every field of this form with care, sign it, and bring it to the office on the first floor before noon. " * 12 + "</p><p>A &nbsp;&nbsp;&nbsp; B &nbsp;&nbsp;&nbsp; C</p><ol>" + "".join(f"<li>Bring paper {i}</li>" for i in range(8)) + "</ol>"),
}
for name, (font, align, body) in P.items():
    css = f"<style>body{{font-family:'{font}';font-size:10.5pt;text-align:{align}}}table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:2px 6px;text-align:{align}}}</style>"
    (out / f"{name}.html").write_text(f"<html><head><meta charset='utf-8'>{css}</head><body>{body}</body></html>", encoding="utf-8")
