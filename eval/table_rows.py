"""Reading one number out of a table: made-up tables, real model, with and without rag.rows (docs/EVALUATION.md, "Reading the
right row of a table"). python eval/table_rows.py dev|held|hard|dates out.jsonl [norows]   (3 to 5 minutes each)"""

import dataclasses
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import prompts
from rag.config import Settings
from rag.pipeline import RAGPipeline
from rag.store import Hit

SPLIT, OUT = sys.argv[1], sys.argv[2]
prompts.TABLE_ROWS = len(sys.argv) < 4
rng = random.Random({"dev": 11, "held": 77, "hard": 505, "dates": 909}[SPLIT])


def money(lo, hi):
    return f"{rng.randint(lo, hi):,}.{rng.randint(0, 99):02d}"


def tables():
    """(name, [passages], [(question, expected)])"""
    if SPLIT == "dev":
        rows = {}
        parts = []
        for s in range(1, 6):
            lines = []
            for m in range(1, 4):
                for d in (3, 9, 14, 21, 27):
                    rows[s, m, d] = (rng.randint(100, 9999) / 10, rng.randint(1000, 9999))
                    lines.append(f"| 2025-{m:02d}-{d:02d} | {rows[s, m, d][0]} | {rng.randint(10000, 99999) / 100} | {rows[s, m, d][1]} | {rng.randint(1, 99) / 100} |")
            parts.append(f"Water station {s} > Daily readings\n\n| Date | Flow | Pressure | Meter | Loss |\n|---|---|---|---|---|\n" + "\n".join(lines))
        picks = rng.sample(sorted(rows), 12)
        yield "readings", parts, [(f"What was the meter reading of water station {s} on 2025-{m:02d}-{d:02d}?", str(rows[s, m, d][1])) for s, m, d in picks]
        names = "Anchor bolt,Ball valve,Cable tray,Drain pan,End cap,Filter mesh,Gate hinge,Hex nut,Inlet pipe,Junction box,Key switch,Lock washer,Motor mount,Needle valve,O-ring,Pipe clamp,Quick coupler,Relief valve,Shaft seal,Tee joint".split(",")
        parts, items = [], []
        for p in range(5):
            lines = []
            for n in names[p * 4:p * 4 + 4]:
                for size in ("small", "medium", "large"):
                    code, price = f"{rng.choice('ABCD')}{rng.randint(10000, 99999)}", money(100, 9999)
                    lines.append(f"| {n}, {size} | {code} | {price} | {rng.randint(1, 900)} |")
                    items.append((n, size, code, price))
            parts.append(f"Price list > Page {p + 1}\n\n| Item | Code | Price (EGP) | In stock |\n|---|---|---|---|\n" + "\n".join(lines))
        qs = []
        for i, (n, size, code, price) in enumerate(rng.sample(items, 12)):
            qs.append((f"What is the price of the {size} {n.lower()}?", price) if i % 2 else (f"What is the code of the {size} {n.lower()}?", code))
        yield "prices", parts, qs
    elif SPLIT == "dates":
        parts, rows = [], {}
        for mast in ("North mast", "Ridge mast", "Coast mast", "Valley mast", "Tower mast"):
            lines = []
            for d in range(2, 30, 2):
                rows[mast, d] = (f"{rng.randint(-99, 399) / 10}", str(rng.randint(9600, 10400)), str(rng.randint(1000, 9999)))
                lines.append(f"| 2024-11-{d:02d} | {rows[mast, d][0]} | {rows[mast, d][1]} | {rng.randint(10, 990) / 10} | {rows[mast, d][2]} |")
            parts.append(f"Weather log > {mast}\n\n| Date | Temperature | Pressure | Humidity | Rotations |\n|---|---|---|---|---|\n" + "\n".join(lines))
        cols = [("How many rotations did the {m} record on 2024-11-{d:02d}?", 2), ("What was the pressure at the {m} on 2024-11-{d:02d}?", 1)]
        yield "masts", parts, [(cols[i % 2][0].format(m=m, d=d), rows[m, d][cols[i % 2][1]]) for i, (m, d) in enumerate(rng.sample(sorted(rows), 24))]
    elif SPLIT == "hard":  # the same row labels in every table: only the heading tells them apart
        branches = ["Harbour branch", "Airport branch", "Station branch", "Museum branch", "Campus branch"]
        months = "January February March April May June July August September October November December".split()
        parts, rows = [], {}
        for b in branches:
            lines = []
            for m in months:
                rows[b, m] = (f"{rng.randint(10000, 99999):,}", f"{rng.randint(10000, 99999):,}", str(rng.randint(100, 999)))
                lines.append(f"| {m} | {rows[b, m][0]} | {rows[b, m][1]} | {rows[b, m][2]} |")
            parts.append(f"Annual report > {b}\n\n| Month | Sales | Costs | Visitors |\n|---|---|---|---|\n" + "\n".join(lines))
        cols = [("What were the sales of the {b} in {m}?", 0), ("How high were the costs at the {b} in {m}?", 1), ("How many visitors did the {b} have in {m}?", 2)]
        yield "branches", parts, [(cols[i % 3][0].format(b=b.lower().replace("harbour", "Harbour"), m=m), rows[b, m][cols[i % 3][1]])
                                  for i, (b, m) in enumerate(rng.sample(sorted(rows), 15))]
        parts, rows = [], {}
        for line_no in (12, 27, 34, 48, 61):
            lines = ["Stop Distance Fare Passengers Delay"]
            for stop in range(101, 115):
                rows[line_no, stop] = (f"{rng.randint(10, 999) / 10}", f"{rng.randint(300, 2999) / 100:.2f}", str(rng.randint(1000, 9999)))
                lines.append(f"S{stop} {rows[line_no, stop][0]} {rows[line_no, stop][1]} {rows[line_no, stop][2]} {rng.randint(1, 99) / 10}")
            parts.append(f"Bus statistics > Line {line_no}\n\n" + "\n".join(lines))
        cols = [("What is the fare at stop S{s} of line {n}?", 1), ("How many passengers were counted at stop S{s} on line {n}?", 2), ("On line {n}, what is the distance of stop S{s}?", 0)]
        yield "buses", parts, [(cols[i % 3][0].format(n=n, s=s), rows[n, s][cols[i % 3][1]])
                               for i, (n, s) in enumerate(rng.sample(sorted(rows), 15))]
    else:
        cities = "Aswan,Bergen,Cadiz,Dakar,Essen,Faro,Genoa,Hanoi,Izmir,Jena,Kyoto,Lima,Malmo,Nantes,Oslo,Porto,Quito,Riga,Sofia,Turku".split(",")
        parts, items = [], []
        for p in range(5):
            lines = []
            for c in cities[p * 4:p * 4 + 4]:
                for y in (2021, 2022, 2023):
                    pop, area = f"{rng.randint(100000, 9999999):,}", f"{rng.randint(1000, 99999) / 10}"
                    lines.append(f"{c}, {y}: population {pop}; area {area} km2; budget {rng.randint(10000, 999999)}; schools {rng.randint(20, 999)}")
                    items.append((c, y, pop))
            parts.append(f"City statistics > Part {p + 1}\n\n" + "\n".join(lines))
        yield "cities", parts, city_questions(items)
        parts, items = [], []
        for p in range(5):
            lines = ["Invoice Customer Net VAT Total"]
            for _ in range(14):
                inv, net = f"INV-{rng.randint(100000, 999999)}", rng.randint(1000, 99999) + rng.randint(0, 99) / 100
                total = f"{net * 1.14:.2f}"
                lines.append(f"{inv} C{rng.randint(1000, 9999)} {net:.2f} {net * .14:.2f} {total}")
                items.append((inv, total))
            parts.append(f"Ledger > Sheet {p + 1}\n\n" + "\n".join(lines))
        yield "invoices", parts, invoice_questions(items)


def city_questions(items):
    ask = ["What was the population of {c} in {y}?", "How many people lived in {c} in {y}?", "For {y}, which population is given for {c}?"]
    qs = [(ask[i % 3].format(c=c, y=y), pop) for i, (c, y, pop) in enumerate(rng.sample(items, 9))]
    by = {(c, y): pop for c, y, pop in items}
    return qs + [(f"How did the population of {c} change from 2021 to 2023?", f"{by[c, 2021]}|{by[c, 2023]}") for c in rng.sample(sorted({c for c, _ in by}), 3)]


def invoice_questions(items):
    ask = ["What is the total of invoice {i}?", "How much has to be paid in total for {i}?", "{i}: total amount?"]
    qs = [(ask[n % 3].format(i=i), t) for n, (i, t) in enumerate(rng.sample(items, 9))]
    pairs = rng.sample(items, 6)
    return qs + [(f"What are the totals of invoices {a[0]} and {b[0]}?", f"{a[1]}|{b[1]}") for a, b in zip(pairs[:3], pairs[3:])]


def numbers(text):
    return re.findall(r"[A-Z]?\d[\d,.]*\d|\d", text)


def same(a, b):
    return a.replace(",", "") == b.replace(",", "")


t = Path(tempfile.mkdtemp())
p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=t, db_dir=t / "db", entailment=False, rerank="off", seed=1))
out = open(OUT, "w", encoding="utf-8")
for name, parts, qs in tables():
    hits = [Hit(x, f"{name}.md", 1, 0.9 - i / 50, x.split("\n")[0], id=f"{name}::p1::s{i}::c0") for i, x in enumerate(parts)]
    right = flagged = 0
    for q, want in qs:
        start = time.time()
        a = "".join(p._stream_call(p._request(q, hits, "concise"))).strip()
        ok = all(any(same(n, w) for n in numbers(a)) for w in want.split("|"))
        shown = {n.replace(",", "") for h in hits for n in numbers(h.text)} | {n.replace(",", "") for n in numbers(q)}
        body = re.sub(r"\[\d+(?:, ?\d+)*\]", "", a)
        unknown = [n for n in numbers(body) if n.replace(",", "") not in shown]
        right += ok
        flagged += bool(unknown) and not ok
        row = {"table": name, "q": q, "want": want, "answer": a, "ok": ok, "unknown": unknown, "s": round(time.time() - start, 1)}
        out.write(json.dumps(row) + "\n")
        out.flush()
        if not ok:
            print("  miss:", name, "|", q, "| want", want, "|", a[:110], "| not in passages:", unknown, flush=True)
    print(f"{SPLIT} {name}: {right}/{len(qs)} right, {flagged} of {len(qs) - right} wrong ones hold a number no passage has", flush=True)
