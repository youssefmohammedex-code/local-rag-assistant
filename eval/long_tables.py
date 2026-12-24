"""Values deep inside long made-up tables, which are split over passages: search and real answers (docs/EVALUATION.md,
"Column names in every part of a long table"). python eval/long_tables.py dev|held concise <passages> <questions> out.jsonl
To compare with an older version, copy this file into a checkout of it."""

import dataclasses
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import Settings
from rag.pipeline import RAGPipeline


def make(split):
    """{file: text}, [(question, wanted, wrong numbers of the same row)]"""
    rng = random.Random({"dev": 21, "held": 818}[split])
    files, qs = {}, []
    if split == "dev":
        sets = [("pumps.md", "Pump tests", "Pump", ["Inlet", "Outlet", "Speed", "Power", "Runtime"], [f"P-{n}" for n in range(300, 700)]),
                ("fields.md", "Harvest records", "Field", ["Area", "Seed", "Water", "Yield", "Workers"], [f"F-{n}" for n in range(700, 1100)])]
    else:
        sets = [("lockers.md", "Locker rentals", "Locker", ["Deposit", "Rent", "Fee", "Days", "Visits"], [f"L-{n}" for n in range(120, 520)]),
                ("trucks.md", "Truck log", "Truck", ["Load", "Fuel", "Distance", "Stops", "Tolls"], [f"T-{n}" for n in range(500, 900)])]
    for name, title, key, cols, keys in sets:
        rows = {k: [str(rng.randint(1000, 9999)) for _ in cols] for k in keys}
        files[name] = (f"# {title}\n\n## All {key.lower()}s\n\n| {key} | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
                       + "\n".join(f"| {k} | " + " | ".join(v) + " |" for k, v in rows.items()) + "\n")
        for i, k in enumerate(rng.sample(keys[25:], 10)):
            c = i % len(cols)
            qs.append((f"What is the {cols[c].lower()} of {key.lower()} {k}?", rows[k][c], [v for j, v in enumerate(rows[k]) if j != c]))
    return files, qs


def pipeline(split, **settings):
    t = Path(tempfile.mkdtemp())
    (t / "docs").mkdir()
    files, qs = make(split)
    for name, text in files.items():
        (t / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=t / "docs", db_dir=t / "db", entailment=False, seed=1, second_search=False, **settings))
    p.ingest()
    return p, qs


SPLIT, MODE, K, N, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
p, qs = pipeline(SPLIT)
right = column = refused = heads = 0
times = []
order = qs[:N // 2] + qs[10:10 + N // 2] if SPLIT == "dev" else [q for pair in zip(qs[:10], qs[10:]) for q in pair]
unfound = 0
log = open(OUT, "w", encoding="utf-8", newline="\n")
for q, want, others in order:
    if len(times) == N:
        break
    hits = p.retrieve(q, K)
    if not any(re.search(rf"\| {q.split()[-1].rstrip('?')} \|.*\b{want}\b", h.text) for h in hits):
        unfound += 1
        continue
    head = any(re.search(r"^\|[\s:|-]+\|$", h.text, re.M) for h in hits if re.search(rf"\b{want}\b", h.text))
    heads += head
    t = time.time()
    a = "".join(p.stream(q, hits, mode=MODE)).strip()
    times.append(time.time() - t)
    nums = re.findall(r"\d+", re.sub(r"\[\d+(?:, ?\d+)*\]", "", a.replace(",", "")))
    ok = want in nums and not any(o in nums for o in others)
    right += ok
    column += not ok and any(o in nums for o in others)
    refused += "don't know" in a or "not " in a and not ok
    log.write(json.dumps({"q": q, "want": want, "answer": a, "ok": ok, "s": round(times[-1], 1)}, ensure_ascii=False) + "\n")
    log.flush()
    if not ok:
        print("  miss:", q, "| want", want, "| names with the row:", head, "|", a[:130].replace("\n", " "), flush=True)
print(f"{unfound} skipped: row not found; {SPLIT} {MODE} k={K}: {right}/{len(times)} right, {column} gave another column, {refused} refused; column names in the row's passage {heads}; {sum(times)/len(times):.0f}s each", flush=True)
