"""Totals, averages, counts and rows above a limit in made-up tables: real answers (docs/EVALUATION.md, "Totals, averages and counts").
python eval/table_totals.py dev|held|last out.jsonl [search]   ("search": only show what was worked out, without answers)
An interrupted run goes on where it stopped. To compare with an older version, copy this file into a checkout of it."""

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


def table(names, rows):
    return f"| {' | '.join(names)} |\n|{'---|' * len(names)}\n" + "\n".join(f"| {' | '.join(map(str, r))} |" for r in rows) + "\n"


def make(split):
    """({file: text}, [(question, the number or the names expected, names that must not appear)])"""
    rng = random.Random({"dev": 11, "held": 50021, "last": 900001}[split])
    files, qs = {}, []

    def names(question, rows, keep):
        qs.append((question, [str(r[0]) for r in rows if keep(r)], [str(r[0]) for r in rows if not keep(r)]))

    if split == "dev":
        parts = [[f"KX-{n}", rng.choice(["Valve", "Seal", "Bearing"]), f"{v / 100:.2f}", s]
                 for n, v, s in zip(range(100, 170), rng.sample(range(500, 90000), 70), rng.sample(range(2, 900), 70))]
        files["parts.md"] = "# Spare parts\n\nCounted in May.\n\n" + table(["Code", "Kind", "Price", "Stock"], parts)
        qs.append(("What is the total stock of all spare parts?", sum(r[3] for r in parts), []))
        qs.append(("What is the average price of a seal?", round(sum(float(r[2]) for r in parts if r[1] == "Seal") / sum(r[1] == "Seal" for r in parts), 2), []))
        qs.append(("How many valves are in the spare parts list?", sum(r[1] == "Valve" for r in parts), []))
        qs.append(("How many spare parts have a stock below 200?", sum(r[3] < 200 for r in parts), []))
        names("Which spare parts have a stock above 850?", parts, lambda r: r[3] > 850)
        names("Which valves cost more than 895?", parts, lambda r: r[1] == "Valve" and float(r[2]) > 895)
        text = "# Water levels\n"
        for station in ("North", "Harbour"):
            rows = [[f"{d} May", rng.randint(100, 999)] for d in range(1, 13)]
            text += f"\n## {station} station\n\n" + table(["Day", "Reading"], rows)
            qs.append((f"What was the average reading at the {station} station?", round(sum(r[1] for r in rows) / 12, 2), []))
        names("On which days was the reading at the Harbour station over 700?", rows, lambda r: r[1] > 700)
        files["levels.md"] = text
    elif split == "last":
        books = [[f"B{n}", rng.choice(["Novel", "Atlas", "Cookbook"]), rng.choice(["Dutch", "Greek", "Finnish"]), p, f"€{c / 100:.2f}"] for n, p, c in
                 zip(range(200, 295), [rng.randint(80, 900) for _ in range(95)], rng.sample(range(500, 9000), 95))]
        files["library.md"] = "# Library books\n\nNew books of this year.\n\n" + table(["Book", "Genre", "Language", "Pages", "Price"], books)
        price = [float(r[4][1:]) for r in books]
        qs.append(("How many novels are in the table of library books?", sum(r[1] == "Novel" for r in books), []))
        qs.append(("How many library books are Greek?", sum(r[2] == "Greek" for r in books), []))
        qs.append(("What is the average number of pages of a Finnish atlas?",
                   round(sum(r[3] for r in books if r[1:3] == ["Atlas", "Finnish"]) / sum(r[1:3] == ["Atlas", "Finnish"] for r in books), 2), []))
        qs.append(("What do the library books cost altogether?", round(sum(price), 2), []))
        names("Which library books have more than 860 pages?", books, lambda r: r[3] > 860)
        names("Which cookbooks cost less than €12?", books, lambda r: r[1] == "Cookbook" and float(r[4][1:]) < 12)
        qs.append(("How many library books have at most 150 pages?", sum(r[3] <= 150 for r in books), []))
        text = "# Weather\n\nMeasured at noon.\n"
        for town in ("Porto", "Bergen"):
            rows = [[f"Week {w}", rng.randint(-5, 30), rng.randint(0, 120)] for w in range(1, 15)]
            text += f"\n## {town}\n\n" + table(["Week", "Temperature", "Rain"], rows)
            qs.append((f"What was the total rain in {town}?", sum(r[2] for r in rows), []))
        names("In which weeks was the rain in Bergen over 80?", rows, lambda r: r[2] > 80)
        names("In which weeks was the temperature in Bergen above 35?", rows, lambda r: r[1] > 35)
        files["weather.md"] = text
    else:
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Lima", "Kyoto"]), f"${c:,}", d] for n, c, d in
                 zip(range(1000, 1085), rng.sample(range(100, 9000), 85), [rng.randint(1, 40) for _ in range(85)])]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Cost", "Days"], trips)
        cost = [int(r[2].strip("$").replace(",", "")) for r in trips]
        qs.append(("How many business trips were there in total?", 85, []))
        qs.append(("How many trips went to Lima?", sum(r[1] == "Lima" for r in trips), []))
        qs.append(("What was the total cost of the trips to Kyoto?", sum(c for r, c in zip(trips, cost) if r[1] == "Kyoto"), []))
        qs.append(("What is the mean cost of a business trip?", round(sum(cost) / 85, 2), []))
        names("Which trips cost more than $8,500?", trips, lambda r: int(r[2].strip("$").replace(",", "")) > 8500)
        qs.append(("How many different cities are in the business trips table?", 4, []))
        text = "# Bakery\n"
        for shop in ("Mill Lane", "Market Square"):
            rows = [[m, *rng.sample(range(1000, 9999), 2)] for m in
                    "January February March April May June July August September October November December".split()]
            text += f"\n## {shop} shop\n\n" + table(["Month", "Sales", "Visitors"], rows)
            qs.append((f"How many visitors did the {shop} shop have in total?", sum(r[2] for r in rows), []))
        names("In which months were the sales of the Market Square shop at least 7,000?", rows, lambda r: r[1] >= 7000)
        qs.append(("What were the average sales of the Market Square shop?", round(sum(r[1] for r in rows) / 12, 2), []))
        files["bakery.md"] = text
    return files, qs


def right(answer, want, others):
    plain = re.sub(r"\[\d+(?:, ?\d+)*\]", "", answer).replace(",", "")
    if want == []:
        return bool(re.search(r"\b(?:no|none|not|never)\b", plain, re.I)) and "don't know" not in plain
    if isinstance(want, list):
        return all(re.search(rf"\b{re.escape(w)}\b", plain) for w in want) and not any(re.search(rf"\b{re.escape(o)}\b", plain) for o in others)
    if isinstance(want, dict):  # {group: number}
        return all(re.search(rf"\b{re.escape(k)}\b", plain) for k in want) and all(right(plain, float(v), []) for v in want.values())
    return any(abs(float(n) - want) < (0.51 if isinstance(want, float) else 0.001) for n in re.findall(r"\d+(?:\.\d+)?", plain))


def main(split, out, only_search=False, make=make):
    files, qs = make(split)
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
    p.ingest()
    if only_search:
        for q, want, _ in qs:
            print(q, "| want", want, "|", [h.note for h in p.retrieve(q, 4) if getattr(h, "note", "")])
        return
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for q, want, others in qs:
            if q in done:
                continue
            start = time.time()
            answer = "".join(p.stream(q, p.retrieve(q, 4), mode="concise")).strip()
            done[q] = {"q": q, "want": want, "answer": answer, "ok": right(answer, want, others), "s": round(time.time() - start)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    # A miss can be a right answer in other words, and a hit can hold a wrong number too: read them.
    for r in done.values():
        print("ok  " if r["ok"] else "MISS", f"{r['s']}s | {r['q']} | {r['want']} | {r['answer']!a}")
    print(f"{split}: {sum(r['ok'] for r in done.values())}/{len(qs)} right", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
