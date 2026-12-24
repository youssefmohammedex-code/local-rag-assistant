"""Highest and lowest values of made-up tables: real answers (docs/EVALUATION.md, "Highest and lowest values").
python eval/table_extremes.py dev|held|last out.jsonl [search]   ("search": only whether the right row is among the passages)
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


def table(names, rows):
    return f"| {' | '.join(names)} |\n|{'---|' * len(names)}\n" + "\n".join(f"| {' | '.join(map(str, r))} |" for r in rows) + "\n"


def make(split):
    """({file: text}, [(question, the row's name, the value)])"""
    rng = random.Random({"dev": 3, "held": 1009, "last": 77003}[split])
    files, qs = {}, []

    def ask(question, rows, column, best, name=0):
        row = best(rows, key=lambda r: float(str(r[column]).replace(",", "").strip("$ €%m")))
        qs.append((question, str(row[name]), str(row[column])))

    if split == "dev":
        pumps = [[f"P-{n}", *rng.sample(range(1000, 9999), 3)] for n in range(300, 325)]
        files["pumps.md"] = "# Pump tests\n\nAll pumps were tested in spring.\n\n" + table(["Pump", "Inlet", "Outlet", "Speed"], pumps)
        ask("Which pump has the highest speed?", pumps, 3, max)
        ask("What is the lowest inlet of any pump?", pumps, 1, min)
        parts = [["-".join(["KX", str(n)]), rng.choice(["Valve", "Seal", "Bearing"]), f"{v / 100:.2f}", s]
                 for n, v, s in zip(range(100, 250), rng.sample(range(500, 90000), 150), rng.sample(range(2, 900), 150))]
        files["parts.md"] = "# Spare parts\n\n" + table(["Code", "Kind", "Price", "Stock"], parts)
        ask("What is the most expensive part?", parts, 2, max)
        ask("Which part has the lowest stock?", parts, 3, min)
        ask("Which valve has the highest price?", [r for r in parts if r[1] == "Valve"], 2, max)
        text = "# Water levels\n"
        for station in ("North", "Harbour", "Bridge"):
            rows = [[f"2025-{m:02d}-{d:02d}", v] for (m, d), v in zip([(m, d) for m in (1, 2) for d in range(1, 29)], rng.sample(range(1000, 9999), 56))]
            text += f"\n## {station} station\n\n" + table(["Date", "Reading"], rows)
            if station != "North":
                ask(f"When was the highest reading at the {station} station?", rows, 1, max)
                ask(f"What was the lowest reading of the {station} station?", rows, 1, min)
        files["levels.md"] = text
    elif split == "last":
        text = "# Mountain huts\n\nOpen from June to September. Children pay half.\n"
        for valley in ("Lower valley", "Upper valley", "East ridge"):
            huts = [[f"{a} hut", b, f"{e:,} m", f"€{p}.50"] for a, b, e, p in
                    zip(rng.sample("Eagle Larch Stone Falcon Birch Raven Glacier Marmot Pine Willow Heron Badger".split(), 7), rng.sample(range(8, 160), 7),
                        rng.sample(range(900, 3400), 7), rng.sample(range(12, 90), 7))]
            text += f"\n## {valley}\n\n" + table(["Hut", "Beds", "Elevation", "Price"], huts)
            if valley == "Lower valley":
                ask("Which hut in the lower valley has the most beds?", huts, 1, max)
            elif valley == "Upper valley":
                ask("What is the cheapest hut in the upper valley?", huts, 3, min)
                ask("What is the greatest elevation of a hut in the upper valley?", huts, 2, max)
            else:
                ask("Which hut on the east ridge has the lowest elevation?", huts, 2, min)
        files["huts.md"] = text
        ships = [[f"MV-{n}", rng.choice(["Tanker", "Ferry", "Trawler"]), rng.choice(["Panama", "Malta", "Norway"]), length, f"{t:,}", y] for n, length, t, y in
                 zip(rng.sample(range(100, 999), 90), rng.sample(range(30, 400), 90), rng.sample(range(500, 200000), 90), [rng.randint(1970, 2024) for _ in range(90)])]
        files["fleet.md"] = "# Fleet register\n\nLengths are in metres.\n\n" + table(["Ship", "Type", "Flag", "Length", "Tonnage", "Built"], ships)
        ask("Which ship has the greatest length?", ships, 3, max)
        ask("Which ferry has the lowest tonnage?", [r for r in ships if r[1] == "Ferry"], 4, min)
        ask("What is the largest tonnage in the fleet register?", ships, 4, max)
        ask("Which ship under the flag of Malta has the largest tonnage?", [r for r in ships if r[2] == "Malta"], 4, max)
        lab = [[f"S{n}", f"{ph / 100:.2f}", f"{c}%", f"-{t}"] for n, ph, c, t in
               zip(range(40, 62), rng.sample(range(200, 1300), 22), rng.sample(range(5, 99), 22), rng.sample(range(1, 80), 22))]
        files["lab.md"] = "# Soil samples\n\n" + table(["Sample", "Acidity", "Humidity", "Temperature"], lab)
        ask("Which sample had the minimum temperature?", lab, 3, min)
        ask("What was the maximum humidity of the soil samples?", lab, 2, max)
    else:
        towns = [[f"{a}{b}", f"{p:,}", h] for (a, b), p, h in zip([(a, b) for a in ("Ash", "Oak", "Elm", "Birch", "Pine", "Alder") for b in ("ford", "ton", "bury", "dale", "wick")],
                                                              rng.sample(range(900, 99000), 30), rng.sample(range(1, 2000), 30))]
        files["towns.md"] = "# Towns of the region\n\nNumbers from the last census.\n\n" + table(["Town", "Population", "Altitude"], towns)
        ask("Which town has the largest population?", towns, 1, max)
        ask("Which town lies at the highest altitude?", towns, 2, max)
        ask("What is the smallest population of a town?", towns, 1, min)
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Lima", "Kyoto"]), f"${c:,}", d, k] for n, c, d, k in
                 zip(range(1000, 1180), rng.sample(range(100, 9000), 180), [rng.randint(1, 40) for _ in range(180)], rng.sample(range(100, 20000), 180))]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Cost", "Days", "Distance"], trips)
        ask("Which trip had the highest cost?", trips, 2, max)
        ask("What was the cheapest trip?", trips, 2, min)
        ask("Which trip to Oslo had the greatest distance?", [r for r in trips if r[1] == "Oslo"], 4, max)
        ask("What is the minimum distance of a trip?", trips, 4, min)
        text = "# Bakery\n"
        for shop in ("Mill Lane", "Market Square"):
            rows = [[m, *v] for m, v in zip("January February March April May June July August September October November December".split(),
                                            [rng.sample(range(1000, 9999), 2) for _ in range(12)])]
            text += f"\n## {shop} shop\n\n" + table(["Month", "Sales", "Visitors"], rows)
            ask(f"In which month did the {shop} shop have the most visitors?", rows, 2, max)
            ask(f"Which month had the lowest sales at the {shop} shop?", rows, 1, min)
        files["bakery.md"] = text
    return files, qs


def main(split, out, only_search=False):
    files, qs = make(split)
    folder = Path(tempfile.mkdtemp())
    (folder / "docs").mkdir()
    for name, text in files.items():
        (folder / "docs" / name).write_text(text, encoding="utf-8")
    p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
    p.ingest()
    right = shown = 0
    # An interrupted run goes on where it stopped.
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for q, name, value in qs:
            if q in done:
                right += done[q]["ok"]
                shown += done[q]["row_shown"]
                continue
            start = time.time()
            hits = p.retrieve(q, 4)
            has_row = any(name in line and value in line for h in hits for line in h.text.split("\n"))
            shown += has_row
            if only_search:
                print(f"{'row shown' if has_row else 'NOT SHOWN'} {q} | {name} {value}", flush=True)
                continue
            answer = "".join(p.stream(q, hits, mode="concise")).strip()
            plain = re.sub(r"\[\d+(?:, ?\d+)*\]", "", answer).replace(",", "")
            wanted = value if re.match(r"What (is|was) the (?!most|cheap)", q) else name
            ok = wanted.replace(",", "").strip("$€") in plain
            right += ok
            print(f"{'ok  ' if ok else 'MISS'} {time.time() - start:.0f}s row shown {has_row} | {q} | {name} {value} | {answer[:120]!a}", flush=True)
            log.write(json.dumps({"q": q, "row": name, "value": value, "row_shown": has_row, "answer": answer, "ok": ok}, ensure_ascii=False) + "\n")
            log.flush()
    # A miss can be a right answer in other words: read them.
    print(f"{split}: {right}/{len(qs)} right, row shown {shown}/{len(qs)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
