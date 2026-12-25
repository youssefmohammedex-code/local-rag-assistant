"""Results per group and between two limits in made-up tables: real answers (docs/EVALUATION.md, "Per group, and between two limits").
python eval/table_groups.py dev|held|last out.jsonl [search]   (see eval/table_totals.py)"""

import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_totals import main, table


def groups(rows, by, value=None):
    """{group: the numbers of its rows}, or its rows when no column of numbers is given."""
    out = defaultdict(list)
    for r in rows:
        out[r[by]].append(float(str(r[value]).strip("$€").replace(",", "")) if value is not None else r)
    return out


def total(g):
    return {k: round(sum(v), 2) for k, v in g.items()}


def mean(g):
    return {k: round(sum(v) / len(v), 2) for k, v in g.items()}


def count(g):
    return {k: len(v) for k, v in g.items()}


def make(split):
    """({file: text}, [(question, what is expected: a number, names, or {group: number}, names that must not appear)])"""
    rng = random.Random({"dev": 21, "held": 60013, "last": 800011}[split])
    files, qs = {}, []

    def names(question, rows, keep):
        qs.append((question, [str(r[0]) for r in rows if keep(r)], [str(r[0]) for r in rows if not keep(r)]))

    def best(question, values, pick):
        name = pick(values, key=values.get)
        qs.append((question, [name], [k for k in values if k != name]))

    if split == "dev":
        parts = [[f"KX-{n}", rng.choice(["Valve", "Seal", "Bearing"]), f"{v / 100:.2f}", s]
                 for n, v, s in zip(range(100, 170), rng.sample(range(500, 90000), 70), rng.sample(range(2, 900), 70))]
        files["parts.md"] = "# Spare parts\n\nCounted in May.\n\n" + table(["Code", "Kind", "Price", "Stock"], parts)
        qs.append(("What is the average price per kind of spare part?", mean(groups(parts, 1, 2)), []))
        qs.append(("What is the total stock for each kind?", total(groups(parts, 1, 3)), []))
        qs.append(("How many spare parts are there of each kind?", count(groups(parts, 1)), []))
        names("Which spare parts have a stock between 400 and 450?", parts, lambda r: 400 <= r[3] <= 450)
        qs.append(("How many spare parts have a price between 100 and 300?", sum(100 <= float(r[2]) <= 300 for r in parts), []))
        best("Which kind of spare part has the highest total stock?", total(groups(parts, 1, 3)), max)
        best("Which kind has the most spare parts?", count(groups(parts, 1)), max)
        names("Which valves have a stock of more than 100 and less than 200?", parts, lambda r: r[1] == "Valve" and 100 < r[3] < 200)
    elif split == "held":
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Lima", "Kyoto"]), rng.choice(["Train", "Plane"]), f"${c:,}", d] for n, c, d in
                 zip(range(1000, 1085), rng.sample(range(100, 9000), 85), [rng.randint(1, 40) for _ in range(85)])]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Transport", "Cost", "Days"], trips)
        qs.append(("How much did the business trips to each city cost in total?", total(groups(trips, 1, 3)), []))
        qs.append(("What is the average number of days of a trip by city?", mean(groups(trips, 1, 4)), []))
        qs.append(("How many trips went to every city?", count(groups(trips, 1)), []))
        qs.append(("What was the average cost of the trips by train for each city?", mean(groups([t for t in trips if t[2] == "Train"], 1, 3)), []))
        names("Which trips cost between $4,000 and $4,500?", trips, lambda r: 4000 <= int(r[3].strip("$").replace(",", "")) <= 4500)
        qs.append(("How many trips to Oslo took more than 10 but less than 30 days?", sum(r[1] == "Oslo" and 10 < r[4] < 30 for r in trips), []))
        best("Which city has the lowest average cost?", mean(groups(trips, 1, 3)), min)
        best("To which city did the fewest trips go?", count(groups(trips, 1)), min)
        qs.append(("What is the average cost per trip?", round(sum(sum(v) for v in groups(trips, 1, 3).values()) / 85, 2), []))
    else:
        books = [[f"B{n}", rng.choice(["Novel", "Atlas", "Cookbook", "Diary"]), rng.choice(["Dutch", "Greek", "Finnish"]), y, p, f"€{c / 100:.2f}"] for n, y, p, c in
                 zip(range(200, 290), [rng.randint(2019, 2023) for _ in range(90)], [rng.randint(80, 900) for _ in range(90)], rng.sample(range(500, 9000), 90))]
        files["library.md"] = "# Library books\n\nNew books of this year.\n\n" + table(["Book", "Genre", "Language", "Year", "Pages", "Price"], books)
        qs.append(("List the average price of the library books per genre.", mean(groups(books, 1, 5)), []))
        qs.append(("How many library books do we have in each language?", count(groups(books, 2)), []))
        qs.append(("What is the total number of pages by genre?", total(groups(books, 1, 4)), []))
        qs.append(("How many novels are there per language?", count(groups([b for b in books if b[1] == "Novel"], 2)), []))
        qs.append(("What did the library books cost in total for each year?", {str(k): v for k, v in total(groups(books, 3, 5)).items()}, []))
        names("Which library books have between 300 and 340 pages?", books, lambda r: 300 <= r[4] <= 340)
        qs.append(("How many Greek books cost at least €20 and at most €60?", sum(r[2] == "Greek" and 20 <= float(r[5][1:]) <= 60 for r in books), []))
        best("Which genre has the highest average number of pages?", mean(groups(books, 1, 4)), max)
        best("What is the most common language of the library books?", count(groups(books, 2)), max)
        best("In which language do we have the fewest cookbooks?", count(groups([b for b in books if b[1] == "Cookbook"], 2)), min)
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
