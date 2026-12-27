"""Second highest, top 3, medians, two groups at once and limits on a group's result: real answers (docs/EVALUATION.md, "Second highest,
medians and two groups").
python eval/table_ranks.py dev|held|last out.jsonl [search]   (see eval/table_totals.py)"""

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_groups import count, groups, mean, total
from table_totals import main, table


def pairs(rows, a, b, value=None):
    """{"Oslo, Train": the numbers of its rows}, by two columns."""
    return groups([[f"{r[a]}, {r[b]}", *r] for r in rows], 0, None if value is None else value + 1)


def make(split):
    """({file: text}, [(question, what is expected: a number, names, or {group: number}, names that must not appear)])"""
    rng = random.Random({"dev": 31, "held": 70001, "last": 810013}[split])
    files, qs = {}, []

    def nth(question, rows, column, first, last, reverse):
        order = sorted(rows, key=lambda r: float(str(r[column]).strip("$€").replace(",", "")), reverse=reverse)
        want = [str(r[0]) for r in order[first - 1:last]]
        qs.append((question, want, [str(r[0]) for r in rows if str(r[0]) not in want]))

    def best(question, values, first, last, reverse=True):
        order = sorted(values, key=values.get, reverse=reverse)
        qs.append((question, order[first - 1:last], order[:first - 1] + order[last:]))

    def keep(question, values, test):
        qs.append((question, [k for k, v in values.items() if test(v)], [k for k, v in values.items() if not test(v)]))

    if split == "dev":
        parts = [[f"KX-{n}", rng.choice(["Valve", "Seal", "Bearing"]), rng.choice(["Leeds", "Turin"]), f"{v / 100:.2f}", s]
                 for n, v, s in zip(range(100, 170), rng.sample(range(500, 90000), 70), rng.sample(range(2, 900), 70))]
        files["parts.md"] = "# Spare parts\n\nCounted in May.\n\n" + table(["Code", "Kind", "Depot", "Price", "Stock"], parts)
        nth("Which spare part has the second highest price?", parts, 3, 2, 2, True)
        nth("What are the top 3 spare parts by stock?", parts, 4, 1, 3, True)
        nth("What are the three cheapest valves?", [p for p in parts if p[1] == "Valve"], 3, 1, 3, False)
        qs.append(("What is the median price of the spare parts?", statistics.median(float(p[3]) for p in parts), []))
        qs.append(("What is the total stock per kind and depot?", total(pairs(parts, 1, 2, 4)), []))
        best("Which kind has the second highest average price?", mean(groups(parts, 1, 3)), 2, 2)
        middle = sorted(count(groups(parts, 1)).values())[1]
        keep(f"Which kinds have at least {middle} spare parts?", count(groups(parts, 1)), lambda v: v >= middle)
    elif split == "held":
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Lima", "Kyoto"]), rng.choice(["Train", "Plane"]), f"${c:,}", d] for n, c, d in
                 zip(range(1000, 1085), rng.sample(range(100, 9000), 85), [rng.randint(1, 40) for _ in range(85)])]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Transport", "Cost", "Days"], trips)
        nth("Which business trip was the third most expensive?", trips, 3, 3, 3, True)
        nth("Which 4 trips had the lowest cost?", trips, 3, 1, 4, False)
        nth("What was the 2nd cheapest trip to Lima?", [t for t in trips if t[1] == "Lima"], 3, 2, 2, False)
        qs.append(("What is the median cost of the trips to Oslo?", statistics.median(float(t[3].strip("$").replace(",", "")) for t in trips if t[1] == "Oslo"), []))
        qs.append(("What is the median number of days for each city?", {k: statistics.median(v) for k, v in groups(trips, 1, 4).items()}, []))
        qs.append(("How many trips were there for each city and transport?", count(pairs(trips, 1, 2)), []))
        best("What are the top two cities by total cost?", total(groups(trips, 1, 3)), 1, 2)
        averages = mean(groups(trips, 1, 3))
        limit = round(sum(sorted(averages.values())[1:3]) / 2, -1)
        keep(f"Which cities have an average cost above ${limit:,.0f}?", averages, lambda v: v > limit)
    else:
        books = [[f"B{n}", rng.choice(["Novel", "Atlas", "Cookbook", "Diary"]), rng.choice(["Dutch", "Greek", "Finnish"]), y, p, f"€{c / 100:.2f}"] for n, y, p, c in
                 zip(range(200, 290), [rng.randint(2019, 2023) for _ in range(90)], rng.sample(range(80, 900), 90), rng.sample(range(500, 9000), 90))]
        files["library.md"] = "# Library books\n\nNew books of this year.\n\n" + table(["Book", "Genre", "Language", "Year", "Pages", "Price"], books)
        nth("Name the 5 library books with the most pages.", books, 4, 1, 5, True)
        nth("What is the second-lowest price of a Greek book, and which book is it?", [b for b in books if b[2] == "Greek"], 5, 2, 2, False)
        nth("Which two atlases are the most expensive?", [b for b in books if b[1] == "Atlas"], 5, 1, 2, True)
        qs.append(("What are the average and the median number of pages of the library books?", statistics.median(b[4] for b in books), []))
        qs.append(("What is the median price per genre?", {k: round(statistics.median(v), 2) for k, v in groups(books, 1, 5).items()}, []))
        qs.append(("What is the average price by genre and language?", mean(pairs(books, 1, 2, 5)), []))
        best("What is the second most common genre of the library books?", count(groups(books, 1)), 2, 2)
        best("Which language has the second fewest books?", count(groups(books, 2)), 2, 2, reverse=False)
        pages = total(groups(books, 1, 4))
        limit = round(sum(sorted(pages.values())[1:3]) / 2, -2)
        keep(f"Which genres have a total number of pages below {limit:,.0f}?", pages, lambda v: v < limit)
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
