"""Shares of a table ("what percentage of the trips were by train?"): real answers (docs/EVALUATION.md, "Shares").
python eval/table_shares.py dev|held out.jsonl [search]   (see eval/table_totals.py)"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_conditions import number
from table_groups import groups
from table_totals import main, table


def make(split):
    """({file: text}, [(question, the percentage or {group: percentage}, [])])"""
    rng = random.Random({"dev": 61, "held": 90061}[split])
    files, qs = {}, []

    def share(question, rows, part, column=None):
        size = (lambda some: len(some)) if column is None else (lambda some: sum(number(r[column]) for r in some))
        qs.append((question, round(100 * size([r for r in rows if part(r)]) / size(rows), 1), []))

    def each(question, rows, by, column=None):
        size = (lambda some: len(some)) if column is None else (lambda some: sum(number(r[column]) for r in some))
        qs.append((question, {k: round(100 * size(v) / size(rows), 1) for k, v in groups(rows, by).items()}, []))

    if split == "dev":
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Lima", "Kyoto"]), rng.choice(["Train", "Plane"]), f"${c:,}", d, rng.randint(2021, 2024)] for n, c, d in
                 zip(range(1000, 1085), rng.sample(range(100, 9000), 85), [rng.randint(1, 40) for _ in range(85)])]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Transport", "Cost", "Days", "Year"], trips)
        share("What percentage of the trips were by train?", trips, lambda t: t[2] == "Train")
        share("What share of the total cost was for trips to Oslo?", trips, lambda t: t[1] == "Oslo", 3)
        share("What percent of trips cost more than $5,000?", trips, lambda t: number(t[3]) > 5000)
        share("What percentage of the trips to Lima were by plane?", [t for t in trips if t[1] == "Lima"], lambda t: t[2] == "Plane")
        share("What is Kyoto's share of the total cost?", trips, lambda t: t[1] == "Kyoto", 3)
        each("What percentage of the trips went to each city?", trips, 1)
        share("What proportion of the trips in 2023 took more than 20 days?", [t for t in trips if t[5] == 2023], lambda t: t[4] > 20)
        each("What is each city's share of the total cost?", trips, 1, 3)
    else:
        shows = [[f"Show {n}", rng.choice(["Opera", "Ballet", "Play"]), rng.choice(["Main hall", "Studio"]), v, f"€{e:,}", rng.randint(2019, 2023)] for n, v, e in
                 zip(range(1, 91), rng.sample(range(40, 1200), 90), rng.sample(range(500, 30000), 90))]
        files["shows.md"] = "# Theatre shows\n\nAll evenings.\n\n" + table(["Show", "Genre", "Stage", "Visitors", "Earnings", "Year"], shows)
        share("What percentage of the shows were operas?", shows, lambda s: s[1] == "Opera")
        share("How many percent of the visitors came to the ballet shows?", shows, lambda s: s[1] == "Ballet", 3)
        share("What share of the shows took place in the studio?", shows, lambda s: s[2] == "Studio")
        share("What fraction of the total earnings came from plays?", shows, lambda s: s[1] == "Play", 4)
        share("What percentage of shows had fewer than 300 visitors?", shows, lambda s: s[3] < 300)
        share("What % of the plays were in the main hall?", [s for s in shows if s[1] == "Play"], lambda s: s[2] == "Main hall")
        share("What percentage of the earnings in 2021 did operas make up?", [s for s in shows if s[5] == 2021], lambda s: s[1] == "Opera", 4)
        each("What is the percentage of shows per genre?", shows, 1)
        each("What share of the earnings does each genre have?", shows, 1, 4)
        share("What percentage of the shows since 2022 earned more than €15,000?", [s for s in shows if s[5] >= 2022], lambda s: number(s[4]) > 15000)
        staff = [[f"P{n}", rng.choice(["Sales", "Support", "Research"]), rng.choice(["Full-time", "Part-time"]), rng.randint(20, 64), rng.randint(0, 30)] for n in range(200, 264)]
        files["staff.md"] = "# Employees\n\n" + table(["Employee", "Department", "Contract", "Age", "Vacation days"], staff)
        share("What percentage of the employees are part-time?", staff, lambda p: p[2] == "Part-time")
        share("What percentage of employees in sales are older than 50?", [p for p in staff if p[1] == "Sales"], lambda p: p[3] > 50)
        share("Which percentage of our employees works in research?", staff, lambda p: p[1] == "Research")
        share("What is the share of support in the vacation days?", staff, lambda p: p[1] == "Support", 4)
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
