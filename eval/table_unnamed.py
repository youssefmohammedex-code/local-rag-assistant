"""Limits that don't name their column ("nurses over 50", "earned more than €15,000"): real answers (docs/EVALUATION.md, "Limits without a column").
python eval/table_unnamed.py dev|held out.jsonl [search]   (see eval/table_totals.py)"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_totals import main, table


def number(cell):
    return float(cell.strip("$€£").replace(",", "")) if isinstance(cell, str) else cell


def make(split):
    """({file: text}, [(question, the number or the names expected, names that must not appear)])"""
    rng = random.Random({"dev": 83, "held": 83003}[split])
    files, qs = {}, []

    def count(question, rows, keep):
        qs.append((question, sum(map(bool, map(keep, rows))), []))

    def share(question, rows, keep):
        qs.append((question, round(100 * sum(map(bool, map(keep, rows))) / len(rows), 1), []))

    def average(question, rows, column):
        qs.append((question, round(sum(number(r[column]) for r in rows) / len(rows), 2), []))

    def names(question, rows, keep):
        qs.append((question, [r[0] for r in rows if keep(r)], [r[0] for r in rows if not keep(r)]))

    if split == "dev":
        staff = [[f"P{n}", rng.choice(["Sales", "Support", "Research"]), rng.randint(20, 66), f"${s:,}"] for n, s in zip(range(200, 270), rng.sample(range(24000, 98000), 70))]
        files["staff.md"] = "# Employees\n\n" + table(["Employee", "Department", "Age", "Salary"], staff)
        count("How many employees are over 50?", staff, lambda p: p[2] > 50)
        count("How many employees in sales earn more than $60,000?", staff, lambda p: p[1] == "Sales" and number(p[3]) > 60000)
        average("What is the average salary of employees under 30?", [p for p in staff if p[2] < 30], 3)
        count("How many employees are between 30 and 40 years old?", staff, lambda p: 30 <= p[2] <= 40)
        names("Which employees in support make less than $35,000?", staff, lambda p: p[1] == "Support" and number(p[3]) < 35000)
        share("What percentage of the employees are aged 60 or older?", staff, lambda p: p[2] >= 60)
    else:
        members = [[f"M{n}", rng.choice(["Rowing", "Judo", "Chess"]), rng.choice(["Leeds", "York"]), rng.randint(12, 80), f"£{f}", rng.randint(2015, 2024)] for n, f in
                   zip(range(500, 588), [rng.randint(40, 400) for _ in range(88)])]
        files["members.md"] = "# Club members\n\nEveryone who joined.\n\n" + table(["Member", "Sport", "Town", "Age", "Yearly fee", "Joined"], members)
        count("How many members are under 18?", members, lambda m: m[3] < 18)
        count("How many judo members over 60 are there?", members, lambda m: m[1] == "Judo" and m[3] > 60)
        average("What is the average yearly fee of members older than 65?", [m for m in members if m[3] > 65], 4)
        count("How many members pay more than £300?", members, lambda m: number(m[4]) > 300)
        share("What percentage of members from York are at least 40 years old?", [m for m in members if m[2] == "York"], lambda m: m[3] >= 40)
        names("Which chess members are over the age of 70?", members, lambda m: m[1] == "Chess" and m[3] > 70)
        count("How many members aged 20 to 30 are there?", members, lambda m: 20 <= m[3] <= 30)
        films = [[f"Film {n}", rng.choice(["Comedy", "Drama", "Horror"]), f"€{e:,}", rng.randint(80, 190), rng.randint(2016, 2022)] for n, e in
                 zip(range(1, 77), rng.sample(range(2000, 90000), 76))]
        files["films.md"] = "# Film nights\n\n" + table(["Film", "Genre", "Takings", "Minutes", "Year"], films)
        count("How many films took in more than €50,000?", films, lambda f: number(f[2]) > 50000)
        count("How many horror films brought in less than €20,000?", films, lambda f: f[1] == "Horror" and number(f[2]) < 20000)
        share("What percentage of the films since 2020 made at least €40,000?", [f for f in films if f[4] >= 2020], lambda f: number(f[2]) >= 40000)
        names("Which comedies earned over €80,000?", films, lambda f: f[1] == "Comedy" and number(f[2]) > 80000)
        average("How long were the films that earned under €10,000 on average?", [f for f in films if number(f[2]) < 10000], 3)
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
