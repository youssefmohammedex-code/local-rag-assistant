"""Results over some of the rows ("the average cost of trips over 5 days"): real answers (docs/EVALUATION.md, "Results over some of the rows").
python eval/table_conditions.py dev|held|last out.jsonl [search]   (see eval/table_totals.py)"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_groups import count, groups, mean, total
from table_totals import main, table


def number(cell):
    return float(str(cell).strip("$€").replace(",", ""))


def make(split):
    """({file: text}, [(question, what is expected: a number, names, or {group: number}, names that must not appear)])"""
    rng = random.Random({"dev": 41, "held": 80021, "last": 820037}[split])
    files, qs = {}, []

    def names(question, rows, keep):
        qs.append((question, [str(r[0]) for r in rows if keep(r)], [str(r[0]) for r in rows if not keep(r)]))

    def extreme(question, rows, column, pick):
        best = pick(rows, key=lambda r: number(r[column]))
        qs.append((question, [str(best[0])], [str(r[0]) for r in rows if r is not best]))

    def best(question, values, pick):
        name = pick(values, key=values.get)
        qs.append((question, [name], [k for k in values if k != name]))

    def average(rows, column):
        return round(sum(number(r[column]) for r in rows) / len(rows), 2)

    if split == "dev":
        parts = [[f"KX-{n}", rng.choice(["Valve", "Seal", "Bearing"]), rng.choice(["Leeds", "Turin"]), f"{v / 100:.2f}", s]
                 for n, v, s in zip(range(100, 170), rng.sample(range(500, 90000), 70), rng.sample(range(2, 900), 70))]
        files["parts.md"] = "# Spare parts\n\nCounted in May.\n\n" + table(["Code", "Kind", "Depot", "Price", "Stock"], parts)
        few = [p for p in parts if p[4] < 200]
        qs.append(("What is the average price of the spare parts with a stock below 200?", average(few, 3), []))
        qs.append(("What is the total stock of spare parts that cost more than 600?", sum(p[4] for p in parts if number(p[3]) > 600), []))
        qs.append(("How many valves with a stock above 300 cost less than 500?",
                   sum(p[1] == "Valve" and p[4] > 300 and number(p[3]) < 500 for p in parts), []))
        extreme("Which spare part with a stock of at least 500 has the lowest price?", [p for p in parts if p[4] >= 500], 3, min)
        qs.append(("How many spare parts with a price over 400 are there per depot?", count(groups([p for p in parts if number(p[3]) > 400], 2)), []))
        names("Which seals cost more than 500 and have a stock below 400?", parts, lambda p: p[1] == "Seal" and number(p[3]) > 500 and p[4] < 400)
        best("Which kind has the highest average price for parts with a stock between 100 and 600?",
             mean(groups([p for p in parts if 100 <= p[4] <= 600], 1, 3)), max)
    elif split == "held":
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Lima", "Kyoto"]), rng.choice(["Train", "Plane"]), f"${c:,}", d, rng.randint(2021, 2024)] for n, c, d in
                 zip(range(1000, 1085), rng.sample(range(100, 9000), 85), [rng.randint(1, 40) for _ in range(85)])]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Transport", "Cost", "Days", "Year"], trips)
        long = [t for t in trips if t[4] > 5]
        qs.append(("What is the average cost of trips over 5 days?", average(long, 3), []))
        qs.append(("What was the total cost of the trips to Oslo that took more than 20 days?", sum(number(t[3]) for t in trips if t[1] == "Oslo" and t[4] > 20), []))
        qs.append(("How many trips were there in 2022?", sum(t[5] == 2022 for t in trips), []))
        qs.append(("What is the total cost per city for trips of at least 30 days?", total(groups([t for t in trips if t[4] >= 30], 1, 3)), []))
        extreme("What was the cheapest trip after 2022?", [t for t in trips if t[5] > 2022], 3, min)
        qs.append(("How many trips by train cost more than $4,000 and took less than 15 days?",
                   sum(t[2] == "Train" and number(t[3]) > 4000 and t[4] < 15 for t in trips), []))
        best("Which city had the most trips over $5,000?", count(groups([t for t in trips if number(t[3]) > 5000], 1)), max)
        names("Which trips to Lima that lasted longer than 25 days cost less than $5,000?", trips, lambda t: t[1] == "Lima" and t[4] > 25 and number(t[3]) < 5000)
    else:
        homes = [[f"R{n}", rng.choice(["Ghent", "Bruges", "Leuven"]), rng.choice(["Studio", "House", "Loft"]), f"€{r:,}", a, rng.randint(1, 6), rng.randint(2015, 2024)]
                 for n, r, a in zip(range(300, 392), rng.sample(range(450, 3800), 92), [rng.randint(20, 240) for _ in range(92)])]
        files["homes.md"] = "# Homes to rent\n\nOffers of this month.\n\n" + table(["Home", "City", "Type", "Rent", "Area", "Rooms", "Year"], homes)
        roomy = [h for h in homes if h[5] >= 4]
        qs.append(("What is the average rent of homes with at least 4 rooms?", average(roomy, 3), []))
        qs.append(("What is the average area of the lofts that have a rent under €1,500?", average([h for h in homes if h[2] == "Loft" and number(h[3]) < 1500], 4), []))
        qs.append(("How many homes in Ghent have more than 3 rooms and a rent below €2,000?",
                   sum(h[1] == "Ghent" and h[5] > 3 and number(h[3]) < 2000 for h in homes), []))
        extreme("Which home with more than 4 rooms has the lowest rent?", [h for h in homes if h[5] > 4], 3, min)
        ranked = sorted((h for h in homes if number(h[3]) < 1000), key=lambda h: -h[4])
        if ranked[2][4] == ranked[3][4]:
            raise ValueError("the third place is shared")
        qs.append(("What are the 3 largest homes by area with a rent under €1,000?", [h[0] for h in ranked[:3]], [h[0] for h in homes if h not in ranked[:3]]))
        qs.append(("What is the average rent per city for homes since 2020?", mean(groups([h for h in homes if h[6] >= 2020], 1, 3)), []))
        qs.append(("How many homes with an area between 50 and 100 are there of each type?", count(groups([h for h in homes if 50 <= h[4] <= 100], 2)), []))
        best("Which type has the lowest average rent among homes with fewer than 3 rooms?", mean(groups([h for h in homes if h[5] < 3], 2, 3)), min)
        qs.append(("What is the median rent of the houses with an area above 100?",
                   (lambda v: (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2)(sorted(number(h[3]) for h in homes if h[2] == "House" and h[4] > 100)), []))
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
