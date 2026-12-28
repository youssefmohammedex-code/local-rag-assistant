"""Columns that say yes or no ("how many orders were paid?"): real answers (docs/EVALUATION.md, "Columns that say yes or no").
python eval/table_flags.py dev|held out.jsonl [search]   (see eval/table_totals.py)"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_conditions import number
from table_groups import count, groups
from table_totals import main, table


def make(split):
    """({file: text}, [(question, what is expected: a number, names, or {group: number}, names that must not appear)])"""
    rng = random.Random({"dev": 71, "held": 70071}[split])
    files, qs = {}, []

    def names(question, rows, keep):
        qs.append((question, [str(r[0]) for r in rows if keep(r)], [str(r[0]) for r in rows if not keep(r)]))

    def best(question, values, pick):
        name = pick(values, key=values.get)
        if list(values.values()).count(values[name]) > 1:
            raise ValueError(f"shared: {question}")
        qs.append((question, [name], [k for k in values if k != name]))

    if split == "dev":
        orders = [[f"O{n}", rng.choice(["Ann", "Bob", "Eve"]), f"€{a}", rng.choice(["Yes", "No"]), rng.choice(["Yes", "Yes", "No"])]
                  for n, a in zip(range(400, 460), rng.sample(range(20, 990), 60))]
        files["orders.md"] = "# Orders\n\n" + table(["Order", "Customer", "Price", "Paid", "Delivered"], orders)
        qs.append(("How many orders were paid?", sum(o[3] == "Yes" for o in orders), []))
        qs.append(("How many orders were not delivered?", sum(o[4] == "No" for o in orders), []))
        best("Which customer has the most paid orders?", count(groups([o for o in orders if o[3] == "Yes"], 1)), max)
        qs.append(("What is the total price of the orders that were not paid?", sum(number(o[2]) for o in orders if o[3] == "No"), []))
        qs.append(("What percentage of the orders were paid?", round(100 * sum(o[3] == "Yes" for o in orders) / 60, 1), []))
        flats = [[f"Flat {n}", rng.choice(["Ghent", "Bruges"]), r, rng.choice(["✓", ""]), rng.choice(["yes", "no"])] for n, r in
                 zip(range(1, 51), rng.sample(range(450, 1900), 50))]
        files["flats.md"] = "# Flats to rent\n\n" + table(["Flat", "City", "Rent", "Balcony", "Pets allowed"], flats)
        qs.append(("How many flats have a balcony?", sum(f[3] == "✓" for f in flats), []))
        qs.append(("What is the average rent of flats without a balcony?", round(sum(f[2] for f in flats if not f[3]) / sum(not f[3] for f in flats), 2), []))
        names("Which flats in Ghent where pets are allowed cost less than 900?", flats, lambda f: f[1] == "Ghent" and f[4] == "yes" and f[2] < 900)
    else:
        members = [[f"M{n}", rng.choice(["Rowing", "Judo", "Chess"]), rng.randint(16, 80), rng.choice(["Y", "N"]), rng.choice(["Y", "N", "N"])] for n in range(100, 170)]
        files["members.md"] = "# Club members\n\n" + table(["Member", "Sport", "Age", "Insured", "Trainer"], members)
        qs.append(("How many club members are insured?", sum(m[3] == "Y" for m in members), []))
        qs.append(("How many uninsured members are there?", sum(m[3] == "N" for m in members), []))
        best("Which sport has the most insured members?", count(groups([m for m in members if m[3] == "Y"], 1)), max)
        qs.append(("What is the average age of the members who are not insured?", round(sum(m[2] for m in members if m[3] == "N") / sum(m[3] == "N" for m in members), 2), []))
        qs.append(("How many insured members are there per sport?", {k: v for k, v in count(groups([m for m in members if m[3] == "Y"], 1)).items()}, []))
        qs.append(("What share of the members is insured?", round(100 * sum(m[3] == "Y" for m in members) / 70, 1), []))
        rooms = [[f"R{n}", rng.choice(["North", "South"]), s, rng.choice(["yes", "no"]), rng.choice(["yes", "no"])] for n, s in zip(range(10, 65), rng.sample(range(4, 200), 55))]
        files["rooms.md"] = "# Meeting rooms\n\n" + table(["Room", "Wing", "Seats", "Projector", "Step-free"], rooms)
        qs.append(("How many meeting rooms have a projector?", sum(r[3] == "yes" for r in rooms), []))
        big = max((r for r in rooms if r[3] == "no"), key=lambda r: r[2])
        qs.append(("Which room without a projector has the most seats?", [big[0]], [r[0] for r in rooms if r is not big]))
        qs.append(("How many rooms in the North wing do not have a projector?", sum(r[1] == "North" and r[3] == "no" for r in rooms), []))
        names("Which rooms with a projector have more than 150 seats?", rooms, lambda r: r[3] == "yes" and r[2] > 150)
        qs.append(("How many rooms are step-free?", sum(r[4] == "yes" for r in rooms), []))
        qs.append(("How many seats do the rooms with a projector have in total?", sum(r[2] for r in rooms if r[3] == "yes"), []))
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
