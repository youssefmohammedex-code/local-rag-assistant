"""Two groups of a table compared ("how many more trips went to Oslo than to Lima?"): real answers (docs/EVALUATION.md, "Two groups compared").
python eval/table_compared.py dev|held out.jsonl [search]   (see eval/table_totals.py)

For "more by train or by plane?" only the name of the larger group is checked, and both are often named: read those answers."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_conditions import number
from table_totals import main, table


def make(split):
    """({file: text}, [(question, the difference, the percentage or [the larger group], [])])"""
    rng = random.Random({"dev": 71, "held": 70079}[split])
    files, qs = {}, []

    def size(rows, column, average):
        if column is None:
            return len(rows)
        total = sum(number(r[column]) for r in rows)
        return total / len(rows) if average else total

    def more(question, rows, one, two, column=None, average=False, percent=False):
        a, b = (size([r for r in rows if part(r)], column, average) for part in (one, two))
        want = 100 * (a - b) / b if percent else a - b
        qs.append((question, round(abs(want), 2) if percent or average else abs(want), []))
        print(f"{question} {a} and {b}", file=sys.stderr)

    def larger(question, rows, by, names, column=None, average=False, least=False):
        sizes = {n: size([r for r in rows if r[by] == n], column, average) for n in names}
        qs.append((question, [(min if least else max)(sizes, key=sizes.get)], []))
        print(f"{question} {sizes}", file=sys.stderr)

    if split == "dev":
        trips = [[f"T{n}", rng.choice(["Cairo", "Oslo", "Oslo", "Lima", "Kyoto"]), rng.choice(["Train", "Plane", "Plane"]), f"${c:,}", d, rng.randint(2021, 2024)] for n, c, d in
                 zip(range(1000, 1085), rng.sample(range(100, 9000), 85), [rng.randint(1, 40) for _ in range(85)])]
        files["trips.md"] = "# Business trips\n\n" + table(["Trip", "City", "Transport", "Cost", "Days", "Year"], trips)
        more("How many more trips went to Oslo than to Lima?", trips, lambda t: t[1] == "Oslo", lambda t: t[1] == "Lima")
        more("How much more did the trips cost in 2022 than in 2021?", trips, lambda t: t[5] == 2022, lambda t: t[5] == 2021, 3)
        more("What is the difference between the total cost of trips to Oslo and trips to Cairo?", trips, lambda t: t[1] == "Oslo", lambda t: t[1] == "Cairo", 3)
        more("How much higher was the average cost of trips by plane than of trips by train?", trips, lambda t: t[2] == "Plane", lambda t: t[2] == "Train", 3, average=True)
        more("How many percent more trips were there in 2023 than in 2024?", trips, lambda t: t[5] == 2023, lambda t: t[5] == 2024, percent=True)
        larger("Were there more trips to Kyoto or to Cairo?", trips, 1, ["Kyoto", "Cairo"])
        larger("Which had the higher total cost, Oslo or Kyoto?", trips, 1, ["Oslo", "Kyoto"], 3)
        more("By how much did the total cost change from 2023 to 2024?", trips, lambda t: t[5] == 2024, lambda t: t[5] == 2023, 3)
    else:
        sales = [[f"S{n}", rng.choice(["Honey", "Honey", "Jam", "Syrup"]), rng.choice(["North", "South", "West"]), f"€{a:,}", j, rng.randint(2020, 2023)] for n, a, j in
                 zip(range(400, 492), rng.sample(range(20, 4000), 92), [rng.randint(1, 60) for _ in range(92)])]
        files["sales.md"] = "# Farm shop sales\n\nAll sales of the shop.\n\n" + table(["Sale", "Product", "Region", "Revenue", "Jars", "Year"], sales)
        more("How much more revenue did we make in 2023 than in 2022?", sales, lambda s: s[5] == 2023, lambda s: s[5] == 2022, 3)
        more("How many more jars of honey than jam were sold?", sales, lambda s: s[1] == "Honey", lambda s: s[1] == "Jam", 4)
        more("How many fewer sales were there in the West than in the North?", sales, lambda s: s[2] == "West", lambda s: s[2] == "North")
        more("By what percentage did the total revenue grow from 2020 to 2021?", sales, lambda s: s[5] == 2021, lambda s: s[5] == 2020, 3, percent=True)
        more("What's the difference in total revenue between honey and syrup?", sales, lambda s: s[1] == "Honey", lambda s: s[1] == "Syrup", 3)
        larger("Did we sell more jars in the North or in the South?", sales, 2, ["North", "South"], 4)
        larger("Which product brought in less revenue, jam or syrup?", sales, 1, ["Jam", "Syrup"], 3, least=True)
        nurses = [[f"N{n}", rng.choice(["Surgery", "Children", "Emergency"]), rng.choice(["Day", "Night"]), rng.randint(22, 64), h] for n, h in
                  zip(range(10, 84), [rng.randint(8, 40) for _ in range(74)])]
        files["nurses.md"] = "# Nurses\n\n" + table(["Nurse", "Ward", "Shift", "Age", "Weekly hours"], nurses)
        more("How many more nurses work the day shift than the night shift?", nurses, lambda n: n[2] == "Day", lambda n: n[2] == "Night")
        more("What is the difference in average age between the nurses in surgery and the nurses in emergency?", nurses,
             lambda n: n[1] == "Surgery", lambda n: n[1] == "Emergency", 3, average=True)
        larger("Are there more nurses in the children ward or in the surgery ward?", nurses, 1, ["Children", "Surgery"])
        larger("Who is older on average, the nurses on the day shift or the nurses on the night shift?", nurses, 2, ["Day", "Night"], 3, average=True)
        more("How many more weekly hours do the nurses in emergency have in total than those in surgery?", nurses,
             lambda n: n[1] == "Emergency", lambda n: n[1] == "Surgery", 4)
        more("Compared with surgery, how many more nurses does emergency have?", nurses, lambda n: n[1] == "Emergency", lambda n: n[1] == "Surgery")
        more("How many more nurses over 50 are there in surgery than in the children ward?", [n for n in nurses if n[3] > 50],
             lambda n: n[1] == "Surgery", lambda n: n[1] == "Children")
    return files, qs


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3, make)
