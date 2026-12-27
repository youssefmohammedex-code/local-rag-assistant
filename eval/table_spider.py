"""Table questions written by other people: the Spider benchmark (https://yale-lily.github.io/spider, CC BY-SA 4.0), each database written out as
a document with one table per section (docs/EVALUATION.md, "Table questions by other people").
python eval/table_spider.py <folder> dev|test [out.jsonl [ids]]

<folder> holds spider_questions.jsonl ({"id", "split", "db", "question", "sql"}) and the databases as spider/<db>.sqlite. Without out.jsonl it only
shows what the code works out, in seconds; with it, the model answers the questions that got a result, or those with the ids given ("sd001,sd002")."""

import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag.citations import content_words
from rag.conditions import worked_out
from rag.extremes import FullTable, names_table

MAX_ROWS = 450  # a longer table is no document


def plain(name):
    """SurfaceArea and song_release_year as people write them in a document."""
    words = re.sub(r"[_\s]+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)).strip()
    return words[:1].upper() + words[1:]


def cell(value):
    if isinstance(value, float) and value.is_integer():  # the database writes the year 1944 as 1944.0
        value = int(value)
    return "" if value is None else re.sub(r"\s+", " ", str(value)).replace("|", "/").strip()


def tables(path):
    """[(name, column names, rows)]"""
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    db.text_factory = lambda b: b.decode("utf-8", "replace")
    out = []
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall():
        if db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] <= MAX_ROWS:
            found = db.execute(f'SELECT * FROM "{name}"')
            out.append((plain(name), [plain(c[0]) for c in found.description], [[cell(v) for v in row] for row in found]))
    return out


def questions(folder, split):
    """The ones about a single table that is short enough, with the rows that the benchmark's SQL gives."""
    out = []
    for line in (folder / "spider_questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q["split"] != f"spider-{split}" or re.search(r"\bjoin\b|\(\s*select|\b(?:intersect|except|union)\b", q["sql"], re.I):
            continue
        db = sqlite3.connect(f"file:{(folder / 'spider' / q['db']).as_posix()}.sqlite?mode=ro", uri=True)
        db.text_factory = lambda b: b.decode("utf-8", "replace")
        table = re.search(r"\bfrom\s+[\"`]?(\w+)", q["sql"], re.I)[1]
        if db.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] <= MAX_ROWS:
            out.append({**q, "gold": [[cell(v) for v in row] for row in db.execute(q["sql"]).fetchall()]})
    return out


def holds(text, gold):
    """Is every value of the right rows in a text? Numbers may be rounded or have commas."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]
    for value in {v for row in gold for v in row}:
        if re.fullmatch(r"-?\d+(?:\.\d+)?", value):
            if not any(abs(n - float(value)) <= 0.0051 for n in numbers):
                return False
        elif value.casefold() not in text.casefold():
            return False
    return True


def results(q, held):
    """What the code works out over every table of the database: one result, or none."""
    title = plain(q["db"])
    full = [FullTable(f"{q['db']}.md", 1, f"{title} > {name}", names, rows) for name, names, rows in held]
    found = [(t, r) for t in full if (r := worked_out(t, q["question"]))]
    if len(found) > 1:  # as in rag.worked_out
        found = [(t, r) for t, r in found if names_table(content_words(q["question"]), t)]
    return "\n".join(note for note, _ in found[0][1]) if len(found) == 1 else ""


def main(folder, split, out="", ids=""):
    folder = Path(folder)
    asked = questions(folder, split)
    held = {name: tables(folder / "spider" / f"{name}.sqlite") for name in {q["db"] for q in asked}}
    right = given = 0
    for q in asked:
        q["note"] = results(q, held[q["db"]])
        q["ok"] = bool(q["note"]) and holds(q["note"], q["gold"])
        given += bool(q["note"])
        right += q["ok"]
        if not out:
            print("right" if q["ok"] else "WRONG" if q["note"] else "none ", f"| {q['db']} | {q['question']} | {q['sql']} | {str(q['gold'])[:160]} | {q['note'][:400]!r}")
    print(f"{split}: {len(asked)} questions, {given} with a result, {right} of them right")
    if out:
        answer([q for q in asked if (q["id"] in ids.split(",") if ids else q["note"])], held, Path(out))


def answer(asked, held, out):
    import dataclasses
    import time

    from rag.config import Settings
    from rag.pipeline import RAGPipeline

    done = {r["id"] for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    with out.open("a", encoding="utf-8", newline="\n") as log:
        for name in sorted(held):
            mine = [q for q in asked if q["db"] == name and q["id"] not in done]
            if not mine:
                continue
            folder = Path(tempfile.mkdtemp())
            (folder / "docs").mkdir()
            text = f"# {plain(name)}\n" + "".join(
                f"\n## {table}\n\n| {' | '.join(names)} |\n|{'---|' * len(names)}\n" + "".join(f"| {' | '.join(r)} |\n" for r in rows) for table, names, rows in held[name])
            (folder / "docs" / f"{name}.md").write_text(text, encoding="utf-8")
            p = RAGPipeline(dataclasses.replace(Settings(), docs_dir=folder / "docs", db_dir=folder / "db", entailment=False, seed=1))
            p.ingest()
            for q in mine:
                start = time.time()
                hits = p.retrieve(q["question"], 4)
                said = "".join(p.stream(q["question"], hits, mode="concise")).strip()
                row = {**{k: q[k] for k in ("id", "db", "question", "sql", "gold", "note")}, "shown": any(h.via == "table" for h in hits),
                       "answer": said, "holds": holds(said, q["gold"]), "s": round(time.time() - start)}
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
