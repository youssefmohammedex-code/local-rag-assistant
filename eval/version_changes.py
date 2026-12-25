"""Questions about what changed between two versions of a document (docs/EVALUATION.md, "Two versions of one document").
python eval/version_changes.py dev|held|last|new out.jsonl
The documents are those of eval/version_lists.py. The printed numbers are a hint; the answers are read by hand."""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import version_lists

# split: (documents of eval/version_lists.py, [(question, what the answer must hold, what it must not say)])
SETS = {
    "dev": ("dev", [
        ("List all differences between the employee handbooks of 2022 and 2025.",
         ["7:00 to 19:00", "8:00 to 18:00", "25 days", "28 days", "110", "140", "three years", "five years", "900", "1,500", "day three", "day two", "balcony", "two days a week"], []),
        ("What has changed about holidays in the handbook?", ["25", "28"], ["110", "900"]),
        ("Did the rules for sick leave change?", ["three", "two"], ["110", "900"]),
        ("What is different in the two versions of the kitchen rules?", ["Friday", "Wednesday", "16:00", "17:30"], []),
        ("Did the amount for lunch and dinner on business trips change?", ["45"], [])]),
    "held": ("held", [
        ("List all differences between the membership terms of 2023 and 2026.",
         ["34", "42", "two weeks notice", "four weeks notice", "once a month", "every Sunday", "two months", "six months", "olarium", "ark for free"], []),
        ("Has the notice period for a monthly contract changed?", ["two weeks", "four weeks"], ["34"]),
        ("What is the difference between the Brio 2 and the Brio 5?", ["1.1", "1.8", "60", "90"], [])]),
    "last": ("last", [
        ("How did the library rules change between 2016 and 2020?", ["ten items", "twenty", "20", "30", "30 minutes", "one hour"], ["thirty items", "two hours"]),
        ("What changed in the library rules since 2020?", ["twenty", "thirty", "30", "50", "one hour", "two hours"], ["ten items"]),
        ("What is new in the garden rules?", ["12", "8", "April to October", "March to November", "Saturdays", "forbidden", "ten hours", "six hours", "hickens", "meadow"], []),
        ("Is burning garden waste still allowed, or has that changed?", ["Saturdays", "forbidden"], ["April to October"])]),
    # Written after rag/changes.py was finished.
    "new": ("new", [
        ("What are the differences between the ferry conditions of 2020 and 2025?", ["5 euros", "8 euros", "4 euros", "6 euros", "24 hours", "two hours", "suitcases"], []),
        ("What has changed for bicycles on the ferry?", ["4", "6"], ["24 hours"]),
        ("Did the opening times of the nursery change between 2023 and 2026?", ["7:00 to 16:00", "6:30 to 17:30"], ["7:30", "60"]),
        ("Have the rules about birthday cakes at the nursery changed?", ["without nuts"], []),
        ("Has the ferry become more expensive for dogs since 2020?", ["5", "8"], [])]),
}


def main(split, out):
    documents, questions = SETS[split]
    p, _ = version_lists.pipeline(documents)
    done = {r["q"]: r for r in map(json.loads, Path(out).read_text(encoding="utf-8").splitlines())} if Path(out).exists() else {}
    with open(out, "a", encoding="utf-8", newline="\n") as log:
        for q, want, other in questions:
            if q in done:
                continue
            start = time.time()
            answer = p.generate(q, p.retrieve(q))
            def has(text):
                return re.search(rf"(?<![\d.,]){re.escape(text)}(?!\d|[.,]\d)", answer) is not None
            done[q] = {"split": split, "q": q, "missing": [w for w in want if not has(w)], "beside_the_point": [w for w in other if has(w)], "answer": answer, "s": round(time.time() - start, 1)}
            log.write(json.dumps(done[q], ensure_ascii=False) + "\n")
            log.flush()
    for r in done.values():
        print(f"## {r['s']}s | {r['q']} | missing {r['missing']} | beside the point {r['beside_the_point']}\n{r['answer']}\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
