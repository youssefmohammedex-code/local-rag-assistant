"""Questions that hold an exact code: where search puts the passage with the answer when the re-ranker may, and may not, push a
passage with a rare code down (docs/EVALUATION.md, "Exact codes and the re-ranker"). No answers are generated.
python eval/code_search.py questions.jsonl <folder>   (<folder>/<docs>/docs and /db hold each document set)"""

import dataclasses
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag.store
from rag.config import Settings
from rag.store import VectorStore


def rank(hits, texts):
    return next((n for n, h in enumerate(hits, 1) if any(re.search(t, " ".join(h.text.split())) for t in texts)), 99)


def main(questions, folder):
    rows = [json.loads(x) for x in Path(questions).read_text(encoding="utf-8").splitlines() if x.strip()]
    stores, ranks = {}, []
    for r in rows:
        if r["docs"] not in stores:
            stores[r["docs"]] = VectorStore(dataclasses.replace(Settings(), db_dir=Path(folder) / r["docs"] / "db"))
        pair = []
        for rare in (0, 3):
            rag.store.RARE_CODE = rare
            pair.append(rank(stores[r["docs"]].search(r["question"], 10), r["texts"]))
        ranks.append(pair)
        print(f"{pair[0]:>3} -> {pair[1]:<3}{'' if pair[0] == pair[1] else 'BETTER' if pair[1] < pair[0] else 'WORSE':7}{r['question']}")
    for k in (1, 4, 10):
        print(f"in the first {k}: {sum(a <= k for a, _ in ranks)} -> {sum(b <= k for _, b in ranks)} of {len(ranks)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
