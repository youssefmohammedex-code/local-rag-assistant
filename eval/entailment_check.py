"""Does the meaning check (rag.entailment) catch what the word check can't, without flagging
correct sentences? Measured on the cited sentences of saved benchmark answers, no LLM calls.

Three kinds of evidence:
- real sentences: every cited sentence of the saved answers (qwen2.5:7b and 3b, temperature 0 and
  0.1, before and after 1.1.0's repairs), checked against the passages the answer was written from
- hand labels: 160 of them, read against their cited passages (eval/entailment_labels.jsonl)
- edits: sentences the word check accepts, changed so they say something false while keeping their
  words: a negation ("is" -> "is not"), an antonym ("optional" -> "required") or another version
  number from the same passage. The word check accepts every edit, by construction.

The model and threshold were chosen on the dev documents (httpcore, Rich, orjson, annotated-types,
the student handbook); the other documents (pydantic, python-dotenv, charset-normalizer, Typer) are
held out. Collect once per document set, then report:

    python -m eval.entailment_check collect --docs ../gen/docs --db ../gen/db --out gen \
        --answers eval/results/list_answers_gen_answers.jsonl eval/results/list_answers_3b_gen_answers.jsonl \
                  eval/results/list_answers_gen_t01_answers.jsonl eval/results/nested_lists_gen_answers.jsonl \
                  eval/results/nested_lists_reverted_gen_answers.jsonl eval/results/four_v111_gen_answers.jsonl \
                  eval/results/list_answers_v11_gen_answers.jsonl
    python -m eval.entailment_check collect --docs ../pdf/docs --db ../pdf/db --out pdf \
        --answers eval/results/list_answers_pdf_answers.jsonl eval/results/list_answers_3b_pdf_answers.jsonl \
                  eval/results/list_answers_pdf_t01_answers.jsonl eval/results/nested_lists_pdf_answers.jsonl \
                  eval/results/nested_lists_reverted_pdf_answers.jsonl eval/results/four_v111_pdf_answers.jsonl
    python -m eval.entailment_check collect --docs data/docs/sample --db data/chroma_eval/sample --out sample \
        --answers eval/results/list_answers_sample_answers.jsonl eval/results/list_answers_3b_sample_answers.jsonl
    python -m eval.entailment_check report

`collect` writes eval/results/entailment_<out>.jsonl; `report` writes eval/results/entailment_check.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
from collections import Counter
from pathlib import Path

from rag import RAGPipeline, Settings
from rag.citations import _belongs, _claims, best_span, check_citations, segments
from rag.entailment import CONTRADICTION, Entailment

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
DEV_DOCS = ("httpcore", "rich", "orjson", "annotated-types", "student handbook")

ANTONYMS = [("greater", "less"), ("minimum", "maximum"), ("before", "after"), ("added", "removed"),
            ("enabled", "disabled"), ("enable", "disable"), ("true", "false"), ("increase", "decrease"),
            ("required", "optional"), ("first", "last"), ("older", "newer"), ("higher", "lower"),
            ("include", "exclude"), ("includes", "excludes"), ("sync", "async"), ("always", "never"),
            ("more", "fewer"), ("supports", "drops"), ("faster", "slower"), ("allowed", "forbidden"),
            ("inclusive", "exclusive"), ("start", "end"), ("deprecated", "recommended"), ("fixed", "introduced")]
_AUX = re.compile(r"\b(is|are|was|were|can|must|should|will|does|do|has|have)\b(?! not\b)")
_VERSION = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b")


def split_of(question: str) -> str:
    return "dev" if any(d in question.lower() for d in DEV_DOCS) else "heldout"


def negate(claim: str) -> str | None:
    if re.search(r"\b(not|no|never|cannot)\b|n't\b", claim):
        new = re.sub(r"\b(is|are|was|were|does|do|can|must|should|will) not\b", r"\1", claim, count=1)
        new = re.sub(r"\bcannot\b", "can", new, count=1) if new == claim else new
        return new if new != claim else None
    m = _AUX.search(claim)
    return claim[:m.end()] + " not" + claim[m.end():] if m else None


def antonym(claim: str) -> str | None:
    for a, b in ANTONYMS:
        for x, y in ((a, b), (b, a)):
            if m := re.search(rf"\b{x}\b", claim, re.I):
                return claim[:m.start()] + (y.capitalize() if m.group()[0].isupper() else y) + claim[m.end():]
    return None


def version_swap(claim: str, passage: str, rng: random.Random) -> str | None:
    mine = _VERSION.findall(claim)
    others = sorted(set(_VERSION.findall(passage)) - set(mine))
    return claim.replace(mine[0], rng.choice(others), 1) if mine and others else None


def edit(claim: str, texts: list[str]) -> tuple[str, str] | None:
    """One meaning-changing edit the word check still accepts, chosen at random (seeded by the claim)."""
    rng = random.Random(claim)
    edits = [(k, e) for k, e in (("negation", negate(claim)), ("antonym", antonym(claim)),
                                 ("version", version_swap(claim, "\n".join(texts), rng))) if e and e != claim]
    if not edits:
        return None
    kind, new = rng.choice(edits)
    checks = check_citations(f"{new} [" + ", ".join(str(i + 1) for i in range(len(texts))) + "]", texts)
    return (kind, new) if checks and checks[0].status == "supported" else None


def collect(args: argparse.Namespace) -> None:
    settings = dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, entailment=False)
    pipeline = RAGPipeline(settings)
    rows, seen, hits_of = [], set(), {}
    for path in args.answers:
        for line in open(path, encoding="utf-8"):
            record = json.loads(line)
            question, answer = record["question"], record["answer"]
            hits = hits_of.setdefault(question, pipeline.retrieve(question))
            texts, sections, paths = [h.text for h in hits], [h.section for h in hits], pipeline.section_paths(hits)
            found = _claims(answer)
            for c in check_citations(answer, texts, sections, paths):
                key = (question, c.claim, tuple(c.cited))
                valid = [i for i in c.cited if 1 <= i <= len(texts)]
                if key in seen or not valid:
                    continue
                seen.add(key)
                under = found[c.index].heading
                cited = ["\n".join(t for h, t in segments(texts[i - 1], sections[i - 1], paths)
                                   if h is None or under is None or _belongs(h, c.claim, under)) for i in valid]
                row = {"question": question, "claim": c.claim, "cited": list(c.cited), "word_status": c.status,
                       "split": split_of(question), "edit": None, "texts": cited}
                rows.append(row)
                if c.status == "supported" and (changed := edit(c.claim, cited)):
                    rows.append(dict(row, claim=changed[1], edit=changed[0], original=c.claim))
    model = Entailment()
    for name, premise in (("line", lambda r: best_span(r["claim"], r["texts"])),
                          ("whole", lambda r: "\n".join(r["texts"]))):
        pairs = [(premise(r), r["claim"]) for r in rows]
        for r, p in zip(rows, model.contradiction(pairs), strict=True):
            r[f"{name}_contradiction"] = round(p, 4)
        if name == "line":
            for r, (span, _) in zip(rows, pairs, strict=True):
                r["span"] = span
    out = RESULTS / f"entailment_{args.out}.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            r.pop("texts")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{sum(r['edit'] is None for r in rows)} sentences and {sum(r['edit'] is not None for r in rows)} "
          f"edits -> {out}")


def report(_: argparse.Namespace) -> None:
    rows = [json.loads(line) for path in sorted(RESULTS.glob("entailment_*.jsonl"))
            for line in open(path, encoding="utf-8")]
    real = {(r["question"], r["claim"], tuple(r["cited"])): r for r in rows if r["edit"] is None}
    labels = [json.loads(line) for line in open(ROOT / "eval" / "entailment_labels.jsonl", encoding="utf-8")]
    for lab in labels:
        lab["row"] = real[(lab["question"], lab["claim"], tuple(lab["cited"]))]
    lines = ["# Meaning check of citations (eval/entailment_check.py)", "",
             f"A word-accepted sentence is flagged when `{Entailment.__module__}` gives a contradiction probability "
             f"of at least {CONTRADICTION}. *line*: the model is given the cited passages' best-matching span "
             "(the rule used); *whole*: the cited passages in full.", ""]
    for split in ("dev", "heldout"):
        accepted = [r for r in real.values() if r["split"] == split and r["word_status"] == "supported"]
        edits = [r for r in rows if r["edit"] and r["split"] == split]
        labeled = [lab for lab in labels if lab["row"]["split"] == split]
        lines += [f"## {split}", "", "| | line | whole |", "|---|---|---|"]
        for name, items in (("word-accepted real sentences flagged", accepted),
                            ("labeled correct (S) sentences flagged",
                             [lab["row"] for lab in labeled if lab["label"] == "S" and
                              lab["row"]["word_status"] == "supported"]),
                            ("labeled wrong (N/P) sentences the word check accepts, flagged",
                             [lab["row"] for lab in labeled if lab["label"] != "S" and
                              lab["row"]["word_status"] == "supported"])):
            cells = [f"{sum(r[f'{v}_contradiction'] >= CONTRADICTION for r in items)} of {len(items)}"
                     for v in ("line", "whole")]
            lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
        kinds = Counter(r["edit"] for r in edits)
        for kind in ("all", *sorted(kinds)):
            items = edits if kind == "all" else [r for r in edits if r["edit"] == kind]
            cells = [f"{sum(r[f'{v}_contradiction'] >= CONTRADICTION for r in items)} of {len(items)}"
                     for v in ("line", "whole")]
            lines.append(f"| edits caught: {kind} | {cells[0]} | {cells[1]} |")
        word_n = sum(lab["label"] != "S" and lab["row"]["word_status"] == "supported" for lab in labeled)
        word_s = sum(lab["label"] == "S" and lab["row"]["word_status"] != "supported" for lab in labeled)
        lines += ["", f"Word check on the {len(labeled)} labeled sentences: accepts {word_n} wrong one(s), "
                      f"flags {word_s} correct one(s).", ""]
        flagged = [r for r in accepted if r["line_contradiction"] >= CONTRADICTION]
        lines += [f"- flagged: “{r['claim']}” (passage: “{' '.join(r['span'].split())}”)" for r in flagged]
        lines.append("")
    (RESULTS / "entailment_check.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--docs", type=Path, required=True)
    c.add_argument("--db", type=Path, required=True)
    c.add_argument("--answers", type=Path, nargs="+", required=True)
    c.add_argument("--out", required=True)
    sub.add_parser("report")
    args = parser.parse_args()
    collect(args) if args.command == "collect" else report(args)


if __name__ == "__main__":
    main()
