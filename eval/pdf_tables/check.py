"""Every table of the HTML pages (make_1.py ... make_4.py <folder>) against what the PDF reader gives back, cell by cell.
Print each page to <name>.pdf with a browser and to word_<name>.pdf with Word first. python eval/pdf_tables/check.py <folder> [-v]"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rag.pdf import read_pdf

show = "-v" in sys.argv
for html in sorted(Path(sys.argv[1]).glob("*.html")):
    src = html.read_text(encoding="utf-8")
    want = [[re.sub("<.*?>", "", c).strip() for c in re.findall(r"<t[dh]>(.*?)</t[dh]>", r)] for r in re.findall(r"<tr>(.*?)</tr>", src)]
    for prefix in ("", "word_"):
        pdf = html.with_name(f"{prefix}{html.stem}.pdf")
        if not pdf.exists():
            continue
        pieces = read_pdf(pdf)
        text = "\n".join(b for _, _, b in pieces)
        got = [[c.strip() for c in r.strip().strip("|").split(" | ")] if not re.fullmatch(r"[|\-]+", r) else None for r in text.split("\n") if r.startswith("|")]
        rows = [r for r in got if r]
        ok = sum(w in rows for w in want)
        heads = sum(1 for a, b in zip(got, got[1:]) if b is None and a == (want[0] if want else None))
        words = set(re.findall(r"\w+", re.sub("<style>.*?</style>|<.*?>", " ", src)))
        lost = words - set(re.findall(r"\w+", " ".join(h + " " + b for _, h, b in pieces)))
        print(f"{prefix + html.stem:14} rows exact {ok}/{len(want)}, table lines {len(rows)}, heads {heads}/{sum(r is None for r in got)}, words lost {len(lost)} {sorted(lost)[:4]}")
        if show and want and ok < len(want):
            for w in [w for w in want if w not in rows][:3]:
                print("     missing", ascii(w)[:150])
            for r in [r for r in rows if r not in want][:3]:
                print("     instead", ascii(r)[:150])
