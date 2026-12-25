"""Do PDFs give back exactly the tables they were made from? (docs/EVALUATION.md, "Tables in PDFs")
python eval/pdf_tables/whole.py folder seed [path of Edge or Chrome]
Made-up documents are printed to PDF in two styles by the browser. Without one, only the PDFs already in the folder are read, such as
"pairs.pdf", saved with Word from the "pairs.html" written there."""

import html
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rag.extremes import whole_tables
from rag.pdf import read_pdf

WORDS = ("amber basin cedar delta ember fjord grove haven inlet jetty knoll ledge meadow notch orchard prairie quarry ridge summit "
         "timber upland valley").split()
STYLES = {"lines": "body{font-family:Calibri,Arial;font-size:11pt} table{border-collapse:collapse;width:100%} "
                   "td,th{border:1px solid #999;padding:4px 8px;text-align:left}",
          "plain": "body{font-family:Georgia;font-size:10pt} td,th{padding:2px 14px;text-align:right} "
                   "td:first-child,th:first-child{text-align:left} th{border-bottom:1px solid}"}


def documents(seed):
    """{name: [(level of the heading or "p" or "table", text or rows)]}"""
    rng = random.Random(seed)

    def word():
        return rng.choice(WORDS).capitalize()

    def prose(n):
        return " ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + "."

    days = "Monday Tuesday Wednesday Thursday Friday".split()
    pairs = [(1, "Opening hours"), ("p", prose(30))]
    for name in ("Riverside", "Hilltop", "Station"):
        pairs += [(2, f"{name} office"), ("table", [["Day", "Hours"], *([d, f"{rng.randint(7, 10)}:00 to {rng.randint(15, 20)}:00"] for d in days)])]
    years = [(1, "Energy use")]
    for name, k, n in (("Factories", 2, 6), ("Homes", 4, 9), ("Schools", 2, 4)):
        rows = [[f"{word()} {i}", *(str(rng.randint(100, 9999)) for _ in range(k))] for i in range(n)]
        years += [(2, name), ("p", prose(12)), ("table", [["", *(str(2019 + i) for i in range(k))], *rows])]
    phones = [(1, "Phone list"), ("table", [["Name", "Extension"], *([f"{word()} {word()}", str(rng.randint(1000, 9999))] for _ in range(90))]), ("p", prose(20))]
    terms = [(1, "Glossary"), ("table", [["Term", "Meaning"], *([f"{word()} {i}", prose(rng.randint(12, 30))] for i in range(12))]), (2, "Notes"), ("p", prose(60))]
    halls = [(1, "Warehouse")]
    for name, n in (("A", 22), ("B", 5), ("C", 31), ("D", 3)):
        rows = [[f"{word()} {rng.randint(10, 99)}", rng.choice(["red", "blue", "green"]), str(rng.randint(1, 500)), f"{rng.randint(10, 999) / 10} kg"]
                for _ in range(n)]
        halls += [(2, f"Hall {name}"), ("table", [["Article", "Colour", "Pieces", "Weight"], *rows]), ("p", prose(25))]
    text = [(1, "Handbook")]
    for _ in range(6):
        text += [(2, f"{word()} {word().lower()}"), ("p", prose(70)), ("p", prose(50))]
    return {"pairs": pairs, "years": years, "phones": phones, "terms": terms, "halls": halls, "text": text}


def to_html(blocks, css=""):
    out = []
    for kind, what in blocks:
        if kind == "table":
            head, *rows = [[html.escape(c) for c in r] for r in what]
            body = "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in r)}</tr>" for r in rows)
            out.append(f"<table><thead><tr>{''.join(f'<th>{c}</th>' for c in head)}</tr></thead><tbody>{body}</tbody></table>")
        else:
            tag = "p" if kind == "p" else f"h{kind}"
            out.append(f"<{tag}>{html.escape(what)}</{tag}>")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Doc</title><style>{css}</style></head><body>{''.join(out)}</body></html>"


def print_pdf(browser, page, pdf, footer):
    """The browser sometimes stays open after printing, so it is stopped once the file is there."""
    run = subprocess.Popen([browser, "--headless", "--disable-gpu", f"--user-data-dir={pdf.with_suffix('')}-browser", f"--print-to-pdf={pdf}",
                            *([] if footer else ["--no-pdf-header-footer"]), page.as_uri()], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.time() + 60
    while time.time() < end and run.poll() is None and not (pdf.exists() and pdf.stat().st_size):
        time.sleep(0.3)
    time.sleep(1)
    run.terminate()


def main(folder, seed, browser=""):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    right = total = 0
    for name, blocks in documents(seed).items():
        (folder / f"{name}.html").write_text(to_html(blocks), encoding="utf-8")
        want, path = [], []
        for kind, what in blocks:
            if kind == "table":
                want.append((" > ".join(path), what[0], what[1:]))
            elif kind != "p":
                path = [*path[:kind - 1], what]
        for style, css in STYLES.items():
            page = folder / f"{name}_{style}.html"
            page.write_text(to_html(blocks, css), encoding="utf-8")
            if browser and not page.with_suffix(".pdf").exists():
                print_pdf(browser, page, page.with_suffix(".pdf"), footer=style == "plain")
        for pdf in sorted(p for p in folder.glob(f"{name}*.pdf")):
            sections = {}
            for page_number, section, text in read_pdf(pdf):
                sections.setdefault(section, []).append((page_number, text))
            got = [(section, names, rows) for section, texts in sections.items() for _, names, rows in whole_tables(texts)]
            found = sum(table in got for table in want)
            wrong = [(s, names, len(rows)) for s, names, rows in got if (s, names, rows) not in want]
            right, total = right + found, total + len(want)
            if wrong or found < len(want):
                print(f"{pdf.name}: {found} of {len(want)} tables right; others: {wrong}")
    print(f"{right} of {total} tables exactly right")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:4])
