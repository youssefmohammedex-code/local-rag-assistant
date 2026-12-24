"""Tables in PDFs become Markdown, and their rows are not taken for page numbers (rag/pdf_tables.py)."""

import random

from conftest import make_pieces_pdf

from rag.loaders import file_hash
from rag.pdf import read_pdf, remove_running_headers

X = (40, 160, 240, 320, 400)
NAMES = ["Part", "Code", "Stock", "Ordered", "Shelf"]


def line(y, cells, font="regular", size=10, at=X):
    return [(x, y, font, size, text) for x, text in zip(at, cells, strict=False) if text]


def rows_of(path):
    return [r for _, _, body in read_pdf(path) for r in body.split("\n") if r.startswith("|")]


def row(cells):
    return "| " + " | ".join(cells) + " |"


def test_empty_cells_stay_in_their_column(tmp_path):
    body = [["Valve", "KX-1", "12", "", "A1"], ["Seal", "KX-2", "", "55", ""], ["Ring", "KX-3", "", "", "B7"], ["Pump", "KX-4", "7", "8", "C2"]]
    page = line(700, NAMES, "bold") + [p for i, cells in enumerate(body) for p in line(684 - 16 * i, cells)]
    make_pieces_pdf(tmp_path / "t.pdf", [[(40, 740, "bold", 16, "Stock list"), *page, (40, 600, "regular", 10, "Ask the office about the parts that are missing here.")]])
    [(_, section, text)] = read_pdf(tmp_path / "t.pdf")
    assert section == "Stock list"  # the bold column names are no heading
    assert text.split("\n") == [row(NAMES), "|---|---|---|---|---|", *map(row, body), "Ask the office about the parts that are missing here."]


def test_a_table_of_numbers_over_many_pages_is_kept_whole(tmp_path):
    """Its rows look like "Page 3" with every digit replaced; all of them were deleted."""
    rng = random.Random(1)
    body = [[f"P-{n}", *[str(rng.randint(1000, 9999)) for _ in range(4)]] for n in range(300, 420)]
    pages = [line(720, NAMES, "bold") if start == 0 else [] for start in range(0, 120, 30)]
    for number, page in enumerate(pages):
        page += [p for i, cells in enumerate(body[number * 30:number * 30 + 30]) for p in line(700 - 16 * i, cells)]
        page += [(40, 770, "regular", 8, "ACME Manual"), (290, 30, "regular", 8, f"Page {number + 1} of 4")]
    make_pieces_pdf(tmp_path / "t.pdf", pages)
    rows = rows_of(tmp_path / "t.pdf")
    assert [r for r in rows if r.startswith("| P-")] == list(map(row, body))
    assert rows.count(row(NAMES)) == 4  # every page's part names its columns
    text = "\n".join(b for _, _, b in read_pdf(tmp_path / "t.pdf"))
    assert "ACME" not in text and "Page 2" not in text


def test_numbers_that_do_not_count_the_pages_are_not_a_footer():
    from rag.pdf import Line
    pages = [[Line(n, f"Total {n * n * 7} boats", 10, False), Line(n, f"- {n + 4} -", 10, False)] for n in range(1, 7)]
    assert [[ln.text for ln in page] for page in remove_running_headers(pages)] == [[f"Total {n * n * 7} boats"] for n in range(1, 7)]


def test_text_that_goes_on_in_a_second_line_of_its_cell(tmp_path):
    page = line(700, NAMES[:4], "bold")
    for i in range(4):
        y = 680 - 40 * i  # the other cells stand in the middle of the two lines
        page += [(40, y, "regular", 10, "A long part"), (40, y - 12, "regular", 10, f"name {i}"),
                 (160, y, "regular", 10, "KX-"), (160, y - 12, "regular", 10, f"{100 + i}"), *line(y - 6, ["", "", str(i * 5), ""])]
    make_pieces_pdf(tmp_path / "t.pdf", [page])
    assert rows_of(tmp_path / "t.pdf")[2:] == [row([f"A long part name {i}", f"KX-{100 + i}", str(i * 5), ""]) for i in range(4)]


def test_two_tables_on_a_page(tmp_path):
    first = line(700, NAMES[:3], "bold") + [p for i in range(3) for p in line(684 - 16 * i, [f"a{i}", f"b{i}", f"c{i}"])]
    second = line(580, NAMES, "bold") + [p for i in range(4) for p in line(564 - 16 * i, [f"{c}{i}" for c in "vwxyz"])]
    between = [(40, 620, "regular", 10, "The second table lists the parts of the other building.")]
    make_pieces_pdf(tmp_path / "t.pdf", [first + between + second])
    rows = rows_of(tmp_path / "t.pdf")
    assert rows[0] == row(NAMES[:3]) and rows[5] == row(NAMES) and len(rows) == 5 + 6


def test_a_table_without_names_has_empty_ones(tmp_path):
    page = [p for i in range(5) for p in line(700 - 16 * i, [f"{i}:30", str(40 + i), str(900 + i)])]
    make_pieces_pdf(tmp_path / "t.pdf", [page])
    assert rows_of(tmp_path / "t.pdf")[:3] == ["|  |  |  |", "|---|---|---|", "| 0:30 | 40 | 900 |"]


def test_text_that_does_not_line_up_is_left_alone(tmp_path):
    rng = random.Random(2)
    page = [(x, 700 - 16 * i, "regular", 10, "word") for i in range(12) for x in sorted(rng.sample(range(40, 500, 37), 3 + i % 3))]
    contents = [p for i in range(6) for p in ((40, 400 - 16 * i, "regular", 10, f"Chapter {i} of the book"), (500, 400 - 16 * i, "regular", 10, str(i * 9)))]
    make_pieces_pdf(tmp_path / "t.pdf", [page + contents])
    assert rows_of(tmp_path / "t.pdf") == []


def test_joined_letters_are_written_apart(tmp_path):
    from rag.pdf import _LIGATURES
    assert "o\ufb03ce \ufb01le \ufb02ow".translate(_LIGATURES) == "office file flow"


def test_only_pdfs_are_read_again_by_the_new_reader(tmp_path):
    for name in ("a.md", "a.pdf"):
        (tmp_path / name).write_text("same", encoding="utf-8")
    assert len(file_hash(tmp_path / "a.md")) == 16 and file_hash(tmp_path / "a.pdf") == file_hash(tmp_path / "a.md") + "-2"
