"""Pictures of a PDF's pages, and where on them the proof of an answer stands (rag.pdf_pages and its routes in rag.web)."""

import io

import pytest
from conftest import make_pdf, make_pieces_pdf, make_styled_pdf
from PIL import Image
from pypdf import PdfReader, PdfWriter
from starlette.testclient import TestClient

from rag.pdf_pages import PdfPages
from rag.web.server import create_app

FERRY = "The ferry leaves at nine in the morning."
DOGS = "Dogs are allowed on the outer deck only."


@pytest.fixture
def two_pages(tmp_path):
    make_styled_pdf(tmp_path / "Ferry.pdf", [[("regular", 12, FERRY)], [("regular", 12, "Rules on board."), ("regular", 12, DOGS)]])
    return tmp_path / "Ferry.pdf"


@pytest.fixture
def client(pipeline, two_pages):
    two_pages.replace(pipeline.settings.docs_dir / "Ferry.pdf")
    (pipeline.settings.docs_dir / "Note.md").write_text("# Note\n\nA note.\n", encoding="utf-8")
    pipeline.ingest()
    return TestClient(create_app(pipeline), base_url="http://localhost:8500", headers={"x-docchat": "1"})


def ink_in(picture: bytes, box) -> int:
    """How many dark pixels there are in a box."""
    image = Image.open(io.BytesIO(picture)).convert("L")
    left, top, width, height = box
    part = image.crop((round(left * image.width), round(top * image.height), round((left + width) * image.width), round((top + height) * image.height)))
    return sum(part.histogram()[:128])


WHOLE = (0, 0, 1, 1)


def test_the_mark_covers_the_sentence_and_nothing_else(two_pages):
    pages = PdfPages()
    [place], [other] = pages.find(two_pages, 2, [DOGS]), pages.find(two_pages, 2, ["Rules on board."])
    picture = pages.picture(two_pages, 2, 1400)
    assert place.page == 2 and len(place.boxes) == 1 and ink_in(picture, place.boxes[0]) > 100
    assert abs(ink_in(picture, place.boxes[0]) + ink_in(picture, other.boxes[0]) - ink_in(picture, WHOLE)) < 20


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_on_a_turned_page_the_mark_turns_along(two_pages, angle):
    writer = PdfWriter()
    for page in PdfReader(two_pages).pages:
        writer.add_page(page).rotate(angle)
    turned = two_pages.with_name("Turned.pdf")
    writer.write(turned)
    pages = PdfPages()
    [place] = pages.find(turned, 1, [FERRY])
    picture = pages.picture(turned, 1, 1400)
    assert len(place.boxes) == 1 and abs(ink_in(picture, place.boxes[0]) - ink_in(picture, WHOLE)) < 20
    assert pages.sizes(turned)[0] == ((792, 612) if angle % 180 else (612, 792))


def test_a_sentence_on_the_next_page_is_found_and_a_made_up_one_is_not(two_pages):
    pages = PdfPages()
    assert [p.page for p in pages.find(two_pages, 1, [DOGS])] == [2]
    assert pages.find(two_pages, 1, ["Cats are allowed on the outer deck only, on Mondays.", "", " | "]) == []


def test_a_sentence_with_another_number_is_not_marked(tmp_path):
    """One wrong digit in a long sentence was once close enough, and a fine of 45 euros proved one of 46."""
    make_styled_pdf(tmp_path / "f.pdf", [[("regular", 12, "Every late report costs a fine of 45 euros in zone 12."), ("bold", 14, "Chapter 20")], [("bold", 14, "Chapter 2")]])
    pages = PdfPages()
    assert pages.find(tmp_path / "f.pdf", 1, ["Every late report costs a fine of 46 euros in zone 12.", "Every late report costs a fine of 45 euros in zone 13."]) == []
    assert len(pages.find(tmp_path / "f.pdf", 1, ["Every late report costs a fine of 45 euros in zone 12."])) == 1
    assert [p.page for p in pages.find(tmp_path / "f.pdf", 1, ["Chapter 2"])] == [2]


def test_a_word_broken_at_the_end_of_a_line_is_found(tmp_path):
    make_styled_pdf(tmp_path / "h.pdf", [[("regular", 12, "Send it to the harbour-"), ("regular", 12, "master before midnight.")]])
    [place] = PdfPages().find(tmp_path / "h.pdf", 1, ["Send it to the harbourmaster before midnight."])
    assert len(place.boxes) == 2


def test_a_sentence_in_a_margin_that_was_cut_off_is_not_marked(two_pages):
    writer = PdfWriter()
    writer.add_page(PdfReader(two_pages).pages[0]).cropbox.upper_right = (612, 400)
    writer.write(two_pages.with_name("Cut.pdf"))
    assert PdfPages().find(two_pages.with_name("Cut.pdf"), 1, [FERRY]) == []


def test_the_cells_of_a_table_drawn_out_of_order_are_marked(tmp_path):
    cells = [(300, 700, "regular", 12, "Harbour master office"), (40, 700, "regular", 12, "Reykjavik marina east")]  # the second column first
    make_pieces_pdf(tmp_path / "t.pdf", [cells])
    places = PdfPages().find(tmp_path / "t.pdf", 1, ["Reykjavik marina east Harbour master office"])
    assert len(places) == 1 and places[0].boxes


def test_a_replaced_file_is_read_again_and_was_not_kept_open(two_pages):
    pages = PdfPages()
    assert len(pages.sizes(two_pages)) == 2
    two_pages.unlink()  # Windows refuses this while a file is open
    make_pdf(two_pages, ["A new text."])
    assert len(pages.sizes(two_pages)) == 1 and pages.find(two_pages, 1, ["A new text."])


def test_the_page_gets_pictures_and_places_from_the_server(client):
    doc = client.get("/api/document", params={"source": "Ferry.pdf"}).json()
    assert doc["pages"] == [[612, 792], [612, 792]] and doc["version"]
    assert "pages" not in client.get("/api/document", params={"source": "Note.md"}).json()
    answer = client.get("/api/page", params={"source": "Ferry.pdf", "page": 1, "width": 900})
    assert answer.headers["content-type"] == "image/png" and abs(Image.open(io.BytesIO(answer.content)).width - 1000) <= 1
    places = client.post("/api/proof", json={"source": "Ferry.pdf", "page": 2, "marks": [DOGS]}).json()["places"]
    assert [p["page"] for p in places] == [2]


@pytest.mark.parametrize("query", [
    {"source": "../secret.pdf", "page": 1, "width": 700}, {"source": "Note.md", "page": 1, "width": 700}, {"source": "Ferry.pdf", "page": 0, "width": 700},
    {"source": "Ferry.pdf", "page": 3, "width": 700}, {"source": "Ferry.pdf", "page": "x", "width": 700}, {"source": "Ferry.pdf"}, {}])
def test_only_pages_of_pdfs_in_the_library_folder_are_served(client, pipeline, query):
    make_pdf(pipeline.settings.docs_dir.parent / "secret.pdf", ["Secret."])
    assert client.get("/api/page", params=query).status_code == 404


def test_a_pdf_that_cannot_be_drawn_is_shown_as_text(client, pipeline):
    (pipeline.settings.docs_dir / "Ferry.pdf").write_bytes(b"not a PDF any more")
    doc = client.get("/api/document", params={"source": "Ferry.pdf"}).json()
    assert "pages" not in doc and doc["sections"]
    assert client.post("/api/proof", json={"source": "Ferry.pdf", "page": 1, "marks": [FERRY]}).json() == {"places": []}
    assert client.post("/api/proof", json={"source": "Ferry.pdf", "page": "1", "marks": [FERRY]}).status_code == 400
