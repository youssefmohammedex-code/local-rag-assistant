"""Scanned pages inside a PDF that has text: indexed without them, and reported (rag.pdf.scanned_pages)."""

from conftest import make_pdf, make_styled_pdf

from rag.pdf import scanned_note, scanned_pages


def _text(text):
    return [("regular", 11, text)]


def test_only_pages_with_an_image_and_no_text_count_as_scanned(tmp_path):
    path = tmp_path / "mixed.pdf"
    # page 2: an image only (a scan); page 3: blank; page 4: text and an image (a figure)
    make_styled_pdf(path, [_text("Intro text about storage."), [], [], _text("A figure caption.")],
                    image_pages=frozenset({2, 4}))
    assert scanned_pages(path, {1, 4}) == [2]


def test_ingest_reports_scanned_pages_and_indexes_the_rest(pipeline):
    make_styled_pdf(pipeline.settings.docs_dir / "report.pdf",
                    [_text("Alpha one covers storage."), [], _text("Alpha two covers search.")],
                    image_pages=frozenset({2}))
    make_pdf(pipeline.settings.docs_dir / "scan.pdf", [])  # no text at all: skipped, as before
    report = pipeline.ingest()
    assert report.scanned_pages == {"report.pdf": [2]}
    assert report.skipped == ["scan.pdf"]
    assert report.files == 1
    assert pipeline.update().scanned_pages == {}  # unchanged files aren't re-read


def test_scanned_note_wording():
    assert scanned_note([2]).startswith("page 2 has no text, only an image (probably scanned)")
    assert scanned_note([2, 5]).startswith("pages 2, 5 have no text")
    assert "… (12 pages)" in scanned_note(list(range(1, 13)))


def test_cli_prints_the_scanned_pages(pipeline, monkeypatch, capsys):
    from rag import cli
    make_styled_pdf(pipeline.settings.docs_dir / "report.pdf", [_text("Alpha one covers storage."), []],
                    image_pages=frozenset({2}))
    monkeypatch.setattr(cli, "RAGPipeline", lambda settings: pipeline)
    cli.main(["ingest"])
    assert "report.pdf: page 2 has no text, only an image (probably scanned)" in capsys.readouterr().out
