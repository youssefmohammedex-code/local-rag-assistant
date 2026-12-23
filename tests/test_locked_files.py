"""Files another program holds open: each keeps what was indexed of it, and never stops the others."""

import pytest

from rag import loaders
from rag import pipeline as pipeline_module
from rag.errors import NoDocumentsError
from rag.loaders import load_file, save_document


@pytest.fixture
def lock(monkeypatch):
    """lock("b.txt"): opening that file fails, as when another program holds it."""
    held: set[str] = set()
    real_hash, real_load = pipeline_module.file_hash, pipeline_module.load_file

    def check(path):
        if path.name in held:
            raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(pipeline_module, "file_hash", lambda path: check(path) or real_hash(path))
    monkeypatch.setattr(pipeline_module, "load_file", lambda path, source: check(path) or real_load(path, source))

    def set_held(*names):
        held.clear()
        held.update(names)
    return set_held


def write(pipeline, name, text):
    (pipeline.settings.docs_dir / name).write_text(text, encoding="utf-8")


def test_a_locked_file_does_not_stop_the_others(pipeline, lock):
    write(pipeline, "a.txt", "Alpha text.")
    write(pipeline, "b.txt", "Bravo text.")
    pipeline.update()
    write(pipeline, "b.txt", "Bravo, edited.")
    write(pipeline, "c.txt", "Charlie text.")
    lock("b.txt")
    report = pipeline.update()
    assert (report.added, report.changed, report.removed, report.locked) == (["c.txt"], [], [], ["b.txt"])
    assert pipeline.store.sources() == ["a.txt", "b.txt", "c.txt"]  # b.txt as it was indexed before
    lock()
    assert pipeline.update().changed == ["b.txt"]


def test_a_file_locked_after_its_fingerprint_was_taken_keeps_its_passages(pipeline, monkeypatch):
    write(pipeline, "a.txt", "Alpha text.")
    write(pipeline, "b.txt", "Bravo text.")
    pipeline.update()
    write(pipeline, "b.txt", "Bravo, edited.")

    def locked_now(path, source):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(pipeline_module, "load_file", locked_now)
    assert pipeline.update().locked == ["b.txt"]
    assert pipeline.store.sources() == ["a.txt", "b.txt"]


def test_a_rebuild_reports_a_locked_file(pipeline, lock):
    write(pipeline, "a.txt", "Alpha text.")
    write(pipeline, "b.txt", "Bravo text.")
    lock("b.txt")
    report = pipeline.ingest()
    assert (report.files, report.locked) == (1, ["b.txt"])


def test_only_locked_files_keep_the_index_and_are_named(pipeline, lock):
    write(pipeline, "a.txt", "Alpha text.")
    pipeline.ingest()
    lock("a.txt")
    with pytest.raises(NoDocumentsError, match="could be opened: a.txt"):
        pipeline.ingest()
    assert pipeline.store.count() == 1


@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.md", "a.html"])
def test_a_locked_document_is_not_called_unreadable(tmp_path, monkeypatch, name):
    def locked(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    for reader in ("read_pdf", "docx_to_markdown", "read_text_file"):
        monkeypatch.setattr(loaders, reader, locked)
    with pytest.raises(PermissionError):
        load_file(tmp_path / name, name)


def test_save_document_drops_folders_and_says_when_it_replaced(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    assert save_document(docs, "../../a.txt", b"one") is False
    assert save_document(docs, "a.txt", b"two") is True
    assert [p.name for p in tmp_path.rglob("*.txt")] == ["a.txt"]
    assert (docs / "a.txt").read_bytes() == b"two"


def test_a_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"old")

    def locked(source, target):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(loaders.os, "replace", locked)
    with pytest.raises(PermissionError):
        save_document(tmp_path, "a.txt", b"new")
    assert [(p.name, p.read_bytes()) for p in tmp_path.iterdir()] == [("a.txt", b"old")]
