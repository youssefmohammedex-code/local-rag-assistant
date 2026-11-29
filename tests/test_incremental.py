"""Incremental index updates: only new, edited and removed files are processed."""

import dataclasses

import pytest
from conftest import fake_embed

from rag.errors import NoDocumentsError
from rag.pipeline import RAGPipeline

DOCS = {
    "a.md": "# Alpha\n\n## One\nAlpha one text about storage.\n\n## Two\nAlpha two text about retries.\n",
    "b.md": "# Beta\n\nBeta explains caching in detail. " * 20,
    "notes/c.txt": "Plain text file about logging and metrics.",
}


def write(pipeline, files):
    for name, text in files.items():
        path = pipeline.settings.docs_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class CountingEmbed:
    def __init__(self):
        self.texts = 0

    def __call__(self, texts, kind="document"):
        if kind == "document":
            self.texts += len(texts)
        return fake_embed(texts, kind)


def snapshot(store):
    data = store._collection.get(include=["documents", "metadatas"])
    return sorted((i, d, m["source"], m["section"], m["file_hash"])
                  for i, d, m in zip(data["ids"], data["documents"], data["metadatas"], strict=True))


@pytest.fixture
def counted(pipeline):
    pipeline.store.embed = counter = CountingEmbed()
    write(pipeline, DOCS)
    return pipeline, counter


def test_first_update_indexes_everything_and_a_second_embeds_nothing(counted):
    pipeline, counter = counted
    report = pipeline.update()
    assert report.added == ["a.md", "b.md", "notes/c.txt"] and report.embedded == pipeline.store.count() > 0
    embedded = counter.texts
    again = pipeline.update()
    assert (again.embedded, again.added, again.changed, again.removed, again.unchanged) == (0, [], [], [], 3)
    assert counter.texts == embedded


def test_only_the_edited_file_is_embedded_and_the_index_matches_a_full_rebuild(counted, tmp_path):
    pipeline, counter = counted
    pipeline.update()
    before = counter.texts
    write(pipeline, {"a.md": DOCS["a.md"] + "\n## Three\nAlpha three text about quotas.\n"})
    report = pipeline.update()
    a_chunks = sum(1 for row in snapshot(pipeline.store) if row[2] == "a.md")
    assert report.changed == ["a.md"] and report.unchanged == 2
    assert counter.texts - before == report.embedded == a_chunks

    full = RAGPipeline(dataclasses.replace(pipeline.settings, db_dir=tmp_path / "fresh"))
    full.store.embed = fake_embed
    full.ingest()
    assert snapshot(pipeline.store) == snapshot(full.store)


def test_added_and_removed_files(counted):
    pipeline, _ = counted
    pipeline.update()
    (pipeline.settings.docs_dir / "b.md").unlink()
    write(pipeline, {"d.md": "# Delta\n\nDelta covers deployment."})
    report = pipeline.update()
    assert (report.added, report.removed, report.unchanged) == (["d.md"], ["b.md"], 2)
    assert pipeline.store.sources() == ["a.md", "d.md", "notes/c.txt"]


def test_a_failed_update_leaves_the_index_unchanged(counted):
    pipeline, _ = counted
    pipeline.update()
    before = snapshot(pipeline.store)
    write(pipeline, {"a.md": "# Alpha\n\nRewritten completely."})

    def offline(texts, kind="document"):
        raise ConnectionError("Ollama is not running")

    pipeline.store.embed = offline
    with pytest.raises(ConnectionError):
        pipeline.update()
    assert snapshot(pipeline.store) == before


def test_an_empty_folder_does_not_wipe_the_index(counted):
    pipeline, _ = counted
    pipeline.update()
    for name in DOCS:
        (pipeline.settings.docs_dir / name).unlink()
    with pytest.raises(NoDocumentsError):
        pipeline.update()
    assert pipeline.store.count() > 0


def test_files_without_text_are_reported_not_indexed(counted):
    pipeline, _ = counted
    write(pipeline, {"empty.txt": "   "})
    assert pipeline.update().skipped == ["empty.txt"]
    assert pipeline.update().skipped == ["empty.txt"]  # and again, not silently forgotten


def test_an_index_built_with_another_embedding_model_is_rebuilt(counted):
    pipeline, counter = counted
    pipeline.update()
    other = RAGPipeline(dataclasses.replace(pipeline.settings, embed_model="other-embed"))
    other.store.embed = fake_embed
    other.store._collection.modify(metadata={"embed_model": "old-model"})
    report = other.update()
    assert report.embedded == other.store.count() and other.store.built_with_current_model()


def test_an_index_from_before_fingerprints_is_reindexed(counted):
    pipeline, _ = counted
    pipeline.update()
    data = pipeline.store._collection.get(include=["metadatas"])
    pipeline.store._collection.update(ids=data["ids"], metadatas=[{**m, "file_hash": ""} for m in data["metadatas"]])
    report = pipeline.update()
    assert report.changed == ["a.md", "b.md", "notes/c.txt"] and report.embedded == pipeline.store.count()
