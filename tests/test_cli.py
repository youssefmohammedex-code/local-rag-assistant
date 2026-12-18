"""The command line (`python -m rag ingest` / `ask`), run end to end with fake embeddings and a fake model."""

import dataclasses

import pytest
from conftest import fake_embed

import rag.cli as cli
from rag.pipeline import RAGPipeline

GUIDE = """# Guide

## Install

Install Guide with pip install guide. Guide needs Python 3.9 or newer.

## Usage

Run guide --help to list the commands.
"""
PAGE = "<html><head><title>FAQ</title></head><body><main><h1>FAQ</h1><p>Guide is free to use.</p></main></body></html>"
CLAIM = "Guide needs Python 3.9 or newer"
ANSWER = CLAIM + " [1]."  # the CLI may correct the passage number, so tests look for CLAIM


class FakeLLM:
    """Answers every answer request with ANSWER; a follow-up rewrite (no system prompt) gets `rewrite`."""

    def __init__(self):
        self.requests = []
        self.rewrite = ""

    def chat(self, model, messages, options, stream=False, keep_alive=None):
        self.requests.append(messages)
        text = ANSWER if messages[0]["role"] == "system" else self.rewrite
        yield {"message": {"content": text}, "done": True}


class OllamaDownPipeline:
    def __init__(self, settings):
        raise ConnectionError("Failed to connect to Ollama.")


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """Runs the CLI against a temporary docs folder and index. Returns (docs folder, fake model, settings used)."""
    docs = tmp_path / "docs"
    docs.mkdir()
    llm, used = FakeLLM(), []

    def make_pipeline(settings):
        used.append(settings)
        pipeline = RAGPipeline(dataclasses.replace(settings, docs_dir=docs, db_dir=tmp_path / "db", rerank="",
                                                   entailment=False, answer_cache=True))
        pipeline.store.embed = fake_embed
        pipeline._llm = llm
        return pipeline

    monkeypatch.setattr(cli, "RAGPipeline", make_pipeline)
    return docs, llm, used


def run(capsys, *argv):
    cli.main(list(argv))
    return capsys.readouterr().out


def test_cli_shows_friendly_error_instead_of_traceback(monkeypatch):
    monkeypatch.setattr(cli, "RAGPipeline", OllamaDownPipeline)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ingest"])
    assert str(exit_info.value).startswith("Error: Can't reach Ollama.")


def test_cli_rejects_unknown_mode(capsys):
    with pytest.raises(SystemExit):
        cli.main(["ask", "--mode", "verbose", "hi"])
    assert "invalid choice" in capsys.readouterr().err


def test_ingest_reports_what_changed_since_the_last_run(cli_env, capsys):
    docs, _, _ = cli_env
    (docs / "guide.md").write_text(GUIDE, encoding="utf-8")
    (docs / "faq.html").write_text(PAGE, encoding="utf-8")
    first = run(capsys, "ingest")
    assert "from 2 file(s)" in first and "2 added" in first

    assert "already up to date" in run(capsys, "ingest")

    (docs / "guide.md").write_text(GUIDE + "\n## Upgrade\n\nRun pip install -U guide.\n", encoding="utf-8")
    (docs / "faq.html").unlink()
    changed = run(capsys, "ingest")
    assert "1 updated, 1 removed" in changed and "1 file(s)" in changed

    assert "full rebuild" in run(capsys, "ingest", "--full")


def test_ingest_lists_skipped_and_unsupported_files(cli_env, capsys):
    docs, _, _ = cli_env
    (docs / "guide.md").write_text(GUIDE, encoding="utf-8")
    (docs / "empty.txt").write_text("", encoding="utf-8")
    (docs / "slides.pptx").write_bytes(b"not indexed")
    out = run(capsys, "ingest")
    assert "Skipped empty.txt: no extractable text" in out
    assert "Ignored 1 unsupported file(s)" in out and "slides.pptx" in out


def test_ingest_with_no_documents_explains_instead_of_wiping_the_index(cli_env):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ingest"])
    assert str(exit_info.value).startswith("Error:")


def test_ask_before_ingest_says_to_ingest_first(cli_env):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ask", "What does Guide need?"])
    assert "Run `python -m rag ingest` first" in str(exit_info.value)


def test_ask_prints_the_answer_citation_check_and_sources_then_saves_it(cli_env, capsys):
    docs, llm, _ = cli_env
    (docs / "guide.md").write_text(GUIDE, encoding="utf-8")
    run(capsys, "ingest")

    out = run(capsys, "ask", "Which Python version does Guide need?")
    assert out.startswith(CLAIM)
    assert "Citation check:" in out
    assert "Sources:" in out and "[1] guide" in out and "via " in out
    calls = len(llm.requests)

    again = run(capsys, "ask", "Which Python version does Guide need?")
    assert "Saved answer from" in again and again.startswith(CLAIM)
    assert len(llm.requests) == calls  # no model call for a saved answer

    fresh = run(capsys, "ask", "--no-cache", "Which Python version does Guide need?")
    assert "Saved answer" not in fresh and len(llm.requests) > calls


def test_ask_after_an_earlier_question_searches_the_rewritten_follow_up(cli_env, capsys):
    docs, llm, _ = cli_env
    (docs / "guide.md").write_text(GUIDE, encoding="utf-8")
    run(capsys, "ingest")
    llm.rewrite = "Which Python version does Guide need?"

    out = run(capsys, "ask", "--after", "How do I install Guide?", "Which Python version does it need?")
    assert "(Searching for: Which Python version does Guide need?)" in out
    answer_prompt = llm.requests[-1][1]["content"]
    assert "How do I install Guide?" in answer_prompt  # the answer model sees the conversation
    assert "Which Python version does it need?" in answer_prompt  # and the question as typed


def test_ask_options_reach_the_settings(cli_env, capsys):
    docs, _, used = cli_env
    (docs / "guide.md").write_text(GUIDE, encoding="utf-8")
    run(capsys, "--chunk-size", "600", "--chunk-overlap", "50", "ingest")
    # chunk settings name the index, so ask must repeat them to find it
    run(capsys, "--chunk-size", "600", "--chunk-overlap", "50", "ask", "-k", "3", "--model", "qwen2.5:3b", "--mode", "concise", "--retrieval", "vector",
        "--list-answers", "single", "Which Python version does Guide need?")
    ingest, ask = used
    assert (ingest.chunk_size, ingest.chunk_overlap) == (ask.chunk_size, ask.chunk_overlap) == (600, 50)
    assert (ask.top_k, ask.llm_model, ask.answer_mode, ask.retrieval, ask.list_answers) == (
        3, "qwen2.5:3b", "concise", "vector", "single")


def test_ctrl_c_exits_quietly_with_code_130(monkeypatch):
    def interrupted(settings):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "RAGPipeline", interrupted)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ingest"])
    assert exit_info.value.code == 130
