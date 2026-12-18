"""Faster answers: shorter prompts (rag.prompts.compact_texts) and loading the models ahead of the first
question (RAGPipeline.warm_up)."""

import dataclasses

from rag.config import Settings
from rag.prompts import build_prompt, compact_texts
from rag.store import Hit

SECTION = "Guide > Install"
BODY = ("Install the package with pip install guide, which also installs its command line tool.\n"
        "Python 3.9 or newer is required, and Windows, macOS and Linux are all supported.")


def hit(text, section=SECTION, source="guide.md"):
    return Hit(text, source, 1, 0.5, section=section)


def test_drops_the_section_line_the_section_attribute_already_gives():
    [text] = compact_texts([hit(f"{SECTION}\n\n{BODY}")], [1])
    assert text == BODY
    other = hit(f"Another heading\n\n{BODY}")  # a first line that is not the section path is kept
    assert compact_texts([other], [1]) == [other.text]


def test_repeated_lines_become_a_note_naming_the_passage_that_shows_them():
    first = hit(f"{SECTION}\n\n{BODY}")
    second = hit(f"Upgrade\n{BODY}\nRun guide --version to check.", section="Guide > Upgrade")
    texts = compact_texts([first, second], [3, 7])  # real ids, as list answers show them
    assert texts[1] == "Upgrade\n(… 2 lines repeated from passage 3 …)\nRun guide --version to check."
    assert texts[0] == BODY  # the first showing is always kept


def test_short_repeats_are_kept():
    """A short line costs about as many tokens as the note that would replace it."""
    first, second = hit("Notes\n\nSee also:\nThe end."), hit("Other\n\nSee also:\nMore here.")
    assert compact_texts([first, second], [1, 2])[1] == "Other\n\nSee also:\nMore here."


def test_build_prompt_compacts_only_when_asked():
    hits = [hit(f"{SECTION}\n\n{BODY}"), hit(f"{SECTION}\n\n{BODY}")]
    full, short = build_prompt("q", hits), build_prompt("q", hits, compact=True)
    assert full.count("Python 3.9") == 2 and short.count("Python 3.9") == 1
    assert "repeated from passage 1" in short
    assert '<passage id="2" source="guide" section="Guide > Install">' in short  # every passage is still shown


class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, **request):
        self.calls.append(request)
        yield {"message": {"content": "An answer [1]."}, "done": True, "eval_count": 3, "eval_duration": 1}

    def generate(self, **request):
        self.calls.append(request)
        return {}


def make_pipeline(tmp_path, **settings):
    from rag.pipeline import RAGPipeline
    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=tmp_path / "docs", db_dir=tmp_path / "db",
                                               rerank="off", entailment=False, answer_cache=False, **settings))
    pipeline._llm = FakeLLM()
    return pipeline


def test_ordinary_answers_get_the_compact_prompt_and_list_answers_do_not(tmp_path):
    pipeline = make_pipeline(tmp_path)
    hits = [hit(f"{SECTION}\n\n{BODY}"), hit(f"{SECTION}\n\n{BODY}")]
    plain = pipeline._request("q", hits, "concise")["messages"][1]["content"]
    listed = pipeline._request("q", hits, "detailed", instructions="Cover each item.")["messages"][1]["content"]
    assert "repeated from passage 1" in plain and "repeated from" not in listed
    off = make_pipeline(tmp_path, compact_prompt=False)._request("q", hits, "concise")["messages"][1]["content"]
    assert "repeated from" not in off


def test_calls_keep_the_model_loaded(tmp_path):
    pipeline = make_pipeline(tmp_path, keep_alive="30m")
    list(pipeline._stream_call(pipeline._request("q", [], "concise")))
    assert pipeline._llm.calls[-1]["keep_alive"] == "30m"
    cold = make_pipeline(tmp_path, cold_calls=True)  # benchmarks unload after every call
    list(cold._stream_call(cold._request("q", [], "concise")))
    assert cold._llm.calls[-1]["keep_alive"] == 0


def test_warm_up_loads_the_answer_model_with_the_answers_context_size(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, num_ctx=6144)
    monkeypatch.setattr(pipeline.store, "embed", lambda texts, kind="document": [[0.0]])
    assert pipeline.warm_up() == []
    [load] = pipeline._llm.calls
    assert load["prompt"] == "" and load["options"] == {"num_ctx": 6144}  # another num_ctx reloads the model
    assert load["keep_alive"] == "30m"


def test_warm_up_is_best_effort(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path)

    def down(*args, **kwargs):
        raise ConnectionError("Ollama is not running")
    monkeypatch.setattr(pipeline.store, "embed", down)
    monkeypatch.setattr(pipeline._llm, "generate", down)
    assert pipeline.warm_up() == ["embedding model", "answer model"]
