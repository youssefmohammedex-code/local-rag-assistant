"""Follow-up questions are rewritten into standalone ones before searching (rag/followup.py)."""

import dataclasses

from test_answer_cache import counted  # noqa: F401  (fixture)

from rag.config import Settings
from rag.followup import clean_rewrite, keeps_question_words, rewrite_prompt


def test_prompt_shows_the_last_earlier_questions_and_the_latest_one():
    prompt = rewrite_prompt("Which Python version does it require?", ["a?", "b?", "c?", "What is httpcore?", " "])
    assert "- What is httpcore?" in prompt and "- a?" not in prompt and "- b?" in prompt
    assert "Latest question: Which Python version does it require?" in prompt


def test_clean_rewrite_takes_the_question_from_the_reply():
    q = "Which Python version does it require?"
    assert clean_rewrite('Rewritten question: "Which Python version does httpcore require?"\nIt refers to httpcore.',
                         q) == "Which Python version does httpcore require?"
    assert clean_rewrite("- Which Python version does httpcore require?", q) == \
        "Which Python version does httpcore require?"
    assert clean_rewrite("", q) == q
    assert clean_rewrite(" ".join(["word"] * 60) + " python version require?", q) == q  # rambling


def test_a_rewrite_may_add_words_but_never_drop_or_swap_the_users_words():
    assert keeps_question_words("How do I set up the hooks there?", "How do I set up the fsspec hooks?")
    assert keeps_question_words("What changed in version 0.10.0?", "What changes were in python-dotenv version 0.10.0?")
    assert not keeps_question_words("What changed in version 0.10.0?", "What changed in python-dotenv 0.10.0?")
    # topic switch: the model put the old library in place of the new one
    q = "Which command prints the python-dotenv variables in JSON format?"
    assert not keeps_question_words(q, "Which command prints the orjson variables in JSON format?")
    assert clean_rewrite("Which command prints the orjson variables in JSON format?", q) == q


def test_pipeline_rewrites_only_with_history_and_when_turned_on(pipeline):
    requests = []

    def call(request):
        requests.append(request)
        yield "Which Python version does httpcore require?"

    pipeline._stream_call = call
    q = "Which Python version does it require?"
    assert pipeline.standalone_question(q, []) == q and not requests
    assert pipeline.standalone_question(q, ["What is httpcore?"]) == "Which Python version does httpcore require?"
    assert requests[0]["options"]["temperature"] == 0
    assert requests[0]["options"]["num_ctx"] == pipeline.settings.num_ctx  # same context: no model reload
    pipeline.settings = dataclasses.replace(pipeline.settings, followups=False)
    assert pipeline.standalone_question(q, ["What is httpcore?"]) == q and len(requests) == 1


def test_followups_setting_from_environment(monkeypatch):
    monkeypatch.setenv("RAG_FOLLOWUPS", "0")
    assert Settings().followups is False
    monkeypatch.delenv("RAG_FOLLOWUPS")
    assert Settings().followups is True


def test_cli_searches_and_caches_with_the_rewritten_question(counted, monkeypatch, capsys):  # noqa: F811
    from rag import cli
    pipeline, _ = counted
    pipeline.update()
    asked = []

    def stream(question, hits, mode=None):
        asked.append(question)
        yield "Alpha one text about storage [1]."

    monkeypatch.setattr(pipeline, "stream", stream)
    monkeypatch.setattr(pipeline, "_stream_call", lambda request: iter(["What does Alpha one cover?"]))
    monkeypatch.setattr(cli, "RAGPipeline", lambda settings: pipeline)
    cli.main(["ask", "--after", "Tell me about Alpha one.", "What does it cover?"])
    assert asked == ["What does Alpha one cover?"]
    assert "(Searching for: What does Alpha one cover?)" in capsys.readouterr().out
    cli.main(["ask", "What does Alpha one cover?"])  # the same standalone question: saved answer
    assert len(asked) == 1 and "Saved answer from" in capsys.readouterr().out
