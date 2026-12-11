"""Follow-up questions are rewritten into standalone ones before searching (rag/followup.py)."""

import dataclasses

from test_answer_cache import counted  # noqa: F401  (fixture)

from rag.config import Settings
from rag.followup import clean_rewrite, keeps_question_words, rewrite_prompt, shorten_answer
from rag.store import Hit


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
    # words pointing at an item of the last answer are replaced, like pronouns
    assert keeps_question_words("What does the last one do exactly?", "What does OPT_UTC_Z do exactly?")
    assert keeps_question_words("What does the second one provide?", "What does python-dateutil provide?")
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
    assert requests[0]["model"] == pipeline.settings.llm_model  # by default the answer model rewrites
    pipeline.settings = dataclasses.replace(pipeline.settings, rewrite_model="small:3b")
    pipeline.standalone_question(q, ["What is httpcore?"])
    assert requests[1]["model"] == "small:3b"
    pipeline.settings = dataclasses.replace(pipeline.settings, followups=False)
    assert pipeline.standalone_question(q, ["What is httpcore?"]) == q and len(requests) == 2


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

    def stream(question, hits, mode=None, conversation=None):
        asked.append(question)
        yield "Alpha one text about storage [1]."

    monkeypatch.setattr(pipeline, "stream", stream)
    monkeypatch.setattr(pipeline, "_stream_call", lambda request: iter(["What does Alpha one cover?"]))
    monkeypatch.setattr(cli, "RAGPipeline", lambda settings: pipeline)
    cli.main(["ask", "--after", "Tell me about Alpha one.", "What does it cover?"])
    assert asked == ["What does Alpha one cover?"]
    assert "(Searching for: What does Alpha one cover?)" in capsys.readouterr().out
    cli.main(["ask", "--after", "Tell me about Alpha one.", "What does it cover?"])  # same follow-up: saved
    assert len(asked) == 1 and "Saved answer from" in capsys.readouterr().out
    cli.main(["ask", "What does Alpha one cover?"])  # asked on its own: answered without the conversation
    assert len(asked) == 2


def test_rewrite_prompt_includes_the_start_of_the_last_answer_without_citations_or_code():
    answer = "Use **load_dotenv()** [1]. Or dotenv_values() returns a dict [2, 3].\n```python\nx = 1\n```\n" + "more " * 300
    prompt = rewrite_prompt("What does the second function return?", ["How do I read a .env file?"], answer)
    assert "Answer to the last of them (shortened):\nUse load_dotenv(). Or dotenv_values() returns a dict." in prompt
    assert "[1]" not in prompt and "x = 1" not in prompt and prompt.count("more") < 200
    assert "Answer to the last" not in rewrite_prompt("q?", ["earlier?"], None)
    assert shorten_answer("a " * 400).endswith(" …") and len(shorten_answer("a " * 400)) <= 602


def test_answer_prompt_shows_the_conversation_only_for_a_rewritten_follow_up():
    from rag.prompts import Conversation, build_prompt
    hits = [Hit(text="Rich requires Python 3.8 or later.", source="rich.pdf", page=1, score=1.0)]
    plain = build_prompt("Which Python version does Rich require?", hits, "concise")
    assert "Question: Which Python version does Rich require?" in plain and "Earlier questions" not in plain
    conv = Conversation(("Does Rich work in Jupyter notebooks?",), "What is the minimum Python version?")
    prompt = build_prompt("What is the minimum Python version for Rich?", hits, "concise", conversation=conv)
    assert "- Does Rich work in Jupyter notebooks?" in prompt
    assert "Question (answer this one): What is the minimum Python version?" in prompt
    assert 'searched as: "What is the minimum Python version for Rich?"' in prompt


def test_a_follow_ups_cache_key_depends_on_its_conversation(pipeline):
    from rag.prompts import Conversation
    q = "What does Alpha one cover?"
    assert pipeline.answer_key(q) == pipeline.answer_key(q, conversation=None)
    a = pipeline.answer_key(q, conversation=Conversation(("Tell me about Alpha one.",), "What does it cover?"))
    b = pipeline.answer_key(q, conversation=Conversation(("Tell me about Alpha.",), "What does it cover?"))
    assert len({pipeline.answer_key(q), a, b}) == 3
