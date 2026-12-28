"""Follow-up questions are rewritten into standalone ones before searching (rag/followup.py)."""

import dataclasses

from test_answer_cache import counted  # noqa: F401  (fixture)

from rag.config import Settings
from rag.followup import (
    answer_items,
    clean_rewrite,
    keeps_question_words,
    outline,
    referred_item,
    rewrite_prompt,
    shorten_answer,
)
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
    assert "Last answer (shortened):\nUse load_dotenv(). Or dotenv_values() returns a dict." in prompt
    assert "[1]" not in prompt and "x = 1" not in prompt and prompt.count("more") < 200
    assert "(shortened)" not in rewrite_prompt("q?", ["earlier?"], None)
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


def test_a_list_answer_is_shown_as_numbered_item_names_however_long_it_is():
    answer = "These are the options:\n\n" + "\n".join(
        f"- **OPT_{i}**: {'what it does ' * 20}[{i}].\n  - a detail" for i in range(1, 13)) + "\n\nUse them together."
    lines = outline(answer).splitlines()
    assert len(lines) == 12 and lines[5].startswith("6. OPT_6: what it does") and lines[-1].startswith("12. OPT_12")
    assert "[6]" not in outline(answer) and len(outline(answer)) < 800


def test_items_come_from_headings_or_else_the_outermost_list():
    assert [n for n, _ in answer_items("### Log\ntext\n- x\n- y\n### `Tree`\n```\n# not a heading\n```")] == ["Log", "Tree"]
    assert answer_items("1. `delim`: the delimiter [1]\n2. Stack Overflow for usage questions [2]") == [
        ("delim", "the delimiter"), ("Stack Overflow for usage questions", "")]
    assert answer_items("Yes, it does [1].\n\n- one note") == []  # a single bullet is not a list
    assert outline("Yes, it **does** [1].") == "Yes, it does."


def test_a_very_long_list_keeps_its_first_and_last_items_with_their_numbers():
    lines = outline("\n".join(f"- version {i}" for i in range(1, 101))).splitlines()
    assert lines[0] == "1. version 1" and lines[-1] == "100. version 100"
    assert lines.count("…") == 1 and len(lines) == 41


def test_rewrite_prompt_puts_each_answer_under_its_question():
    prompt = rewrite_prompt("And the first one?", ["a?", "b?", "c?", "d?"], "D answer [1].", ["A", None, "C " * 400])
    assert "- b?\n- c?\nAnswer (shortened):\nC C" in prompt and "- a?" not in prompt  # only the last 3 questions
    assert "- d?\nLast answer (shortened):\nD answer.\n" in prompt
    assert prompt.count("C ") < 130  # an earlier answer gets less room than the last one
    assert "- c?\n- d?\nLast answer" in rewrite_prompt("And the last one?", ["c?", "d?"], "D")  # optional


def test_only_a_question_that_points_back_gets_the_earlier_answers():
    """Other follow-ups keep the prompt they were measured with."""
    prompt = rewrite_prompt("Does it support numpy?", ["a?", "b?"], "- x: one\n- y: two", ["A answer"])
    assert "- a?\n- b?\n\nAnswer to the last of them (shortened):\n- x: one - y: two\n" in prompt
    assert "A answer" not in prompt and "point back" not in prompt


def test_the_item_an_ordinal_means_is_worked_out_in_code():
    answer = "\n".join(f"- **opt{i}**: text" for i in range(1, 6))
    for said, name in (("the second one", "opt2"), ("the last one", "opt5"), ("the second to last option", "opt4"),
                       ("the third-to-last one", "opt3"), ("the 4th", "opt4"), ("the former", "opt1")):
        assert referred_item(f"What does {said} do?", answer)[1] == name, said
    assert referred_item("What does the ninth one do?", answer) is None  # no such item
    assert referred_item("What does it do?", answer) is None
    assert referred_item("What does the last one do?", "It has a, b and c.") == ("last", "c")  # see test_series.py
    assert 'In this answer, "the second to last one" is: opt4' in rewrite_prompt(
        "What is the second to last one for?", ["Which options are there?"], answer)


def test_words_that_only_point_at_an_earlier_answer_may_be_replaced():
    rewrite = "What does tzdata provide for pandas?"
    for asked in ("What does the third dependency you named provide?", "What does the 3rd one provide?",
                  "Of the dependencies you listed earlier, what does the third one provide?",
                  "In your first answer, what does the last package provide?"):
        assert keeps_question_words(asked, rewrite), asked
    # everything else the user typed still has to stay
    assert not keeps_question_words("What does the third one you mentioned cost?", rewrite)
    assert not keeps_question_words("With override=True, what is the first place dotenv looks?",
                                    "What is the first place dotenv looks?")
