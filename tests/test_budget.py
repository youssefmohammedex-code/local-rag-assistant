"""Prompts that would not fit the model's context window, and answers that reach the length limit."""

import dataclasses
import re

import pytest

from rag import budget
from rag.errors import QuestionTooLongError
from rag.followup import rewrite_prompt
from rag.pipeline import CUT_NOTE
from rag.prompts import SYSTEM_PROMPT, Conversation, question_block
from rag.store import Hit

PROSE = "The library opens at nine and closes at ten in the evening on every working day. "
NUMBERS = "| 2024-01-15 | 1,204.50 | 98.2 | 3310.77 |\n"


def hits(text, n=10):
    """Passages with a number of their own in every line, so none counts as a repeat of another."""
    return [Hit(f"Row {i}: " + text.replace("204", str(200 + i)), f"d{i}.txt", 1, 0.9 - i / 100, id=f"d{i}")
            for i in range(1, n + 1)]


def shown(request):
    return [int(i) for i in re.findall(r'<passage id="(\d+)"', request["messages"][1]["content"])]


def size(request):
    return budget.estimate_tokens(request["messages"][0]["content"] + request["messages"][1]["content"])


@pytest.mark.parametrize("text,exact", [  # counted with qwen2.5's tokenizer
    (PROSE * 10, 171), (NUMBERS * 25, 950),
    ('const { a: b } = await fetch(`${x}/y`, { method: "POST" });\n' * 15, 315),
])
def test_the_estimate_is_close_and_rather_high(text, exact):
    assert 0.9 * exact <= budget.estimate_tokens(text) <= 1.3 * exact


def test_ordinary_passages_all_fit(pipeline):
    request = pipeline._request("When does it open?", hits(PROSE * 12, 18), "detailed")
    assert shown(request) == list(range(1, 19))
    assert request["options"]["num_predict"] == pipeline.settings.max_answer_tokens
    assert (pipeline.last_stats.left_out, pipeline.last_stats.shortened) == (0, 0)


def test_tables_of_numbers_lose_the_last_passages_not_the_first(pipeline):
    request = pipeline._request("How much on 15 January?", hits(NUMBERS * 23), "detailed")
    ids = shown(request)
    assert ids == list(range(1, len(ids) + 1)) and 4 <= len(ids) < 10
    assert pipeline.last_stats.left_out == 10 - len(ids)
    assert request["messages"][0]["content"] == SYSTEM_PROMPT
    assert size(request) <= budget.prompt_room(pipeline.settings.num_ctx)
    assert request["options"]["num_predict"] >= budget.MIN_ANSWER


def test_a_list_answer_keeps_every_passage_and_shortens_them(pipeline):
    request = pipeline._request("List all rows.", hits(NUMBERS * 23), "detailed", instructions="List each row.")
    assert shown(request) == list(range(1, 11))
    assert (pipeline.last_stats.left_out, pipeline.last_stats.shortened) == (0, 10)
    assert size(request) <= budget.prompt_room(pipeline.settings.num_ctx)


def test_real_ids_are_kept_when_passages_are_left_out(pipeline):
    request = pipeline._request("How much?", hits(NUMBERS * 23), "detailed", ids=list(range(11, 21)))
    assert shown(request)[:3] == [11, 12, 13]


def test_a_question_as_long_as_a_document_is_refused_with_advice(pipeline):
    with pytest.raises(QuestionTooLongError, match="Shorten it to about 1,400 words"):
        pipeline.retrieve(PROSE * 200)
    pipeline._stream_call = lambda request: pytest.fail("too long to rewrite")
    assert pipeline.standalone_question(PROSE * 200, ["What is it?"]) == PROSE * 200


def test_a_long_earlier_question_is_shortened_in_later_prompts():
    long = PROSE * 100
    assert len(question_block("Why?", Conversation((long,), "Why?"))) < 1000
    assert len(rewrite_prompt("Why?", [long])) < len(rewrite_prompt("Why?", ["x"])) + 700


class LimitedLLM:
    def __init__(self, text, reason):
        self.text, self.reason = text, reason

    def chat(self, **request):
        yield {"message": {"content": self.text}, "done": False}
        yield {"message": {"content": ""}, "done": True, "done_reason": self.reason, "eval_count": 9, "eval_duration": 1}


@pytest.mark.parametrize("text,reason,end", [
    ("It opens at nine [1].", "stop", "It opens at nine [1]."),
    ("It opens at", "length", "It opens at" + CUT_NOTE),
    ("Run:\n```\nnpm in", "length", "Run:\n```\nnpm in\n```" + CUT_NOTE),  # the note is not part of the code
])
def test_an_answer_cut_at_the_limit_says_so(pipeline, text, reason, end):
    pipeline._llm = LimitedLLM(text, reason)
    assert "".join(pipeline.stream("When does it open?", hits(PROSE, 2))) == end
    assert pipeline.last_stats.tokens == 9


def test_a_small_context_window_still_gets_a_prompt(pipeline):
    pipeline.settings = dataclasses.replace(pipeline.settings, num_ctx=1024)
    request = pipeline._request("When?", hits(PROSE * 12), "concise")
    assert shown(request)[0] == 1 and size(request) <= 768
