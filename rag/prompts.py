"""What the answer model is shown: the system prompt, the answer modes and the prompt for one answer,
including a follow-up's conversation (see rag.followup)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.followup import HISTORY_TURNS
from rag.loaders import pretty_source
from rag.store import Hit

SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions about the user's documents. "
    "Use ONLY the numbered passages you are given; never invent facts. "
    "If the passages do not contain the answer, reply exactly: "
    "\"I don't know based on the provided documents.\" "
    "If they only partly answer it, answer that part and say what is missing."
)


@dataclass(frozen=True)
class Mode:
    k: int
    instructions: str


MODES: dict[str, Mode] = {
    "detailed": Mode(
        k=10,
        instructions=(
            "Write a thorough, complete answer using every relevant passage above. "
            "If the question asks about several things (for example 'all', 'every', 'list', "
            "'compare', 'explain'), cover each one; do not stop after the first few. "
            "Format with Markdown: short headings or bullet points for multi-part answers, "
            "and keep important specifics such as names, numbers, rules and steps."
        ),
    ),
    "concise": Mode(k=4, instructions="Answer in 1-3 sentences."),
}


CITATION_RULE = ('After each fact, put the passage id in brackets, for example: "... a GPA of 3.0 [2]." '
                 "Steps and code examples are facts too: end the sentence that introduces each one with the "
                 "id of the passage it comes from. Cite inside the sentences, not in a list at the end.")


@dataclass(frozen=True)
class Conversation:
    """A follow-up's context for the answer prompt: the earlier questions and the question as typed.
    The pipeline is given the standalone question (what was searched); the answer model sees all three,
    so a rewrite that picked the wrong subject can't steer the answer on its own."""
    earlier: tuple[str, ...]
    asked: str


FOLLOWUP_HINT = True  # show the searched question to the answer model too


def question_block(question: str, conversation: Conversation | None) -> str:
    if not conversation or not conversation.earlier:
        return f"Question: {question}"
    earlier = "\n".join(f"- {q}" for q in conversation.earlier[-HISTORY_TURNS:])
    block = (f"Earlier questions in this conversation, for context:\n{earlier}\n\n"
             f"Question (answer this one): {conversation.asked}")
    if FOLLOWUP_HINT and conversation.asked.strip() != question.strip():
        block += f'\n(Read with the earlier questions, it was searched as: "{question}")'
    return block


def build_prompt(question: str, hits: list[Hit], mode: str = "detailed", ids: list[int] | None = None,
                 instructions: str | None = None, conversation: Conversation | None = None) -> str:
    # XML-style tags keep small models from copying passage headers into the answer.
    blocks = []
    for i, h in zip(ids or range(1, len(hits) + 1), hits, strict=True):
        attrs = f'id="{i}" source="{pretty_source(h.source)}"'
        if h.section:
            attrs += f' section="{h.section}"'
        if not h.section or h.source.lower().endswith(".pdf"):  # PDFs: page numbers matter for citations
            attrs += f' page="{h.page}"'
        blocks.append(f"<passage {attrs}>\n{h.text}\n</passage>")
    context = "\n\n".join(blocks) if blocks else "(no context found)"
    return (f"{context}\n\n{question_block(question, conversation)}\n\n"
            f"{instructions or MODES[mode].instructions} {CITATION_RULE}")
