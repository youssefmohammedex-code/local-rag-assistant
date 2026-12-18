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


REPEAT_MIN_CHARS = 80  # a shorter repeat costs about as many tokens as the note that replaces it


def compact_texts(hits: list[Hit], ids: list[int]) -> list[str]:
    """The passages' text as the answer model is shown it, about 18% fewer tokens to read (the model reads
    a prompt about as slowly as it writes on a laptop CPU; see docs/EVALUATION.md, "Faster answers"):
    - the first line is dropped when it is the section path, which the passage's section attribute gives;
    - a run of lines already shown in an earlier passage becomes a note naming that passage. Chunks of a
      section overlap, and a short section borrows the text that follows it, so neighbouring passages
      often repeat each other.
    The stored passages are unchanged: search, the citation checks and the source cards use the full text."""
    seen: dict[str, int] = {}  # line -> id of the first passage showing it
    out = []
    for h, pid in zip(hits, ids, strict=True):
        lines = h.text.split("\n")
        if h.section and lines and lines[0].strip() == h.section.strip():
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines = lines[1:]
        kept, i = [], 0
        while i < len(lines):
            line = lines[i].strip()
            if line in seen:
                end = last = i  # the run: repeated lines and the blank lines between them
                while end < len(lines) and (not lines[end].strip() or lines[end].strip() in seen):
                    last = end if lines[end].strip() else last
                    end += 1
                run = [x for x in lines[i:last + 1] if x.strip()]
                if sum(len(x) for x in run) >= REPEAT_MIN_CHARS:
                    word = "line" if len(run) == 1 else "lines"
                    kept.append(f"(… {len(run)} {word} repeated from passage {seen[line]} …)")
                    i = last + 1
                    continue
            kept.append(lines[i])
            i += 1
        for line in lines:
            if line.strip():
                seen.setdefault(line.strip(), pid)
        out.append("\n".join(kept))
    return out


def build_prompt(question: str, hits: list[Hit], mode: str = "detailed", ids: list[int] | None = None,
                 instructions: str | None = None, conversation: Conversation | None = None,
                 compact: bool = False) -> str:
    """`compact`: show the passages through compact_texts."""
    # XML-style tags keep small models from copying passage headers into the answer.
    ids = ids or list(range(1, len(hits) + 1))
    texts = compact_texts(hits, ids) if compact else [h.text for h in hits]
    blocks = []
    for i, h, text in zip(ids, hits, texts, strict=True):
        attrs = f'id="{i}" source="{pretty_source(h.source)}"'
        if h.section:
            attrs += f' section="{h.section}"'
        if not h.section or h.source.lower().endswith(".pdf"):  # PDFs: page numbers matter for citations
            attrs += f' page="{h.page}"'
        blocks.append(f"<passage {attrs}>\n{text}\n</passage>")
    context = "\n\n".join(blocks) if blocks else "(no context found)"
    return (f"{context}\n\n{question_block(question, conversation)}\n\n"
            f"{instructions or MODES[mode].instructions} {CITATION_RULE}")
