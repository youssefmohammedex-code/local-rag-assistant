"""What the answer model is shown: the system prompt, the answer modes and the prompt for one answer,
including a follow-up's conversation (see rag.followup)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from rag.citations import segments
from rag.followup import HISTORY_TURNS, shorten_question
from rag.loaders import pretty_source
from rag.rows import notes_block, rows_block
from rag.similar import similar_block
from rag.store import Hit
from rag.tables import is_separator
from rag.versions import only_version_asked, versions_block

SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions about the user's documents. "
    "Use ONLY the numbered passages you are given; never invent facts. "
    "If the passages do not contain the answer, reply exactly: "
    "\"I don't know based on the provided documents.\" "
    "If they only partly answer it, answer that part and say what is missing."
)


# Asked whether a dog needs a ticket, where the passages don't say, the model answered "no". Longer wordings with an example or a warning
# against concluding from silence were no better, and made it miscalculate (docs/EVALUATION.md, "Fewer made-up claims").
SAYS_SO = "If the passages do not say something that was asked, write that they do not say it. "


@dataclass(frozen=True)
class Mode:
    k: int
    instructions: str


MODES: dict[str, Mode] = {
    "detailed": Mode(
        k=10,
        instructions=(
            SAYS_SO +
            "Write a thorough, complete answer using every relevant passage above. "
            "If the question asks about several things (for example 'all', 'every', 'list', "
            "'compare', 'explain'), cover each one; do not stop after the first few. "
            "Format with Markdown: short headings or bullet points for multi-part answers, "
            "and keep important specifics such as names, numbers, rules and steps. "
            # Against padding, some of it invented. Asking for a short, direct answer as well was tried and
            # dropped: it lost 1 fact in 10 (docs/EVALUATION.md, "Less padding in ordinary answers").
            "Leave out what was not asked: remarks about the passages or about your answer, reasons or advice the "
            "passages do not give, and a closing summary."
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


TABLE_ROWS = True  # show the table rows a question asks about again next to it (rag.rows)
FOLLOWUP_HINT = True  # show the searched question to the answer model too


def question_block(question: str, conversation: Conversation | None) -> str:
    if not conversation or not conversation.earlier:
        return f"Question: {question}"
    earlier = "\n".join(f"- {shorten_question(q)}" for q in conversation.earlier[-HISTORY_TURNS:])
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
        # A table's column names are needed next to its rows, also when an earlier passage of the table showed them.
        heads = {n for i, x in enumerate(lines) if is_separator(x) for n in (i - 1, i)}
        kept, i = [], 0
        while i < len(lines):
            line = lines[i].strip()
            if line in seen and i not in heads:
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


def _covered(text: str, owner: str) -> bool:
    """Is every line of `text`, after its heading line, in `owner`? A last line cut short (" …") may be the start of one."""
    have = {line.strip() for line in owner.split("\n")}
    lines = [line.strip() for line in text.split("\n")[1:] if line.strip()]
    if lines and lines[-1].endswith("…"):
        start = lines.pop().rstrip("… ")
        if not any(line.startswith(start) for line in have):
            return False
    return all(line in have for line in lines)


def list_texts(hits: list[Hit], ids: list[int], paths: set[str],
               outside: Callable[[Hit, list[str | None]], list[bool]] | None = None) -> list[str]:
    """The passages' text for a list answer. compact_texts could replace an item's own text with a note, when the
    short section before it borrowed that text. Here the borrowed copy is the one removed, and only when the
    passage of the section it belongs to is shown too, so nothing is lost. What chunks of one section repeat
    from each other is still noted as in compact_texts. `paths`: every section path of the documents.
    `outside(hit, headings)`: which of the sections a passage runs on into lie outside the list being answered;
    their text is removed too (see rag.lists.outside_list)."""
    trimmed = []
    for h in hits:
        if not h.section:
            trimmed.append(h)
            continue
        (_, own), *borrowed = segments(h.text, h.section, paths)
        gone = outside(h, [heading for heading, _ in borrowed]) if outside else [False] * len(borrowed)
        kept = [own] + [text for (heading, text), out in zip(borrowed, gone, strict=True) if not out and not any(
            o is not h and o.source == h.source and o.section.split(" > ")[-1] == heading and _covered(text, o.text)
            for o in hits)]
        trimmed.append(replace(h, text="\n".join(kept).rstrip()))
    sections: dict[tuple[str, str], list[int]] = {}
    for n, h in enumerate(trimmed):
        sections.setdefault((h.source, h.section), []).append(n)
    out = [""] * len(hits)
    for members in sections.values():
        for n, text in zip(members, compact_texts([trimmed[n] for n in members], [ids[n] for n in members]), strict=True):
            out[n] = text
    return out


def build_prompt(question: str, hits: list[Hit], mode: str = "detailed", ids: list[int] | None = None,
                 instructions: str | None = None, conversation: Conversation | None = None,
                 compact: bool = False, list_paths: set[str] | None = None,
                 outside: Callable[[Hit, list[str | None]], list[bool]] | None = None) -> str:
    """`compact`: show the passages through compact_texts, or through list_texts when `list_paths` is given
    (with `outside`, see list_texts)."""
    # XML-style tags keep small models from copying passage headers into the answer.
    ids = ids or list(range(1, len(hits) + 1))
    versions = versions_block(question, hits) if instructions is None else ""
    if versions and (asked := only_version_asked(question, hits)):
        # Shown the other versions too and told not to use them, the model still took a number from one of them.
        kept = [(i, h) for i, h in zip(ids, hits, strict=True) if h.source == asked or not h.edition]
        ids, hits = [i for i, _ in kept], [h for _, h in kept]
    if not compact:
        texts = [h.text for h in hits]
    else:
        texts = compact_texts(hits, ids) if list_paths is None else list_texts(hits, ids, list_paths, outside)
    blocks = []
    for i, h, text in zip(ids, hits, texts, strict=True):
        attrs = f'id="{i}" source="{pretty_source(h.source)}"'
        if h.section:
            attrs += f' section="{h.section}"'
        if not h.section or h.source.lower().endswith(".pdf"):  # PDFs: page numbers matter for citations
            attrs += f' page="{h.page}"'
        if h.edition in ("newest", "older") and instructions is None:
            attrs += f' version="{h.edition}"'
        blocks.append(f"<passage {attrs}>\n{text}\n</passage>")
    context = "\n\n".join(blocks) if blocks else "(no context found)"
    # Only for ordinary answers: list answers and repairs (`instructions`) go through every item anyway.
    rows = (notes_block(hits, ids) or rows_block(question, hits, ids)) if TABLE_ROWS and instructions is None else ""
    if rows:
        context += f"\n\n{rows}"
    if versions:
        context += f"\n\n{versions}"
    if instructions is None and (similar := similar_block(hits)):
        context += f"\n\n{similar}"
    return (f"{context}\n\n{question_block(question, conversation)}\n\n"
            f"{instructions or MODES[mode].instructions} {CITATION_RULE}")
