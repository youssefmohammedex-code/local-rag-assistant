"""Yes/no questions about a rule with an exception: "The train takes ten hours. May I fly?"

The model quotes "you take the train, unless the train takes more than eight hours" and may still conclude that flying is not allowed: about
1 in 4 such answers is wrong, and none of four other prompts did better; a form filled in first gained too little for its time
(docs/EVALUATION.md, "Rules with exceptions"). So the answer is left as it is, and the rule is shown under it in the document's own words, for the reader to decide."""

from __future__ import annotations

import re

from rag.citations import all_forms, content_words, word_forms
from rag.store import Hit

# A sentence that asks for yes or no, also after the situation: "I was ill. Are they paid?", "If I am ill, may I ...?"
_YES_NO = re.compile(r"(?:^|[.?!,;:]\s+)(?:and |but |so |then )?(?:is|are|am|was|were|do|does|did|has|have|can|could|will|would|should|must|may|might)"
                     r"(?:n't)?\s+(?!you\b)[^.?!]*\?", re.I)
_EXCEPTION = re.compile(
    r"\b(?:unless|except(?:ions?|ing)?|but not|as long as|provided that|apart from|other than (?:in|for|with|on|when|if)|exempt(?:ed)?|excluded|otherwise|however|instead(?! of)|in (?:the )?case of"
    r"|only (?:[\w-]+ ){0,5}?(?:if|when|with|for|together|after|before|on|until|in|at|by|during|outside|inside)"  # "can only borrow a camera after the course"
    r"|(?:do|does|did|is|are)(?: not|n't) (?:apply|hold|count|valid)"
    r"|(?:with|without|needs?|requires?) (?:(?:the|a|an|your|their|prior|written) ){0,3}(?:consent|permission|approval|agreement|signature))\b", re.I)
# Needs the sentence before it: "They are not paid, except ...", "Pupils are exempt from this."
_LEANS_BACK = re.compile(r"^(?:they|(?:the|this) (?:rule|fee|charge|limit)|those|these|this|that|it|later|longer|shorter|earlier|he|she|such|a longer|otherwise|in (?:this case|(?:the )?case of))\b"
                         r"|\bhowever, (?:they|it|this|these)\b|\b(?:it|them|this) instead\b|\b(?:apply|exempt(?:ed)?|excluded) (?:from|to|for) (?:this|these|that|it|them)\b|\b(?:exempt(?:ed)?|excluded)\W*$", re.I)
_SENTENCE_END = re.compile(r"(?:(?<=[^\d\s][.!?])|(?<=\d\d[.!?]))\s+(?=[A-Z\"“(])")  # "before 18:00. The", but not "1. The"
BEST_PASSAGES = 3
MIN_SHARED = 2  # words of the question in the rule
MAX_RULES = 2
MAX_CHARS = 350


def _sentences(text: str) -> list[str]:
    """The sentences of a passage's prose, without code, tables and headings."""
    out, code = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            code = not code
        elif not code and not re.match(r"\s*[|#]", line):
            out += [s.strip(" *_>-") for s in _SENTENCE_END.split(line.strip())]
    return [s for s in out if s]


def rules_to_check(question: str, answer: str, hits: list[Hit]) -> list[tuple[int, str]]:
    """(passage number, the rule in the document's words) for a yes/no question that a rule with an exception may decide."""
    if not _YES_NO.search(question):
        return []
    cited = {int(n) for m in re.findall(r"\[(\d+(?:, ?\d+)*)\]", answer) for n in m.split(",")}
    asked = content_words(question)
    found: list[tuple[int, int, str]] = []
    for i, h in enumerate(hits, start=1):
        if i > BEST_PASSAGES and i not in cited:
            continue
        body = h.text[len(h.section):] if h.section and h.text.startswith(h.section) else h.text
        sentences = _sentences(body)
        for n, sentence in enumerate(sentences):
            if not _EXCEPTION.search(sentence):
                continue
            rule = f"{sentences[n - 1]} {sentence}" if n and _LEANS_BACK.search(sentence) else sentence
            have = all_forms(content_words(rule))
            shared = sum(bool(word_forms(w) & have) for w in asked)
            if shared >= MIN_SHARED and len(rule) <= MAX_CHARS and all(rule != r for _, _, r in found):
                found.append((shared, i, rule))
    best = max((s for s, _, _ in found), default=0)
    return [(i, rule) for s, i, rule in found if s == best][:MAX_RULES]
