"""Finding filler sections in list answers and regenerating only those."""

import dataclasses
import re

from rag.filler import filler_headings, is_filler, sections, splice


def test_filler_bodies():
    for body in ["- No specific versions mentioned [1].", "- Not relevant to the question [3]",
                 "- No specific release notes provided [1.2.4]", "- [38]", "", "- No relevant information provided",
                 "- [Not applicable for this version]", "- No specific 2.14 release mentioned [12].",
                 "- No v0.10.0 changes are listed [3]"]:
        assert is_filler(body), body
    for body in ["- Fix SOCKS support for http URLs (#492) [12].", "- Python 3.8+ is required [10].",
                 "- Adds X. " + "More real content here. " * 10 + "Details are not mentioned elsewhere."]:
        assert not is_filler(body), body


def test_sections_and_splice_change_only_the_named_bodies():
    answer = "Intro line.\n\n### 1.0\n- No changes listed [1].\n\n### 0.9\n- Real change [2].\n"
    assert [h for h, _, _ in sections(answer)] == ["1.0", "0.9"]
    assert filler_headings(answer) == ["1.0"]
    fixed = splice(answer, {"1.0": "- Added a parser [1]."})
    assert fixed == "Intro line.\n\n### 1.0\n- Added a parser [1].\n\n### 0.9\n- Real change [2].\n"


def _list_setup(pipeline):
    from test_lists import GUIDE, overlap_scorer
    pipeline.settings = dataclasses.replace(pipeline.settings, list_answers="checklist")
    pipeline.list_scorer = overlap_scorer
    (pipeline.settings.docs_dir / "guide.md").write_text(GUIDE, encoding="utf-8")
    pipeline.ingest()
    question = "Describe every module"
    return question, pipeline.retrieve(question, k=4)


class SummarizingLLM:
    """Writes a real bullet under each "### name" it is asked for, citing that section's first passage."""

    def __init__(self, filler_again=()):
        self.prompts = []
        self.filler_again = set(filler_again)

    def chat(self, model, messages, options, stream=False, keep_alive=None):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        out = []
        for name in re.findall(r"^### (.+)$", prompt, re.MULTILINE):
            first = re.search(rf'<passage id="(\d+)"[^>]*section="[^"]*{re.escape(name)}"', prompt)
            bullet = "- Nothing is mentioned here." if name in self.filler_again else \
                f"- {name} owns its component [{first.group(1) if first else 1}]."
            out.append(f"### {name}\n{bullet}\n")
        yield {"message": {"content": "\n".join(out)}, "done": True, "eval_count": 1, "eval_duration": 1e8}


def test_repair_regenerates_only_filler_sections_without_the_question(pipeline):
    question, hits = _list_setup(pipeline)
    modules = [i for i in pipeline.list_items(question, hits) if i.name.startswith("Module ")]
    names = [i.name for i in modules]
    answer = "\n\n".join(f"### {i.name}\n" + ("- No specific information provided [1]." if i.name.endswith(("A", "C"))
                                                else f"- {i.name[:8]} owns component {i.name[7]} [{i.passages[0]}].")
                         for i in modules)
    pipeline._llm = SummarizingLLM()
    fixed, repaired = pipeline.repair_filler(question, hits, answer)
    assert repaired == 2 and filler_headings(fixed) == []
    assert "### Module A — Part A\n- Module A — Part A owns its component" in fixed
    assert f"- Module B owns component B [{modules[1].passages[0]}]." in fixed  # untouched
    prompt = pipeline._llm.prompts[0]
    assert question not in prompt and "Question: What does each of these sections" in prompt
    items = {i.name: i for i in pipeline.list_items(question, hits)}
    shown = {int(n) for n in re.findall(r'<passage id="(\d+)"', prompt)}
    assert shown == set(items[names[0]].passages) | set(items[names[2]].passages)  # real ids, only those sections


def test_repair_keeps_a_section_whose_new_text_is_filler_too(pipeline):
    question, hits = _list_setup(pipeline)
    name = next(i.name for i in pipeline.list_items(question, hits) if i.name.startswith("Module"))
    answer = f"### {name}\n- Not relevant to the question [1].\n"
    pipeline._llm = SummarizingLLM(filler_again={name})
    assert pipeline.repair_filler(question, hits, answer) == (answer, 0)


def test_bracketed_names_and_citation_fixes():
    from rag.repair import fix_item_citations, plain_name
    assert plain_name("[0.17.1] - 2021-04-29") == "0.17.1 - 2021-04-29"
    # A pull-request number copied as a citation becomes the section's only passage, or is dropped.
    assert fix_item_citations("- Fix FIFO reads [586] [26].", [26]) == "- Fix FIFO reads [26] [26]."
    assert fix_item_citations("- Fix FIFO reads [586].", [26, 27]) == "- Fix FIFO reads ."
    assert fix_item_citations("- Fix FIFO reads [27].", [26, 27]) == "- Fix FIFO reads [27]."
    # One passage: every bullet can only come from it, so uncited bullets get its citation.
    assert fix_item_citations("- Fix A.\n - Detail B.\n[34]\n", [34]) == "- Fix A. [34]\n - Detail B. [34]\n"
    assert fix_item_citations("- Fix A.\n- Fix B [27].", [26, 27]) == "- Fix A.\n- Fix B [27]."  # can't tell which


class IdHeadingLLM:
    """Writes the section's passage id as its heading ("### [3]"), as qwen did for bracketed names."""

    def chat(self, model, messages, options, stream=False, keep_alive=None):
        prompt = messages[-1]["content"]
        ids = re.findall(r'<passage id="(\d+)"', prompt)
        text = "\n".join(f"### [{i}]\n- Real content from this passage [{i}].\n" for i in ids)
        yield {"message": {"content": text}, "done": True, "eval_count": 1, "eval_duration": 1e8}


def test_a_passage_id_written_as_heading_still_maps_to_its_section(pipeline):
    question, hits = _list_setup(pipeline)
    item = next(i for i in pipeline.list_items(question, hits) if i.name.startswith("Module") and len(i.passages) == 1)
    answer = f"### {item.name}\n- Nothing is mentioned here.\n"
    pipeline._llm = IdHeadingLLM()
    fixed, repaired = pipeline.repair_filler(question, hits, answer)
    assert repaired == 1 and f"- Real content from this passage [{item.passages[0]}]." in fixed


def test_duplicate_headings():
    from rag.filler import duplicate_headings
    copied = "- [22] Latest V1.10.26 release.\n- [22] Supports Python 3.14.\n"
    answer = f"### v2.14.4\n{copied}\n### v2.14.3\n{copied}\n### v2.14.0\n- [5] Supports Python 3.14.\n"
    assert duplicate_headings(answer) == ["v2.14.4", "v2.14.3"]
    assert duplicate_headings("### a\n- One [1].\n\n### b\n- Two [2].\n") == []
    # One sentence repeated under several releases, each with its own citation, is still a copy.
    repeated = ("### v2.14.3\n- Same text here [12].\n\n### v2.14.2\n- Same text here [13].\n\n"
                "### v2.14.1\n- Same text here [14].\n\n### v2.14.0\n- Own text [15].\n")
    assert duplicate_headings(repeated) == ["v2.14.3", "v2.14.2", "v2.14.1"]
    # Two items can truly share a sentence: orjson's two deprecated options.
    pair = ("### OPT_SERIALIZE_DATACLASS\n- This is deprecated and has no effect in version 3. [17]\n\n"
            "### OPT_SERIALIZE_UUID\n- This is deprecated and has no effect in version 3. [19]\n")
    assert duplicate_headings(pair) == []


def test_repair_rewrites_sections_copied_under_other_items(pipeline):
    question, hits = _list_setup(pipeline)
    names = [i.name for i in pipeline.list_items(question, hits) if i.name.startswith("Module")][:3]
    answer = "\n\n".join(f"### {n}\n- Module A owns component A [1]." for n in names)
    pipeline._llm = SummarizingLLM()
    fixed, repaired = pipeline.repair_filler(question, hits, answer)
    assert repaired == 3 and all(f"- {n} owns its component" in fixed for n in names)


def test_failed_sections_are_those_no_checked_sentence_supports():
    from rag.citations import check_citations, failed_sections
    passages = ["Version 1.0 adds a streaming parser for large files.", "Version 0.9 fixes socket leaks on timeouts."]
    answer = ("### 1.0\n- This is the latest version as of April 2025 [1].\n\n"
              "### 0.9\n- Fixes socket leaks on timeouts [2].\n- It was a popular release overall [2].\n\n"
              "### 0.8\n- Yes [1].\n")  # too short to check: not counted as failed
    assert failed_sections(answer, check_citations(answer, passages)) == {"1.0"}


class UnbackedLLM:
    """Rewrites each section with a sentence its passages don't contain."""

    def __init__(self):
        self.prompts = []

    def chat(self, model, messages, options, stream=False, keep_alive=None):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        out = [f"### {name}\n- This was the newest release as of spring 2025 [1].\n"
               for name in re.findall(r"^### (.+)$", prompt, re.MULTILINE)]
        yield {"message": {"content": "\n".join(out)}, "done": True}


def _unbacked_answer(pipeline, question, hits):
    """Module A: a sentence no passage supports (httpcore's "latest version as of" bullets); Module B: real."""
    a, b = [i for i in pipeline.list_items(question, hits) if i.name.startswith("Module")][:2]
    return a, b, (f"### {a.name}\n- This is the latest version as of April 24th, 2025 [{a.passages[0]}].\n\n"
                  f"### {b.name}\n- Module B owns component B [{b.passages[0]}].\n")


def test_repair_rewrites_a_section_no_citation_supports(pipeline):
    question, hits = _list_setup(pipeline)
    a, b, answer = _unbacked_answer(pipeline, question, hits)
    pipeline._llm = SummarizingLLM()
    fixed, repaired = pipeline.repair_filler(question, hits, answer)
    assert repaired == 1 and "latest version" not in fixed
    assert f"- {a.name} owns its component" in fixed and f"- Module B owns component B [{b.passages[0]}]." in fixed
    assert len(pipeline._llm.prompts) == 1 and b.name not in pipeline._llm.prompts[0]


def test_a_rewrite_no_citation_supports_either_is_not_kept(pipeline):
    question, hits = _list_setup(pipeline)
    _, _, answer = _unbacked_answer(pipeline, question, hits)
    pipeline._llm = UnbackedLLM()
    assert pipeline.repair_filler(question, hits, answer) == (answer, 0)


def test_a_nested_heading_matches_its_own_item_not_the_outer_one():
    # Typer: the outer list's "Example" and the inner "An example with two subcommands" both match by
    # substring; taking the first gave the rewrite the outer section's passages.
    from rag.citations import best_heading_match, same_heading
    names = ["Example", "Example upgrade", "An example with two subcommands", "Run the upgraded example"]
    heading = "An example with two subcommands"
    assert next(i for i, n in enumerate(names) if same_heading(n, heading)) == 0  # the old choice
    assert best_heading_match(names, heading) == 2
    assert best_heading_match(names, "example with two subcommands") == 2  # no exact match: the most specific
    assert best_heading_match(names, "5. Example") == 0  # leading ordinal: same_heading's punctuation rule
    assert best_heading_match(names, "License") is None


def test_answers_without_filler_cost_no_call(pipeline):
    question, hits = _list_setup(pipeline)
    pipeline._llm = SummarizingLLM()
    answer = "### Module A — Part A\n- Module A owns component A [1].\n"
    assert pipeline.repair_filler(question, hits, answer) == (answer, 0)
    assert pipeline._llm.prompts == []
