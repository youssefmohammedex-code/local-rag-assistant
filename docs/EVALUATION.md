# Evaluation and engineering notes

How each part of the [Local RAG Assistant](../README.md) was measured, what failed, and what was changed. Sections are in the order the work was done, so later sections sometimes correct earlier ones; corrections say so.

## Contents

- [Retrieval evaluation harness](#retrieval-evaluation-harness)
  - [Results](#results)
  - [Retrieval comparison: vector-only vs hybrid](#retrieval-comparison-vector-only-vs-hybrid)
  - [List questions: section expansion](#list-questions-section-expansion)
  - [Generalization test: documents the system was never tuned on](#generalization-test-documents-the-system-was-never-tuned-on)
  - [PDFs: recovering structure](#pdfs-recovering-structure)
  - [Choosing how many lists to expand](#choosing-how-many-lists-to-expand)
  - [Long list answers: helping the 7B model not skip items](#long-list-answers-helping-the-7b-model-not-skip-items)
  - [List questions that name a code ("every 2.14 release")](#list-questions-that-name-a-code-every-214-release)
  - [Choosing between the two expanded lists (the httpcore invention)](#choosing-between-the-two-expanded-lists-the-httpcore-invention)
  - [Filler under each item of a whole-changelog list (fixed by repairing only those sections)](#filler-under-each-item-of-a-whole-changelog-list-fixed-by-repairing-only-those-sections)
  - [Checking citations](#checking-citations)
  - [Reproducible list-answer benchmark](#reproducible-list-answer-benchmark)
  - [The list chooser answered by position: a heading-name fallback](#the-list-chooser-answered-by-position-a-heading-name-fallback)
  - [Model comparison: `llama3.2:3b` vs `qwen2.5:7b`](#model-comparison-llama323b-vs-qwen257b)
  - [Stopping repetition loops](#stopping-repetition-loops)
  - [Very long lists: whole changelogs](#very-long-lists-whole-changelogs)
  - [Undecided between nested lists: the question's wording decides](#undecided-between-nested-lists-the-questions-wording-decides)
  - [Sections no citation supports (rewritten like filler)](#sections-no-citation-supports-rewritten-like-filler)
  - [How-to answers with code left most sentences uncited](#how-to-answers-with-code-left-most-sentences-uncited)
  - [Cross-encoder re-ranking](#cross-encoder-re-ranking)
  - [Incremental re-indexing and the answer cache](#incremental-re-indexing-and-the-answer-cache)
  - [Correcting wrong passage numbers](#correcting-wrong-passage-numbers)
  - [Lists from a document the question isn't about](#lists-from-a-document-the-question-isnt-about)
  - [Where the time goes, and a smaller model](#where-the-time-goes-and-a-smaller-model)
  - [Checking what a cited sentence means](#checking-what-a-cited-sentence-means)
  - [Follow-up questions](#follow-up-questions)
  - [Follow-ups that refer to the answer](#follow-ups-that-refer-to-the-answer)
  - [A smaller model for the rewrite](#a-smaller-model-for-the-rewrite)
  - [FAQ items written as bold lines: not worth a chunking change yet](#faq-items-written-as-bold-lines-not-worth-a-chunking-change-yet)
  - [Faster answers: shorter prompts and loading the models early](#faster-answers-shorter-prompts-and-loading-the-models-early)
  - [Follow-ups about a long list or an older answer](#follow-ups-about-a-long-list-or-an-older-answer)
  - [Items listed in a sentence](#items-listed-in-a-sentence)
  - [Faster list answers: only the chosen list, without borrowed text](#faster-list-answers-only-the-chosen-list-without-borrowed-text)
  - [Questions about one release: its own list first](#questions-about-one-release-its-own-list-first)
  - [List answers keep to the chosen list's text](#list-answers-keep-to-the-chosen-lists-text)
  - [Releases named by their place: "the latest release"](#releases-named-by-their-place-the-latest-release)
  - [A named release's kinds of changes, a level down](#a-named-releases-kinds-of-changes-a-level-down)
  - [Citation check: other forms of a word](#citation-check-other-forms-of-a-word)
  - [Less padding in ordinary answers](#less-padding-in-ordinary-answers)
  - [One ordinary word too many](#one-ordinary-word-too-many)
  - [Questions in other words](#questions-in-other-words)
  - [Yes/no questions read as list questions](#yesno-questions-read-as-list-questions)
  - [A second search](#a-second-search)
  - [False warnings on right answers](#false-warnings-on-right-answers)
  - [Settings lost inside long lists](#settings-lost-inside-long-lists)
  - [Settings that are shown and still misread: a hint that didn't help enough](#settings-that-are-shown-and-still-misread-a-hint-that-didnt-help-enough)
  - ["How do I ... all ...?" read as a list question](#how-do-i--all--read-as-a-list-question)
  - [Typos, and two questions in one message](#typos-and-two-questions-in-one-message)
  - [Prompts that don't fit the context window](#prompts-that-dont-fit-the-context-window)
  - [Reading the right row of a table](#reading-the-right-row-of-a-table)
  - [Column names in every part of a long table](#column-names-in-every-part-of-a-long-table)
  - [Exact codes and the re-ranker](#exact-codes-and-the-re-ranker)
  - [Tables in PDFs](#tables-in-pdfs)
  - [Highest and lowest values](#highest-and-lowest-values)
  - [Totals, averages and counts](#totals-averages-and-counts)
  - [Per group, and between two limits](#per-group-and-between-two-limits)
  - [Second highest, medians and two groups](#second-highest-medians-and-two-groups)
  - [Results over some of the rows](#results-over-some-of-the-rows)
  - [Table questions by other people](#table-questions-by-other-people)
  - [Lists of rows](#lists-of-rows)
  - [First and latest dates](#first-and-latest-dates)
  - [834 unseen table questions](#834-unseen-table-questions)
  - [Two versions of one document](#two-versions-of-one-document)
  - [Rules with exceptions](#rules-with-exceptions)
  - [Unrelated documents](#unrelated-documents)
  - [Similar documents](#similar-documents)
  - [What the model adds of its own](#what-the-model-adds-of-its-own)
  - [Fewer made-up claims](#fewer-made-up-claims)

## Retrieval evaluation harness

`eval/questions.jsonl` holds hand-written questions, each with the document that contains the answer and a reference answer. The harness builds one index per chunk size and reports:

- **hit@1 / hit@k**: how often the correct document is the first result, or appears in the top k
- **MRR**: mean reciprocal rank of the correct document
- **retrieval latency**
- **faithfulness / correctness** (with `--judge`): an LLM-as-judge checks that the answer is supported by the retrieved context and agrees with the reference

```bash
python -m eval.run_eval              # retrieval metrics
python -m eval.run_eval --judge      # plus answer quality (slower)
```

Results are written to `eval/results/results.md` and `results.csv`.

### Results

Run on the included sample documents (12 questions, `llama3.2:3b` as both generator and judge, k=4, laptop CPU: Ryzen 7 4750U, 16 GB RAM, no GPU):

| chunk_size | overlap | chunks | hit@1 | hit@4 | MRR | retrieval_ms | faithfulness | correctness |
|---|---|---|---|---|---|---|---|---|
| 300 | 45 | 30 | 1.000 | 1.000 | 1.000 | 1912 | 0.750 | 0.917 |
| 600 | 90 | 14 | 1.000 | 1.000 | 1.000 | 1902 | 0.917 | 0.917 |
| 1000 | 150 | 8 | 1.000 | 1.000 | 1.000 | 1901 | 1.000 | 1.000 |

**Findings:**
- **Larger chunks gave more faithful answers.** Faithfulness rose from 75% at 300 characters to 100% at 1000. Small chunks often cut a rule away from its conditions, for example the GPA threshold separated from the "no grade below B" clause, so the model filled the gaps itself.
- **Document-level retrieval is saturated.** With only two sample documents, every config found the right document first, so hit@k and MRR don't separate the configs here. A harder benchmark needs more documents and passage-level labels.
- **Retrieval latency (about 1.9 s) is dominated by model swapping.** The eval alternates between the embedding model and the LLM, which Ollama reloads on CPU. In the interactive app, query embedding is much faster.
- **Caveats:** this is a small sample (12 questions, so one question is about 8 points), and the same 3B model generates and judges the answers, so treat these numbers as directional.

**Prompt engineering note:** the first prompt labelled passages as `[1] (source, p. 1)` and ended with `Answer:`. `llama3.2:3b` often replied with only the label `[1] (sample/student-handbook.md, p. 1)`. Wrapping passages in `<passage id=…>` tags and putting explicit answer instructions *after* the question fixed it.

### Retrieval comparison: vector-only vs hybrid

This is scored at the **passage level**: a hit only counts if the retrieved passage contains the answer, not just the right document (document-level scores were 100% everywhere). Settings: k=4, 1000-character chunks.

| Question set | Retrieval | hit@1 | hit@4 | MRR | Latency |
|---|---|---|---|---|---|
| Sample docs, 12 questions | vector | 83% | 100% | 0.92 | ~0.2 s |
| Sample docs, 12 questions | hybrid | 83% | 100% | 0.92 | ~0.2 s |
| Private architecture docs, **20 held-out questions** | vector | 55% | 70% | 0.63 | ~0.15 s |
| Private architecture docs, **20 held-out questions** | hybrid | **70%** | **95%** | **0.83** | ~0.15 s |
| Private architecture docs, 20 held-out questions | hybrid + exact-code headings (see below) | **90%** | **100%** | **0.95** | ~0.2 s |
| Third-party package docs (Markdown, TXT, PDF), **30 blind questions** | vector | 57% | 80% | 0.67 | ~0.15 s |
| Third-party package docs (Markdown, TXT, PDF), **30 blind questions** | hybrid + exact-code headings | **70%** | **87%** | **0.76** | ~0.2 s |

Broken down on the held-out set:

| Question type | vector hit@4 | hybrid hit@4 | vector MRR | hybrid MRR |
|---|---|---|---|---|
| Asks about an ID (*"What is D19 about?"*), 10 questions | 4/10 | 9–10/10 | 0.30 | 0.78 |
| Plain language (*"How is an incident's status determined?"*), 10 questions | 10/10 | 10/10 | 0.95 | 0.90 |

**Findings:**
- **Embeddings can't tell identifiers apart:** "decision D13" and "decision D21" look almost the same to the embedding model. Vector search never found D13, D16 or D27 in its top 10.
- **Plain BM25 wasn't enough.** In "What did decision D13 *decide*?", the rare word "decide" outweighed "D13". The fix: boost identifier-like query terms (letters + digits), count the section heading twice so the section *named* D13 beats sections that merely mention it, and weight the keyword ranking higher when the question contains an identifier.
- **Honest trade-off:** on plain-language questions, hybrid pushed one answer from rank 1 to 2 (MRR 0.95 → 0.90). It still always lands in the top 4.
- **Exact codes in headings go first.** A later test on third-party docs showed that *"What changed in python-dotenv **0.10.0**?"* still failed. BM25 ranked the 0.10.0 section 1st, but fusion favours passages found by *both* rankings, so 0.10.1, 0.10.2 and other entries pushed it out of the top 10. The identifier rule also only knew letter+digit codes like "D13" and not versions like `0.10.0`. Now any code with digits (letters mixed in, or joined by `.` `-` `:`) counts as exact. A section whose own heading carries the exact code from the question goes first. On the 20 held-out questions this raised hit@1 from 70% to **90%** and hit@4 from 95% to **100%**. On 30 questions about third-party docs, hit@4 went from 83% to 87%.
- **Avoiding self-deception:** the heuristics above were tuned on 5 queries, then measured on 20 *different* held-out questions. Tuning also exposed a real bug: the candidate pool depended on k, so asking for 4 passages could miss what 10 passages found. A fixed pool of 50 makes the ranking consistent: the top 4 is always the start of the top 10. The cost is one ID question at k=4 (10/10 → 9/10), which I kept rather than tuning on the held-out set.

### List questions: section expansion

Questions like *"describe every module"* or *"list all the decisions"* need **every** item, but top-k retrieval returns the k most *similar* passages, which cluster on a few items. With k=10, the retrieved text contained only 22% of the modules and 23% of the decisions.

**How it works (current version):**
1. Detect list questions (*all / every / each / list*).
2. Retrieve 20 candidates. Each one's own section, every ancestor heading, and the file's top level (for documents without a title) count as a possible "list".
3. Summarize each possible list as its **full heading path plus its sub-headings** (*"orjson > Types: dataclass; datetime; enum; …"*). The summary most similar to the question, using the same embedding model as search, is the list. There are no hand-tuned weights.
4. **Additive by design:** keep exactly the normal top-k passages, then add the first passage of every sub-section in document order, trimmed to fit a ~20k-character total budget.
5. **Expand the two best-matching sections, not one** (added later; see "Choosing how many lists to expand" below).

**Coverage** is the share of required items that appear anywhere in the retrieved text (k=10), measured on 26 list questions across 3 document sets:

| Question set | Expansion off | Expansion on |
|---|---|---|
| Private architecture docs: 6 questions | 47% | 87% |
| Private architecture docs: 4 held-out questions | 73% | 92% |
| Sample docs: 2 questions | 94% | 100% |
| Third-party package docs: 6 questions | 59% | 78% |
| Third-party package docs: 5 held-out questions | 79% | 89% |
| Third-party package docs: 3 fresh questions (written last, never used for design) | 67% | 83% |
| **All 26 questions** | **66%** | **87%** |
| Questions worse than with expansion off | — | **0 of 26** |

**How it got here (an overfitting story):**
- **v1 used hand-tuned weights.** It scored 100% on the private docs, including held-out questions, but those questions all came from the same 3 documents. On new third-party documents it made some list questions **worse** than no expansion: held-out coverage fell from 79% to 67%, and the Typer README fell from 57% to 14%. Questions that name a product ("all the types *orjson* can serialize") matched the document title, so the whole document was "the list".
- **v2 chose the section by embedding similarity of "heading: sub-headings" summaries.** It was better on new documents but still picked the whole document when a question named the product, because only the document summary contained that name.
- **v3 adds the full heading path to every summary** (the same idea as the passage headers). It was better on unseen documents and slightly worse on the original private docs. No selection rule won everywhere: **deciding which section a question wants listed is genuinely ambiguous.**
- **The final change made expansion additive.** It never removes a normal result, only adds, so a wrong pick costs context space, not answers. Across all 26 questions, no question scored lower than with expansion off.

**Cost:** list questions send roughly twice the text to the model (about 8–15k characters instead of 5–8k), so on CPU the first word appears later, and complete answers to long lists are long. The earlier v1 answer to *"describe every module…"* covered all 9 modules with the correct owners but took about 10 minutes on CPU.

### Generalization test: documents the system was never tuned on

**Why:** every design choice above was tuned on one set of documents, so the results could be overfitting. To test that, I built a second corpus from documents I didn't write: the README/manual files of 9 installed Python packages.

**The corpus** (~400 KB, 777 passages, 3 file types):
- Markdown: pydantic, python-dotenv, orjson, typer, charset-normalizer, annotated-types
- Plain text: the RST-formatted tqdm manual, and numpy's bundled licenses
- A 14-page PDF made from httpcore's README

**The questions** were written by reading the documents *before* running any search:
- 30 precise questions
- 14 list questions in three batches (design, held-out, and fresh, written last)
- 3 questions the documents can't answer

**What it found:**
- **Overfitting in list expansion:** its hand-tuned v1 made some list questions *worse* on new documents (see above), which led to the additive redesign.
- **Overfitting in the identifier rule:** it only knew "D13"-style codes and missed versions like `0.10.0`.
- **6 file-handling bugs** your own documents never triggered: encoding, setext headings, BOM, front matter, lock files, and unsupported files being dropped silently.

**End-to-end answers** (qwen2.5:7b, Concise mode, hand-graded, 13 answerable and 3 unanswerable questions):

| Result | Count |
|---|---|
| Correct, with citation | **11 / 13** |
| Retrieval missed, model said "I don't know" (no hallucination) | 2 / 13 → 1 after the exact-code fix (the remaining one is a PDF) |
| **Made-up answers** | **0** |
| Unanswerable questions correctly refused | **3 / 3** |

**Known remaining weaknesses:**
- **Vocabulary mismatch can hurt hybrid search:** for "JSON Lines" vs "JSONL", vector-only search found it at rank 2 and hybrid didn't.
- **PDF list questions:** see the PDF section below.

### PDFs: recovering structure

**The problem:** PDF text extraction returns flat lines per page, so PDF passages had no headings and were cited only by page number. On top of that, every page's running header and "Page N" footer added noise. On 17 blind questions over 4 test PDFs, **hybrid search was worse than vector-only** (hit@4 88% vs 94%): the keyword boosts that help Markdown had nothing to work with.

**The test PDFs** are built like real documents: headings in larger bold fonts, body text, code in a monospace font, and a running header and page footer on every page. They're made from 3 package READMEs, plus one **plain single-font PDF** with no styling at all (see `eval/generalization/make_pdfs.py`).

**What changed:**
1. **Headings from fonts.** Each line's font size and weight is read. The body size is learned per document, and lines noticeably larger, or bold at body size, become headings, with bigger fonts at higher levels. Single-font PDFs fall back to numbered headings ("2.1 Setup") and otherwise stay page-based instead of inventing structure.
2. **Running headers and footers are removed:** short lines that repeat at the top or bottom of most pages.
3. **Sections continue across page breaks.** Each page of a section is its own piece, so citations read *"Dependencies, p.2"*.
4. **Tiny sections borrow context.** I tried three options; borrowing context was the only one that didn't hurt Markdown:

   | Option | PDF hit@4 | Third-party Markdown hit@4 | Third-party lists |
   |---|---|---|---|
   | Off | 88% | 87% | 78% |
   | Merge small sections | 94% | **80%** ⬇ | **61%** ⬇ (merged changelog entries lost their headings, breaking exact-version lookup and list expansion) |
   | **Borrow context from the following sections** | 88% | 87% | 81% |
5. **Stemmed keywords** (Snowball). The question "require" didn't match the heading "Requirements".

**Results** (hybrid, k=4; PDFs with all changes):

| | Before | After |
|---|---|---|
| PDF questions found first (hit@1) | 59% | **71%** |
| PDF questions in the top 4 (hit@4) | 88% | **100%** |
| PDF MRR | 0.73 | **0.83** |
| Third-party Markdown hit@4 | 87% | **90%** |
| Your-docs held-out hit@1 | 90% | 85% (one question dropped one rank) |
| PDF list coverage | 76% | 59% at first, then **87%** after expanding the two best lists (see below) |

**End-to-end with qwen2.5:7b** on the PDF questions that failed before:
- *"Which Python version does httpcore require?"* went from "I don't know" to **"HTTP Core requires Python 3.8+"**.
- *"What does pandas aim to become?"* went from "I don't know" to the correct answer, cited as *"What is it?, p.1"*.
- *"What changed in httpcore 1.0.5?"* is now correct, cited as *"1.0.5 (March 27th, 2024), p.3"*.

**The trade-off this introduced, and its fix:** structured PDFs first made PDF list questions *worse* (76% → 59%). A whole PDF page happened to pack in many changelog entries, while per-section passages depend on list expansion choosing the right section. For *"every httpcore release"*, it picked one release's "Added / Fixed" sub-list over the whole changelog, by 0.793 to 0.791 cosine similarity.

### Choosing how many lists to expand

**The near-tie above showed that the section selector is often unsure.** Rather than add a tuned tie-break rule (that's what overfit before), I compared four strategies with no tuned constants, on **29 list questions over 4 document sets** (private, sample, third-party Markdown/TXT and PDFs):

| Strategy | Coverage | Questions worse than top1 | Avg. characters sent |
|---|---|---|---|
| No expansion | 68% | 10 | 7.5k |
| top1: expand the best-matching section (previous default) | 86% | – | 12.2k |
| ancestor: prefer a parent section among the top 3 | 84% | 3 | 12.5k |
| nested-both: expand the best two only if one contains the other | 94% | 0 | 13.5k |
| **top2: expand the two best-matching sections** | **97%** | **0** | 15.5k |

- **PDF list questions:** 58% → **87%**, now *above* the old page-based 76%.
- **Every other list set** also improved: private 87% → 100%, third-party 77% → 100%.
- **Precise questions are unchanged,** because only list questions are routed through expansion.
- **Cost:** about 27% more text sent for list questions, still within the 20k-character budget.
- **End-to-end** (qwen2.5:7b, Detailed mode, hand-graded): for *"Summarize each section of the Rich README"* (a PDF), retrieval delivered all 10 sections. The answer covered 9 of them, each with a citation and page; it skipped "Toad" even though that passage was retrieved. It also attached the wrong code example to 2 sections and listed some sub-features as if they were sections. Retrieval is no longer the bottleneck for this question; the 7B model is.
- **Caveat:** the PDF list evidence is only 3 questions. One more held-out question was planned, but two of the three generated candidates had to be dropped (an empty list, and items that were common words).
- **Questions that don't name their subject are ambiguous:** in "Which command prints the variables in JSON format?", orjson is *about* JSON.

### Long list answers: helping the 7B model not skip items

**Once retrieval delivered every item, the remaining errors came from qwen2.5:7b itself.** Given 10+ sections in one prompt, it skipped some, merged others, and attached examples to the wrong section. I compared three generation strategies end-to-end (Detailed mode), all using the same retrieved passages:

- **single:** one call, as before.
- **checklist:** one call, with the outline of the expanded sections added to the prompt.
- **per-item:** one call per 3 sections, each seeing only its own sections' passages.

Coverage is the share of expected items found in the answer. **Every answer was also read by hand,** because the automatic score is fooled both ways: it gave 44% to a complete answer that dropped the "Module B —" prefix, and 100% to an answer with invented content.

| 6 list questions (used while designing) | Coverage | Total time | Notes |
|---|---|---|---|
| single | 94.7% | 37 min | Rich README: skipped 2 of 10 sections, put the Console example under "Rich Print" |
| checklist, strict ("exactly these headings") | 96.7% | 23 min | padded answers with the unrelated 2nd expanded list (13 headings for an 8-section handbook); orjson FAQ 100% → 80% |
| per-item | 96.7% | 37 min | same padding problem, slowest, choppy answers |
| **checklist, soft (default)** | **96.7%** | **14 min** | exactly the right headings on 5 of 6 questions |

**Held-out check:** the soft wording was revised once after seeing these 6 questions, so it was re-tested on 6 list questions from documents it was never tuned on:

| Held-out list question | single | checklist |
|---|---|---|
| orjson: types it serializes natively | 88% | 100% |
| orjson: option flags | 100% | 100% |
| Typer: sections of the README | 100% | 100% |
| charset-normalizer: top-level sections | 80% | 100% |
| Typer: walk through the example upgrade | partial (content right, sections unnamed) | 67%, padded with unrelated sections |
| httpcore guide (PDF) | wrong (listed changelog keywords) | right headings, **invented content** |
| Time (first 5 questions) | 20 min | **9.5 min** |

- **Wins:** checklist was never worse on coverage, never skipped a section that exists as a heading, and is about **2× faster**, because it doesn't pad.
- **What it doesn't fix:**
  - **Items that live inside a section's text, not as headings,** don't benefit. orjson's 5 FAQ questions scored 100%, 80% and 60% across runs; that's run-to-run variance at temperature 0.1.
  - **An outline can invite confident invention.** On httpcore the model wrote plausible facts with citations that don't support them. The single strategy was also wrong there, just more obviously. *(Fixed below, under "Choosing between the two expanded lists".)*
- **Tried and reverted:**
  - A strict "exactly these headings" outline: it forced unrelated sections into the answer.
  - Outlining only the best-matching list: it would break annotated-types, whose constraints are in the second-ranked list.
  - Listing each section's passage ids in the outline: it lowered coverage on 3 of 13 questions and did not stop the httpcore invention.
- **Not counted as a model failure:** "List every 2.14 release of pydantic" scored 0% with both strategies, because only 38% of the releases were retrieved. That was a retrieval gap, fixed below.

### List questions that name a code ("every 2.14 release")

**Why it failed:** the right list was the changelog itself, but its summary was a wall of 100+ version numbers that didn't resemble the question, so three individual 2.14 releases' sub-lists ranked higher. Even when a whole changelog is picked, expansion fills the budget in document order and can run out before older releases.

**The fix reuses the exact-code detection from keyword search:**
- **Filtering:** when a list question contains a code (`2.14`, `v3`, `0.10.0`) and 2+ sub-sections of a section are named by it, that section's candidate list becomes just those sub-sections.
- **Matching at boundaries:** `2.14` matches `v2.14.4` and `v2.14.0b1` but not `v12.14` or `2.140`, and `v2.14.0` doesn't match `v2.14.0b1`.
- **Everything else is unchanged:** questions without a code, and codes that name only one sub-section ("the v2.14.0 release notes"), behave as before.

| Check | Before | After |
|---|---|---|
| The pydantic question | 38% | **100%** |
| The 29 existing list questions | 96.9% | 99.1% (only the pydantic question changed) |
| **20 generated questions** (every major.minor group of 2+ releases in every changelog in the test corpora, Markdown and PDF, not hand-picked) | 86.4% | **100%**, none worse |

End to end, qwen2.5:7b now lists all 8 releases in order, each with its own changes; spot-checked facts match the source.

Choose the strategy with `RAG_LIST_ANSWERS` or `python -m rag ask --list-answers single|checklist|per-item`. Concise mode and non-list questions always use one plain call.

### Choosing between the two expanded lists (the httpcore invention)

**Why the model invented content:** for *"What are all the sections of the httpcore guide?"*, retrieval expanded two lists, the guide's 7 sections and the changelog's 39 releases, because embedding similarity ranked the changelog higher. The answer had the right headings, but filled them with plausible facts taken from the 40 unrelated passages.

**The fix: ask the model which list the question means, before answering.**
- **The question:** a one-letter multiple choice ("A or B?"), which a 7B model handles far more reliably than ignoring 40 irrelevant passages.
- **Asked in both orders:** the model leans towards one letter when unsure, so a pick counts only if both orders agree. Otherwise both lists are kept, as before.
- **What the answer then sees:** the normal top-k passages (always kept) plus the chosen list's passages only, shown in document order.
- **Cost:** two extra replies of about one token each.

**Chooser picks on all 13 list questions:**
- **Correct:** 11 picks.
- **Abstained:** 2 questions, python-dotenv's use cases and Typer's example upgrade, where the orders disagreed and both lists were kept. These turned out to be position bias, and are now resolved by a fallback question (see "The list chooser answered by position" below).
- **Nothing to choose:** the Rich README expands a single list.
- **Wrong picks:** none.

| Check | Before | After |
|---|---|---|
| httpcore guide, 3 runs, read by hand | right headings, invented content | **all 7 sections in every run, facts match the passages** (Python 3.8+, h11/certifi, socksio, SEMVER, `httpcore==1.*`) |
| 6 list questions used while designing | 96.7% | **100%** (orjson FAQ was 60–100% across runs) |
| 7 held-out list questions | 5 at 100%, Typer upgrade 67%, httpcore invented | **all 7 at 100%** |

One caveat on the held-out row: Typer's upgrade question is one where the chooser abstained. Its 67% → 100% change came with document order and may partly be run-to-run variance.

### Filler under each item of a whole-changelog list (fixed by repairing only those sections)

**What happens:**
- **The questions:** ones that ask only for the names of a changelog's releases, e.g. *"Which releases does the python-dotenv changelog list?"*
- **What works:** the answer usually names every release, in order.
- **What fails:** under each release, qwen2.5:7b writes a filler bullet such as "No specific versions mentioned" or "not relevant to the question". The passages it was shown do contain that release's changes. It's not invented content, but the answer doesn't say what changed.

**How it was measured:**
- **The questions:** every changelog in the test corpora with 5+ releases (httpcore, python-dotenv, pydantic), each asked in 3 phrasings. They were generated, not hand-picked.
- **The score:** the share of a section's bullets that only say there is nothing there.
- **A check on the score itself:** it reads 0 on all 13 regular list questions.

| Wording of the per-section instruction | python-dotenv (held out) | httpcore | pydantic |
|---|---|---|---|
| current: "1-3 bullet points using only the passages from that section" | 84 of 84 sections filler (2 phrasings) | 35 of 39 | none |
| + "summarize ... even when the question only asks for the names" | still filler; one answer looped | 102 of 102 | **real changes** under each release |
| + "never write that a section has no information" (every outlined section has passages) | still filler, all 3 phrasings | not finished (stopped once python-dotenv failed) | not run |

**Decision:** none of the wordings fixed the documents they weren't tuned on, so the original wording stays.

**Also tried and reverted:** numbering passages 1..n in document order, with citations mapped back to their real ids. It didn't help, and the pydantic 2.14 question dropped to 88%.

**Why it's probably hard to fix with wording:** the model seems to check each section's text for the thing the question asks about, like "versions". An instruction that's needed elsewhere invites exactly that check: *"if the items the question asks for are listed inside a section's text, use those items as headings"*. orjson's FAQ depends on it.

**The fix: leave the answer as written and regenerate only its filler sections** (`RAGPipeline.repair_filler`).
- **Finding filler:** after the answer is written, code finds the sections whose body only says there is nothing there, or has no text.
- **Regenerating:** those sections are regenerated a few at a time, without the user's question, which is what triggers the filler. The task is neutral ("what does each of these sections say?"). Each call sees only those sections' passages, under their real ids.
- **Splicing:** the new text replaces just those sections. A section whose new text is filler again is left as it was.
- **Cost:** answers without filler aren't touched and cost nothing. Across the 13 regular list questions, 0 sections are filler, so their results can't change.

**Three more problems showed up on python-dotenv, each fixed in code:**
- **Bracketed headings:** names like `[0.17.1] - 2021-04-29` made the model write passage ids as headings (`### [26]`). Repair prompts now list names without brackets, and an id heading is still matched through its passage.
- **Neighbouring releases mixed in:** passages run on into the next release, and the model mixed its changes in, so one `dotenv_path` change appeared under four releases. Passages in repair prompts are now cut to their own section, using the same splitter as the citation checker.
- **Pull-request numbers copied as citations** (`[#700]` → `[700]`): these are replaced by the section's passage.
  - **Uncited bullets:** a section regenerated from a single passage can only restate that passage, so its uncited bullets get that citation. The model had left 213 of 378 bullets uncited.

| Filler sections repaired | Before the three fixes | After |
|---|---|---|
| httpcore "list every release" (used to design it) | 35 of 35 | — |
| python-dotenv, 2 answers (exposed the three problems) | 65 of 84 | **82 of 84** |
| **httpcore, 3 answers never used for design or tuning** | — | **102 of 102** |

**Checking the repaired sections:**
- **Citations:** all 367 cited bullets in them pass the citation check. 8 bullets in sections built from several passages are left uncited.
- **By hand:** 16 random repaired sections were compared word for word with their source passages. All are correct, with no invented changes and none moved from a neighbouring release.

**Cost:** about one extra model call per 8 filler sections. A 45-release answer takes about 15 more minutes on a laptop CPU.

### Checking citations

**Why:** qwen2.5:7b often cites by position rather than content. It puts [1], [2], [3] under the 1st, 2nd and 3rd headings, whatever those passages say. It also moves a fact to a neighbouring heading. A citation is a claim to verify, not a fact.

**How:** after the answer is written, every cited sentence is compared with every passage it was given. This uses plain word overlap, with no extra model call; it takes milliseconds.
- **The score:** the share of the sentence's content words that the passage contains.
- **Supported:** a cited passage contains at least half of them.
- **Miscited:** no cited passage does, but another passage clearly does, and that one is named as the likely right source.
- **Unsupported:** no passage does. The sentence may be invented, or paraphrased too loosely to check.

The app shows the result under each answer. It's a single ✓ line when everything checks out, or a "Citation check" list of the sentences to verify. The CLI prints the same.

**Three rules, each added for a failure found in real answers:**
- **Numbers and codes must match:** "Python 3.6" is not supported by a passage that says 3.8, however many other words they share. The same goes for `#478`, `v2.11.8`, "Module C" and "2 weeks".
- **Only a passage's own section counts:**
  - **The problem:** a passage can run on into the next sections. The one for release 0.14.6 ends with "0.14.5 (January 18th, 2022)" and that release's changes, so a 0.14.5 change cited for 0.14.6 looked supported.
  - **The rule:** a passage is cut where another section of the same document begins.
  - **Exception 1:** its own sub-sections (a release's "Fixed") don't end it.
  - **Exception 2:** text it runs on into still counts for a sentence written under that section's heading.
- **A sentence that names a version may use that version's text:** "v2.11.8: Fix mypy plugin" may use the v2.11.8 text that a neighbouring passage runs on into.

**How it was evaluated:**
- **Answers that already existed:** saved benchmark answers, re-checked against the passages they were generated from. No answer was generated for this.
- **Hand-labeling:** every flag was read by hand, and so was a random sample of what it called supported.
- **Freezing:** the rules were fixed before the unseen sets. Set 2 was never used for any change.

| Set | Claims | Flags that are real errors | Wrong claims missed |
|---|---|---|---|
| Known-bad: two old httpcore answers with invented content (used to design the rules) | 66 | — | caught 35 of 36, 1 false alarm in 30 correct claims |
| Unseen set 1: 14 list answers | 172 | 12 of 14 | 0 in a sample of 40 |
| Unseen set 2: 11 list answers (no change made after seeing it) | 112 | **10 of 10** | 1 in a sample of 30 |

**What it found in answers that scored 100% on coverage:**
- **The student handbook answer:** probation, graduation and exam rules cite the lab-safety or grading passages: 5 sentences in one run and 6 in another.
- **orjson:** two option flags cite each other's passages.
- **Typer:** "FastAPI's little sibling" cites the Installation passage.

**Limits:**
- **No judgment of meaning:** a sentence that reuses a passage's words but reverses what it says would pass. A small inference model now checks for this too; see [Checking what a cited sentence means](#checking-what-a-cited-sentence-means).
- **Generic sentences can pass on shared words alone.** In the known-bad set, "the major version is incremented for backwards incompatible changes" shared "major", "version" and "changes" with the versioning passage.
- **The 2 false alarms on set 1:**
  - **Rich:** a summary of Rich's examples that the cited passage introduces under other words.
  - **pydantic:** a release change filed under a sub-heading whose release line carries extra link text.
- **Stricter thresholds:** at 0.6 it caught one more real error on the regular answers but added three false alarms on fair paraphrases ("brute force approach" for "I'm brute forcing"), so 0.5 stays.

The checker also flags filler. "No relevant information provided [1]" comes out unsupported in 88 of 88 cases.

### Reproducible list-answer benchmark

`eval/list_answers.py` runs the list questions end to end (retrieve, answer, repair filler) and scores:
- coverage of the expected items
- headings
- filler sections left
- citation check
- time

It runs with temperature 0, a fixed seed and `--cold` by default, so a rerun on the same machine and Ollama version gives the same answers.

**Why `--cold` is needed:**
- **A seed alone wasn't enough:** two seeded runs of the Typer README question differed in two sentences' wording.
- **Why:** the second run reused Ollama's cached copy of the prompt (80 s instead of 157 s), and computing it from cache gives slightly different numbers.
- **The fix:** `--cold` unloads the model after every call. Two cold runs were then identical character for character, and identical to the first, uncached, run.
- **The evidence:** `eval/results/determinism_*.md`.

```bash
# build the test documents first (eval/generalization/README.md), then one command per document set:
python -m eval.list_answers --cold --docs ../gen/docs --db ../gen/db --out list_answers_gen \
    --questions eval/generalization/q_lists.jsonl eval/generalization/q_lists_fresh.jsonl eval/generalization/q_lists_heldout.jsonl
python -m eval.list_answers --cold --docs ../pdf/docs --db ../pdf/db --out list_answers_pdf \
    --questions eval/generalization/q_pdf_lists.jsonl eval/generalization/q_pdf_lists_heldout.jsonl
python -m eval.list_answers --cold --docs data/docs/sample --db data/chroma_eval/sample --out list_answers_sample \
    --questions eval/questions_broad.jsonl
```

**Baseline (seed 42, temperature 0):** 12 public list questions, 5 used in design and 7 held out.
- **First run:** 11 were at 100%. Typer's "walk me through each part of the example upgrade" was at 67%, so the mean was 97.2%. This corrected the list-chooser results above, where that question showed 100% in one run, flagged there as possibly run-to-run variance.
- **After fixing the chooser's position bias (next section):** **all 12 at 100%**.
- **Citations:** 124 of 135 cited sentences pass the citation check. After the how-to citation change, the rerun gives 133 of 154; see [the how-to section](#how-to-answers-with-code-left-most-sentences-uncited). After [correcting wrong passage numbers](#correcting-wrong-passage-numbers), the rerun gives **167 of 172** (gen 113/117, PDF 29/30, sample 25/25), with coverage still 100%. On 1.1.1, after [rewriting sections no citation supports](#sections-no-citation-supports-rewritten-like-filler), it gives **160 of 165** (gen 106/110, PDF 29/30, sample 25/25), coverage still 100%. The count is lower although no answer got worse: charset-normalizer's Changelog section has 6 correct bullets instead of 13 (see that section's last part); `eval/results/list_answers_v111_{gen,pdf,sample}.md`.
- **Filler:** no answer has any left.
- **Time:** about 45 minutes.
- **Per-question tables:** `eval/results/list_answers_{gen,pdf,sample}.md`.

### The list chooser answered by position: a heading-name fallback

**The Typer 67%, investigated:**
- **Retrieval found both lists:** Typer's 7 top-level README sections, and the 3 parts of "Example upgrade" the question asks about.
- **The chooser answered "B" in both orders,** so it was picking a position, not a list. The two-order check correctly called that a disagreement and kept both lists.
- **The answer outline then mixed both lists.** The model filed "An example with two subcommands" under the heading "Example upgrade", so the scorer, which looks for the item's name, missed it.
- **The same thing happened to python-dotenv's use cases.**

**The fix:**
- **When the letters disagree,** the model is asked again in both orders, this time to answer with the list's heading (`choose_heading_prompt`). A heading can't be chosen by position.
- **The reply must match one heading exactly,** in full or by its last part ("Other Use Cases"), and both orders must agree.
- **Questions the letters already decide never reach the heading question,** so their picks can't change.

**Why not use the heading question alone:** on the 13 design questions it was worse than letters wherever letters already worked. It named "Serialize" for orjson's option flags, which identifies neither list, and gave a different heading in each order for the private modules question. As a fallback it only gets the cases letters can't decide.

| Chooser check | Result |
|---|---|
| 13 design questions | both stuck cases resolved correctly; the other 11 unchanged |
| **16 list questions not used for this** (7 public, 9 on private docs) | letters decided 11, all correct. Of the 5 that needed the fallback: **3 correct picks, 2 still undecided (both lists kept, as before), 0 wrong** |
| Reproducible rerun of the 9 package-doc list questions | Typer upgrade 67% → **100%**; python-dotenv use cases still 100%, now with exactly its 4 use cases. The **7 questions the letters decide reproduced the earlier answers character for character**, in a separate run on a later day |

### Run-to-run spread at the app's real setting

The benchmark above is reproducible on purpose: temperature 0 and a fixed seed. The app answers at temperature 0.1 with a random seed, so the same question can get a different answer each time. To measure how different, the 11 package-doc list questions were each answered 3 times at that setting (`--temperature 0.1 --seed none --runs 3`, about 2 h 45 min):

| Set | Answers | Coverage | Filler left | Citations supported |
|---|---|---|---|---|
| gen (9 questions) | 27 | **100% in every run** | 0 | 270/290 (93%) |
| PDF (2 questions) | 6 | **100% in every run** | 0 | 88/92 (96%) |

**Findings:**
- **The wording changes, the content doesn't.** No question got the same text 3 times, but every run named every expected item, with the same headings. For python-dotenv's use cases, the 3 answers differ only by a comma, a pair of backticks and one extra citation. orjson's FAQ question, which scored 100%, 80% and 60% across runs in an early version of list answers, now scores 100% in all 3.
- **Answer length varies more on open questions:** charset-normalizer's section descriptions ranged from 1,327 to 2,217 characters across runs, all with the same 11 headings.
- **One answer broke its links.** In 1 of 3 runs of "List every 2.14 release of pydantic", the model replaced all 15 GitHub pull-request links with passage numbers (`[#14136](https://12)`). The release list was complete and correct, but that run's citations fell to 1/9 supported, which is most of the gap to 100% on gen. A search of every saved benchmark answer found this in no other answer, including all fixed-seed runs. *(Fixed: see the next section.)*
- **Hand-checked:** the broken-links answer and all 3 python-dotenv answers in full; the rest by their per-run counts (headings, length, citations).

Per-question tables: `eval/results/list_answers_{gen,pdf}_t01.md`.

### Restoring links the model replaced with passage numbers

The answer clean-up already handled one form of this: links whose target was the prompt's passage tag (`[#14136](https://id="12")`) became their text plus a citation. The spread run showed a second form, the bare number (`[#14136](https://12)`), which a URL never is.

**The fix (`fix_leaked_id_links`):**
- **Both forms are recognised.** A target of only digits after `https://` is treated like the passage tag.
- **The real URL is put back** when the passages link that same text: the cited passage is searched first, then the others. If passages give different URLs for the text, none is guessed.
- **Otherwise the link becomes its text plus the citation**, as before. That happens, for example, with text extracted from a PDF, which usually loses its links.

**Replayed on every saved gen and PDF list answer** (44 answers, same retrieval, new clean-up):

| | Result |
|---|---|
| Answers changed | **1 of 44**: the broken pydantic answer; the other 43 are identical |
| That answer's links | all 15 restored, each to the pull request its number names (checked by hand and mechanically) |
| That answer's citations | 1/9 → **15/16** supported |
| Spread run totals with the fix | 358/382 → **372/389** cited sentences pass the check |

The fix is in the answer clean-up, so it doesn't need the model to behave. Cached answers from earlier versions are not reused (`CACHE_VERSION` 3).

### Model comparison: `llama3.2:3b` vs `qwen2.5:7b`

Both models were tested with the same retrieval (1000-character chunks, k=4, Concise mode). `qwen2.5:7b` judged every answer, and the private set was also **checked by hand** because a model judging its own answers can be biased. Every answer is saved to `eval/results/*_answers.jsonl` so the grading can be audited.

| Question set | Model | Correct (hand-checked) | Faithfulness (judge) | Avg. answer time |
|---|---|---|---|---|
| Sample docs, 12 questions | llama3.2:3b | 100% (judge) | 91.7% | 11.6 s |
| Sample docs, 12 questions | qwen2.5:7b | 100% (judge) | 100% | 29.3 s |
| Private 110 KB architecture docs, 8 questions | llama3.2:3b | **7 / 8** | 62.5% | 15.1 s |
| Private 110 KB architecture docs, 8 questions | qwen2.5:7b | **8 / 8** | 87.5% | 37.0 s |

**Findings:**
- **On the easy sample set, the models tie on correctness**, so harder, realistic documents were needed to tell them apart.
- **On the real docs, llama3.2:3b named the wrong owner for one module**, even though every retrieved passage named the right person. It also padded another answer with an unrelated name, and once cited a section heading instead of a passage number. qwen2.5:7b answered all 8 correctly, with clean citations.
- **The judge is imperfect:** it marked one of qwen's correct, well-cited answers as unfaithful. That's why the hand check matters.
- **Broad question in Detailed mode:** llama3.2:3b wrote 559 words but mixed data contracts into the module list. qwen2.5:7b wrote a cleaner 360-word answer with the correct owner and responsibilities for 8 of the 9 modules, but missed one module and repeated a generic "interactions" line.
- **Trade-off:** qwen2.5:7b is about 2.5x slower on CPU (about 4 tok/s vs 6–8 tok/s). Correctness matters more for a document assistant, so it is the default. The DocChat model picker switches to llama3.2:3b for speed.

### Stopping repetition loops

Answers are capped at 3,000 tokens (see "Reliability" in the README), but at ~3 tokens/s on a laptop CPU the cap alone still means ~15 minutes of repeated text. So the answer is also watched as it streams.

- **The rule:** once citation numbers are ignored, the answer stops when its last lines are one block of 1–30 lines repeated 3 times in a row. A note is added saying why, and the stream is closed, which makes Ollama cancel the generation (checked in its log).
- **Checked on every saved benchmark answer:** all 124 were replayed in small chunks, the way tokens stream. It stopped exactly the 3 runaways and none of the other 121, including filler answers that repeat one bullet under 39 different headings. The 8.8-hour answer now stops after 4,700 characters instead of 345,000.
- **The margin, honestly:**
  - **Why 3 copies:** with 2 copies in a row, it would also cut two normal answers whose example code has a similar block twice.
  - **Inside one line** (added later): a loop such as "2, 2, 2, ..." never ends its line, so one ran for 16 minutes, to the length limit. Now an answer is also stopped when the last 300 characters of an unfinished line are one piece of up to 100 characters repeated. Of 23,237 texts in the result files, this stops only that answer.
  - **Counting on** (added later): asked for an average, the model listed part numbers up to KX-477, of a table that ends at KX-169, for 18 minutes. Now an answer is also stopped after 100 numbers in a row that go up by one with the same text between them. Of 23,535 texts, this stops only that answer. It still takes about 5 minutes to get there, because a real list may hold dozens of codes in a row.
  - **What gets lost:** one stopped answer (a single line repeated about 48 times) had later recovered and listed the releases. Stopping loses that part, a trade-off for never showing a long loop.

### Very long lists: whole changelogs

**The problem:** "List every release" over a changelog with 35–48 releases. The context budget for passages (20,000 characters) holds about 30 releases, and two things went wrong:
- **Retrieval picked sub-lists:** for pydantic, two releases' "What's Changed" lists (New Features, Fixes, …) ranked above the changelog itself, so only 17–33% of the releases reached the model.
- **The model skipped what it was given:** charset-normalizer had 35 releases with passages; the answer wrote 11 and skipped all 24 of the 3.x releases at the top (57% coverage).

**The changes:**
- **A list the hits spread across:** when one candidate list has hits in at least 4 of its sub-sections and one of the two picked lists sits inside it, it replaces the second pick. Unrelated lists are never swapped in (the first version of this rule did that in 4 questions, including python-dotenv's use cases, and was narrowed).
- **A closing note:** items of the answered list that had no passages in the context are named from the document's headings under "Also in this list, without details", so the answer says what it left out instead of looking complete.
- **Skipped sections are written afterwards,** from their own passages, and inserted in document order. This only runs when the answer clearly follows the list: at least 3 headings, and most of them, must be exact item names. A looser check matched orjson's FAQ answer (one heading, "Questions") and Typer's example steps.
- **Copied sections are repaired:** in pydantic's answer the model copied one release's three bullets, citation and all, under 13 other releases that had passages of their own. A section whose body is word for word another section's body is now regenerated like filler. The citation checker also missed those bullets, because they were written "- [22] Text" with the citation first; it now reads that form.
- **Filler detection** also catches placeholder bullets like "- [Not applicable for this version]".

None of these rules changes any of the 12 suite answers: the spread rule leaves their retrieval unchanged, and the repair rules don't fire on any saved answer except the long-list ones.

| Check | Before | After |
|---|---|---|
| Retrieved coverage, 41 list questions over 4 document sets | 87.2% | **95.7%** (6 better, 0 worse; thresholds 3–5 give the same result) |
| charset-normalizer, "List every release" (35 of 46 releases fit) | 57% | **100%** of headings; the 24 skipped 3.x releases were written and each checked against the document; the 11 that didn't fit are named in the note; 49 of 57 citations check out (the 8 that don't are in sections the model wrote in its first pass) |
| httpcore (PDF), "What are all the versions" | 85% retrieved | **100%**, 0 filler, **88 of 88** citations check out |
| pydantic, "What are all the versions" | 17% retrieved | **100%**, 0 filler, **47 of 55** citations check out; the 13 copied sections now each have their own release's changes; the 17 releases that didn't fit are named in the note |

All answers are cold and seeded (`--cold`, seed 42, temperature 0); the before numbers come from the same questions on the earlier code. Results are in `eval/results/long_lists_{gen,pdf,pyd}.md`. The pydantic row in `long_lists_gen` is the answer with the copied sections, before that repair; `long_lists_pyd` is the rerun after it.

**Still imperfect in the pydantic answer:** the chooser picked the README's top-level list, which in that file holds both the README sections and the releases. So the answer also has 8 headings such as "Installation" and "Help", and the note names a "New Contributors" sub-heading as if it were a release. Nothing is made up, but a person would have left those out.

**Tried and reverted:**
- **A yes/no question per list,** for when the chooser can't decide: in every undecided case the model said yes to both lists or no to both, so it never decided anything.
- **Completing the outer list** when the two candidates are nested (the whole changelog and one release's "Added / Fixed"): right for "every release in the changelog", wrong for questions like Typer's "each part of the example upgrade", where the inner list is the answer. The document's structure can't tell these apart; only the question's wording can.

**The limit this left:** across 12 phrasings of whole-changelog questions, the chooser decided 7 (all correctly) and stayed undecided on 5, all of them nested lists. When it's undecided, both lists are kept, and filler repair still runs, but the note and the skipped-section repair don't, because it isn't clear which list the answer should complete. The next section closes most of that gap with the question's wording.

### Undecided between nested lists: the question's wording decides

**The rule** (`nested_pick`, used only when the chooser is undecided and one list sits inside the other): take the item of the outer list that holds the inner list (a release such as `[1.1.0]`).
- **The question names that item** (its version code, or at least half its words): the inner list is meant.
- **The question names a code the outer list's heading doesn't have** ("List all the changes in httpcore 1.0.0", when 1.0.0 isn't the item): still undecided, because the question asks about something specific that wasn't found.
- **Otherwise** the outer list: the question asks about the list as a whole.

The inner list's own heading doesn't count. "What's Changed" sits under every pydantic release, so "what changed in each release" doesn't name one.

**Measured only on what the chooser leaves undecided** (cold, seed 42, temperature 0):

| Question set | Undecided by the chooser | Decided by the rule |
|---|---|---|
| 12 whole-changelog phrasings (used to design it) | 5, all nested | **5 of 5 correct** (the outer list) |
| 11 held-out list questions (8 Markdown, 3 PDF) | 3, all nested | **2 correct** (the outer list); "List all the changes in httpcore 1.0.0" stays undecided, as it should |
| 23 benchmark questions | 0 | nothing changes |
| 10 questions on private documents | 1, not nested | nothing changes |

**End to end:** 7 whole-changelog questions the rule now decides were answered in full (pydantic, python-dotenv, httpcore PDF). The rule picked the whole changelog in all 7, with 94–100% coverage and the "Also in this list, without details" note where releases didn't fit. Hand-checking them found one answer with invented sections, which led to the next section. Results are in `eval/results/nested_lists_{gen,pdf}.md` (the answers before that fix).

**Chooser mistakes the rule can't fix,** seen on the held-out questions, all on questions the chooser does decide (the rule never overrides it):
- "Summarize each release in the python-dotenv changelog" got one release's sub-list (`[1.1.0]`) instead of the changelog.
- Two questions about pydantic v2.14.4 and v2.14.3 got another release's sub-list.

### Sections no citation supports (rewritten like filler)

**What happened:** in the httpcore answer to "List every release in the changelog", qwen2.5:7b wrote one bullet under each of the 28 newest releases: "This is the latest version as of April 24th, 2025 [1]", with a different date each time. That's invented. The passages it was shown held every one of those releases' real changes, and the two other httpcore phrasings used them. The filler detector missed it because none of its patterns says "nothing here". The citation checker flagged all 28.

**The fix, without a new phrase list:** a section where at least one sentence was checked and none is supported (`rag.citations.failed_sections`) is regenerated by the same repair as filler. One condition guards against the checker's own mistakes (it uses word overlap): the new text replaces the old only if at least one of its sentences passes the check.

**Flagged in saved answers** (detection only): 27 sections in the httpcore answer and 10 in python-dotenv's. In the earlier benchmark answers, most flag 0, and none flags more than 5.

**Replayed on every saved answer it flags** (the same stored first pass, then the new repair):

| Answer | Sections rewritten | Citations supported, before → after |
|---|---|---|
| httpcore PDF, "List every release in the changelog" (used to design it) | 27 | 28/68 → **93/106** |
| python-dotenv, "List every release in the changelog" | 10 | 57/86 → **74/84** |
| pydantic, "List every release in the changelog" | 4 (1 by this rule; 3 were copies of each other) | 77/79 → 78/79 |
| httpcore PDF, "Which releases does the changelog list?" | 1 | 94/104 → 95/104 |
| pydantic, "List every 2.14 release" (benchmark, and the same answer in one run at 0.1) | 1 | 20/21 → **22/22** |
| pydantic, "List every 2.14 release", another run at 0.1 (the one with broken links) | 5 | 1/9 → **20/20** |
| annotated-types, "Describe each constraint type" (run at 0.1) | 1 | 13/14 → **16/16** |
| charset-normalizer, "Describe each top-level section" (run at 0.1) | 2 | 14/17 → **22/24** |

**Checked by hand, every rewritten section against its passages:**
- **httpcore:** the 27 invented bullets are now each release's real changes.
- **python-dotenv:** the 10 sections keep the same changes with the right passage numbers. The old ones were off by one or two, and some pointed past the last passage. One old section (0.7.1) also listed two of 0.7.0's changes, and the rewrite dropped them.
- **pydantic:** a section that said "I don't know" now has its release's changes.
- **Nothing invented** in any rewrite. Three python-dotenv bullets carry leftover pull-request markers like `([#60])`, which are harmless.

**Cost:** about one extra model call per 8 flagged sections, and none for answers whose citations check out. The 27 httpcore sections took 10 minutes.

**Fresh end-to-end run** of the same 7 questions with both fixes (cold, seed 42, temperature 0; `eval/results/nested_lists_fixed_{gen,pdf}.md`):

| Question | Before the fix | Fresh run |
|---|---|---|
| httpcore PDF, "List every release in the changelog" | 28/68 | **93/106** |
| httpcore PDF, "Which releases does the changelog list?" | 94/104 | **95/95** |
| python-dotenv, "List every release in the changelog" | 57/86 | **84/87** |
| the 4 other answers (pydantic ×3, httpcore "what changed") | unchanged | unchanged |

Coverage is unchanged, at 94–100%. The rewritten sections were compared with the documents again: the httpcore rewrites match the replay word for word, and nothing is invented in any of them. Two of the 7 first drafts (python-dotenv's, and httpcore's "Which releases") differ from the earlier run despite the same seed, so this run isn't an exact replay of the earlier one. In python-dotenv's, the differences are mostly corrected passage numbers. In httpcore's "Which releases", 6 releases lost bullets copied from a neighbouring release.

**Not covered:**
- **An invented sentence that shares its section's words passes:** one "This is the latest version as of November 11th, 2021 [1]" is left in the httpcore answer, under 0.14.0. Its passage contains that release's date and the word "version", so word overlap passes it and the section is never flagged. A rule for sentences that only restate their heading would catch it, but this is its only known case, so it's left as a known limit rather than tuned to one sentence.
- **Wrong passage numbers in a section where at least one sentence is right** are left to the existing number correction, which fixes only certain cases.

**A rewrite given another section's passages (found after 1.1.0, fixed in 1.1.1):** rerunning the 12-question benchmark on 1.1.0 gave 161 of 166 supported citations, about the same as before. Checking the 6 changed answers by hand found a regression the count hid:
- **Typer, "Walk me through each part of the example upgrade":** the correct section "An example with two subcommands" was replaced by sentences about the earlier "Run it" example. They passed the check (9/10, up from 8/9) because they really are in the passages they cite; they're just the wrong section's.
- **charset-normalizer:** the Changelog section came out with 6 correct bullets instead of 13 (`eval/results/list_answers_v11_*`).

Running both questions on 1.0.0 and on 1.1.0 again reproduced each version's answer, so it wasn't run-to-run variance.

**First fix, tried and reverted:** judge sections after citation numbers are corrected, as the final answer is. Typer and charset-normalizer were back to their 1.0 answers, but two of the gains above went (`eval/results/nested_lists_reverted_*`): python-dotenv 84/87 → 74/84, and httpcore "Which releases" 95/95 → 84/105, with 0.17.0 missing and the 0.17.x releases' changes shifted one release down. Those drafts put a release's changes under its neighbour's heading, and correction can renumber a citation but can't move a sentence, so the sections were no longer flagged.

**The real cause:** a section to rewrite is matched to its list item by heading, and the first match was taken. Items from both candidate lists are searched, and "An example with two subcommands" also contains "example", the README's outer section, whose passages are the "Run it" ones. Now an exact heading match wins, then the most specific (longest) one (`rag.citations.best_heading_match`). Sections are judged on the draft again.

**Rerun of the 4 affected questions** (`eval/results/four_v111_{gen,pdf}.md`), checked by hand against the documents:

| Question | 1.1.0 | Judged after correction (reverted) | 1.1.1 |
|---|---|---|---|
| Typer, example upgrade | 9/10, wrong section | 8/9 | **8/9, correct section** |
| charset-normalizer, top-level sections | 23/24 | 30/31 | 23/24 (same answer as 1.1.0) |
| python-dotenv, every release | 84/87 | 74/84 | **86/87** |
| httpcore PDF, "Which releases" | 95/95 | 84/105 | **95/95** (same answer as 1.1.0) |

- **python-dotenv:** 0.10.2 now lists all 4 of its changes, each correct. 0.10.0 lost "Drop Python 3.3 support", and in 0.6.0 one thank-you name came out as a passage number ("Thanks [44]"). The other 8 changed sections differ only in formatting.
- **The full 12-question benchmark on 1.1.1** gives 160 of 165. 11 answers are identical to 1.1.0, and Typer's is the corrected one.

**Lesson:** a rising citation count isn't proof of a better answer. Sentences from the wrong section still pass a check that only asks whether the cited passage contains them, so changed answers are read, not only counted.

**Still not covered:** charset-normalizer's "💼 For Enterprise" section is flagged on the draft, although its citations pass once their numbers are corrected. Rewriting it changes which sections are repaired together, and the Changelog section (which the draft skipped, so it's written by the repair) comes out with 6 correct bullets of 13. Nothing in it is wrong, but it's less complete.

**Traced after 1.1.1:** the question was rerun on 1.1.1 with every repair input logged (flagged sections, the draft, each repair call's passages):

| How it was run | Draft's Changelog | Repair call that writes it | Bullets |
|---|---|---|---|
| `--cold`, alone (the benchmark's setting) | skipped | together with "For Enterprise" (passages 1–5, 8–10, 18, 19) | **6**, the answer identical to the benchmark's |
| warm cache, alone | one vague sentence, flagged | Changelog alone | **13** |
| warm cache, right after the Typer question | skipped | Changelog alone | **3** |

- **With `--cold`, the question order doesn't matter:** run alone, the answer is identical to the benchmark's character for character. The 13 → 6 is the mechanism described above: in 1.1.x "For Enterprise" is flagged, so it's repaired in the same call as the Changelog, and that call writes less. In 1.0.0 nothing flagged "For Enterprise".
- **The warm runs show how fragile this one call is:** with the cached prompt left from an earlier request, the same Changelog-only call wrote 13 bullets or 3. The app runs warm, so in the app this section's length varies too.
- All 22 bullets across the runs are correct. No version is complete either: the changelog has 35 releases, and 13 bullets cover two of them.

A rule to make this one call write more (requiring every passage to be covered, say) would be tuned to a single section whose answers are all correct, so none was added. A top-level summary of a long changelog stays a known limit: correct, but its length varies.

**A check for answers that got shorter** (`eval/compare_answers.py`). The citation check scores what an answer says, not what it leaves out, so this went unnoticed until answers were read. The script compares two benchmark runs section by section and flags every section that went missing, lost list items, or kept less than 60% of its words. Run on the saved results, it flagged 4 sections:

| Runs compared | Section flagged | Read by hand |
|---|---|---|
| 1.0.0 → 1.1.1, generated docs | charset-normalizer Changelog, 13 → 6 items | shorter, as traced above (repaired together with another section) |
| 1.0.0 → 1.1.1, PDFs | Rich "Textual", 17 → 8 words | same fact, reworded |
| 1.0.0 → 1.1.1, sample | handbook "Academic Standing", 4 → 3 items | two bullets merged, nothing lost |
| 1.1.0 → 1.1.1, generated docs | Typer "An example with two subcommands", 4 → 3 items | the 1.1.1 fix: the 4 were the wrong section's |

The thresholds weren't adjusted to clear the 3 harmless flags. The script's job is to show which sections to read, and here that's 4 sections instead of every changed answer. It exits with status 1 when it flags anything, so it can gate a release check.

### How-to answers with code left most sentences uncited

**Found while recording the README demo:** "How do I load variables from a .env file with python-dotenv?" got a correct, well-structured answer with code, and 0 of 10 passages cited. The benchmarks had no how-to questions, so this was never measured.

**Measured** on 12 how-to questions over the demo library (python-dotenv, Typer, orjson, httpcore): 6 to find the cause, 6 held out to test the fix, plus 3 factual questions as controls. One seeded answer each, counting the sentences outside code that carry a citation.

**Why it happened:**
- **Citations moved off the text:** the model put a step's citation on its own line after the code block ("[6]"), or as a footer ("Passage id: [9]"). The step itself was left uncited, so the citation checker had nothing to check.
- **No citations at all** in some answers. The citation rule's only example was a short fact ("a GPA of 3.0 [2]"), not a step or a code example.

**The fix:**
- **The citation rule now says** steps and code examples are facts too, and that citations go inside the sentences, not in a list at the end.
- **That made the model cite inside the code** ("pip install python-dotenv [1]", "load_dotenv()  # ... [6]"), which breaks code a user copies. So after the answer is written, citations at the end of a code line, and citation lines right after a block, are moved to the last sentence before the block (`move_code_citations`). Only real passage ids move, and only after a word or comment, never after "=", "(" or ",", so code such as `x = [1]` is untouched. Replayed on every saved answer, it changed only the how-to answers.

| How-to answers | Sentences with a citation |
|---|---|
| 6 questions used to find the cause | 11% (8 of 73) → **41%** (23 of 56) |
| **6 held-out questions** | 15% (8 of 53) → **37%** (17 of 46); citations that check out 3 → 8 |

**Honest limits:**
- **Most how-to sentences are still uncited.** Adding citations automatically by word overlap was not done: it would attribute sentences the model never attributed.
- **One control answer got worse:** for "Which Python versions does orjson support?" the new answer invented "Python 3.95" (it mixed in Rust 1.95). The citation checker flagged all three of its claims. With one sample per question, it can't be told apart from run-to-run variation.
- **The rule is in every prompt,** so the 12-question list benchmark was rerun with it (cold, seed 42, temperature 0):
  - **Coverage is unchanged:** all 12 at 100%, and no filler left. Time is about the same, 45 minutes.
  - **More sentences are cited, and a smaller share pass the check:** 133 of 154 (86%), compared with 124 of 135 (92%) before.
  - **Checked by hand,** the 21 that fail are not invented facts:
    - **15 name the right fact but give the wrong passage number.** The checker finds the right passage for each. Ten of them are in the student-handbook answer, which cited one passage for a whole section's facts.
    - **6 are paraphrases the word-overlap check can't confirm.** Each one is true in the document: charset-normalizer's percentile table, its `-n`/`-m` flags and its "brute forcing" line; Rich's examples list; httpcore's status, headers and content.
  - **The saved answers in `eval/results/list_answers_*` were later replaced** by the run with re-ranking ([next section](#cross-encoder-re-ranking)).

### Cross-encoder re-ranking

**What it does:** hybrid search returns its top 20. A cross-encoder reads the question and each passage *together*, scores how well the passage answers it, and re-orders them. Embeddings compare two vectors computed separately, so they can't do this. A section whose heading carries the exact code asked about ("0.10.0", "D13") stays first, because that match is certain and a model score is not. The model runs on CPU with onnxruntime and tokenizers, which Chroma already installs (`rag/rerank.py`).

**How it was chosen (dev set only):** 30 precise questions about third-party docs (`q_precise.jsonl`). Two models and three pool sizes were compared, k=10:

| Re-ranker | Pool | hit@1 | hit@10 | MRR | Added time per question |
|---|---|---|---|---|---|
| none (hybrid) | — | 0.667 | 0.900 | 0.764 | — |
| `ms-marco-MiniLM-L-6-v2` (22M, ~91 MB) | 10 | 0.733 | 0.900 | 0.796 | ~0.6 s |
| `ms-marco-MiniLM-L-6-v2` | **20** | **0.767** | **0.967** | **0.833** | **~1.5 s** |
| `ms-marco-MiniLM-L-6-v2` | 50 | 0.767 | 0.900 | 0.823 | ~3.8 s |
| `bge-reranker-base` (278M, int8, ~280 MB) | 20 | 0.700 | 0.933 | 0.797 | ~4.7 s |
| `bge-reranker-base` | 50 | 0.700 | 0.933 | 0.797 | ~14 s |

MiniLM with a pool of 20 was frozen as the default before any other set was run. The larger model was weaker here, and 3–9× slower.

**Checked on sets not used for the choice:**

| Question set | Questions | hit@1 | MRR | hit@4 and hit@10 |
|---|---|---|---|---|
| PDF precise questions | 17 | 0.706 → **0.941** | 0.833 → 0.971 | 100% → 100% |
| Sample handbook | 12 | 0.917 → **1.000** | 0.958 → 1.000 | 100% → 100% |
| Private docs, held-out questions | 20 | 0.850 → **0.950** | 0.908 → 0.975 | 100% → 100% |
| Private docs, original questions | 8 | 1.000 → 0.875 | 1.000 → 0.938 | 100% → 100% |
| **All** | **57** | **48 → 54** first | | unchanged |

**What it got wrong:**
- **On the private set:** "who owns the Backend API module" now ranks a second document's team-ownership section first. That section answers the question too. The passage the benchmark expects moved to rank 2.
- **On the dev set,** 5 questions moved up to rank 1 and 2 moved down:
  - A dotenv question went from rank 1 to 5, behind the "File format" section.
  - charset-normalizer's "98 % accuracy" passage fell out of the top 10. This is a real miss.
- **With concise answers (k=4),** that miss costs one dev question at hit@4: 0.900 → 0.867.

**List questions:** the list step looks at the same 20 candidates, so only their order changes. Across 19 list questions, retrieved coverage stayed the same on 17. On the httpcore changelog PDF it went up, 74% → 79%.
- **The one exception went 100% → 50%, and was a false alarm.** Without re-ranking, the "New Contributors" text came from **v2.12.1's** section, a different release, and the coverage check only matches strings. Neither ranking retrieves v2.14.0's own "New Contributors".

**End to end (12 list questions, cold, seed 42):**
- **Coverage stays at 12 of 12 at 100%,** and no filler is left.
- **Citations:** 149 of 171 cited sentences pass the check (87%), compared with 133 of 154 (86%) without re-ranking.
- **The 22 that fail were checked by hand,** and none is an invented fact:
  - **20 give the right fact with the wrong passage number.** In the handbook answer, the model cited each section's own number as the passage id: section 5, "Attendance", cites [5].
  - **2 are true paraphrases** the checker can't confirm: Typer's `--formal` flag, and pydantic's Python 3.15 support.
- **Time:** about 56 minutes, up from 45. Most of the extra is the filler repair below (pydantic: 685 s), plus a longer charset-normalizer answer.

**Three defects this run exposed, fixed in general form:**
- **Filler that names a code:** with the re-ranked passages, the pydantic 2.14 answer wrote "No specific 2.14 release mentioned" under 7 of 8 releases. The filler pattern allowed only plain words in that phrase, so "2.14" slipped through, and the benchmark's own filler count said 0.
  - **The fix:** the pattern now allows codes.
  - **Copies with different citations:** a body repeated under **3 or more** sections now counts as copied even when each copy cites a different passage. At 2, it doesn't: orjson's `OPT_SERIALIZE_DATACLASS` and `OPT_SERIALIZE_UUID` really are both "deprecated, no effect in version 3".
  - **Replayed on every saved answer,** it flags only this one.
  - **The limit:** a real pair is missed. The saved pydantic changelog answer copies v2.11.5's fixes under v2.11.7.
- **Links pointing at the passage tag:** repairing those 7 sections, the model wrote GitHub links as `[#14136](https://id="12")`, borrowing the prompt's `<passage id="12">`. Such a link is never a real URL, so it now becomes `#14136 [12]`. With that, the repaired answer passes 20 of 21 citations, and the last one is true.
- **The benchmark's own coverage check:** the handbook answer wrote "Grading System" for "3. Grading System" and was scored 0%, though all 8 sections were there. A list item's leading number is now optional.

**The setting:** `RAG_RERANK` (`minilm`, `bge` or `off`) and `RAG_RERANK_POOL`, plus a "Re-rank results" switch in the app. The model is downloaded once on first use. If that fails, for example when offline, search keeps the hybrid ranking and says so.

**Results:** `eval/results/rerank_*.md` (retrieval) and `eval/results/list_answers_*.md` (end to end).

### Incremental re-indexing and the answer cache

**Before:** adding or editing one file re-embedded the whole library, about 4 minutes for 9 files. Asking the same question again cost the full 1–5 minutes again.

**Incremental re-indexing** (`RAGPipeline.update`, used by the app and by `python -m rag ingest`):
- **Fingerprints:** each file is fingerprinted by a hash of its bytes, stored with its passages.
- **What gets processed:** new and edited files are chunked and embedded, removed files are dropped, and the rest is kept.
- **Why it equals a rebuild:** chunking never looks across files (tiny sections borrow context only from their own file), so updating file by file gives the same index as a full rebuild.
- **Safe on failure:** every embedding is computed before the index is touched, as with a full rebuild, so a failure halfway leaves the index as it was.
- **Rebuilt in full instead:**
  - an index built with another embedding model, which is now recorded with the index;
  - an index from before fingerprints were stored.

Measured on a copy of the 9 third-party documents (Ollama `nomic-embed-text`, laptop CPU):

| Step | Time | Passages embedded |
|---|---|---|
| Full build, 9 files | 248.5 s | 777 |
| Update, nothing changed | 0.1 s | 0 |
| Update, 1 file edited (python-dotenv.md) | **25.9 s** | 85 |
| Update, 1 PDF added (httpcore guide) | **18.9 s** | 85 |
| Update, 1 file removed | 0.1 s | 0 |
| Full rebuild of the resulting 9 files | 244.2 s | 798 |

**Checked against a fresh full build of the same files:**
- **Identical index:** the same 798 chunk ids, the same text and metadata, and an embedding difference of 0.0.
- **Retrieval:** on the 30 dev questions, the top 10 was identical on 29 questions in the first comparison. Three more rounds were identical on all 30, comparing both indexes and the same index twice.
  - **The one difference didn't come from the index,** whose contents are identical. Most likely it came from Ollama's query embedding on that call.

**The answer cache** (`rag/cache.py`, SQLite next to the index):
- **The key:**
  - the question, with case and spacing ignored;
  - the model and every answer setting (mode, k, search, re-ranking, temperature, seed, list settings);
  - a fingerprint of the indexed files.
- **Invalidation:** editing, adding or removing any document changes the fingerprint, so no saved answer outlives the documents it came from.
- **What a cache hit shows:**
  - **In the app:** "⚡ Saved answer from … (it took 116s)", with a **Regenerate** button.
  - **In the CLI:** a note, plus a `--no-cache` flag.
- **Size limit:** the newest 500 answers are kept.

| Same question asked again | Time |
|---|---|
| App, detailed answer | 116 s → **under 4 s** (the page redraw) |
| CLI, concise answer, different case and spacing | 24 s → 3.2 s (mostly Python start-up); the lookup itself is 56 ms |

**A bug the tests missed at first:** `AnswerCache` has `__len__`, so an *empty* cache is falsy in Python. Every `if pipeline.cache:` skipped saving the first answer, so the cache never filled. The unit tests used the cache directly and passed. The real CLI run showed no "Saved answer". A test now asks twice through the CLI and checks that the model ran once.

**Limits:**
- **Only exact repeats are served:** a reworded question is answered again.
- **The app's default temperature is 0.1,** so a fresh answer can differ a little from the saved one. Regenerate gives a new sample.

### Correcting wrong passage numbers

**Before:** the citation checker flagged a sentence as *miscited* when another passage said it, but the answer kept the wrong number. In the re-ranking run, wrong numbers were 20 of the 22 failed citations.

**The 30 miscited sentences in the saved answers (20 dev, 10 held out), sorted by hand:**
- **The section's position used as the passage id:** the handbook answer cited section "5. Attendance" as [5] and "6. Examinations" as [6].
- **Swapped ids:** two neighbouring orjson FAQ answers cite each other's passage.
- **One passage cited for a whole section:** Typer, Rich's "Textual" section, pydantic releases.
- **Off by one release:** charset-normalizer facts written under the wrong release. Here the number is right for the fact, and the *fact* is in the wrong place, so a new number would hide the error.
- **Partial matches:** the sentence adds words no passage has.

**The rule** (`check_citations` sets `fix`, `correct_citations` applies it) replaces a miscited number only when the choice is unique:
- **Under a heading:** exactly one retrieved passage from that heading's section contains every content word of the sentence (a score of 1.0). The heading's ordinal and link markup are ignored, so "### 5. Attendance" matches "Handbook > 5. Attendance".
- **Without a heading:** exactly one retrieved passage supports the sentence at all, and it does so completely (after 1.13.0, from a score of 0.75: see [below](#one-ordinary-word-too-many)).
- **Otherwise the flag stays:** a fact under the wrong heading, two equally good passages, or a partial match.
- **The new number replaces all of the sentence's citations,** since the sentence came from that one passage.

It runs after the answer is written, in the CLI, the app and `RAGPipeline.generate`. The app shows "N citation numbers corrected", with each change on hover. The CLI lists them. Saved answers from before the fix aren't served again (`CACHE_VERSION` 2).

**Replayed on the 30** (with the first rule): it corrects 20, and all 20 are right by hand: the 10 handbook sentences, both orjson swaps, 3 Typer steps, Tidelift, the Textual sentence and 3 pydantic sentences. It keeps the other 10, which is right for each: the off-by-one releases, the pydantic v2.11.7 copies, the partial matches, "CLI" written under Installation, and one sentence two passages support equally.

**These 30 were looked at while writing the rule,** so a fresh test was run: **32 new answers** (17 PDF questions, 12 handbook questions, 3 new list questions; seed 42) that no part of the rule had seen.

| Fresh answers | Before | After |
|---|---|---|
| Cited sentences that pass the check | 112 of 145 (77%) | **134 of 145 (92%)** |
| Miscited | 30 | 8 |
| Numbers corrected, right by hand | | **22 of 22** |

- **Where the 22 are:**
  - **19 in one PDF answer** that listed nine httpcore releases and cited them in reverse order: [9] for 0.16.3, [8] for 0.16.2, down to [1].
  - **3 in the Typer example-upgrade answer,** which cited a later step for the first one.
- **The 8 kept are all partial matches,** where the best passage scores below 1.0:
  - **No heading:** 5 sentences (0.80–0.93). One of them has 3 passages that each support it in part.
  - **Under a heading:** 3. One is a PDF typo the model corrected: the passage says "us UNIX domain sockets", the answer "use". The other two are a reworded httpcore change and a Typer sentence that adds details.
- **What it doesn't fix:** the PDF answer with 19 corrections answered "Where can I find the list of changes between pandas releases?" with httpcore's changelog. Its numbers are right now, but the answer is about the wrong project. That's a relevance failure, not a citation one.

**Results:** `tests/test_citations.py` has the cases (corrected, misplaced, two candidates, partial, no heading).

### Lists from a document the question isn't about

**Found by the fresh run above:** "Where can I find the list of changes between pandas releases?" was answered with httpcore's changelog, nine releases with citations.
- **The cause:** the word "list" made it a list question.
  - **The normal top 10 were all from the pandas guide,** and they contain the answer: the changes are listed on GitHub.
  - **List selection looks at the top 20,** and that pool included httpcore passages. httpcore's changelog was the most list-like section, so it was expanded and dominated the context.

**The rule:** a list is expanded only from a document the normal search found, its top k (`LISTS_FROM_FOUND_DOCUMENTS`).

**Checked before keeping it:**
- **Replayed on every list question,** public and private, at k=10 and k=4: the pandas question is the only one at k=10 whose picked list came from a document outside the top k.
- **Retrieved list coverage is unchanged on all 4 sets,** private included, at both k. At k=4 the context shrinks on two sets: the handbook questions no longer bring in the lab-safety document's list, and the reverse.
- **The list benchmark's answers can't change:** at k=10 its retrieved passages are identical with and without the rule, and answers are seeded.
- **The pandas question now** gets a one-line answer that the changes are on GitHub, from the right passage. The citation number is wrong, and the correction above leaves it, because 8 pandas passages partly match the sentence. The checker still names the right passage.

**On 12 new list questions written for this,** about documents that may lack the list asked for:
- **Fixed:** "List all the pandas versions and what each one changed" no longer brings in httpcore's changelog.
- **Unchanged and fine:** 9 of them. One was answered in full: "What changed in each Rich release?" still expands httpcore's changelog as a second list, because the chooser couldn't decide. The answer stays on Rich: it summarizes the Rich guide's sections, which have no release notes, and doesn't borrow any httpcore release.
- **Still wrong: "List every fsspec release."** The fsspec document has no releases, so the normal search itself returns 5 httpcore changelog passages, and the answer lists httpcore's releases as if they were fsspec's. The rule can't help when the other document is among the normal results. *(Fixed by the second rule below.)*

**A second rule for that case** (`LISTS_NAMED_ELSEWHERE_DROPPED`): drop a list whose document never mentions a word of the question that names another found document. A document's name words come from its file name and title. The httpcore guide never says "fsspec", and "fsspec" names `fsspec-plain.pdf`.
- **The first version was too strict,** and the new questions showed it:
  - "What are all the rules for exams?" and "List every rule about exams" lost the handbook's list.
  - The cause: "rules" names `lab-safety-rules.md`, and the handbook never uses the word "rule", though its Examinations section has the exam rules.
- **So the top result decides:** a list from the document of the first search result is always kept. When the name words and the search disagree, the search is the better evidence. With that:
  - "List every rule about exams" keeps the handbook list.
  - "What are all the rules for exams?" still loses it, because the search ranks `lab-safety-rules.md` first.
- **Measured on every list question,** public and private, at k=10 and k=4:
  - **No change:** the 14 gen-set and 10 private list questions.
  - **Changed, all correctly:** the two sample-set benchmark questions drop the other document's list (the handbook question loses lab safety, and the reverse).
  - **Coverage:** retrieved coverage is unchanged on every set.
- **The sample list benchmark,** re-run because its retrieval changed:
  - **Coverage:** still 100%.
  - **Citations:** 25 of 25 pass, against 14 of 24 in the saved result. That saved result predates the citation-number correction, so most of this gain comes from the correction, not from this rule.
- **End to end on the questions it changes** (seed 42):

| Question | Before | After |
|---|---|---|
| List every fsspec release. | httpcore's releases presented as fsspec's | "no explicit mentions of specific fsspec releases" |
| List every section of the fsspec document. | Rich's and pandas' sections expanded | fsspec's own 8 parts, 7 of 8 citations pass |
| What are all the rules for exams? (handbook list dropped) | | The handbook's Examinations rules, 3 of 3 citations pass: the normal results still hold the handbook's passages |

- **The limit that remains:** the rule depends on documents having distinct names. A question that names a project only in passing ("lists like pandas has") would drop a list it should keep, unless that document is the top result.

### Where the time goes, and a smaller model

**Profiled** (`eval/profile_answer.py`, results in `eval/results/profile_{gen,sample}.json`): every model call and retrieval step of 3 of the slowest benchmark questions and one ordinary question, warm (the app's setting), temperature 0, seed 42.

| Question | Total | Retrieval and re-ranking | Model reading the prompt | Model writing |
|---|---|---|---|---|
| orjson option flags (6,300-token prompt) | 343 s | 6 s | **187 s (55%)** | 137 s (40%) |
| charset-normalizer sections | 389 s | 8 s | **159 s (41%)** | 220 s (57%) |
| pydantic 2.14 releases | 420 s | 5 s | **169 s (40%)** | 246 s (59%) |
| "What is the attendance policy?" | 83 s | 4 s | **54 s (65%)** | 22 s (27%) |

- **Everything outside the model takes seconds:** search, re-ranking, the two list-chooser calls (10–20 s) and the citation checks.
- **Reading the prompt is as slow as writing:** about 35–40 tokens/s on this CPU, so a list prompt takes 2–3 minutes before the first word appears. The app already streams the answer, so the wait users feel is mostly this.
- **The repair is a second full call when it runs:** 132 s for charset-normalizer, 213 s for pydantic.

**Ollama's thread and batch settings don't help** (`eval/results/ollama_threads_{1,2}.json`, the same 2,100-token prompt each time, a fresh first line so no cached prompt is reused). Default settings ranged from 29.9 to 38.6 tokens/s across 4 runs; 8 threads gave 29.4–39.7, batch sizes 256 and 1024 gave 37.0–42.0 in single runs. Only 4 threads was clearly worse (26.8). The spread between runs of the same setting is larger than any difference between settings, so nothing was changed.

**A smaller model, `qwen2.5:3b`, on the 12-question benchmark** (`--cold`, seed 42, temperature 0; `eval/results/list_answers_3b_*`):

| | qwen2.5:7b (1.1.1) | qwen2.5:3b |
|---|---|---|
| Total time, 12 questions | 58 min | **25 min** |
| Questions at 100% coverage | **12 of 12** | 7 of 12 (orjson types 75%, orjson FAQ 80%, Typer README 29%, python-dotenv 25%, charset-normalizer 10%) |
| Cited sentences passing the check | **160 of 165** | 91 of 103, and 4 answers cite nothing |

Read by hand, the 3b answers fail in ways the list handling can't repair:
- **It ignores the answer format:** 6 answers have no section headings, so the outline and repair steps have nothing to work on. The orjson option flags came back as 14 bare names with no descriptions.
- **It loops:** the charset-normalizer answer repeats the same benchmark percentiles until it stops, and never reaches the other 10 sections.
- **It drops whole sections:** the Typer README answer covers 2 of 7.

Some answers are fine: the student handbook answer is complete and correct, only formatted as bullets instead of headings. But a model that halves the time and loses 5 of 12 list answers isn't a trade worth making, so `qwen2.5:7b` stays the default. The model picker in DocChat still offers any installed model.
### Checking what a cited sentence means

**Why:** the citation check compares words, not meaning (see [Checking citations](#checking-citations)). "`Lt(x)` means greater than `x`" or "'h2' is now strictly required" uses only words its passage contains, so it passed, although the passage says "less than" and "optional". That was the check's main documented limit.

**How:** a small natural-language-inference model reads a passage and a sentence together and says whether the passage entails it, contradicts it or neither. `cross-encoder/nli-deberta-v3-xsmall` (22M parameters, int8 ONNX, ~87 MB) runs on the CPU through onnxruntime, like the re-ranker. `nli-deberta-v3-small` (173 MB) was compared too.

**The data** (`eval/entailment_check.py`, no LLM calls):
- **Real sentences:** all 1,123 distinct cited sentences of 15 saved benchmark answer files (qwen2.5:7b and 3b, temperature 0 and 0.1, before and after the 1.1.0 repairs), each with the passages its answer was written from. The current check reproduces every saved verdict, so these are the same passages.
- **Hand labels:** a random sample of 160 sentences (120 the word check accepts, 40 it flags), each read against its cited passage before any model score was looked at (`eval/entailment_labels.jsonl`).
- **Meaning-changing edits:** 526 sentences the word check accepts, edited to say something false while keeping their words: a negation ("is" → "is not"), an antonym ("optional" → "required") or another version number from the same passage. The word check accepts every one, by construction. In a random sample of 36, 34 were clearly false; 2 were borderline ("Last, install `uv`…", "fixing fewer regressions").
- **Split:** the model, the input and the threshold were chosen on the dev documents (httpcore, Rich, orjson, annotated-types, the student handbook). pydantic, python-dotenv, charset-normalizer and Typer were held out and measured once.

**What failed first: giving the model the whole passage.** It called a changelog bullet copied word for word a contradiction of its own list: "Increase the allowable HTTP header size to 100kB." against a passage containing exactly that line got 0.91. Full-precision weights did the same, so quantization wasn't the cause. Short imperative bullets and lists are far from the everyday sentences these models are trained on. Requiring entailment instead of no contradiction was worse: paraphrases and bullets mostly get "neutral". Three-line windows helped but still flagged 8% of correct sentences. The larger model flagged more correct sentences and caught fewer edits.

**The rule:** the model is given only the span of the cited passages the sentence copies: the 1–3 consecutive lines or sentences with the highest word overlap (`citations.best_span`). A sentence the word check accepts is marked "contradicted" when the model gives that span a contradiction probability of at least 0.7. On dev, 0.5–0.9 gave nearly the same results.

| | Dev: best span (the rule) | Dev: whole passage | Held-out: best span | Held-out: whole passage |
|---|---|---|---|---|
| Edits caught | **222 of 269** (83%) | 212 of 269 | **202 of 257** (79%) | 183 of 257 |
| – negations | 100 of 102 | 100 of 102 | 78 of 82 | 76 of 82 |
| – antonyms | 88 of 121 | 87 of 121 | 93 of 97 | 88 of 97 |
| – version swaps | 34 of 46 | 25 of 46 | 31 of 78 | 19 of 78 |
| Real sentences the word check accepts, flagged | **2 of 538** | 59 of 538 | **0 of 457** | 20 of 457 |
| Hand-labeled correct sentences flagged | 0 of 59 | 5 of 59 | 0 of 60 | 1 of 60 |

The 2 false flags are both correct sentences: "`Timezone` can be used with `None` to express that a naive datetime is allowed" (the passage: "`Annotated[datetime, Timezone(None)]` must be a naive datetime") and "Run `python -m pip install rich` to install".

**Later finding:** in ordinary answers most of its flags are false, see [False warnings on right answers](#false-warnings-on-right-answers).

**What it changes in real answers: nothing yet.** On the 12 current benchmark answers it flags no sentence, so the citation check stays at 160 of 165. Of the 120 labeled sentences the word check accepts, only 1 was wrong, and that one adds a detail ("and failed connections") rather than reversing one, which a contradiction check doesn't look for. qwen2.5:7b copies its passages closely, so the measured value is a safety net for the case the word check was blind to, at no measured cost in false alarms on held-out documents.

**Where it runs:** only in the check shown with an answer (the app, the CLI and the benchmark report). Section repair and citation correction keep the word check alone, so answers are generated exactly as before. The model loads in about 5 s the first time, then checks a benchmark answer in 0.2–1.3 s. If it can't be downloaded, the word check runs alone, with a warning. `RAG_ENTAILMENT=0` turns it off.

**Limits:**
- **Version swaps:** only 40–74% are caught. A different number in an otherwise identical line is often read as "neutral".
- **Invented sentences that contradict nothing still pass:** "This is the latest version as of November 11th, 2021" isn't contradicted by its passage. It just isn't there, and the word check let it through because the date is.
- **The edits are synthetic:** they test the blind spot directly, but real reversals by the model were not found in the saved answers, so how often it fires in use is unknown.

### Follow-up questions

**Why:** in a conversation, the second question often leans on the first: "Which Python version does it require?" after "What is httpcore?". Searched as typed, "it" matches nothing, and the passage about httpcore's Python version may not be found.

**Test set:** `eval/followups.jsonl`, 36 two-turn conversations about public documents (the third-party and PDF sets of the generalization test, plus the sample handbook). Each has the earlier question, the follow-up, a standalone version written by hand and the text the right passage contains. 28 are follow-ups; 8 are topic switches ("standalone"): the next question is about something else, and must keep working. They are split before any tuning: 16 development conversations (python-dotenv, orjson, Rich, fsspec) and 20 held-out ones on other documents (httpcore, Typer, tqdm, numpy licenses, charset-normalizer, pydantic, annotated-types, pandas), measured once.

The first version of the set was too easy: the follow-ups still named their subject, so 11 of 13 were found at rank 1 as typed. It was rewritten so follow-ups leave the subject out, the way people ask, before anything was built or measured on it.

**Four ways to search** (`python eval/followup_check.py <set> <docs> <db> <dev|heldout>`):
- **raw:** the follow-up as typed.
- **concat:** the previous question pasted in front of it.
- **rewrite:** the chat model (qwen2.5:7b, temperature 0) rewrites the follow-up into a standalone question from the last 3 earlier questions, and is told to return a self-contained question unchanged. This is what the app does.
- **standalone:** the hand-written standalone question, as a reference.

**Development (16 conversations), three prompt versions:**
1. A plain prompt fixed pronouns but rarely filled in a missing subject ("How do I auto-format the code?" after a question about fsspec stayed as it was).
2. Asking it to add the library, tool or document the conversation is about fixed that. But it swapped topics once: "Which command prints the python-dotenv variables in JSON format?", after a question about orjson, became "...the orjson variables...". It also copied the prompt's example into answers ("...at the library").
3. The example was removed, and a **guard** was added that doesn't depend on the prompt: a rewrite may add words and replace reference words ("it", "they", "there"), but must keep every other word the user typed (compared after stemming). Otherwise the question is searched as typed. This is a rule about what a rewrite is allowed to do, not a fix for one case: a rewrite that drops or replaces the user's own words is no longer the user's question.

Expected passage in the top 5, version 3:

| Development | raw | concat | rewrite | standalone |
|---|---|---|---|---|
| 12 follow-ups | 10 | 11 | 11 | 11 |
| 4 topic switches | 4 | 3 | 4 | 4 |

**Held-out (20 conversations), measured once with version 3:**

| Held-out | raw | concat | rewrite | standalone |
|---|---|---|---|---|
| 16 follow-ups, in the top 5 | 12 | 15 | **15** | 14 |
| 16 follow-ups, at rank 1 | 10 | 11 | **12** | 13 |
| 4 topic switches, in the top 5 | 4 | 3 | **4** | 4 |

Pasting the previous question in front finds as many follow-ups, but it breaks a topic switch: "What version constraint should I put in requirements.txt for orjson?" after a question about httpcore fell to rank 6, because httpcore's words pull the search toward httpcore. The rewrite left all 8 topic switches working, in both splits. Results: `eval/results/followups_dev_1.6.0.jsonl` and `followups_heldout_1.6.0.jsonl`, with each searched question.

**Reading the rewrites by hand** (held-out): most are what a person would write ("Which async backends does httpcore support?"). The misses:
- **A detail is carried over:** "What's the default maximum interval between display refreshes?" after a question about tqdm in CI became "...for tqdm in CI jobs?". The extra words pulled the search away, and it was the one follow-up the rewrite didn't find (the hand-written question only reached rank 9).
- **The wrong subject:** "And the GCC runtime library shipped with it?" after a question about numpy's OpenBLAS became "...shipped with OpenBLAS" (numpy was meant). It was still found at rank 1. A topic switch to tqdm, asked after a question about Typer, got "for typer-slim" added; the guard allows added words, and it was still found at rank 1.
- **A formatting slip:** one rewrite kept the "- " bullet the prompt uses to list earlier questions. Bullets are now stripped. This doesn't change the search, which ignores punctuation, so the held-out set was not rerun.

**In the app** (public PDF set): "Does Rich work in Jupyter notebooks?" then "What is the minimum Python version?" was searched as "What is the minimum Python version required for Jupyter notebooks?". The passage "Rich requires Python 3.8 or later" was found and cited, but the answer reasoned about Jupyter, because the rewritten question is also the one answered. The app shows "Searched for: ..." under the question, so a wrong rewrite is visible and can be rephrased.

**Cost:** one model call of up to 80 tokens per question after the first: 6–10 s on the laptop CPU (median 7 s on development, 8 s on held-out). The first question of a conversation, and `RAG_FOLLOWUPS=0`, skip it. The rewrite uses the same context size as answers, so Ollama doesn't reload the model.

**Limits:**
- Only the earlier **questions** are used, not the answers. A follow-up about something only the answer mentioned ("What does the second option do?") isn't resolved. (Changed in 1.7.0, see [Follow-ups that refer to the answer](#follow-ups-that-refer-to-the-answer).)
- The collections are small (4–10 documents), so a follow-up as typed is often found anyway: 12 of 16 held-out follow-ups. The gain is larger when the subject's name is what separates the right passage from similar ones (httpcore's Python version: not retrieved as typed, rank 2 rewritten; pandas' list of changes: not retrieved, rank 1).
- 36 conversations; the numbers are evidence, not guarantees.

### Follow-ups that refer to the answer

**Why:** two limits of the first version. The rewrite saw only the earlier questions, so "What does the last one do?" after an answer listing three orjson options had nothing to resolve. And the rewritten question was also the one answered, so a wrong rewrite steered the answer: "What is the minimum Python version?" after a question about Rich in Jupyter was searched, and answered, as "...for Jupyter notebooks".

**What changed:**
- **The rewrite sees the start of the last answer:** up to 600 characters, with citations, code and markup removed, under the earlier questions. The prompt now also asks it to replace a reference to an item of the answer ("the second one") with that item's name.
- **The guard lets those references go:** a rewrite must keep the user's words, except words that point back at the conversation. "last", "first" to "tenth", "former", "latter", "previous" and "above" joined "it" and "they". Without this, every rewrite of "What does the last one do?" dropped "last" and was rejected, so giving the rewrite the answer changed nothing at first (development, before this fix: 21 of 23 found either way).
- **The answer model sees the conversation:** a rewritten follow-up is answered from the passages found with the rewrite, but the prompt shows the earlier questions and the question as typed ("answer this one"), with the searched question as a hint. A question that wasn't rewritten is answered exactly as before. A follow-up's saved answer is keyed on its conversation too.

**Test set:** 14 conversations were added to `eval/followups.jsonl`: 12 whose follow-up only makes sense with the previous answer ("Why should I be careful with the last one?"), with the answer written by hand from the documents, and 2 topic switches after an answer. 6 + 1 are development (orjson, python-dotenv, Rich, fsspec), 6 + 1 held out (httpcore, Typer, pandas, annotated-types). The 36 earlier conversations got the answer qwen2.5:7b gave to their first question (concise mode, seed 7), mistakes included: one says orjson doesn't support JSON Lines, one is a refusal. In the app the rewrite always sees a real answer.

**The 20 earlier held-out conversations were already measured once, for 1.6.0.** Here they only check that nothing got worse. The new held-out rows were run once, after the design was fixed on development.

**Search** (expected passage in the top 5; `python -m eval.followup_check`):

| | as typed | previous question pasted | rewrite from questions (1.6.0) | rewrite from questions + answer | hand-written |
|---|---|---|---|---|---|
| Development, 23 conversations | 19 | 20 | 20 | **22** | 22 |
| of which 6 refer to the answer | 4 | 5 | 5 | **6** | 6 |
| Held-out, 16 earlier follow-ups | 12 | 15 | 15 | **15** | 14 |
| Held-out, 6 that refer to the answer | 5 | 4 | 4 | **5** | 6 |
| Held-out, 5 topic switches | 5 | 4 | 5 | **5** | 5 |

On development, "What does the last one do exactly?" became "What does the OPT_UTC_Z option do exactly in orjson?" and went from not found to rank 1. On held-out the gain is one conversation over the 1.6.0 rewrite and none over searching as typed: these collections are small, so a reference like "the last one" often still finds its passage through the question's other words. Two held-out rewrites went wrong: "How do I use the third one without negotiating it first?" (HTTP/2 prior knowledge) became "How do I use http2 without negotiating it first?", which missed its passage, and "What does the second one provide?" (python-dateutil) became "What does pandas provide?".

**Answers** (concise mode, every rewritten follow-up, read by hand; right = answers what was asked, correctly):

| | Development (19) | Held-out (21) |
|---|---|---|
| A: the rewritten question only (1.6.0) | 16 | 19 |
| B: conversation, without the searched question | 17 | 19 |
| C: conversation + the searched question as a hint (used) | **19** | 19 |

- **A** fails when the rewrite is wrong: it answered about Jupyter instead of Rich, refused after a garbled rewrite, and hedged on "Where should we gather during a fire evacuation at the library?" (the rewrite added "at the library").
- **B** fails on references to the answer: it can't see the answer, so "the second function" became `load_dotenv` instead of `dotenv_values`, and "the second one" became NumPy, the first item.
- **C** got every development answer right. On held-out it tied: both misses come from the two wrong rewrites above. In one of them A's refusal was better: the HTTP/2 prior-knowledge passage wasn't retrieved, A said it didn't know, and C answered "install the http2 extra", which the passages don't support.

Results: `eval/results/followups_dev.jsonl`, `followups_heldout.jsonl` (search) and `followups_answers_dev.jsonl`, `followups_answers_heldout.jsonl` (the three answers to each rewritten follow-up).

**Cost:** the answer adds about 150 tokens to the rewrite prompt: median 7.0 s → 9.7 s per follow-up on held-out. (The development run was slower overall, 12 → 16 s, with the laptop under load.) The answer prompt grows by the earlier questions, a few dozen tokens.

**Limits:**
- Only the start of the **last** answer is used. A reference to an earlier answer, or to an item past the first 600 characters of a long answer, isn't resolved. (Changed after 1.12.0, see [Follow-ups about a long list or an older answer](#follow-ups-about-a-long-list-or-an-older-answer).)
- The rewrite can still pick the wrong item (2 of 6 held-out references). The answer model then answers what was searched, and the "Searched for: ..." line is how the user notices.
- 50 conversations, 40 answers per variant read by hand by one person; the held-out difference between the variants is zero, so the answer gain rests on 19 development follow-ups.

### A smaller model for the rewrite

**Why:** rewriting a follow-up is a short task, and qwen2.5:7b takes 6–16 s for it on the laptop CPU. `RAG_REWRITE_MODEL` now picks the model that rewrites; empty (the default) means the answer model.

**Search** (development only, same 23 conversations and measure as above; `RAG_REWRITE_MODEL=qwen2.5:3b python -m eval.followup_check ...`):

| | rewrite by qwen2.5:7b | rewrite by qwen2.5:3b |
|---|---|---|
| Expected passage in the top 5 | **22** of 23 | 21 of 23 |
| 12 follow-ups / 6 that refer to the answer / 5 topic switches | 11 / 6 / 5 | 10 / 6 / 5 |
| Median rewrite time in this run | 16.3 s | 6.0 s |

qwen2.5:3b often leaves out what the question is about: "What is the minimum Python version?" after a question about Rich stayed as it was and wasn't found (rank 1 with qwen2.5:7b). It resolved every reference to the answer that qwen2.5:7b did ("the last one" became `OPT_UTC_Z`).

**End to end** (rewrite, search, concise answer, as in the app; `python -m eval.followup_timing`, 4 development follow-ups, the two settings alternating, seed 7; the warm second round):

| | rewrite (median) | follow-up total (median) | 4 follow-ups |
|---|---|---|---|
| qwen2.5:7b rewrites | 9.1 s | 44.7 s | 172 s |
| qwen2.5:3b rewrites | 2.9 s | 41.9 s | 161 s (−7%) |

Switching between the two models costs nothing here: both fit in memory, and an answer of the same length took the same time after either rewrite (25.7 s vs 26.8 s, 18.7 s vs 18.7 s). The saving is the rewrite itself, 6–9 s per follow-up; the other two answers came out longer after the smaller model's rewrites. A first run while another heavy job used the CPU looked like the opposite (the smaller model slower overall), so it was rerun on an idle laptop.

**Decision:** the default stays qwen2.5:7b. The saving is 6–9 s of 35–50 s per follow-up, and it costs one conversation in 23 on development, one whose answer would then be about the wrong thing. `RAG_REWRITE_MODEL=qwen2.5:3b` is there for anyone who wants the speed. Nothing was tuned on these results, so the held-out conversations weren't used.

Results: `eval/results/followups_dev_qwen2.5-3b.jsonl` (search) and `eval/results/followups_timing.jsonl` (both rounds).

### FAQ items written as bold lines: not worth a chunking change yet

**The idea (from the roadmap):** list handling expands a section's sub-sections, so items written inside a section's text, such as FAQ questions as bold lines, get no help. Making a standalone bold line a sub-heading would change how every document is chunked: every index rebuilt and every list benchmark rerun.

**How common it is:** the READMEs of 141 installed Python packages were searched for standalone bold lines. Only one uses them for FAQ items: sqlglot, 6 questions under `## FAQ`. Two more use bold lines as small headings (torch: "**Common**"; watchdog's changelog: "**Other Changes**"); the orjson FAQ in the benchmark already uses headings.

**How DocChat does on it now** (sqlglot's README indexed alone; "What are all the questions in sqlglot's FAQ?", detailed mode, seed 7):
- All 6 FAQ items are covered, each with its answer; 5 of 6 bullets name the question, and the first gives only its answer.
- Since FAQ has no sub-sections, the list that got expanded was the whole README: 27 passages, 17 of them from unrelated sections. The answer stayed on the FAQ because the FAQ's passages ranked first.

**Decision:** not built. One real case can't be split into development and held-out, and the cost (re-indexing, hours of list benchmarks) is high for a pattern found in 1 of 141 documents. Worth revisiting with a set of FAQ-heavy documents, where the waste of expanding the whole document would show more. Answer: `eval/results/faq_sqlglot_answer.txt`.

### Faster answers: shorter prompts and loading the models early

"Where the time goes" found that reading the prompt is 40–65% of an answer's time. This work tried to make that wait shorter without changing what the model sees. Measured with `eval/compact_check.py`: warm, temperature 0, seed 42, answer cache off, both variants of each question run back to back in alternating order.

**What didn't help:**
- **A smaller context window (`num_ctx` 4096 instead of 8192):** read and wrote at the same speed. A different `num_ctx` also makes Ollama reload the model (8–10 s), so it isn't worth a separate setting per mode.
- **Ordering passages so Ollama reuses its cached prompt:** Ollama reuses the start of the previous prompt, and the same passages with a new question were read in 2.3 s instead of 24.3 s. But follow-ups share few passages with the previous turn (0.4 of 4 in concise mode, 1.8 of 10 in detailed), and almost never at the start, so there is little to reuse.

**Where prompt tokens go to waste** (28 real prompts): each passage starts with its section path, and the passage's first line often repeats it (about 6% of the tokens). Lines already shown in an earlier passage, from overlapping chunks and from sections borrowed by short passages, are another 14%.

**Shorter prompts** (`rag.prompts.compact_texts`): the repeated header line is dropped, and a run of lines already shown in an earlier passage is replaced by a note such as "(… 5 lines repeated from passage 3 …)" when it is at least 80 characters long. Shorter repeats stay, since the note would save little. Passage numbers don't change, and the citation check still compares against the full passages. List answers and repairs keep the full passages, because they ask for every item of a section. (List answers changed after 1.12.0, see [Faster list answers: only the chosen list, without borrowed text](#faster-list-answers-only-the-chosen-list-without-borrowed-text).) `RAG_COMPACT_PROMPT=0` turns it off.

**Development** (`eval/generalization/q_precise.jsonl` and `q_ood.jsonl`, 33 questions on the generalization corpus; `eval/results/compact_dev.jsonl`):

| | Concise: full | Concise: shorter | Detailed: full | Detailed: shorter |
|---|---|---|---|---|
| Prompt tokens (mean) | 1,123 | 1,003 (−11%) | 2,679 | 2,264 (−15%) |
| Reading the prompt (mean) | 25.4 s | 19.2 s | 44.5 s | 36.1 s |
| Whole answer (mean) | 35.8 s | **30.8 s (−14%)** | 83.1 s | **65.3 s (−21%)** |
| Expected fact in a cited passage | 22 of 33 | 23 of 33 | 25 of 33 | 25 of 33 |
| Cited sentences passing the check | 37 of 40 | 35 of 38 | 60 of 81 | 57 of 71 |

**Held-out, measured once** (17 PDF questions, `q_pdf_precise.jsonl` on the generated PDFs, and the 12 student handbook questions, `eval/questions.jsonl` on `data/docs/sample`; `eval/results/compact_heldout_{pdf,sample}.jsonl`):

| | Concise: full | Concise: shorter | Detailed: full | Detailed: shorter |
|---|---|---|---|---|
| PDFs: prompt tokens | 1,117 | 961 (−14%) | 2,431 | 1,958 (−19%) |
| PDFs: whole answer | 46.8 s | **38.8 s (−17%)** | 93.2 s | **82.9 s (−11%)** |
| PDFs: expected fact cited | 16 of 17 | 17 of 17 | 13 of 17 | 14 of 17 |
| PDFs: sentences passing | 19 of 22 | 20 of 21 | 21 of 27 | 25 of 31 |
| Handbook: prompt tokens | 1,009 | 780 (−23%) | 2,223 | 1,702 (−23%) |
| Handbook: whole answer | 30.4 s | **25.7 s (−15%)** | 54.6 s | **40.0 s (−27%)** |
| Handbook: expected fact cited | 11 of 12 | 12 of 12 | 11 of 12 | 12 of 12 |
| Handbook: sentences passing | 13 of 14 | 13 of 13 | 19 of 22 | 18 of 21 |

The handbook's full detailed answers include one that the citation check sent back for a repair (14 model calls against 12), so its −27% overstates the saving. The medians, 52.3 s against 39.2 s, still differ by a quarter.

**Read by hand:** every question where the two variants disagreed on whether the expected fact was cited, 5 on development and 6 held-out.
- **Better with the shorter prompt:** the full prompt answered "How do I say a datetime must be naive?" with an unrelated orjson option. The shorter one gave the right answer, `Annotated[datetime, Timezone(None)]`.
- **Slightly worse:** "Does orjson output a str or bytes?" (detailed) is right both ways (bytes), but the shorter one adds a muddled sentence about deserialization.
- **The other 9 are correct both ways.** The difference is only which passage got cited or how a phrase is worded. For example, the handbook's 12-credit-hour limit is cited as passage 3 in one answer and passage 1 in the other.

**Loading the models early:** the first question used to wait for the answer model (about 10 s), the embedding model, the re-ranker and the meaning-check model. The app now loads them in the background as soon as it starts (`RAGPipeline.warm_up`, 27 s on this laptop), at the same `num_ctx` as the answers so Ollama doesn't load the model again. It also asks Ollama to keep the models loaded for 30 minutes instead of its default 5 (`RAG_KEEP_ALIVE`), so a pause to read an answer doesn't mean waiting for the load again.

**Decision:** shorter prompts are on by default. On held-out questions they cut answer time by 11–27% with the same or better citations, and the one slightly worse answer read by hand was still correct.

### Follow-ups about a long list or an older answer

**Why:** the rewrite saw only the first 600 characters of the last answer, as running text. "The sixth one" of a long list was often past the cut, or miscounted, and "the third dependency you named" two questions ago couldn't be resolved at all.

**What changed**, only for questions that point back at an answer ("the second one", "the last option", "you mentioned"):
- **A list answer is shown as its numbered items.** The items are the answer's headings, or else its outermost bullets or numbers, each cut so that they all fit.
- **Code does the counting.** With numbered items in front of it, the model still read "the second to last one" as the wrong option, so the prompt now says which item the phrase means.
- **The answers to the two questions before the last one are shown too**, up to 250 characters each or as an outline.
- **The guard lets pointing phrases go.** It rejected correct rewrites for dropping "you listed earlier", or "dependency" in "the third dependency". Every other word the user typed must still be kept.

**Other follow-ups keep the released prompt, character for character.** The first version used the new wording for every follow-up, and one earlier development conversation got worse: "Which command prints the variables in JSON format?" no longer had its subject filled in (rank 3 to 6). With the final version, 42 of the 50 earlier conversations get an identical prompt. The other 8 were rerun: 7 are in the top 5, as before.

**Test set:** `eval/followups_items.jsonl`, 32 new conversations, written and split before any change. 14 are development (orjson, python-dotenv, Rich, fsspec) and 18 held out (Typer, tqdm, annotated-types, charset-normalizer, pandas, httpcore). The answers are written by hand from the documents, in the style of the model's. Each conversation names the item a correct rewrite must mention ("resolved"), because in collections this small a search often finds the passage without it.

**Held-out, measured once** (`python -m eval.followup_items_check`):

| | 1.12.0 | now |
|---|---|---|
| Resolved: item of a list answer (8) | 4 | **8** |
| Resolved: item of an older answer (6) | 0 | **5** |
| Topic switches left alone (4) | 4 | 4 |
| Expected passage in the top 5 (the 14 references) | 8 | **12** |
| Median time per rewrite | 11.3 s | 11.7 s |

Searching those 14 as typed finds 9, and the hand-written questions find 12. On development, the references resolved went from 4 to 9 of 11.

**Reading the rewrites:**
- **The one miss:** "In your first answer, what can go wrong with the last constraint when numbers are very large?" stayed almost as typed. That answer listed its constraints in a sentence, so there were no items to count.
- **Right item, passage not found:** "What exactly does shellingham detect?" is what was asked, but its passage wasn't retrieved. Searched as typed, it was at rank 1.
- **Right but clumsy:** "What do I have to install to use Supports async backends?" copies the item's text. It was found at rank 1.

**Limits:**
- Items in a sentence ("NumPy, python-dateutil and tzdata") are left to the model, which still miscounts sometimes: "the second one" of that list became NumPy. (Changed, see the next section.)
- Only the last 3 questions and their answers are considered. On the command line, `--after` takes questions only, so there are no answers to point at.
- One person wrote the conversations and the code, and 18 held-out conversations are few. These numbers measure the rewrite and the search, not the final answers.

Results: `eval/results/followups_items_{dev,heldout}.jsonl`, and the same names ending in `_1.12.0` for the version before.

### Items listed in a sentence

"pandas requires NumPy, python-dateutil and tzdata": now "What does the second one provide?" is about python-dateutil. `rag/series.py` finds the items in the sentence, counts them, and the rewrite prompt says which one is meant, as it did before for bulleted lists.

`eval/followup_sentences.py`: 8 conversations to work with and 22 held out, written before the code. A rewrite is right if it names the item that is meant and none of the others, or leaves a question alone that points at none ("the first train to the airport").

| 22 held-out conversations | Before | Now |
|---|---|---|
| Right item named | 14 (13 when repeated) | **22** |

**Real answers made it stricter.** I wrote the 22 answers myself, and the first version found the item in all of them. In 2,162 real answers from earlier evaluations, it also took "Rain barrels are welcome and may hold up to 500 litres" for a list of two. Now two things only count as a list when they are names, are announced as a pair, or the question says "the latter".
Half-sentences, bare numbers, "I don't know" answers and answers with two lists never count. That leaves 174 instead of 568 answers with a list. I read a sample of about 40: some 4 still hold something that nobody would point at, such as "large, multi-dimensional arrays".

**Earlier conversations:** of 82, 72 get the same prompt as before. The other 10 were run again: the one that was wrong ("the second one" as NumPy) is right now, and the 9 others still name the right item. "How do I turn off rich globally to show nicely formatted errors?" is clumsy.

**Limits:** this measures which item the rewrite names, not the final answers (they are in the next section). A list in an older answer only counts when the question points back at it ("you mentioned earlier").

### Answers to follow-ups

The two sections before measure what is searched. `eval/followup_answers.py` replays a short conversation, answers its last question as the web app does, and I read every answer. The documents are made up so that the neighbour of the item that is meant has another value: a mix-up shows.

| Conversations | Before | Now |
|---|---|---|
| 22 held out, written before any change | 19 (18 when repeated) | **20** |
| 8 more with short wordings ("And the other one?", "How much is the last?"), written after the fix | 2 | **7** |

**What was wrong** was again the searched question, not the answer step. Once the right item is searched, its value is right too, although the answer model doesn't see the earlier answers. Changed:
- An ordinal at the end of the question ("And the second to last?") points at an item, also without "one".
- "The other one" is the one of two listed things that no later question named.
- "You can borrow books, films and board games": the first item is "books", not "You can borrow books".

**A fix that was dropped.** "Where do I put empty cartridges?", after a question about the library, was searched as "... at the city library?" and refused. (The refusal does quote the right sentence of the printer's document.) A check that searches such a question as typed solved it, and undid exactly the two wrong rewrites recorded in 82 earlier conversations.
But on 10 new conversations, 5 of them with a new topic, all 10 answers were right without it. With it, "How much does a ticket cost?" got "A lost ticket costs 20 euros" from another document, instead of a refusal.

**Still wrong:**
- "And the third?", when the list is two answers back. (Fixed, see the next section.)
- "And with a bicycle?" after the price of a ferry ticket: the bicycle's 4 euros are left out (it varies: right in two runs, wrong in most).
- "Do I need a deposit for the first one?": the model answers yes, although the document asks for an ID card there. This was one of the 7 conversations to work with (6 right, before and now).

**Limits:** I wrote the documents, the conversations and the code, and the sets are small. The earlier answers are fixed and well-formed; real ones are messier. Results: `eval/results/followup_answers.jsonl`.

### The last question again, about another item

"Which boats are there?" "How many people does Heron carry?" "And the third one?" The model often rewrote this as a question about the list, or repeated the last question with the old item. Now code does it: when a follow-up is nothing but an item, it repeats the last question with the name changed, "How many people does Gannet carry?" (`last_question_again` in `rag/followup.py`).
It only does so when an answer listed the items, and the last question names exactly one of them. The model isn't asked for a rewrite, so the search starts at once.

| Conversations (`eval/followup_answers.py`) | Before | Now |
|---|---|---|
| `same`: 10 written before this code was run on them | 4 | **10** |
| `older`: 12 that showed the problem, so not unseen | 9 | 11 |

**Tried first and dropped:** telling the model in the prompt which item is meant, as for lists in the last answer. On `older`, 8 answers were right with it, against 9 without.

**Unchanged:** the 22 held-out conversations (21 right this time, because the answer about the bicycle, which varies, was right), and the prompts of 82 earlier conversations.

**Limits:** a follow-up with more words goes to the model: "On which day is the second one taught?", asked after a question about something else, still fails. The new name is put in as it stands in the list, so the question can be clumsy ("On which day is drums taught?"). The command line's `--after` knows no answers, so nothing changes there.

### What is only said about a neighbour

"Do I need a certificate for the hedge trimmer?", when the document asks for one only for the chainsaw. On 14 such questions (`neighbours`), the model gave 4 flat answers like "No, it does not have to be returned with a full tank", where the document says nothing about it. A fifth was muddled: "Yes, you need a trailer for the cement mixer", asked about the ladder. With the meaning check on, as it is by default, all 4 flat answers carry a warning; the muddled one doesn't. So does 1 correct "no", about open fires on a pitch. Nothing was changed.

Results of both sections: `eval/results/followup_last_question.jsonl`.

### Faster list answers: only the chosen list, without borrowed text

**Why:** a list answer takes 2–6 minutes on a laptop CPU, and about half of that is the model reading the prompt. List prompts still held two kinds of text the answer doesn't need.

**What changed:**
- **Borrowed text is shown once** (`rag.prompts.list_texts`). A short section's passage runs on into the sections after it. In a list those sections have passages of their own, so the borrowed copy is cut, but only when every line of it is in a passage that is shown. The shortening used for ordinary answers could have replaced an item's *own* text with a "repeated from" note. `RAG_COMPACT_PROMPT=0` turns this off.
- **Only the chosen list's passages are shown** (`rag.lists.CHOSEN_LIST_ONLY`). When the list chooser picks one of the two candidate lists, the ordinary search results outside that list are now left out too. When it can't decide, everything stays.

**Measured** with `eval/list_speed.py`: temperature 0, seed 42, the variants of each question in rotating order. The model is unloaded and loaded again before each answer. A first run only sent an unrelated prompt in between, and one 3,105-token prompt was then "read" in 1 second from Ollama's cache, so that run was thrown away. The script now stops if a prompt is read that fast.

| | Development (12 benchmark questions) | Held-out, measured once (10 new questions) |
|---|---|---|
| Total time, before | 2,929 s | 1,821 s |
| Borrowed text cut | 2,522 s (−14%) | not run |
| **Chosen list only as well** | **2,251 s (−23%)** | **1,330 s (−27%)** |
| Reading the prompts | 1,374 → 927 s (−33%) | 1,077 → 606 s (−44%) |
| Writing | 1,552 → 1,323 s | 742 → 723 s |
| Questions at 100% coverage | 12 → 12 | 8 → 9 |
| Cited sentences passing the check | 152 of 155 → 163 of 166 | 98 of 103 → 117 of 123 |

The held-out questions (`eval/generalization/q_lists_speed_heldout.jsonl`) were written before any answer was generated, on the same documents as the benchmark. Time varies by question: from −60% (pydantic releases) to +9% (orjson's Serialize section), because a shorter prompt sometimes gets a longer answer.

**Read by hand, all 22 pairs:**
- **Better:** "List every 0.10 release of python-dotenv" was six broken lines such as "[12] - 2020-01-17", and is now all six releases with their changes.
- **Worse, and the citation check doesn't see it:** "List all the kinds of changes in charset-normalizer 2.1.0". Both candidate lists were other releases (2.0.1 and 2.0.7). Before, four of the six changes named were really from 2.1.0, from an ordinary search result. That result is now left out, and most of the changes listed are from 2.0.5–2.0.7. Every citation passes, because the passages do say it, about another release.
- **Slightly worse:** the httpcore guide's "Requirements" no longer says Python 3.8+ and describes a neighbouring section instead. charset-normalizer's unsupported Python versions are garbled. The pydantic releases and parts of the handbook have fewer details.
- **The rest** name the same items with similar detail.

**Limits:** when neither candidate list is the right one, the answer now depends on it entirely. (Fixed for questions that name one release, see [Questions about one release: its own list first](#questions-about-one-release-its-own-list-first).) Nothing was tuned after reading the held-out answers, so this case is left as it is. Each variant ran once per question.

Results: `eval/results/list_speed_{dev,heldout}.jsonl`.

### Questions about one release: its own list first

**Why:** "List all the kinds of changes in charset-normalizer 2.1.0" was answered with changes from 2.0.5–2.0.7 (see above). Two causes:
- **The right list was never offered.** The question names one release, so the code filter (for "every 2.14 release") leaves the changelog as it is. Every release's list reads "Added; Changed; Fixed", so similarity ranked 2.0.1 and 2.0.7 above 2.1.0.
- **A link's address counted as a name.** The heading `[2.1.1](…/compare/2.1.0...2.1.1)` contains "2.1.0", so it matched a question about 2.1.0.

**What changed** (`rag.lists.named_item_lists`, `NAMED_ITEM_FIRST`):
- When a code in a list question names exactly one item of a candidate list, and that item has 2+ sub-sections, the item's own list is offered first. The chooser still decides between it and the next best list.
- Link addresses are ignored when matching codes.
- A code naming several items ("every 2.14 release") works as before.

**Test set:** one question per release with 2+ sub-sections, in every changelog of the test corpora (charset-normalizer, pydantic, python-dotenv, the httpcore PDF): "List all the kinds of changes in httpcore 0.13.0." A release is any heading named by a version, with 2+ sub-sections, next to 2+ other headings named by versions. The questions (`eval/generalization/q_release_lists.jsonl`) were generated by that rule, not chosen by hand, and split by a hash of the question into 45 for development and 35 held out. The "before" runs used a copy of the code before the change. The held-out ones weren't read until the design was final.

| `python -m eval.release_lists` | Development, before | Development, after | **Held-out, before** | **Held-out, after** |
|---|---|---|---|---|
| The release's own list offered | 25 of 45 | 45 of 45 | 24 of 35 | **35 of 35** |
| The chooser picks it | 25 of 45 | 45 of 45 | 24 of 35 | **35 of 35** |

Every miss before the change was a list that was never offered.

**The 30 earlier list questions** (no model call; which lists each one is offered, old code against new): 27 are unchanged. The 3 that changed all improved:
- charset-normalizer 2.1.0 now gets 2.1.0's list.
- "Summarize every category of changes in pydantic v2.13.0" was offered the **pre-release** v2.13.0b1's list before, and now gets v2.13.0's.
- "Summarize every part of the pydantic v2.14.0 release notes" now gets the release itself (What's Changed and New Contributors), not only its "What's Changed" part.

**End to end:** The 2.1.0 question was answered again with the new code. Its answer names all 7 of 2.1.0's changes, against 4 before, and its 9 citations check out. It also adds 2 changes from other releases that sit in neighbouring passages: "Explicit support for Python 3.11" and "ASCII miss-detection on rare cases" (2.0.12). (Fixed: see [List answers keep to the chosen list's text](#list-answers-keep-to-the-chosen-lists-text).)

**Limits:** only questions that name an item by a code (a version, an ID) are helped. A release named in words ("the latest release") still depends on similarity. (Now handled for the newest and oldest release: see [Releases named by their place: "the latest release"](#releases-named-by-their-place-the-latest-release).)

Results: `eval/results/release_lists_{dev,heldout}.jsonl`, and the same names ending in `_1.12.0` for the code before.

### List answers keep to the chosen list's text

**Why:** after the fix above, the 2.1.0 answer still listed 2 changes from other releases. A passage is cut to a fixed size, so a short section's passage runs on into the sections after it: 2.1.0's "Removed" passage went on into its "Deprecated" and then into 2.0.12's "Fixed" and "Added". The model wrote those as 2.1.0's changes, with citations that check out, because the text really was in the passage it cited.

**What changed** (`rag.lists.run_on_paths`, `outside_list`, `RUN_ON_OUTSIDE_DROPPED`): once the chooser has picked a list, each passage's run-on parts are placed in the document. Each part is the next section, in document order, with that heading. A part outside the chosen list is left out of the passages the answer model reads. The stored passages, the citation checks and the source cards are unchanged. A part that can't be placed is kept.

**Measured with no model** (`python -m eval.run_on_text`): for each of the 80 questions about one release (the set above), the passages the answer gets once that release's list is chosen. It counts how many of their lines come from no section of the release. Here a section's text means its passages up to where they run on, so a leaked line can't count as the release's own.

| Lines from other sections in the passages | Development (45) | **Held-out (35)** |
|---|---|---|
| Before | 259 lines, in 37 questions | 224 lines, in 31 questions |
| After | 2 lines, in 2 questions | **8 lines, in 7 questions** |

The lines left are all bare headings with nothing under them ("Added", "Fixed", "Fixes", "New Contributors", "Packaging", "v2.11.0b2 …", "v2.12.0a1 …"): a heading cut short, or one that can't be placed.

**End to end:** the 2.1.0 question now gets exactly 2.1.0's 7 changes, with none from other releases, and all 7 citations check out.

**Limits:** only applies once the chooser picks one list. When it can't decide, both lists' text is shown as before. It also needs the shorter prompt (`RAG_COMPACT_PROMPT`, on by default).

Results: `eval/results/run_on_text_{dev,heldout}.jsonl`.

### Releases named by their place: "the latest release"

**Why:** "List all the kinds of changes in the latest pydantic release" names no version, so similarity chose the list, and it can't tell which release is the latest.

**What changed** (`rag.lists.ordinal_pick`, `ordinal_item_lists`, `ORDINAL_ITEM_FIRST`):
- "Latest", "newest", "most recent", "last" or "current", and "first", "earliest", "oldest" or "initial", followed within 2 words by "release" or "version" (singular, so "the last 3 releases" doesn't count), pick the highest or the lowest version among a list's items.
- This works by version number, whatever order the changelog is written in.
- A final release is preferred to a pre-release: pydantic's oldest final release is v2.10.0, not v2.10.0b1.
- That release's list is offered first, as for a version named by its number. When the chooser can't decide between it and the whole changelog, the wording decides for the release.
- An item counts as a release only if its heading starts with a version. During development, "Pydantic V1.10 vs. V2" was taken as release 1.10, the oldest. That was the 2 development misses, fixed before the held-out run.

**Test set:** the newest and oldest final releases with 2+ sub-sections. Only charset-normalizer and pydantic have those: python-dotenv's and httpcore's newest and oldest releases have at most one sub-section, so there's no list to pick. Each release was asked about in 3 wordings, 12 questions in all. The release each one means was written down by hand from the headings (`eval/generalization/q_release_places.jsonl`). The questions were split by a hash: 8 for development, 4 held out.

| `python -m eval.release_lists --questions …q_release_places.jsonl` | Development, before | Development, after | **Held-out, before** | **Held-out, after** |
|---|---|---|---|---|
| The release's own list chosen | 0 of 8 | 8 of 8 | 0 of 4 | **4 of 4** |

**No other question changes:** of the 451 earlier evaluation questions, 1 has such wording ("What is the first version of Typer that vendored Click?"), and it isn't a list question.

**End to end:** "List all the kinds of changes in the latest pydantic release" got v2.14.4, the right release. Its answer was thin, though: the kinds of changes (Packaging, Changes, Performance, Fixes) are sub-sections of its "What's Changed", one level below the list items, so the answer gave 2 of the 11 changes under "What's Changed", and 1 of its 2 citations checks out. Kinds nested a level down are a separate limit, not changed here. (Fixed: see [A named release's kinds of changes, a level down](#a-named-releases-kinds-of-changes-a-level-down).)

**Limits:** a small test set (12 questions, 4 releases), because the test documents have only 4 such releases. Only the two ends are handled: "the previous release" or "the second release" still depend on similarity.

Results: `eval/results/release_places_{dev,heldout}.jsonl`, and the same names ending in `_before` for the code before.

### A named release's kinds of changes, a level down

**Why:** "List all the kinds of changes in the latest pydantic release" found the right release, v2.14.4, but its answer gave 2 of the release's 11 changes. Two causes:
- **The kinds are a level below the release's items.** v2.14.4's items are "What's Changed" and "New Contributors". The kinds of changes (Packaging, Changes, Performance, Fixes) are sub-sections of "What's Changed". As one item, "What's Changed" got only its first passage: Packaging.
- **The release's passages were cut to about 350 characters.** Both candidate lists are expanded before the model chooses, and the other one (the whole document, 57 items) shared the list budget. After the choice, the other list is dropped, but the release's passages stayed cut.

**What changed:**
- `rag.lists.deepen` (`DEEPEN_NAMED_ITEMS`): the list of a release a question names (by its version or its place) goes one level deeper where an item has 2+ sub-sections of its own: "What's Changed" becomes Packaging, Changes, Performance and Fixes. Each is shown under its own heading.
- `RAGPipeline.widen_passages` (`CHOSEN_LIST_WIDENED`): once a list is chosen, its passages are cut again from their full text, to share the whole list budget. The citation checks and the source cards see the text the model read.

**Measured with no model** (`python -m eval.run_on_text`): for each of the 80 questions about one release, how many of the release's own change lines ("- …", "* …") the passages show in full, and the characters the model reads.

| | Development (45) | **Held-out (35)** |
|---|---|---|
| Change lines shown, before | 307 of 419 (73%) | 294 of 512 (57%) |
| Change lines shown, after | 372 of 419 (89%) | **369 of 512 (72%)** |
| Questions with more shown / fewer | 13 / 0 | **10 / 0** |
| Characters the model reads | 46,614 → 54,839 (+18%) | 48,949 → 59,230 (+21%) |

**The chooser still picks the release:** the deeper list changes how the release is described to it, for the 23 of the 92 release questions where a list goes deeper (all pydantic). It picked the release in 12 of 12 development and 11 of 11 held-out ones, as before.

**Other list questions:** the wider passages apply to any chosen list. On the 30 earlier list questions, with each of their two candidate lists as the pick, the model reads 1% more (281,399 → 284,864 characters): a short list's passages grow, and a long list's stay at the minimum.

**End to end:**
- "The latest pydantic release" now names all 5 kinds and 10 of the 11 changes, against 2 before. The 11th is in a second Fixes passage, which isn't added. 10 of 13 citations check out. The 3 that don't are the New Contributors lines, where the model wrote a passage number as each link's address (`[#14223](15)`), as described under "Broken links".
- "pydantic v2.14.3" names all 4 of its kinds, with 12 of its 19 changes, and all 13 citations check out. Its passages showed 2 of its change lines before.

**Limits:**
- Each kind still gets its first passage only, so a long one (Fixes, with 40+ changes in a big release) is shown in part: 72% of held-out change lines are shown.
- The answer asks for 1-3 bullets per heading, so not every shown change is listed.
- An item's own text above its sub-sections is left out when it's replaced by them.

Results: `eval/results/release_coverage_{dev,heldout}.jsonl` (`_before` for the code before) and `release_lists_deepened_{dev,heldout}.jsonl`.

### Citation check: other forms of a word

**Why:** a correct handbook answer was flagged in the app. "If you fail to do so, you will be academically dismissed" was checked against "Failure to do so results in academic dismissal", and "fail"/"failure" and "academically"/"academic" counted as different words: 1 of 3 words matched (3 of 3 now). The word check's stemmer only cut -ing, -ed, -es and -s, and not consistently: "change" stayed "change" but "changes" became "chang", "fixes" became "fixe" but "fixed" became "fix", and "added" was too short to cut at all, so it never matched "add".

**How:** two words now match when one is a regular form of the other (`citations.word_forms`):
- **Inflections, handled the same way every time:** changes, changed and changing all match change; applied matches apply; stopped matches stop; used matches use.
- **Endings that keep the meaning:** -ure, -al, -ion, -ation, -ment, -able, -ity, -ate and -ly. So fail matches failure, dismiss matches dismissal, connect matches connection, require matches requirement, and configure matches configuration.
- **Not followed:** an -al that makes an adjective from an -ion noun, because the meaning changes. "optional" is not "option", and "additional" is not "addition". On the design data, matching "optional" to "options" let a wrong sentence through.
- **Unchanged:** numbers and codes still have to match exactly.

**The data** (no new answers were needed for the first set):
- **Saved answers:** the 1,138 cited sentences of the 15 saved benchmark answer files, with the 160 hand labels (see [Checking what a cited sentence means](#checking-what-a-cited-sentence-means)). The held-out totals were printed on the first run, so this set counts as design data.
- **Fresh answers:** the 59 precise questions (30 on the generalization documents, 17 on the PDFs, 12 on the sample documents), answered with the current pipeline. That gave 118 cited sentences, split by document as before. Every flagged sentence was read by hand.

| | Saved answers (1,138) | Fresh dev (69) | Fresh held-out (49) |
|---|---|---|---|
| Flags before → after | 143 → 140 | 8 → 7 | 9 → 8 |
| Correct sentences no longer flagged | 0 | 1 ("elevators should not be used" for "Do not use elevators") | 0 |
| Wrong sentences now accepted | 3 short changelog lines (1 hand-labeled wrong) | 0 | 1 partly wrong (pandas: the command is in the passage, "a community-led collection of packages" isn't) |

**What it shows:**
- **False flags from word forms are rare in these answers.** qwen2.5:7b mostly copies its passages. Of the 17 fresh flags, 1 was this problem. Of the other 16, 6 cite the wrong passage number while another passage matches, and 10 are sentences no passage clearly backs, such as "This can be seen in the example provided", or details the model added.
- **The losses sit right at the threshold.** The old check caught "Added iPython Support [48]" and "Adds an unspecified feature [52]" (3 words each) only because "added" didn't match "add", and "features" didn't match "feature". With consistent matching they pass at 2 of 3 words, like any 3-word line that copies 2 words.
- **A guard was tried and dropped:** a claim of 4 words or fewer needing 3 found caught the 3 short lines, but flagged correct ones too ("Earlier changes can be found", "Appends a newline to the output").

**Cost:** 2-3 ms more per list answer (17 → 19-20 ms, over 65 answers).

**Limits:** the matching follows endings only. "expelled" for "dismissed" or "ask" for "request" still don't match, and short claims stay the word check's weak spot.

### Less padding in ordinary answers

**Why:** the detailed mode asks for "a thorough, complete answer using every relevant passage", also when the answer is one fact. Reading 59 answers of 1.13.0 to ordinary questions showed what the model does with that: it answers, then keeps going. "This restriction is in place to ensure that students on probation can focus on improving their academic performance" is in no passage, "This is stated directly in the installation section" says nothing, and at 3-4 tokens/s each such sentence costs seconds.

**The change:** one sentence added to the instruction: "Leave out what was not asked: remarks about the passages or about your answer, reasons or advice the passages do not give, and a closing summary." The rest is as before.

**What was tried first and dropped: asking for a short answer.** Two wordings replaced "thorough" with "answer directly and completely, then stop". On the first questions they looked best, a third to half of the words with the fact still there. Reading the answers showed what was missing, so 12 questions with several facts each were written, with the facts listed from the documents before any answer was generated (`eval/q_facts.jsonl`, `eval/answer_facts.py`):

| 12 questions, 40 facts | Facts found | Words | Cited sentences flagged |
|---|---|---|---|
| 1.13.0 | 38 | 1,004 | 6 of 32 |
| Short answer | 33 | 449 | 0 of 19 |
| Short answer, "give every case, condition and exception" | 34 | 487 | 0 of 22 |
| **Thorough, but leave out what was not asked** | **38** | **762** | 3 of 31 |

The short wordings lost Docker as a way to install tqdm, nested bars as a reason for tqdm's extra lines, and the limits for Python 3.5. The padding was a separate problem from the length.

**Confirmed once on 12 other questions** (`eval/q_facts_confirm.jsonl`), written before the chosen wording had been run on them:

| 12 unseen questions, 40 facts | Facts found | Words | Tokens written | Cited sentences flagged |
|---|---|---|---|---|
| 1.13.0 | 35 | 1,180 | 1,875 | 6 of 37 |
| **Leave out what was not asked** | **38** | **866** | **1,268** | 4 of 35 |

- **27% fewer words and 32% fewer tokens to write, with no loss of facts.** The 3 extra facts are too few to claim the answers got more complete: one answer had different passages to work from.
- **Time:** the saving is in the writing only. Reading the passages takes most of an ordinary answer's time and hasn't changed.
- **Refusals still work:** the 2 questions with no answer in the documents were refused, and "Does orjson support YAML?" got a no.

**Also fixed, found while reading:** a correct, cited answer sometimes ended with "I don't know based on the provided documents." on its own line. 1.13.0 did it in 1 of 59 answers. The line is now removed when the text before it cites a passage (`drop_stray_refusal`); a refusal on its own stays.

**Limits:**
- **Some padding is left:** "These rules ensure your safety and compliance with the laboratory safety standards" is still there.
- **Facts are matched by pattern,** so a wrong sentence can match. The answers were read as well.
- **One answer per question** at temperature 0.1.
- **List answers aren't affected:** they have their own instructions.

Results: `eval/results/answer_facts.jsonl` and `answer_facts_confirm.jsonl`.

### One ordinary word too many

**Why:** 6 of the 17 fresh flags in [the word-form check](#citation-check-other-forms-of-a-word) were right sentences with the wrong passage number. The [correction rule](#correcting-wrong-passage-numbers) can leave such a sentence flagged over a single extra word, because the right passage had to contain all of them: "To **qualify** for the Dean's Honor List, a student must complete at least 15 credit hours..." cited [6], and the handbook passage that says it has no "qualify".

**What the saved answers show:** on 123 development answers the rule leaves 90 miscited sentences alone, and in 82 of them the sentence is under a heading. Many of those are a change listed under the wrong release, mostly in answers saved by earlier versions. The flag is right there, and a new number would hide the error, so nothing changes under a heading.

**The change:** with no heading and exactly one passage that supports the sentence, a score of 0.75 is enough instead of 1.0. A number or code missing from the passage still rules it out.

| | Answers | Left without a heading | Newly corrected | Right by hand |
|---|---|---|---|---|
| Development | 123 | 8 | 1 | 1 |
| Held out, run once | 132 | 10 | 4 | 4 |

**The gain is small:** 5 sentences in 255 answers, two of them from the same question. The other 13 keep their flag because two or more passages support them, or because too much of the sentence is in none.

### Questions in other words

**Why:** most questions in this evaluation use the documents' own words. People don't: they ask how to make a bar "vanish", not about `leave=False`. 72 questions were written that way, each with the exact text that answers it, before any search was run: 40 for development (tqdm, httpcore, the sample documents) and 32 held out (orjson, Rich, Typer, charset-normalizer). `eval/paraphrase_search.py` checks whether that text is in the 10 passages the model gets.

**Result:** 33 of 40 and 27 of 32.

**A search change that looked good and was dropped.** The re-ranker had pushed out passages that the embeddings ranked in their first 5. Keeping those 5 among the 10 found more of the expected texts: 35 of 40, and 28 of 32 held out. On the 59 older questions it lost one and gained one. Then the 3 questions it had "rescued" were answered for real, with and without it, and **all 3 answers got worse:**
- **orjson with integer keys:** the right answer (`OPT_NON_STR_KEYS`) became "should work" and the wrong option.
- **A bar that vanishes:** the answer now began with how to keep the bar.
- **Size in MB:** a wrong `unit='MB'` was added.

Other passages had held those answers all along. So the expected-text score is a lower bound, and a change that only improves it is not an improvement. It was one answer per case, but there was nothing on the other side to set against it.

**What the questions did uncover: ordinary questions read as list questions.** Any question with "all", "every", "each" or "list" got a list question's passages and instructions. "Bars overlap **each** other" got 44 passages, from charset-normalizer's changelog among others.

**The change** (`is_list_question`): "list" counts when it is a request ("List the...", "give me a list of...", "which releases does it list?"), not when it is a thing ("the list of changes", "the Dean's Honor List"). "Each other", "every time", "at all" and similar don't count, nor does "How do I ... each ...".

| Question | Passages before | Passages now | Characters to read |
|---|---|---|---|
| Bars overlap each other on Windows... | 44 | 10 | 19,916 → 8,192 |
| ...a line break at the end of each orjson record? | 27 | 10 | 19,421 → 8,987 |
| ...the list of changes between pandas releases? | 15 | 10 | 11,792 → 8,106 |
| ...to qualify for the Dean's Honor List? | 15 | 10 | 9,862 → 7,392 |

- **Real list questions:** of the 355 questions in this repository, 6 are no longer read as list questions, and none of the 6 asks for a list.
- **40 fresh wordings**, labelled before the rule was run on them once (`eval/q_list_wordings.jsonl`): ordinary questions taken for lists 20 → **5** of 20, list questions missed 0 of 20.
- **Answers:** all four are right with 10 passages. Three were also compared with the old rule, whose answers were right too, so the gain is less to read, not better answers. Times aren't given: the runs weren't comparable.

**Left:** yes/no questions such as "Does it work on all platforms?" were still read as list questions; see the next section.

### Yes/no questions read as list questions

**The change** (`_YES_NO` in `rag/lists.py`): a question that starts with "is", "does", "can" and so on is no longer a list question, unless it asks to be shown the list ("Can you describe every module?", "Can I see all the options?", "Is there a list of all the flags?").

**36 more fresh wordings**, labelled before the rule was run on them (batch 2 in `eval/q_list_wordings.jsonl`):

| | Ordinary questions taken for lists | List questions missed |
|---|---|---|
| Before | 18 of 18 | 1 of 18 |
| With the rule | **0 of 18** | 1 of 18 |

The missed one, "Is there a complete list of grades?", was lost by the change in the previous section, not by this one. "A complete list of" and "a full list of" now count as requests. No list question in this repository's question sets is lost.

**Three questions answered for real**, with and without the rule:
- **"Is it safe to share one httpcore pool between all threads?"** Without it: 44 passages, mostly changelog, **300 s, and "I don't know"**, although the README says "Thread-safe / task-safe connection pooling". With it: 10 passages, **87 s, and the right answer** with its citation.
- **The other two** (goggles in all labs, tqdm slowing every iteration) got the same 10 passages either way, because no list matched them. Their answers are right both times.

**Also tried and dropped: cutting passages the re-ranker finds irrelevant.** Reading 10 passages is most of an ordinary answer's wait. On 70 development questions, 62 have their expected text among the 10:

| Rule | Expected texts lost | Text left to read |
|---|---|---|
| Always 8 passages | 1 | 80% |
| Always 6 passages | 3 | 61% |
| Score within 6 of the best, at least 4 | 1 | 81% |
| Score within 4 of the best, at least 4 | 3 | 72% |

The scores do no better than a fixed number, and even 8 passages lose an answer, so all 10 stay. The held-out questions weren't used.

### A second search

**Why:** 24 of the [questions in other words](#questions-in-other-words) were answered for real and every answer was read against the documents (`eval/results/everyday_answers.jsonl`). The 24 include 10 whose expected text the search had missed, so they are harder than average:

| Answer | Questions |
|---|---|
| Right | 13 |
| **"I don't know", although the documents say it** | **5** |
| Wrong or misleading | 5 |
| About another package than the one meant ("Is there something for async code?") | 1 |

All 5 refusals had the same cause: the passage wasn't among the 10. The question says "follow a 301", the document "handle redirects".

**The change** (`rag/second_search.py`): when an answer starts with "I don't know based on the provided documents", the model is asked for the keywords a manual would use, the search runs again with the question and those keywords, and the question is answered from the first 6 passages that weren't shown before. If that is a refusal too, the first answer stays. Answers that were given are never touched.

**Choosing the search,** on the 7 development questions whose expected text was missed. Found among 10 new passages:

| Second search | Found |
|---|---|
| Further down the first search | 3 of 7 |
| A made-up sentence from the manual, with or without the question | 5 of 7 |
| Keywords alone | 5 of 7 |
| **Keywords and the question** | **6 of 7, always in the first 3** |

**The whole path, for real** (`eval/results/second_search.txt`):
- **The 5 wrong refusals: 3 now get the right answer.** They are 2 of the 3 held-out ones (leaving out microseconds, the size compared with chardet) and 1 of the 2 development ones (header size). One of the 3 misspells the option in its code sample, though not in its text.
- **10 questions the documents can't answer,** written before the run ("What is the Wi-Fi password in the labs?"): nothing was invented. 8 were refused twice, 1 was answered at once with "orjson does not provide functionality for..." and 1 changed from "I don't know" to "it does not directly export tables to Excel", which the passages don't say either way.

**Cost:** only after a refusal: 7-12 s for the keywords and 23-65 s for the second answer when it is a refusal too. The first answer stays on screen meanwhile. `RAG_SECOND_SEARCH=0` turns it off. List questions don't use it, because their answer follows the list the first search picked.

**Refusals in the model's own words:** "The passages do not mention a deposit [1, 2]" didn't start with "I don't know", so it got no second search and no quotes from other documents. Coming out of the second search, it even counted as an answer found and replaced the first one. `is_refusal` now also accepts an answer whose every sentence says that the documents don't say. An answer with a fact in it stays an answer.
- **Saved answers:** of 3,850 texts in `eval/results` that don't start with the standard sentence, it picks out 8, all of them refusals. All 8 come from questions about the made-up documents of `eval/mixing.py` and `eval/versions.py`.
- **Real "no" answers are kept:** "The printer does not store scans [2]" is an answer. `eval/mixing.py refusal-dev` and `refusal-held` hold 12 such questions, 6 of them held out, and all 12 are told apart (`eval/results/refusal_answers.jsonl`).
- **The gain is not measured on unseen questions.** Of the 8 held-out questions the documents don't answer, 6 got the standard sentence, so nothing changed for them. One answer listed unrelated facts and ended with "there is no information about whether visitors can be brought", which is not recognised: a useful partial answer looks the same. One was made up ("Sable does not compress the copies").
- **Cost:** the time of a second search for each refusal that is newly recognised.

**Left:** the 5 wrong or misleading answers. Two had the right passage and misread it: `smoothing` should go towards 0 for a steadier estimate, not 1, and hiding a dataclass field also needs `OPT_PASSTHROUGH_DATACLASS`.

### False warnings on right answers

**Why:** 19 more everyday questions (`eval/q_everyday.jsonl`), each with the right answer written down before the run, were answered for real (`eval/results/everyday_answers_new.jsonl`). **17 of 19 answers are right.** One misread the settings (a bar that seems stuck needs `miniters=1`; the answer starts with `unit_scale`), and one was refused, also after the [second search](#a-second-search) (`dynamic_ncols`), so that search has now rescued 3 of 6 wrong refusals. What stood out were the warnings: 10 sentences in the right answers were flagged, most of them true.

**The data:** 328 saved ordinary answers with their passages rebuilt by the current search, 620 cited sentences. The concise and detailed answers of `compact_heldout_*` were held out. All flags on the rest were read by hand.

**The meaning check is much less reliable here than on list answers.** [Its evaluation](#checking-what-a-cited-sentence-means) found 2 false flags in 995 real sentences, but nearly all of those are copied changelog bullets. In ordinary answers it called 13 sentences contradicted, and **11 of the 13 are true**. "This will add a `+00:00` suffix" was compared with a line about another option, and "orjson does not support JSON Lines" with the heading "Will it support NDJSON or JSONL?".

**Tried and dropped:**

| Rule (development answers) | False flags left, of 10 | Falsified sentences caught, of 179 |
|---|---|---|
| Not for sentences starting with "This", "It", … | 8 | 158 |
| At least 60% of the words in the compared line | 7 | 140 |
| Not against questions and headings | 7 | 171 |
| Not if a nearby line entails the sentence | 9 | 175 |
| The first three together | 3 | 120 |

- **A higher threshold** can't help: the model is 81-100% sure of the false ones, most of them 95% or more.
- **A second opinion from qwen2.5:7b** on flagged sentences only (4-5 s each) dropped 11 of 13 flags on development answers. On the held-out ones there was a single flag, a false one, and it kept it, while losing 16 of 30 falsified sentences. A clear cost for an unproven gain.

**What changed instead:**
- **The wording.** The flag no longer says "the passage seems to say otherwise", which was usually untrue. It says "compare it with the passage" and shows the line, so checking takes a glance.
- **Dotted names** match when the passage has each part: `orjson.JSONDecodeError` against orjson's own `JSONDecodeError`. Version numbers must still match whole.
- **Sentences that only point somewhere** ("Here is the relevant code snippet", "These steps are detailed in passage 1") are no longer judged, and "Based on the provided documents," no longer counts as part of a claim.

**Result of the word rules:** 7 distinct sentences changed on the development answers, all 7 rightly (2 now supported, 5 no longer judged). On the held-out answers nothing changed, so they do no harm there, but the gain is shown on the development answers only.

**Left:** true sentences in the answer's own words still get "no passage clearly supports it", such as "Since 220 volts is significantly higher than 50 volts, you would need a teaching assistant". The word check can't tell a sound conclusion from an invented one.

### Settings lost inside long lists

**Why:** several answers about a setting named the wrong one, or none. For 5 of 7 development questions about tqdm, the setting's description never reached the model: a reference packs many settings into one passage, so the passage's embedding is about none of them in particular.

**The change** (`rag/entries.py`): in sections with at least 3 list entries, each entry is also embedded alone, under its section's or file's name. After the usual 10 passages, the model gets the entries among the 8 closest that those passages don't already hold, from the documents they come from. `RAG_ENTRY_SEARCH=0` turns it off. List questions work as before.

**The first version failed its check.** It added the 5 closest entries of any document. On the questions it was built with, 9 of 10 answers were right, from 5. On unseen ones:

| | Off | On |
|---|---|---|
| Expected text found, 32 [questions in other words](#questions-in-other-words) | 27 | 27 |
| Settings questions answered right, of 12 | 6 | 7, one lost |

- **The lost answer**, about date formats in orjson, had been given four changelog lines from other packages.
- **Run-to-run spread:** for 4 questions no entry was added, and 3 of those answers still changed. Differences of one or two answers from single runs mean little, so the next check rested on search, which repeats exactly.

**The second version** was chosen on all questions seen so far, 84 with the text that answers them:

| Entries added | Expected text found | Characters added |
|---|---|---|
| None | 61 | 0 |
| 5 closest of any document | 70 | 536 |
| 5 closest, only the found documents | 70 | 327 |
| **8 closest, only the found documents** | **73** | 512 |
| 8 closest, only the found documents, no changelogs | 72 | 537 |

**Held-out check.** All the gains above came from one document, tqdm's manual. So 32 new questions were written about five guides that ship with npm 11.20 and were never used here (semver, pacote, undici's Client and Dispatcher, npm install), with the design fixed and before any search on them (`eval/q_settings_heldout.jsonl`):

| Expected text found | Off | On |
|---|---|---|
| Questions a list entry answers | 15 of 24 | **21 of 24** |
| Questions ordinary text answers | 6 of 8 | 6 of 8 |

**Answers,** read by hand (`eval/results/settings_answers.jsonl`): the 6 gained questions twice with different seeds, 16 others and 4 unanswerable ones once.
- **The 6 gained:** 2 went from wrong to right in both runs (HTTP/2 in undici, errors on 404 and 500). The other 4 were already right or nearly so, because another passage had named the setting.
- **The 16 others:** 13 right either way, 3 wrong either way.
- **The 4 unanswerable:** nothing invented.

So the gain in answers is real but smaller than the gain in search: 17 of 22 right without, 19 with.

**Cost:** indexing takes longer, by half on the largest set (777 passages in 229 s, their 1,205 entries in 120 s more), and every index has to be rebuilt once.

**Left:** a setting can be shown and still be misread ("how long a response body may take" was answered with the size limit). A fix was tried and [left out](#settings-that-are-shown-and-still-misread-a-hint-that-didnt-help-enough).

```bash
# docs: the five guides, copied from npm's folder in a Node.js installation
python -m eval.paraphrase_search --questions eval/q_settings_heldout.jsonl --docs ../npm/docs --db ../npm/db --set node
```

### Settings that are shown and still misread: a hint that didn't help enough

**Why:** in most of the wrong answers left about settings, the right one was among the passages, and the model named one that sounds similar: undici's `maxResponseSize` for `bodyTimeout`, `MaxLen` for `Le`.

**What was tried:** before answering, the model was shown only the closest list entries and asked which one the question means. It was asked twice, the second time with the list reversed, because the order sways it. On 39 development questions, a single pick was right 21 times out of 29, and a pick that stayed the same both ways 13 times out of 14. The picked entry, or both when the two picks differed, was then repeated next to the question as a hint. An extra instruction to compare similar settings was tried first and fixed none of the misread ones.

**On the questions it was built with it looked good:** 16 of 19 answers right, from 11. The final version, which only used entries the model was already shown, wasn't run on them again; it gave a worse hint for at least one.

**On new questions it didn't.** 36 were written with their answers before the run (`eval/q_pick_heldout.jsonl`), about six guides never used here: arborist, node-gyp, nopt, @npmcli/config, package.json and Streamlit's layouts. Each was answered once without the hint and, if there was one, once with it, cut at 220 tokens, and read by hand (`eval/results/pick_answers.jsonl`):

| Right answers | Without | With |
|---|---|---|
| Questions a list entry answers | 20 of 24 | 21 of 24 |
| Questions ordinary text answers | 7 of 8 | 7 of 8 |
| Questions the guides can't answer | 4 of 4 | 4 of 4 |

- **Fixed (2):** why a level of the configuration didn't load (`loadError`), and the arguments as the user typed them (`argv.original`). In the second, the hint named another guide's `argv`, so the gain is partly luck.
- **Broken (1):** the real path of a linked package. The answer still names `node.realpath`, but says it gives the link's own place.
- **Still wrong (1):** whether an installed version fits. The hint named the error `INVALID`, not `edge.valid`.
- **No hint, wrong (1):** the file behind each configuration level.
- **Close calls:** two answers counted as right are not perfect. One reads `parsed.remain` in its code sample instead of `parsed.argv.remain`, and one makes cards equally high with `height="stretch"`, which the guide also gives, instead of the expected `row_height`. Neither had a hint, so they don't affect the comparison.

**Cost:** a median of 25 s more per question and up to 39 s, also when no hint came out of it.

**Decision: not added.** One answer more in 24 is within the [run-to-run spread](#settings-lost-inside-long-lists), and every ordinary question about documents with such lists would wait longer. Most of the development questions had been picked because they went wrong, which leaves more room to improve than new questions do: without any hint, 20 of the 24 were already right.

### "How do I ... all ...?" read as a list question

**Why:** in the [check of the hint](#settings-that-are-shown-and-still-misread-a-hint-that-didnt-help-enough), "How do I make node-gyp compile on all processor cores?" was refused, although the guide says `--jobs max`. "How do I ... each ...?" was already an ordinary question, but "How do I ... **all** ...?" still counted as a request for a whole list, with a list's passages and instructions. So did "Which flag silences all output?".

**The change** (`_NOT_A_LIST` in `rag/lists.py`): "all", "every" and "each" no longer ask for a list in a question about how or where to do something, about the one setting or command for it, about why something happens, after a condition ("... if every request fails?") or after "the same". "How do I see all the options?" and "Which option does each command accept?" still do.

**Fresh wordings,** labelled before the rule was run on them (batches 3 and 4 in `eval/q_list_wordings.jsonl`). The rule was extended after batch 3, so batch 4 is the fair test:

| | Ordinary questions taken for lists | List questions missed |
|---|---|---|
| Batch 3, before | 23 of 24 | 0 of 24 |
| Batch 3, first version | 10 of 24 | 0 of 24 |
| Batch 3, final | 5 of 24 | 0 of 24 |
| Batch 4, before | 18 of 20 | 1 of 20 |
| **Batch 4, final, run once** | **2 of 20** | **0 of 20** |

These questions were written to contain "all", "every" or "each", so ordinary use meets the problem far less often: 22 of the 318 other questions in `eval/*.jsonl` counted as list questions, and 4 of the 22 were ordinary ones. All 4 are fixed, and no list question is lost.

**Answered for real** with the old and the new rule, those 4 and one more (`eval/results/all_questions_answers.jsonl`):

| Question | Before | Now |
|---|---|---|
| node-gyp on all processor cores | Refused | Right (`-j max`) |
| orjson output the same on every run | Refused | Right (`OPT_SORT_KEYS`) |
| All `st.grid` cards equally high | Right, but copied from the guide in pieces | Right, with an example |
| All naive datetimes into UTC | Right | Right |
| Which option fixes each tqdm bar's line | Wrong (`lock_args`) | Wrong (`lock_args`) |

One answer each. Times aren't given, because the runs weren't comparable.

**Left:** 7 of the 44 ordinary wordings still count as list questions, such as "What is the default timeout for all operations?" and "Who signs every contract?". Their wording is too close to "What is the penalty for each offence?", which does ask for a list. `tests/test_lists.py` names all 7.

### Typos, and two questions in one message

**Why:** every question above is one clean sentence. People also type in lowercase, make slips and ask two things at once.

**Search,** on the 40 development [questions in other words](#questions-in-other-words), whose answering text is known (`eval/results/typed_questions_search.jsonl`). The slips are swapped, missing, doubled or neighbouring letters in two words of 5 letters or more; the pairs join two questions about the same documents:

| How it's asked | Text found |
|---|---|
| As written | 37 of 40 |
| Lowercase, no punctuation | 36 of 40 |
| Two typing slips | 36 of 40 |
| Two questions in one message | 34 of 40 |

So typos need no fix: "Do I need to insttall anythong else for tqdm to work?" is one of the few that lose their text.

**Answers to two questions at once,** 8 pairs read by hand (`eval/results/two_in_one_answers.jsonl`): both halves were answered every time, and 4 of the 16 halves were wrong, all about tqdm's settings. The three pairs about httpcore and the handbook were right.

**Tried and dropped: a search for each question.** The 5 tqdm pairs again, with 6 passages for each question and the entries closest to it, and each half on its own:

| | Halves clearly right |
|---|---|
| One message, one search (as it is) | 5 of 10 |
| One message, a search for each question | 6 of 10 |
| Two messages | 6 of 10 |

- **Pairing may cost a little:** the size in MB and the bar that vanishes were right alone and not in a pair. Searching separately mended the first only.
- **Most of the wrong halves are wrong either way.** No version said how to keep short loops from showing a bar (`delay`), and none gave a properly right answer about a steadier speed (lower `smoothing`) or a bar only for people watching (`disable=None`; alone, the answer names it after recommending `True`). In most of these the text was among the passages and was [misread](#settings-that-are-shown-and-still-misread-a-hint-that-didnt-help-enough).

One answer of 10 from single runs is no clear gain. A separate answer to each question might do more, but takes about twice as long, and asking one at a time does the same. The held-out questions weren't used, because nothing was changed.

### Prompts that don't fit the context window

Ollama reports no error for a prompt larger than `num_ctx`. A 1,904-token prompt in a 1,024-token window was read as 514 tokens: the start is
dropped, with the system prompt and the best passages, and the model said it had no information about a fact in passage 1.

Ordinary documents are far from the limit. On 60 questions over five sets of public documents, the prompts for 10 passages have at most 3,543 of
8,192 tokens, and 5,905 for 20 passages. Text full of numbers is different, because qwen2.5 reads every digit as one token:

| Text | Characters per token |
|---|---|
| English prose | 4.5 |
| Code | 2.9 |
| Chinese | 1.7 |
| A table of numbers | 1.1 |

**The fix.** `rag/budget.py` estimates a prompt's tokens and keeps 1,536 free for the answer. An ordinary answer leaves out the last passages, the weakest
matches; a list answer needs a passage for every item, so all of them are shortened. The estimate was set against qwen2.5's own
tokenizer on 1,306 passages: for ten passages together it is 5% to 32% high. For tables of numbers it is 8% low, and for German 24% low,
which the room kept for the answer absorbs.

**On real questions nothing changes:** all 120 prompts for ordinary questions (10 and 20 passages) keep every passage. Of 15 broad list prompts, 2 are
shortened slightly.

**One end-to-end check,** 16 made-up water stations with a table of readings each and "Who operates water station 5?", the right passage found first:

| | Tokens read | Answer |
|---|---|---|
| Before | 4,098 | "Water station 5 is operated by Millbrook [7]." (wrong) |
| After, 2 passages left out | 6,938 | "Water station 5 is operated by Kelso [1]." (right) |

**Still open:** the 7B model miscopies digits from dense tables. Asked for a meter reading of 9128, with the right passage first and everything fitting, it
answered 9228 and 9224 in two runs. The citation check flags such an answer, because the number isn't in the passage. The next section shows the row again.

### Reading the right row of a table

Asked for one number out of tables of numbers, the model sometimes gives another row's: "What was the pressure at the Ridge mast on 2024-11-26?"
got 9716, a number that is in that table under another date. The citation check compares words and numbers with the whole passage, so it
accepts such an answer. Of the 8 wrong answers below, 7 were numbers the passages do hold.

**What was built.** `rag/rows.py` finds the rows that share the rarest words with the question, counting the words of their section ("Ridge mast"), and
the prompt repeats them under the passages, next to the question, with their column names. Only when at most 4 rows stand out, and never instead
of the passages. It takes no model call.

**Results** (`eval/table_rows.py`; made-up tables, 5 per kind; answers in `eval/results/table_rows_answers.jsonl`). The design was made on the
first two kinds and not changed after:

| Tables | Questions | Right without | Right with |
|---|---|---|---|
| Development: readings by date, price list | 24 | 20 | 24 |
| Unseen: city statistics, invoices (every row has its own name) | 24 | 24 | 24 |
| Unseen: branches by month, bus stops by line | 30 | 29 | 30 |
| Unseen: weather masts by date | 24 | 21 | 24 |

No right answer became wrong. Tables where every row has its own name were read correctly anyway; the mistakes come from dense tables that repeat the
same dates or codes. An answer takes about a second longer.

**Ordinary questions are hardly touched:** of 125 questions on public documents, 3 get a row shown, one of them the row that answers it.

**Not covered:** questions about a whole table ("the highest reading") get no rows, because none stands out, and the model still has to compare
the numbers itself. Long tables that are split over passages are the next section's subject. In "sales of the Airport branch in March" the row itself shares
only one ordinary word with the question, so no row is shown (15 of 15 were right without).

### Column names in every part of a long table

A table longer than 1,000 characters is split over passages, and only the first one held the line that names the columns. The row a later passage
starts with was usually cut as well. Asked for the rent of locker L-312, the model was shown bare numbers and gave another column's.

**What was built.** When a passage from the middle of a Markdown table is read from the index, `rag/tables.py` puts the table's column names above
its rows and makes a cut first row whole from the passage before it. The index and the search ranking are unchanged, so nothing has to be indexed again.

**Results** (`eval/long_tables.py`; made-up tables of 400 rows, two per split, questions like "What is the rent of locker L-312?"; answers in
`eval/results/long_tables_answers.jsonl`). Only questions whose row the search found are compared, because the change can't affect the others:

| Tables | Passages shown | Questions | Right before | Right now |
|---|---|---|---|---|
| Development | 4 | 9 | 7 | 9 |
| Unseen | 2 | 12 | 9 | 12 |

Of the 5 wrong answers, 4 were a number from another column and 1 was "I don't know". The unseen questions got 2 passages to keep the run short.
These are small samples of made-up tables.

**Real documents:** 7 of 1,329 passages of the public test documents change. A first version dropped the cut row instead of completing it, which
lost text in tables with sentences in their cells.

**Not covered:** tables that are not Markdown (or Word and HTML, which are converted to it), such as those in PDFs (see [Tables in PDFs](#tables-in-pdfs)); heads longer than 500 characters; and rows the search
doesn't find. With 4 passages, 4 of 20 development questions with an exact code missed their row; with 10 passages, none did. The next section fixes that.

### Exact codes and the re-ranker

"What is the inlet of pump P-673?" names a row by its code. Keyword and meaning search together put the passage with that row 1st or 2nd in all 20
development questions, and then the re-ranker, which can't read a table of codes and numbers, put it as low as 8th. With 4 passages (concise answers),
4 of the 20 were lost. A code in a section heading was already protected; one in the text was not.

**What was built.** A passage with an exact code from the question that at most 3 passages hold may be moved up by the re-ranker, but not below the
place the search gave it. Questions without a code are ranked exactly as before.

| Questions | Passages | Before | Now |
|---|---|---|---|
| Development: rows of long tables (20) | first 4 | 16 | 20 |
| Unseen: rows of three other tables (30) | first 1 | 16 | 27 |
| Unseen: two codes in one question, both rows found (12) | first 4 | 8 | 12 |
| Real documents, `eval/q_codes.jsonl` (30) | first 1 | 22 | 23 |
| Real documents, `eval/q_codes.jsonl` (30) | first 4 | 26 | 27 |
| Real documents, `eval/q_codes.jsonl` (30) | first 10 | 26 | 28 |
| Older question sets, those with a code (7) | first 1 | 6 | 7 |

The 30 real questions (`eval/code_search.py`) were written for this check, some with a code that is only mentioned in passing ("I have col1 and col2 in Streamlit. How
do I add a border ...?"). Two moved down, by one place each; none left the first 4. Two expected texts were corrected after the first run because they
were not in the documents; the change itself was not touched after it. These are rankings only, no answers were generated.

### Tables in PDFs

A PDF holds text at positions, no tables. Read line by line, a table lost its empty cells ("Bearing ring, steel KX-102 A1": is A1 the stock or the
shelf?) and its column names. Looking into that showed something worse: the rows of a table of numbers that runs over 3 pages or more **were deleted**.
Running headers were found by treating all digits as equal, so "P-300 1234 5678" and "P-337 8765 4321" looked like "Page 1" and "Page 2". A table of
120 rows lost all of them, without a message.

**What was built.** `rag/pdf_tables.py` turns lines of three or more cells that stand under each other into a Markdown table. Cells keep their
column when others are empty, text that wraps inside a cell stays together, and the rest of a table on the next page gets the column names. What does not line
up is left as the text it was. A repeated line is a header or footer only when its text is the same, or its number counts along with the pages.
Joined letters ("oﬃce") are written apart, so that a search for "office" finds them.

**Results: rows that come back exactly** (`eval/pdf_tables/`; made-up pages printed by Edge and by Word, 2 files per page):

| Pages | Rows exact before | Now |
|---|---|---|
| Set 1, to design it: numbers, empty cells, wrapped text | 0 of 382 | 382 of 382 |
| Sets 2 to 4: money, dates, 3 tables on a page, centred, no names, ... | 0 of 1,178 | 1,178 of 1,178 |
| Pages that only look like tables: 2 and 3 columns of text, code, contents, a form, notes, a letter (11 files) | no false table | no false table |

Sets 2 to 4 were each new when first run, and each showed something to fix: a table skipped before a wider one and long names (set 2), tables where only
the first line fills every column (set 3), codes cut at a hyphen (set 4). So the numbers above are after the fixes, not a test on unseen pages. On its first run, set 4 had
every cell in the right column, with a space inside the codes of one table ("T- 40").

**Answers** (12 questions about single cells of tables from sets 2 to 4, 3 passages, `eval/results/pdf_tables_answers.jsonl`): 6 right before, 11 now. Checked by hand: one old
answer that held the right number called it a payment and then said "I don't know", so it counts as wrong. The one miss now is an "I don't know". One question
names a player who is in the table twice; the new answer gives both values.

**Real documents:** the text of the 5 public test PDFs did not change; none holds such a table.

**Whole tables, in their own section.** The numbers above count rows, and that hid something: the calculations over a table (next two sections)
worked for Markdown, Word and HTML files, but for PDFs only 56 of 110 test questions got the same result. Four causes, all fixed:

- A heading between two tables with the same columns became a row, and the second table's rows stood under the first table's heading: Bergen's rain
  counted as Porto's.
- Tables of two columns stayed lines, and their names ("Day Reading") became a heading. Two bold names above short texts now make a table. So do names
  that leave out the first column ("| | 2023 | 2024 |").
- The date and address a browser prints below a page stood between the parts of a table, and the last one or two rows on a new page were left out.
- Word writes some spaces as a piece of their own; they were dropped, which glued words together ("notchamber").

`eval/pdf_tables/whole.py` counts the tables that come back exactly: names, every row, the right section and nothing cut off.

| Tables | Exact before | Now |
|---|---|---|
| The files of the calculation tests, printed by Edge and Word (25 files) | 12 files | 25 files |
| Set 1, to design it (39 tables, Edge and Word) | 17 | 38 |
| Set 2, new; 38 on its first run, then the lost spaces were fixed | 17 | 39 |
| Set 3, new; its one miss led to the rule below | 17 | 38 |
| Set 4, new, on the finished design (24 tables, Edge) | 9 | **24** |

All 110 questions now get the same result from PDFs as from Markdown. The two misses are a glossary whose columns Word set so close together that nothing
shows where one ends. In set 3 the table broke off there after 9 of 12 rows and looked whole, so a total over it would have been wrong without a sign of it.
The line it breaks off at is now kept as a row of one cell, and nothing is worked out from a table with such a row. The sets above and the pages that only look like tables give the same
rows as before, and so do the 5 public PDFs.

**Not covered:** columns with almost no space between them, tables of two columns without bold names, cells that span columns, PDFs whose text is drawn in another order, and other programs than the two tried.
PDFs indexed before are read again at the next **Update index**.

### Highest and lowest values

"Which part has the lowest stock?" is about every row of a table. The model sees a few passages of a long table, and even with the right row among
them it named another one, in a sentence that looks like any right answer: 6 of 30 were right over the three sets below. The citation check can't see it.

**What was built.** `rag/extremes.py` puts the whole table together again from the index, compares the column in code and gives the model the row as a passage to cite.
A wrong comparison would look just as certain, so it only happens when every word of the question is accounted for: by the column, the section or the file name, or the
cells of the rows meant ("the highest price of a valve"). It stays out when two columns or two tables fit, when units are mixed, when a row
may be a total, and for questions that need more ("except"; "over 100" is [read by other code](#results-over-some-of-the-rows) now). The passages with the other rows are then left out.

**Results** (`eval/table_extremes.py`; made-up tables of 7 to 180 rows, 4 passages; every answer read, in `eval/results/table_extremes_answers.jsonl`):

| Questions | Right before | Now |
|---|---|---|
| First set, to design it | 3 of 9 | 9 of 9 |
| Second set, new when first run | 1 of 11 | 7 of 11 at first, 11 of 11 after the changes below |
| Third set, run once on the finished design | 2 of 10 | **9 of 10** |

The second set showed two faults. The passage of a tiny section also holds the text after it, so one shop's table counted as another's too; now only a section's own text
is compared. And the model passed over the given row for one in the raw table once, and named a trip by its city; now the row is spelled out with its column names and
the raw rows are left out. That also made answers faster: 41 s to 29 s on average in the third set.

The miss in the third set: "under the flag of Malta" was taken for a comparison like "under 100", so the model was on its own and gave the right tonnage to the wrong ship. "Under the" no longer
counts as one, and the question is answered rightly now; the score stays as it was measured. One answer of the second set called a distance "miles", which the table does not say.

**Ordinary questions:** of 507 public test questions, 4 ask for an extreme by their words ("the minimum passing grade"), and none of them gets a comparison.

**Not covered:** totals, averages and counts (see [below](#totals-averages-and-counts)); numbers written as "1.234,56"; dates ("the latest delivery"); tables that are not Markdown once read;
and a table the search did not find.

### Totals, averages and counts

"What is the average price of a seal?", "How many trips went to Lima?", "Which parts have a stock above 850?": the model got 1 of 11 such questions right on the third
set below, and none on the first two. It added up the rows it could see, with mistakes, and named rows that don't fit, also in a table of 12 rows it saw whole.

**What was built.** `rag/totals.py` works these out over the whole table, with exact decimals, by the rules of [the section above](#highest-and-lowest-values): only when every word of the
question is accounted for. Some traps it has tests for: a total row is not added in; "how many cities" counts different cities, not rows; "how many trips went to Berlin" is
not 0 when the table has no Berlin; "how many valves do we have" may mean the stock, so it is left alone; "is the total above 5,000" is not the total of the rows above
5,000; percentages are not added up; "12 May" is not 12 of a unit called May (which the highest and lowest values had wrong too).

**Results** (`eval/table_totals.py`; made-up tables of 12 to 95 rows, 4 passages; answers in `eval/results/table_totals_answers.jsonl`; counted by reading every answer, because the script
passes some wrong ones):

| Questions | Right before | Now |
|---|---|---|
| First set, to design it | 0 of 8 | 7 of 8 at first, 9 of 9 after the changes below (one question added) |
| Second set, new when first run | 0 of 10 | 8 of 10 at first, 10 of 10 after the changes below |
| Third set, run once on the finished design | 1 of 11 | **11 of 11** |

What the first two sets changed: told that no reading of one station was over 700, the model named a day of another station. So no raw table rows are shown next to a result any more. It
also doubted results that were worded awkwardly ("26 different entries in the 26 rows with lima. However, it is not specified how many went to Lima"), and argued two right months out of a list
of six. The result now starts with "The answer is", and the rows are named as "where City is Lima". "Cost" and "Price" stand for each other when a table has only one of them.

An answer of the third set took 23 s on average, from 80 s, because the raw rows are not read. The ten highest and lowest questions of the third set above were asked again after these changes: all right.

**Ordinary questions:** none of the 507 public test questions gets a calculation.

**Not covered:** shares, dates, two tables together, and a table the search did not find. Groups, two limits and medians came later (next two sections). More than 15 rows above a limit are counted, and the first
15 named.

**In a conversation.** Asked after "What was the total rain in Bergen?", the question "What was the average reading at the North station?" was rewritten as a follow-up to "... in the
document about the rain in Bergen", which fits no table. A question that names its table and that code can answer as it was typed is now left as it is, which also saves the
rewrite. Of the 82 follow-ups in the test files, 81 can't be affected, because they ask for nothing that is worked out. Tried in the app with four PDFs: three such questions in a row,
all right, 12 to 16 s each.

### Per group, and between two limits

"What is the average price per genre?" and "Which books have between 300 and 340 pages?" were left to the model, which got 1 of 27 right, by guessing. It wrote out long sums with numbers that
are not in the table, or took the stock of a part for the number of parts.

**What was built.** `rag/totals.py` now also gives a result for each entry of a column ("per city", "for each kind", "by genre", years too), names the group with the highest or lowest
result ("Which city has the highest total cost?", "What is the most common language?"), gives the highest or lowest row of each group, and takes a range as well as one limit. The rule stays: every
word of the question must be accounted for. So it leaves alone "cost per day", a rate and not a group; "for each city and year", because giving only the cities would look like an answer to
the whole question; ranges over two columns ("more than $100 and less than 5 days"); groups with rows that have no name; and "the total cost per trip" when the rows are the trips.

**Results** (`eval/table_groups.py`; tables of 70 to 90 rows, 4 passages; answers in `eval/results/table_groups_answers.jsonl`, all read by hand). The three sets were written before the code:

| Questions | Right before | Now | Time per answer |
|---|---|---|---|
| First set, to design it | 0 of 8 | 8 of 8 | 35 → 19 s |
| Second set | 0 of 9 | 9 of 9 | 59 → 22 s |
| Third set, run once on the finished design | 1 of 10 | **9 of 10** | 68 → 19 s |

The code worked out all 27 correctly. In the one miss the model rounded the averages again ("approximately €40" for 40.22), because the result called them "(rounded)". It now says "to two decimals", and asked again
the model gives them exactly.

**Other questions:** the 60 questions of the two sections above give the same results as before. Of the 507 public test questions, 11 are looked at because of their words ("the minimum Python version") and none gets a
result.

**Not covered:** words the table doesn't hold ("Who earns ..." with a column Salary), more than 25 groups.

### Second highest, medians and two groups

"Which part has the second highest price?", "What are the top 3 trips by cost?", "What is the median price per genre?", "What is the average price by genre and language?" and "Which cities have an
average cost above $4,600?" were still left to the model. It named a wrong book with confidence, or said it didn't know.

**What was built.** `rag/ranks.py` reads the places a question asks for ("the second highest", "the three cheapest", "the top 5 ... by cost", "which 2 parts have the lowest ...") and hands the plain question
to the code of the sections above. `rag/totals.py` also works out medians, more than one result ("the average and the median"), a result for each pair of two groups, the second or the top groups, and
limits on the results of groups. Every word of the question must still be accounted for. Equal numbers share a place, and the ones equal to the last of a "top 3" are named too.

**Results** (`eval/table_ranks.py`; tables of 70 to 90 rows, 4 passages; answers in `eval/results/table_ranks_answers.jsonl`, all read). The questions were written before the code:

| Questions | Right before | Now | Time per answer |
|---|---|---|---|
| First set, to design it | 0 of 7 | 6 of 7 | 58 → 20 s |
| Second set | 0 of 8 | 8 of 8 | 174 → 18 s |
| Third set | 0 of 9 | **8 of 9** | 59 → 20 s |

The code worked out all 24 correctly, at the first run. That says little about other wordings, because one person wrote the questions and the code. So 59 more questions were written to mislead it, and read. Four results were wrong or
misleading, two of them before this change too, and are fixed and tested: "Which year had more than 3 trips?" compared the year with 3; "Which cities have trips of more than 5 days?" named the trips and not the cities; "the
top 2 cities by average cost and number of trips" was answered for the cost only; and "the top 2 cities by cost" could name one city twice.

**The misses** came from the model: shown the right book, it said that the second lowest price can't be told from one row, and it called the part with the second highest price "the Bearing". The passage now says
that the whole table was compared and which row it is. Asked again, all 9 questions about places are right; the table above keeps the numbers of the first run. In one answer counted as right, four trips had the right names
and costs but were said to be in ascending order, and were not.

**Before,** one answer took 16 minutes, which is most of the 174 s: asked for a median, the model wrote "2, 2, 2, ..." until the length limit. See [Stopping repetition loops](#stopping-repetition-loops).

**Other questions:** the 87 questions of the three sections above get the same results as before. Of the public test questions, the same 11 are looked at because of their words, and none gets a result.

**Not covered:** the highest and the average in one question, the second highest of each group, groups compared with the average, "the top 3" of
times or ranks (the lowest ones are the best there), and three groups.

### Results over some of the rows

"What is the average cost of trips over 5 days?", "How many homes in Ghent have more than 3 rooms and a rent below €2,000?" and "What was the cheapest trip after 2022?" were still left to the model, because they
hold a limit and ask for a result.

**What was built.** `rag/conditions.py` takes the condition out of the question, keeps the rows that meet it, and hands the plain question to the code of the sections above. So it works with all of them: totals,
averages, medians, counts, groups, the highest, and the top 3. Up to three conditions are read, also years ("in 2022", "since 2020"). A condition only counts when it names one column of numbers, by name, unit or currency, and stands
behind a word for the rows. "Cities with more than 5 days" may mean the days of all their trips, and gets no result. When no row meets the condition, that is the answer.

**Results** (`eval/table_conditions.py`; tables of 70 to 92 rows, 4 passages; answers in `eval/results/table_conditions_answers.jsonl`, all read). The questions were written before the code:

| Questions | Right before | Now | Time per answer |
|---|---|---|---|
| First set, to design it | 1 of 7 | 6 of 7 | 196 → 15 s |
| Second set | 1 of 8 | **8 of 8** | 53 → 14 s |
| Third set | 1 of 9 | 9 of 9 | 55 → 18 s |

At its first run the code worked out 22 of the 24 correctly and gave no result for two of the third set ("the 3 largest homes by area with a rent under €1,000", "among homes with ..."). Both wordings were added before the answers
were measured, so the third set is no longer unseen, and the second set is the fairer number. The one right answer of the second set before gave a wrong reason.

**The miss:** shown the right row, the model said that the cheapest part is "the Seal" instead of KX-166, as it had with places before. The result now names the row for every highest and lowest value. Asked again with that wording, all 33 questions about one highest or lowest row are right (30 of them from [the first of these sections](#highest-and-lowest-values)); the table above keeps the first run.

**Misleading questions.** About 130 more were written to mislead it. Four results were wrong or misleading, and are fixed and tested. "Is the total cost of trips over 5 days more than $1,000?" took the $1,000 for a second condition. Three were older than
this change: "How many days did trips over $500 take in total?" compared the days with 500, "the total number of rooms in homes over 60" looked for more than 60 rooms, and "the cost between 2021 and 2022" was read as dollars.
One is left: "the trips we planned" is taken for the trips by plane, because the two words share a form.

**Before,** one answer took 18 minutes. See [Stopping repetition loops](#stopping-repetition-loops).

**Other questions:** the 111 questions of the four sections above get the same results. Of the public test questions, the same 11 are looked at, and none gets a result.

**Not covered:** exact numbers ("trips of 5 days"), dates, shares, two conditions joined by "or", comparisons between two sets of rows ("more in 2022 than in 2021"), and two tables together.

### Table questions by other people

The tables and questions of the five sections above were made up by the person who wrote the code. The public [Spider](https://yale-lily.github.io/spider) benchmark (CC BY-SA 4.0) has databases and questions by other people, with the SQL that answers them.
`eval/table_spider.py` writes each database out as a document with one table per section. Of a sample of 200 questions about 20 databases, 85 are about one table of at most 450 rows: 42 to work with, and 43 about 10 other databases.

**What the code worked out at first was little, and partly wrong.** In the first half it gave 2 results. In the second, 5, and 3 of them were wrong: "How many poker players are there?" counted the 7 rows of another table, "How many dogs went through
any treatments?" the 3 types of treatment, and "the year that had the most concerts" was the highest year of another table. Made-up documents with one tidy table each had never shown this.

**What was changed,** on the first half: the numbers of an "Employee ID" are names and not numbers; rows are called by their name instead of their ID; "Count the number of", "Return the", "youngest", "older than" and "100 million" are read;
a name of several words is one name ("North America"); of several tables, the one that the question names is used; and "the average, minimum and maximum age" is one question. A word that fits several kinds of cells ("republics", with
"Federal Republic" and "Czech Republic") gets no result.

**The second half, opened once after that:** 9 results, 6 right, 1 right by chance (the highest year again) and 2 wrong (the treatments again). So a count now needs proof that the rows are the things counted, and "the most concerts" can't be the highest year.

| Code only, after all changes | Before | Now |
|---|---|---|
| 85 questions about one table | 7 results, 3 wrong | 16 results, 0 wrong |
| 100 questions that need several tables, where a result is easily wrong | 3 results, 3 wrong | 2 results, 0 wrong (they name the shop and the department by ID) |

Both halves have been seen by now, so this is no score on unseen questions; the first run on the second half is the fair one. The 100 questions were run after the changes, and showed one more wrong count (airlines instead of their flights), since fixed.
Every question was also asked of the tables of all other databases. 4 get a result, and each is right for the table that it names.

**Real answers** to the 16 questions with a result (`eval/results/table_spider_answers.jsonl`, all read): 7 right before, **16 now**, in 19 s instead of 41 s on average. For one of them the benchmark's own number is off: its SQL counts a missing horsepower as 0.

The other 69 of the 85 questions got no result here. The next section is about them.

### Lists of rows

What does the model do with the 69 [Spider](#table-questions-by-other-people) questions that the code left to it? All were asked and every answer read: **22 of 69 right.** Looking up one row works ("the airport with code AKO", "the content of the series Sky Radio").
Lists and counts over several rows don't: asked for the 10 employees by age, it named the youngest and the oldest; of 6 conductors who are not from the USA it found 2; "CD or DVD" was counted as 6 orchestras instead of 11.

So `rag/listed.py` now writes such lists out: the columns asked for, in the order asked for (numbers, dates or letters), up to 25 rows. And `rag/conditions.py` reads three more kinds of condition, for lists as well as for counts, averages, highest and lowest values:
one of several values ("in Ghent or Bruges"), a value to leave out ("not from the USA") and an exact number ("with 4 rooms").

As before, nothing is said when it may be wrong. "Which cities do not have a loft?" is not about the homes that are no lofts, "Which staff are not in Sales?" is unclear next to "Field Sales", and "What are the options?" asks for more than their names.

| Code only, 85 questions about one table | Results | Wrong |
|---|---|---|
| Before | 16 | 0 |
| Now | **42** | 0 (one differs from the benchmark, whose SQL counts a missing horsepower as 0) |

| Real answers to the 26 questions with a new result | Before | Now |
|---|---|---|
| Right | 5 | **25** |
| Average time | 72 s | 42 s |

The 26th has the 12 conductors in the right order, but writes its citation as "(1)" behind every name, which reads like their years of work (such a citation is now put into square brackets). All answers are in `eval/results/table_spider_lists_answers.jsonl`.

**These questions are no unseen test:** all 69 had been read before the code was written. The checks against wrong results: the 100 Spider questions that need several tables (still 2 results, both by ID), every question asked of the other databases (4 results, each right for its table),
512 questions of the other evaluation sets against the tables of the documents (none gets a result), and about 100 misleading questions about four made-up tables, now partly in `tests/test_listed.py`.

**Not covered:** the other 43 questions, 17 of them right. Next to the lookups that work, they ask for the first or latest date, for two results at once, for a part of a word, or for something that is only clear from another table.

### First and latest dates

"How much did the most recent visit cost?", "When was the drill last visited?", "the five latest contracts": the model compares dates no better than other numbers. `rag/dates.py` reads a column of dates ("2024-03-05", "5 March 2024", "March 5, 2024", "05/03/2024" when the
table shows which number is the day), finds the first or latest rows, and gives them to the model.

`eval/table_dates.py` has two made-up tables: 48 service visits to work with, and 56 contracts with other wordings, written before the code saw them. The code got all 8 results of the second one right at its first run. Real answers, all read (`eval/results/table_dates_answers.jsonl`):

| | Before | Now |
|---|---|---|
| Service visits, 7 questions (development) | 3 right | **7 right** |
| Contracts, 8 questions (unseen) | 1 right | **8 right** |
| Average time | 35 s | 18 s |

Before, the model took the latest date of the passages that it had been shown, or simply the last row of the table. "How much does the most recent treatment cost?" of the Spider benchmark is right now, too.

**Nothing is said when the date isn't clear:** "the last invoice" of a table with a date sent and a date paid, a "last inspection" when the table also has planned ones, or "05/03/2024" when no row shows the order. "The oldest employee" is not the one who started first, and "the last visit" is not about a column
"Next visit"; that last mistake was in the first draft, and misleading questions found it. As before, none of the 512 ordinary questions gets a result.

**Not covered:** "the last visit to each machine", "the second most recent", and versions, because the version released last may be an update of an older one.

### Columns that say yes or no

"Which customer has the most paid orders?" was worked out over **all** orders: "paid" is the name of a column, so the word counted as known, and it chose nothing. The result looked certain and answered another question. Trick questions about shares (next section) found it.

`rag/flags.py` recognises columns that hold both answers (yes/no, Y/N, true/false, ticks). "Paid orders", "were not paid", "without a balcony", "uninsured" and "where pets are allowed" now choose rows. An empty cell means no only next to ticks; otherwise it is left out, and the result says so.
Used in another way ("the balcony size", "a balcony or furnished"), nothing is worked out.

`eval/table_flags.py` has two made-up tables to work with and two others, written before the code. Real answers to the 12 questions about the second pair, all read (`eval/results/table_flags_answers.jsonl`):

| | Before | First run | Now |
|---|---|---|---|
| Right answers | 0 of 12 | **11 of 12** | 12 of 12 |
| Average time | 29 s | 12 s | 14 s |

The code had all 12 results right at its first run. Once the model said "I don't know" to "16 rows with Projector: no"; "16 rows with no under Projector" is understood. The first count gave the old version 2 right answers, but one names the right sport with a wrong number, and the other says 12 rooms instead of 16.

**Not covered:** other wordings such as "flats that allow pets", and columns with a third answer ("partly").

### Shares

"What percentage of the trips were by train?" is two questions that the code can already answer: how many trips were by train, and how many trips there are. `rag/shares.py` asks both and divides, also for sums ("Oslo's share of the total cost") and for each group ("the percentage of shows per genre").
Both parts have to be clear by the same rules as before, and count the same things.

`eval/table_shares.py`: 8 questions to work with, and 14 about two other tables, written before the code. At the first run the code had 11 of the 14 right and none wrong; "took place in" and "works in" were added after that. Real answers, all read (`eval/results/table_shares_answers.jsonl`):

| 14 questions on unseen tables | Before | Now |
|---|---|---|
| Right answers | 0 | **13** |
| Average time | 84 s | 29 s |

Before, the model added up the rows it was shown, for up to two and a half minutes, and got 60% instead of 35.6%. The one that is still wrong gets no result: "earned more than €15,000" doesn't name the column "Earnings" clearly enough. It is right since [limits without a column](#limits-without-a-column).

**Nothing is said** when a part isn't in the table ("were cancelled"), for a column with losses, where a share means little, and when the table has percentages of its own. The earlier table questions (42 + 43 and 801 of Spider, 512 ordinary ones) give the same results as before both changes.

**Not covered:** shares of a share. "How many percent more than in 2021" came next.

### Two groups compared

"How many more trips went to Oslo than to Lima?" names two entries of one column, so it is two plain questions again. `rag/compared.py` asks the code for both and subtracts. It covers counts, totals and averages, a change from one year to another (also in percent), and "more by train or by plane?".

`eval/table_compared.py`: 8 questions to work with, and 14 about two other tables, written before the code. At its first run the code had 11 of the 14 results right, none wrong and 3 missing; after three wordings were added, 13. Real answers, all read (`eval/results/table_compared_answers.jsonl`):

| 14 questions on unseen tables | Before | Now |
|---|---|---|
| Right answers | 0 | **13** |
| Average time | 63 s | 20 s |

Before, two answers named the right group, but with made-up totals, so they aren't counted. The script's own count differs: it only looks for a name or a number, and it misses names written in small letters.

**When the question has it the wrong way round, the answer says so.** Asked how many more nurses work the day shift, when 6 fewer do, the old version said "3 more". Now it says "not more but 6 fewer".

The question that is still wrong is "How many more nurses over 50 ...": nothing says that 50 is an age, so there is no result and the model guesses. The next section is about that.

**Nothing is said** when it isn't clear what to compare: "How much more does a trip to Oslo cost?" (an average?), "the cost in 2022" (total or average?), "seals than valves" of a table that also has their stock, three groups, two groups in different years, or "the percentage difference between" two of them (a percentage of which one?).
Trick questions found the mistake with the stock in the first draft. The earlier table questions give the same results as before, and none of 512 ordinary and 834 Spider questions gets a comparison.

**Not covered:** "how many times more", "than last year" without the year, and more than two groups.

### Limits without a column

"Nurses over 50" doesn't say that 50 is an age, and "earned more than €15,000" doesn't say which column holds the earnings. Both had no result before. `rag/unnamed.py` writes the name of the column into the question, and the rules for limits decide the rest. It is careful about it:

- A bare number is an age only for people ("members over 60"), if the table has one column with ages. For anything else the question has to say so ("aged", "years old"). "Orders over 50" are not 50 years old, and "over 50 hours" is no age either.
- A verb has to fit the name of a column with that currency: "earned" a salary or takings, "pay" a fee or a rent. "Films that cost more than €15,000" is not about their takings.

`eval/table_unnamed.py`: 6 questions to work with, and 12 about two other tables, written before the code. At its first run the code had 11 of the 12 results right, and none wrong. Real answers, all read (`eval/results/table_unnamed_answers.jsonl`):

| 12 questions on unseen tables | Before | Now |
|---|---|---|
| Right answers | 1 | **11** |
| Average time | 58 s | 13 s |

Before, one answer said that no member is under 18, and that the youngest is 15. The one right answer was for "older than 65", which the code knew already. "How long were the films that earned under €10,000 on average?" still gets no result, because "how long" doesn't name the column "Minutes".
The two questions that the last two sections left open are right now as well.

**The Spider questions found a mistake.** "What are the different countries with singers above age 20?" listed the singers instead of their countries. "Which countries ..." was right before, and now both are. Of the 834 questions, 3 more get a right result, none a new wrong one, and none of the 512 ordinary questions gets a result.

**Not covered:** "people" in a table of employees, "older than the average", and ages of things without the word ("machines over 10").

### 834 unseen table questions

The sections above end with rules that were written after reading the questions. For a fair test, the rest of the [Spider](#table-questions-by-other-people) development set was used: 834 questions about the same 20 databases, none of them read before. One half (10 databases, 500 questions) was opened to
work with; the other (10 databases, 334 questions) stayed closed until the code was committed. Questions about longer tables than 450 rows are left out, which leaves 801: 411 about one table and 390 that need several.

**The code as it was, on both halves:** 142 results, 132 right (**93%**) and 10 not. The first count said 135: the check accepts a result that has the right number anywhere in it, so every result was then read or compared more strictly. The ones that were not right:

- "the number of cartoones written by Joseph Kuhr" and "List all cartoon directed by Ben Jones" (twice) were about the entries of the column that the question gives: 1 instead of 2, and "Ben Jones".
- "the total number of matches" was the sum of the match numbers, and "the best rank" a list of all rows.
- "How many different degrees are offered?" counted the degree programs of the students, and "the section named h" gave all sections.
- "houses or apartments with more than 1 room" can be read in two ways.
- Two right rows were named by a code or an ID, where the question asks for the name, which only another table has.

**What was changed** with the open half: `rag/wording.py` reads other wordings of counts ("the offices and the number of employees in each", "grades with 4 or more students", "the year with the fewest matches"), "the horsepower of the car with the highest weight", "cars produced in 1974" and "high schoolers" of a table "Highschooler".

**The closed half, opened once after that:** 66 results, 59 right and 7 not. The new wordings gave 4 more results there, all right; the 7 come from the older rules. Then they were fixed, too.

| Code only, 801 questions | Results | Right |
|---|---|---|
| Before | 142 | 132 (93%) |
| Now, after all fixes (no unseen score) | **169** | 168 (the last one names the right employee by ID) |

The benchmark's own SQL is off for 3 of these: it compares a missing horsepower as a word, or counts it as 0. For 2 others it finds nothing because the cells have a space at the end. These results count as right.

**Real answers** to 18 questions whose result has changed, the 9 of the closed half and 9 drawn from the 35 of the open one (`eval/results/table_spider_fair_answers.jsonl`, all read): 8 right before, **17 now**, in 23 s instead of 38 s on average. The one that is still wrong gets no result
any more ("How many different degrees are offered?"), and the model guesses 5 instead of 3. Two of these answers were first given with IDs instead of names, because two names occur twice; now both are in the result.

**What this says:** on tables and questions that nobody has tuned it to, expect up to about 1 in 10 of the worked-out results to be wrong or not what was asked. The prompt shows the model what was counted ("the number of different entries under Written by"), and so does the source shown with an answer.

**Not covered:** the other 243 questions about one table get no result, and those that need several tables are left to the model.

### Two versions of one document

**How it was found.** 12 questions about made-up everyday documents (rules that conflict, wrong assumptions, facts from two documents, exceptions) went mostly well: 10 right. The conflicting files were
short, though, with the date next to the rule. In a longer handbook the date is on the first page only. With the handbooks of 2022 and 2025 in one folder, none of 6 answers said which rule counts: "between 110 and 140
euros", or 25 days of holiday instead of 28, with an invented reason.

**What was built** (`rag/versions.py`). Documents with the same title, apart from dates and version words, that share at least 45% of their words are taken for versions of one document. Versions shared 55-92%, and the
most alike of 68 pairs of different public documents 27%. The title keeps "Brio 2" and "Brio 5" apart, whose manuals share 90%. The sentence in which each document dates itself is shown to the model word for word, and code
compares the dates. The model is given a sentence to fill in: the newest answer and its date, then what the older one says. All of their passages are shown, because two documents can look like versions and both count, such as
two rental contracts. Only a question about "the rules of 2019", or what something cost "in 2022", is shown the version of that time alone. Without dates, the answer says that the documents
don't show which one is current. The source cards name the file and the version.

**Results** (`eval/versions.py`; the app's default settings; answers in `eval/results/versions_answers.jsonl`, all read by hand). Right means: the rule that counts is given as the answer, not as one of two equal ones; for the other
kinds, the right document's value.

| Questions | Before | Now | Of these, which of two rules counts |
|---|---|---|---|
| First set, to design it | 4 of 8 | 8 of 8 | 2 → 6 of 6 |
| Traps, to design it: two valid contracts, no dates | 3 of 4 | 4 of 4 | |
| Second set | 3 of 8 | 8 of 8 | 0 → 4 of 4 |
| Third set | 4 of 8 | 8 of 8 | 1 → 4 of 4 |
| Fourth set, about an older version (3) and the current one (2) | 1 of 5 | **5 of 5** | 0 → 2 of 2 |

The second and third sets were unseen when first run: 8 of 8 and 7 of 8. The miss gave the size of 2024 for "under the rules of 2019", although the hint named the right document. The fourth set was written to test that
kind of question, and naming the right passages by number got 5 of 5, but one answer went on to list every other rule for two minutes. Another wording was short and gave a number of the wrong version. So the wording
isn't trusted with it any more: when code knows which version a question means, the passages of the others are left out of the prompt, and all 6 such questions are right. The sources still list them. These 6 had been seen by then. All
other questions of the second and third sets were asked again with the finished hints and stayed right. Reading the hints of all questions also showed three mistakes that no answer had: two pairs of versions mixed in one hint, a hint about another document than the best
passage's, and an ordinary word that only the old rules use pointing to the old rules. Before all this, the outdated rule was given as the answer in 5 of the 14 questions of the first three sets about which rule counts.

**A list question that wasn't one:** "How much can I spend on courses each year?" was read as a request for a list. "How much ... each year" is a rate now; none of the 1,030 public questions changes.

**List questions** were worse. "List all rules of the employee handbook" gave the rules of 2022 from first to last, without a word about the edition of 2025. The two versions have the same headings, so the two best candidate lists were
the same list twice, and the model could only guess. It also merged versions into a rule that none of them has ("60 to 90 euros a month"), and answered "the handbook of 2022" with "I don't know".

Now one version is chosen before the list is: the one the question names, else the newest. The others' passages are left out, and code compares the parts the answer uses, section by section, and writes below it: "This list follows
handbook-b (1 March 2025), the newest version. handbook-a (1 January 2022) says something else about: Working hours; Holidays. It also has: Smoking." Without dates, the list follows the version of the best passage, and the note says that the documents
don't show which one is current. Two documents that both count, such as two contracts, are left alone when the question names one of them.

| List questions (`eval/version_lists.py`, answers in `eval/results/version_lists_answers.jsonl`, read by hand) | Before | Now |
|---|---|---|
| First set, to design it | 1 of 5 | 5 of 5 |
| Second set | 1 of 4 | 4 of 4 |
| Third set | 1 of 5 | 5 of 5 |
| Fourth set | 2 of 4 | 3 of 4 |

The second set was right when first run. The third got 3 of 5: two answers followed the right version and stopped after the first of three sections, because passages of other documents were still in the prompt. They are left out now
when the version's list is the only candidate. The fourth set was written after that change and run once. Its miss is the same before and after: "List all differences between the ferry conditions of 2020 and 2025" gets "I don't know". The 68
pairs of public documents are still all taken for different ones, so nothing changes for them.

**What changed?** "List all differences between the ferry conditions of 2020 and 2025" got "I don't know", and "Did the opening times change between 2023 and 2026?" a plain "did not change", although they had. Comparing two texts needs no model, so
code does it (`rag/changes.py`): it splits the same section of both versions into sentences and quotes those that differ, each with its date and passage. If the question names a part ("sick leave"), only that one is shown and the others that differ are named; if
that part is the same in both, the answer quotes it and says so. A sentence that only moved is no change, and a section with a new heading is recognised by its sentences. The versions are the two that the question names, else the newest and the one before it.

| Questions about changes (`eval/version_changes.py`, answers in `eval/results/version_changes_answers.jsonl`, read by hand) | Before | Now |
|---|---|---|
| First set, to design it | 3 of 5 | 5 of 5 |
| Second set | 1 of 3 | 2 of 3 |
| Third set | 1 of 4 | 4 of 4 |
| Fourth set, written afterwards | 2 of 5 | 5 of 5 |

These answers take 1 to 4 seconds instead of 16 to 187. The first run of the fourth set got 4 of 5: "Has the ferry become more expensive?" wasn't recognised as such a question, and is now. The miss in the second set isn't about versions: asked for the difference between
two coffee machines, the model also gives them the prices of a gym's contracts, before and now. A question like "the difference between a monthly and a yearly contract" is left to the model, as is everything when the best passage's document has no other version.

**Correct answers were flagged.** The citation check adds the document's date to each passage, because the answer may cite it. It was added at the end, where it belonged to the next section when a passage ran on into it, so "42 euros, valid from 3 February 2026"
could be flagged. It stands below the passage's heading now. None of the 60 quotes in the first three sets is flagged, by either check.

**Not covered:** what a change means ("is the new contract better for me?"), and a sentence whose wording changed but not its meaning, which is shown as a change; a new version with another title, or rewritten so much that
fewer than 45% of the words are shared; dates written in words of other languages; and a document that only says "draft". The dates are compared with each other, not with today, so a version that starts next month is
called the newest, with its date.

### Rules with exceptions

"For shorter distances you take the train, unless the train takes more than eight hours." Asked "My trip is 500 km and the train takes ten hours. May I fly?", the model quoted this sentence and concluded that
flying is not allowed. On 36 such questions about made-up rules (`eval/exceptions.py`, the app's default settings, read by hand), **10 answers were wrong or contradicted themselves**: 2, 3 and 5 of 12 in the three sets.
Some mix up two rules: "music is not allowed on Sundays", where only drilling is. The passages were right every time, and the citation check passes such answers, because the sentences they quote are real.

**Four other prompts, none better:**

| Prompt | Right |
|---|---|
| None, as in the app | 10 of 12; 4 of the 6 hardest |
| "First the rule and its exception, then whether it applies, then yes or no" | 9 of 12; 3 of the 6 |
| A sentence to fill in: "The rule is ... It does not hold when ... Here ..., so the exception applies / does not apply. Yes / No" | 3 of the 6 |
| The same, with the rule split at "unless" by code | 3 of the 6 |
| "Think it through step by step" as the last instruction, the answer at the end | 2 of the 6 |

Most wrong answers say correctly that the exception applies, and then "No". The answer isn't stable either: with another random seed the app answered the train question correctly. This is the limit of a 7B model, so the answers are left as
they are.

**What was built** (`rag/exceptions.py`): under the answer to a yes/no question, the app and the command line show the rule in the document's own words when it has an exception ("unless", "except", "only if", "as long as" ...), and say that the model often
draws the wrong conclusion from one. The sentence must be in one of the best three passages or a cited one, and share two words with the question. No model is involved, and it takes no time.

- **New questions, written after the code** (`python eval/exceptions.py rules`): 14 of 15 as expected, 4 of them questions where nothing should be shown. The miss is "only allowed on the lower field".
- **The 36 questions above:** a rule is shown for 24, and for 5 of the 10 wrong answers. The other 5 are about rules without such a word ("Drilling is also not allowed on Sundays").
- **Ordinary questions:** 1 of the 93 yes/no questions of the public question sets shows a rule, and it is the right one.

**Tried and dropped: a form before the answer.** One extra call had the model fill in the facts, the rule, the exception, whether it applies, and yes, no or "not said". When it came to yes or no, the answer was told so. The form was
shaped on the 36 questions above. Then 24 new ones (`fresh`), written before the code was finished, were asked once with and once without it. All answers were read by hand; an answer that leaves the question open counts as wrong.

| | Without the form | With it |
|---|---|---|
| The 36 questions it was shaped on | 26 | 32 |
| **24 new questions** | **18** | **20** |
| Seconds per answer, new questions, average | 20 | 50 |

- **The gain mostly didn't carry over:** on the new questions, three answers got better and one got worse. "I have lived here for four years. Can I leave with one month's notice?" was right before; the form said yes, and the answer followed it.
- **It answers where the documents don't:** "I have a cold. May I skip the lab?" changed from "the passages do not specify" to "you may not skip the lab". The other 38 ordinary questions show no new mistake of this kind.
- Two answers better out of 24 can be chance, and every such question would take 2.5 times as long. So the app doesn't have the form.
- **The rule shown under the answer helped less here:** it appeared for only 1 of the 6 wrong answers, which led to the next step.

**More wordings for the rule under the answer.** It knew "unless" and "except", but not "this does not apply if", "can only borrow a camera after", "with the written consent of", "exempt", "however" or "otherwise". Two more sets of questions about made-up rules
(`python eval/exceptions.py wordings`, `wordings-last`) check that the deciding sentence is shown, or nothing when there is none:

| | Before | Now |
|---|---|---|
| `wordings`, used to build it | 0 of 20 rules | 20 of 20 |
| **`wordings-last`, written afterwards, first run** | **1 of 18 rules** | **7 of 18** |
| `wordings-last`, after closing the gaps it showed | | 12 of 18 |
| Questions without such a rule, both sets | 10 of 10 show nothing | 10 of 10 |

- **7 of 18 is the honest figure for new wordings.** 12 is after "only in", "the rule is not valid for" and similar were added, so it is no longer unseen. Rules without any telling word stay out of reach: "Those with a box seat may go in at any time."
- **The 16 wrong answers of the 60 questions above:** a rule is shown for 11, from 6. For 2 of the 11 it is a rule about something else.
- **Ordinary questions:** 3 of the 93 yes/no questions of the public sets show a rule, from 1, and all three fit. "Instead of" and "however" at first brought up unrelated sentences of software manuals.

### Unrelated documents

With several documents in one folder, an answer about one can take facts from another. `eval/mixing.py` asks 36 questions about five folders of made-up documents (a gym next to a nursery, a pool next to a museum); the answers are in `eval/results/mixing_answers.jsonl`, read by hand.

**The harmful case is a question that the right document doesn't answer.** "At what times is the gym open?" got "The gym is open from 7:30 to 17:00 [3]", the opening times of the nursery. "Is music allowed in the sauna?" got "No", a rule of a camping site.

**What was built** (`rag/subject.py`): when the question names what a document is about, by a word of its title, passages of documents that never mention that word are left out. If the answer then is "I don't know", the closest sentences of those documents are quoted
below it with their source, chosen by the re-ranker and copied by code.

| Questions, right answers | Before | Now |
|---|---|---|
| The document asked about doesn't say | 7 of 12 | 12 of 12 |
| The answer is in a general document that doesn't name the subject | 2 of 4 | 1 of 4, and 1 quoted below "I don't know" |
| All others: one document answers, or several are needed | 13 of 20 | 13 of 20 |

- **The cost** is the second row: "Where do I complain about the museum?" was answered from a page about all buildings of the town, which never mentions the museum. Now the answer is "I don't know", followed by that sentence ("... go to the desk in the town hall, room 12").
- **Order of the work:** the first set shaped the rule. In the first run of the next two, one answer was still wrong (a dog in the garden), because the rule kept out when the best passage came from another document; that condition was removed. The fourth set was written to break the
  rule and led to the quotes. The fifth confirms the final code: its one false answer is gone and no right one was lost.
- **Two topics:** in "Can I end my gym contract, and what does lunch cost?" only the first half names a document, so nothing is left out. 10 such questions lost no document they need.
- **Public questions:** 146 with a known answer text, 63 of them with passages of several documents. The rule acts on 4 and never removes the answer. Few of them name a title, so this shows little beyond that it rarely interferes.
- **Tried and dropped: leaving out what scores far below the best passage.** On the public questions it looked perfect, with no answer lost at any limit. But they all have one topic. In "What is the notice period, and may a child with a fever come?" the document with the notice period
  scores 10 points below the best passage, like an unrelated one.

**Not covered:** questions that name no title word ("What happens if I am late?"); documents without a telling title or file name; an answer that says it found nothing in other words than "I don't know" gets no quotes. Two documents that are both about the question: next section.

### Similar documents

Two manuals of one maker, two rental agreements, two plans of one service: their passages read almost the same, and the model gives one the facts of the other. "How do I clean the milk frother of the Brio 2?" got "rinse it after every use", but only the Brio 5 has one. "What is the difference between Statistics 1 and Statistics 2?" got "both have a computer lab". The rule above doesn't help, because all of them are about "Brio".

`eval/mixing.py similar-dev` and `similar-held` ask 24 questions about 10 such documents and a general one; the answers are in `eval/results/mixing_answers.jsonl`, read by hand. An answer that leaves out a difference it was asked for counts as wrong.

**What was built** (`rag/similar.py`): two documents are of one kind when their titles differ in one word or number (else their file names) and they have the same headings or mostly the same words.

- The question names one of them: the passages of the other are left out, unless that one mentions it or the question compares. After "I don't know", its closest sentence is quoted with its source.
- It names several, or none: the prompt lists the sections that only one of them has ("Milk: in brio-5, not in brio-2").
- It asks what they have in common: such sections are not shown at all. Telling the model that they are no part of the answer didn't help.

| Questions, right answers | Before | Now |
|---|---|---|
| Development | 6 of 11 | 11 of 11 |
| Held out, run once | 9 of 13 | 11 of 13 |

- **Held out:** the two courses no longer share a computer lab, and the comparison of two flats no longer forgets the garden. Two answers are still wrong. Asked what the flats have in common, the answer no longer gives both a garden, but calls the rents "the same: 640 and 780 euros". The comparison of two plans leaves out how long copies are kept, before and now.
- The three held-out questions about something the named document doesn't say were right before too; in the development set both were wrong. So the gain there is less certain than the table suggests.
- **Public documents:** in 5 sets with 2 to 9 documents each, no two are of one kind, so nothing changes for them. "arborist" and "npmcli config" have such titles and are told apart by their headings.

**Not covered:** documents of one kind with differently built titles ("Brio 2" and "Manual for the Brio 5 Plus"); a difference inside a section that both have, which the note doesn't list; and questions about one of them that also hold a word such as "other", "than" or "better", where all are shown.

### What the model adds of its own

**Why:** asked what it costs to take a dog on a ferry, the model cited five right sentences and added "the cost is included in the regular ticket price". No passage says so. The page still said that all cited sentences match, because the added sentence cites nothing and only cited sentences were checked. Of 1,084 saved answers with citations, 453 have at least one uncited sentence: introductions, conclusions, advice, and some inventions.

**What can't be told:** whether such a sentence is true. On the development answers, no limit on shared words separates the two: "Therefore, you may not fly" is wrong and shares most of its words, while many true rewordings share few. So nothing is called false. What is pointed out is that a sentence names no source.

**The rule** (`rag/unsourced.py`): a sentence without a citation is underlined unless a passage backs it. That means 1-3 neighbouring lines hold at least 90% of its words, or the inference model of the [meaning check](#checking-what-a-cited-sentence-means) gives those lines a probability of at least 0.7 of saying it. Introductions, code, tables and "the documents don't say" are left out.

**Citations have the same gap.** The word check accepts a cited sentence when half of its words are in the passage. "The laser cutter may not be used to cut acrylic because the material, PVC, is not allowed [1]" passed, although the passage only bans PVC. Such a sentence now gets a grey number unless the lines hold 75% of its words or the inference model reads them as saying it. It still counts as matching in the benchmarks, so older numbers stay comparable.

**Sentences written by hand** (`python -m eval.unsourced sentences`), 16 true and 16 false ones about three made-up documents, written before the check saw them. The rule for sentences without a citation was fixed by then. The rule for citations was added afterwards: its limit was chosen on the development answers, but the acrylic answer that prompted it is about one of these documents.

| | True | False or not in the documents |
|---|---|---|
| Without a citation: underlined | 3 of 16 | **14 of 16** |
| With a citation: shown as proven, before | 14 of 16 | 7 of 16 |
| With a citation: shown as proven, now | 13 of 16 | **1 of 16** |

**Saved answers**, with their passages found again by today's search:

| | Development | Held out |
|---|---|---|
| Answers with an underlined sentence | 91 of 240 | 68 of 224 |
| Accepted citations now grey | 118 of 444 | 84 of 405 |

- **Real answers:** 20 new questions that the documents answer only in part (`eval/results/unsourced_dev.jsonl`, `unsourced_held.jsonl`). In the 10 held-out answers the check pointed out both inventions found by reading them: "if you lose the key, you will still get your 2 euro coin back" and the acrylic.
- **Tried and dropped:** giving the inference model more text. With the closest lines of three passages joined, it excused 20 more of 152 development sentences, but also 4 of 9 false ones ("A ticket for the dog costs 14 euros").
- **Cost:** under 0.6 s per answer, once the model is loaded.

**Left:**
- **Much of what is marked is right:** conclusions, and true sentences in other words. The marks are therefore quiet, and say what to compare rather than that something is wrong.
- **False sentences that reuse the passage's words still pass:** "The night bus also runs on Sundays" is shown as proven, and "The laser cutter can be used without an introduction" is not underlined.
- **This only marks such sentences.** Getting the model to write fewer of them is the next section.

### Everyday documents, and calculations done again

`eval/everyday.py`: made-up everyday documents (a lease, minutes, a staff handbook, a manual and others) and questions that people ask them, answered in the app's default mode. I read every answer; this is the state before the change below, which adds a note and leaves the answers as they are.

| Questions | Right |
|---|---|
| 18 about a lease and minutes | 14 |
| 18 about a handbook and a manual, held out | 16 |
| 10 that need a calculation | 5 |
| 10 that need a calculation, held out | 7 |

**The worst mistake** was a rent of "1,675 euros", added up from 980, 140 and 55 euros. It is 1,175. The sentence with the three numbers was marked as proven, since they are right, and nothing was said about the total.

**Now code does the calculations again** (`rag/sums.py`): the ones written with signs ("565 + 639 + 694 = 1,900"), and sums and differences in words ("by adding ...", "subtracting ... from ..."). If the result is another one, it is put behind the line: "Calculated again: 565 + 639 + 694 = 1,898, not 1,900." A later step that uses the wrong sum is noted too.
The answer's own number stays, because sometimes the steps are the mistake: the lease's deposit was right, and explained as "3 * (980 - 140)".

| Answers | With a calculation | Wrong result, noted | Missed | False alarms |
|---|---|---|---|---|
| Earlier evaluations, 6,436 different lines | 39 lines | **16** | 0 | 0 |
| The 28 questions to work with | - | 5 answers, one of them only after a fix | 0 | 0 |
| The 28 held-out questions | - | 0 | 0 | 0 |

So the held-out questions don't show a benefit: no answer there had a wrong calculation in it. How often it helps depends on the question. Most of the 16 lines add up long columns of a table, and many such questions are worked out by code by now.

**What it doesn't solve:**
- **Results that are never calculated.** Asked what dinner and drinks cost per guest, the model listed 46 and 21 euros and stopped. Five of the held-out questions went wrong, and all of them left out the calculation or a part of it.
- **Wrong steps.** "38 + 96 + 54 + 17" is added up right now, but the museum's 8 euros are missing.
- **Right results look unproven.** "26 * 60 = 1,560 euros" is grey, because no passage has the number 1,560.
- Percentages of a number ("20% of 1,450"), dates, and calculations in words other than sums and differences aren't checked.

The first and third of these are the subject of the next section. Results: `eval/results/everyday.jsonl`.

### Calculations done before the answer is written

**What changed** (`rag/formula.py`): when a question asks for an amount, the model is first asked only for the arithmetic ("46 + 21"). Code does the calculation, and the answer is written with the result in view. A calculation is used only if every number in it stands in the passages or the question, or is a usual one such as 12 months. The passages come first in both requests, so Ollama reads them once.

| Questions | 1.15.0, right | Now, right |
|---|---|---|
| 18 new ones, written before the change: 12 need a calculation, 6 only look like it | 14 | **18** |
| 20 that need a calculation, from the section above | 12 | 15 |
| 8 about amounts that the documents don't give | 7 | 7 |

An answer to the 18 took 44 seconds instead of 42. Of the 8, the same question goes wrong both times: a price for storing furniture is made up from the price of the van.

**Some answers got worse.** The model misreads some conditions, and now a wrong sum looks finished:
- The lease's deposit, "three months' rent without heating and water", was 2,940 euros, which is right. Now it is 2,520, because the model subtracts the heating.
- "The phone over 24 months" gets the plan's activation fee added.

Of the 36 questions about the lease, minutes, handbook and manual, 8 get the first request. The other prompts are unchanged. Three of the 8 are newly right (the rent of 1,175 euros, two nights in London, 35% off a book) and one is newly wrong (the deposit). Of 6 questions about the sample handbook, three got a calculation that didn't belong, and the answer ignored it each time.

**Tried and dropped:**
- **A first request that offers the word NONE** for "nothing to calculate". The model took it for 16 of 22 questions.
- **A more careful note** ("It may have left something out ...: compare each number with the passages first"). On six questions it lost two right answers, the school trip and the family ticket, and the deposit was argued both ways.

**Right results are marked differently.** "26 * 60 = 1,560 euros" was marked as unsupported, because no passage has the number 1,560. If the calculation is right and its numbers are in the passages or the question, the sentence is now one to compare yourself, like others that no passage clearly says. It isn't marked as proven: whether it was the right calculation to do is for the reader to see. This also covers totals of amounts listed before, and results explained in words ("dividing 114 euros by 12").

**Fixed:** "adding the income, and then subtracting the costs" was read as one long sum, and a right result was called wrong.

**What it doesn't solve:** questions with "all" ("What do all pupils pay for the coach?") are answered as lists and get no first request. Sometimes the answer ignores a right result. A bare result without its calculation is still marked as unsupported.

Results for the 46 questions in the table: `eval/results/everyday_calculated.jsonl`.

### Saying what each number is

**Why:** the step above sometimes calculated the wrong thing, because the model misread a condition ("three months' rent without heating and water").

**What changed** (`rag/formula.py`): the model now writes what each number is, "980 (euros per month) * 3 (months)", instead of the bare arithmetic. A calculation may also use a number that follows from the question (8 hours worked of 12, so 4 are missing) and half of something.

| Full answers, right (read by hand) | Before | Now |
|---|---|---|
| 10 new questions with conditions, used while working on it | 8 | 9 |
| 10 more, held out and run once | 5 | **7** |
| 20 older ones that need a calculation | **15** | 13 |
| 18 older ones, 12 of which need a calculation | 18 | 18 |
| 8 about amounts that the documents don't give | 7 | 7 |

"Before" is the version of the section above. That is 53 of 66 before and 54 now: better on conditions, worse on the older sums, and too few questions to call it more than a small gain.

- **Right again:** the lease's deposit, 2,940 euros.
- **Newly wrong:** "What do the plan, the phone and the insurance cost together per month?" The phone costs "19 euros a month for 24 months", and the model divides the 19 by 24. In the other one, the calculation was right (230 euros left over), but the answer did its own and got 680.
- **Still wrong:** the phone over 24 months. The calculation is right now (456), but the answer takes off a student discount that nobody asked about. The automatic check of `eval/everyday.py` counts it as right, because 456 is mentioned.
- **Held out, wrong both times:** the 10% off for a group of 12, the month without a fee in a year of lessons, and the deposit added to the price of a violin.

An answer to the held-out questions took 45 seconds instead of 33. The two runs were at different times, and an answer with the same words took 58 seconds in one and 41 in the other, so only part of that is the longer request.

**Tried and dropped,** comparing only the calculation on 15 questions known by then. The bare request got 9 right and the chosen one 13. Copying the sentences that matter first got 12, two longer wordings 12 and 10, and "if it costs nothing, write 0" 11. Small changes in the wording matter, so 13 of 15 is flattering.

**Fixed:** the check of written-out calculations skipped a chain such as "18 × 75 + 600 = 1800 + 600 = 2400". It now puts "1,950, not 2400" behind it. The answers above are from before this fix, which changes no answer but adds that note to the one with 680. On 12,852 lines from earlier evaluations, it marks the same 22 as before.

Results for all 66 questions: `eval/results/everyday_conditions.jsonl`.

### Answers that use the calculation

**Why:** in the section above, some answers had the right result in view and still gave another one. Of about 50 calculations, 6 were right and not used: 2 of those questions never got one in the app, because "all" made them list questions. In 4 other answers, the model was right to ignore a wrong calculation, so "always use it" would trade one mistake for another.

**What changed:**
- **The answer sees what the numbers stand for** (`rag/formula.py`): "19 (monthly phone cost) * 24 (months) = 456" instead of "19 * 24 = 456". It is told to compare that with the question, to use the result if it fits, and to calculate itself if it doesn't.
- **Code also does the step before the result:** "(38 + 96 + 54 + 17 + 8) - 60 = 213 - 60 = 153". Answers that went through the steps often got the middle one wrong.
- **One amount for all of something is not a list** (`rag/lists.py`): "What do we pay for all the rooms?", "together", "in total", "come to". With "each", "every", "per" or "which" it still is one. Of the 135 list questions in the evaluations and tests, 5 are read differently, all of them rightly.

| Full answers, right (read by hand) | Before | Now |
|---|---|---|
| 14 new questions with discounts and fees next to the amount, held out | 12 | 12 |
| 10 new questions with long sums, remainders and "all", written after the change, run once | 5 | **7** |
| The 66 questions of the section above | 54 | 59 |

- **The gain on the 66 is partly tuning:** the 6 unused results are among them and were used to compare wordings.
- **On the new questions, both gains come from the list rule.** The earlier version ignored no right calculation there, so they don't show whether the new note helps, only that it does no harm.
- **Right now:** the phone (456 euros), what is left of the budget (230), what is still to be paid after the deposit (153), dinner with drinks (67), and the two with "all". None of the 66 got worse.
- **Still wrong:** the monthly total with the phone's price divided by 24, a helmet that is free for children, "What does all the food cost?" (still a list), a price per person that counts one of three nights, and a question whose remainder needs that price.

Answers take one second longer (40 instead of 39). In 48 answers, 17 sentences are marked as unsupported instead of 34, but 44 have no source instead of 33, because more steps are written out.

**Tried and dropped:** showing the names without asking for a comparison. On the 10 most telling questions, answers then followed 3 of 4 wrong calculations.

Questions without a calculation were not run again, because their request is the same. Results: `eval/results/everyday_used.jsonl`.

### Tried and dropped: showing the conditions of a price

**Why:** most amounts that are still wrong miss a condition that stands in the passages: "free for children under 14", "74 euros each", "10% off for groups of ten or more", "no fee in August".

**1. The sentences with conditions, next to the request for the calculation.** Compared on 28 known questions, only the calculation: 14 that it got wrong and 14 that it got right in earlier runs.

| Request | Calculations right |
|---|---|
| As it is | 13 of 28 |
| With up to 6 sentences before the request | 17 |
| The same sentences after the request | 13 |
| Before the request, only sentences that share a word with the question | 14 |

The 17 looked like progress, but a slightly different choice of sentences took it away again, and each version got other questions right. One that was right became wrong with every version: the phone over 24 months, which got the activation fee added again. So the 17 says more about chance than about the idea.

**2. Under an amount, the condition that the answer doesn't mention,** without the model. On 89 recorded answers it would have shown a sentence under 5 of the 12 wrong ones, of use for 3 of them, but also under 25 of the 77 right ones, such as the price of a family ticket under the price of a single one. A warning that is mostly beside the point gets ignored.

**Kept from this round:** "What does all the food cost?" asks for one amount and is no longer a list (630 euros, before only the price of a portion). A name that starts with a number can be read, "0.9 (10% discount)". A difference written the wrong way round, "345 - 390" for "How much cheaper?", is used.

The 12 questions of `terms-held` in `eval/everyday.py` were written for this round and not run then. They were the start of [another attempt](#conditions-of-a-price-second-attempt), which worked better.

### Dates that have to be worked out

**Why:** contracts and notices rarely state a deadline. They say "10 days before the first evening". Asked "By what date do I have to register?", the app repeated that rule, or counted wrong: "5 weeks after 14 January 2027 is 28 February 2027".

**What changed** (`rag/deadlines.py`), in the same way as for amounts:
- **The model names the date and the period,** "8 September 2026 (first evening) - 10 days (registration)", and code counts. Both have to stand in the passages or the question. For a weekday the model only names the date, and for the days between two dates it names both.
- **The passages decide the direction.** The model wrote "+ 10 days" for "10 days before". If the passages only say "before" with a period, code subtracts it.
- **The passages decide what to count from.** For "3 weeks before the exhibition closes", code takes the date in the sentence that says when the exhibition closes. The model had taken the handover.
- **A date in the question comes first:** "I arrive on 10 March. Until when can I cancel?" is counted from 10 March, also without a year.
- **"Is it still in time on 20 August?"** is compared by code.
- **The date stands at the very end of the request.** Before the question, 5 answers still repeated the rule with the right date in view.
- **"By what date does every household get a visit?" is not a list question** (`rag/lists.py`), as it asks for one date.

| Full answers, right | Before | First run | Now |
|---|---|---|---|
| 17 questions used for tuning | 6 | | 16 |
| 15 held-out questions (`dates-held`) | 6 | 12 | 13 |
| 12 new questions, several dates close together (`dates-new`) | 1 | 9 | 12 |
| 12 new questions, dates given in the question (`dates-last`) | 4 | 8 | 11 |

- **The first runs are the fair numbers:** 29 of 39, from 11. Each set was written before the change it was meant to judge, and the mistakes found in it led to the next change, so "Now" is partly tuning.
- **Still wrong:** the notice period after the probation instead of the two weeks during it. Proof of insurance counted from the opening, because "the handover" and "is handed over" share no word. The end of a guarantee that starts with a delivery that has to be counted first. And one answer that contradicts itself: "it is not too late ... so it is too late".
- **Newly wrong:** of 7 older everyday questions that this affects, one got worse. "Holidays of more than two weeks have to be requested 3 months ahead, shorter ones 2 weeks ahead": for three weeks from 1 September, the answer says "3 months ahead" and then "by 18 August", which is 2 weeks before. Without counting it gave no date. The automatic check missed it. With two rules in one sentence, the model can count with the wrong one. Fixed since, see the next section.
- **Not counted:** working days, and anything that depends on today's date.

Answers take 27 seconds on average, from 31, with the first request included; other work on the computer makes such times rough. A counted date is marked as a sentence to compare yourself, not as proven: the counting is right, but whether it is the right rule is for you to see.

**Also found:** the check of written calculations read "14 September 2026 + 10 weeks = 28 November 2026" as 2026 + 10 and "corrected" it to 2,036. Dates are now counted as dates: "23 November 2026, not 28 November 2026". On 25 answers with marked calculations in the older results, nothing changed.

**Tried and dropped:** listing the passages' dates in the request, and asking for the wording of the passages in brackets. Both made the model pick wrong dates that it had got right before.

Results: `eval/results/everyday_dates.jsonl`.

### Two rules, and the date by the right one

**Why:** "Holidays of more than two weeks have to be requested 3 months ahead, shorter ones 2 weeks ahead." For three weeks from 1 September, the app counted 2 weeks and answered "by 18 August" instead of 1 June. If the question didn't say how long the holiday is, it gave the date of one rule as if it were the only one.

**What changed** (`rag/deadlines.py`):
- **Code finds the other rule.** When the period that the model names stands beside another one for another case, in the same sentence or the next, both belong together: "members ... 10 days before, guests ... 4 weeks before".
- **Code compares lengths:** three weeks are more than two, five months are within the first year. The model took a month for less than two weeks.
- **Otherwise the model says which case the question is about,** in a short request of its own with six examples. On 24 cases used for tuning, 21 were right (16 when asked for a number alone, 11 with the examples in one message). Its reason has to share a word with the question, because it once made up "after the probation period".
- **If the question doesn't say it, the answer gives every date** and the case it is for.
- **The direction comes from the rule itself.** "Three months' notice" was subtracted, because another rule of the document said "3 months ahead". A notice given on a date is now always counted forward.
- **"Count from 5 April 2027, + 5 weeks"** is read. The comma made code drop the calculation.

| Full answers, right | Before | First run | Now |
|---|---|---|---|
| 12 questions used for tuning (`rules`) | 7 | | 12 |
| 13 held-out questions (`rules-held`) | 10 | 12 | 12 |
| 12 new questions, bullet points and three rules in a row (`rules-new`) | 8 | 9 | 12 |

- **The first runs are the fair numbers:** 21 of 25, from 18. The model alone was already right most of the time when the question named the case. The largest gain is where it doesn't: of 5 unseen questions of that kind, none was right before and 4 are now.
- **Still wrong:** "My lease ends on 30 April. When do I get the deposit back?" gives only the date for a flat without damage, and does not mention that damage makes it four months later.
- **Older questions:** old and new code give the same calculation for all but two of them, checked over 5,696 combinations of question, date and period. Both of these are better now: 1 June for the three weeks, and both dates for a notice that may fall in the probation period or after it. The seven older questions that give a date were asked again: six are right. For the seventh, the model said "I don't know" once and gave the right date when asked again, with the same request as before the change.

Answers take 33 seconds on average, from 35. A right date was still often marked as unsupported; the next section is about that.

Results: `eval/results/everyday_rules.jsonl`.

### Right dates that looked wrong

**Why:** of the 88 right answers in the two sections above, 46 had a sentence marked as unsupported, wrongly cited or without a source. "You can cancel until 25 August 2026, which is 14 days before the first evening" was one of them: the date stands in no passage. A mark that is wrong every other time is one that nobody reads.

**What changed** (`counted_words` in `rag/deadlines.py`): each sentence is now judged by itself.
- **A sentence with a date that is counted right** needs no passage for that date, its period and its weekday, nor for the words of the question. It is marked as one to compare yourself, not as proven, because the rule may be the wrong one.
- **If the answer says what it counts from,** the date has to be right from there. If it doesn't, a date of the passages and a period of theirs have to lead to it.
- **An explanation** ("This is calculated by subtracting 3 weeks from the closing date") has to lead to a date in the answer.
- **The mark stays** when a date is a day off, the weekday is wrong, the period named doesn't fit, or the year was made up.

| Answers with such a mark | Before | Now |
|---|---|---|
| 88 right answers from the sections above | 46 | 13 |
| 5 wrong ones | 3 | 3 |
| 169 right answers, with those of earlier versions | 91 | 30 |
| 82 wrong ones | 44 | 36 |
| 12 right answers to new questions (`marks-new`), at the first run | 7 | 2 |

- **The fair number is the last row:** the rule was adjusted on the answers in the others, but on none of the new questions.
- **The price:** 8 wrong answers of earlier versions lost their mark. Their dates are counted right, but by the wrong rule or from the wrong day, and code can't see that.
- **Still marked although right:** mostly "Can I still cancel on 20 August?", where the date is the one in the question.
- **Not done for amounts,** where 136 of 208 right answers have such a mark. The same rule brought that to 106, but there a right sum of the wrong things is the usual mistake: "a violin for five months costs 128 euros" lost its mark too.

**Also found with the new questions:** 4 of the 16 answers were wrong. Three only repeated the rule and gave no date, and for two of those the model had named "3 March 2027" as the departure, which is on 3 June.
- **A misread month is put right,** if exactly one date of the passages has that day and year.
- **"+ 2 months (deposit return) or + 6 months (damage)"** was thrown away, because it names two periods. Now the rule for each case is looked up.
- **What it changes:** the notes for 4 of 107 saved replies. All four questions were asked again and are right now, also two from the sections above that had been wrong: the end of the kitchen's warranty and the deposit of the lease. They are the ones that showed the problem, so this is no fair number.
- **Still wrong:** the deposit for the garden plot, where the model names no date to count from. The last rehearsal was counted from the return instead of the departure and was not asked again in full.

Results: `eval/results/everyday_marks.jsonl`, with the marks of both versions.

### The day that a rule counts from

**Why:** "The deposit is due 5 days before the handover", and elsewhere "Plot 14 is handed over on 22 March 2027". Asked how the date is worked out, the model wrote "5 days before the handover - 5 days", without any day, or took the day of another event. In other answers the date was counted right, and the answer left it out.

**What changed** (`rag/deadlines.py`):
- **The model is asked for the day alone,** in a short request with the rule and the sentences that have a date. The period is hidden from it ("some time before the handover"). With the period in view and numbered days, it started to calculate, and 4 of 32 rules were right; without, 28.
- **Only when there is a reason:** the model named no day of the passages, or called it something that the sentence of that day doesn't say ("9 June 2027 (departure)", when the choir comes back). That is 16 of 123 saved replies, and takes about 5 seconds. Six notes changed, and all six are right now.
- **A counted date that the answer leaves out is added below it,** with its calculation.
- **A misread month is put right only after that.** In 1.16.0 "2 April 2027 (arrival)" became 2 February, the day of birth.

| Full answers, right | 1.16.0 | First run | Now |
|---|---|---|---|
| 16 new questions (`starts-new`) | 10 | 13 | 14 |
| 10 more, written when the rule was finished (`starts-last`) | 7 | 10 | 10 |

- **The first runs are the fair numbers:** 23 of 26, from 17. In 3 of the 23, the date stands only in the added line, below an answer that repeats the rule.
- **Changed after the first 16:** at first the model was asked about every day that the rule doesn't name in the same words. That overruled a right one: the boxes for a move come 12 days before "the van comes".
- **Older questions:** the proof of insurance, the deposit for the garden plot and the last rehearsal, all wrong before, are right now. "Is it too late on 5 June?" still gets an answer that contradicts itself, now with the right calculation below it.
- **Still wrong:** two questions about "the move", which the document only describes as "the van comes". The model counts from the day the old flat is given back.

Answers to the 16 questions take 31 seconds on average, from 28.

Results: `eval/results/everyday_starts.jsonl`.

### Right amounts that looked wrong

**Why:** of 208 right answers about amounts, 136 had a sentence marked as unsupported, wrongly cited or without a source. "2 × 24 + 8 = 56 euros" stands in no passage. The rule for dates was not used for amounts at first, because a right sum of the wrong things is the usual mistake there.

**What changed** (`rag/sums.py`, `rag/unsourced.py`, `rag/formula.py`):
- **A right sum is called that, and no more:** "The model calculated with numbers from your documents, and the result is right for these numbers. Check that they are the right ones for your question." The sentence is still pointed out, but no longer as made up.
- **Only if code can follow it:** every number comes from the passages, the question or a step before, and the result stands in the answer.
- **A bare result gets its calculation below it,** if the program's result is the same. If it isn't, nothing is added. That is 31 of the 208 right answers below, and 4 of the 51 wrong ones, whose calculation was wrong in the same way.

| 259 saved answers, marked again | 1.16.0 | Now |
|---|---|---|
| 208 right ones with a mark that sounds like a mistake | 136 | **54** |
| 51 wrong ones with such a mark | 30 | 24 |
| 51 wrong ones with any mark | 41 | 41 |

- **The price:** 6 wrong answers now only have the milder mark. Their sums are right, and their numbers aren't.
- **Wrong results are still caught:** in 102 right answers the result was changed to a wrong one, and all 102 were noticed, as before.
- **Not a fair number:** the rules were adjusted on these answers.

Results: `eval/results/everyday_sums_marks.jsonl`.

### Conditions of a price, second attempt

**Why:** "Two adults and a 3-year-old" were charged for the child, although younger children are free. The model's calculation misses what stands next to the price, and showing it all conditions didn't help (see "Tried and dropped" above).

**What changed** (`rag/terms.py`): first the calculation, then the conditions.
- **Code picks the sentences:** from the document that the numbers are from, about the same things, and not in the calculation yet. A discount for groups of ten needs ten people in the question, one for students needs a student.
- **The model is asked about these sentences alone,** without the passages: which of them concern the question? If one does, it writes the calculation again with that sentence in view.
- **Code does what needs no model:** "no fee in July and August" makes a year ten months. With "from the fourth day on, skis cost 16 euros a day", five days are three at the first price and two at the other. If the question is about that one thing only, code writes the whole line.

**Calculations only,** 82 saved ones: 7 changed. 6 were wrong and are right now, 1 is still wrong, and none that was right got worse. The rules were made with these in view.

| Full answers, right (read by hand) | 1.16.0 | First run | Now |
|---|---|---|---|
| 14 new questions (`terms-new`) | 11 | 12 | 14 |
| 10 with prices that change from some day on (`parts-new`) | 6 | 7 | 9 |
| 10 more of these (`parts-last`) | 9 | 9 | |
| 14 more with conditions (`terms-last`), written when the code was finished | 9 | 11 | |
| All | 35 | **39** of 48 | |

- **The first runs are the fair numbers,** and the gain is small: 4 of 48. Each set was written before the code of its run was tried on it, and the code was improved after the first three.
- **How they were read:** an answer that gives two different amounts is counted as wrong, even if the right one is among them. The automatic check in `eval/everyday.py` is milder.
- **Dividing the days brought nothing on its own fair set:** the model already got 9 of 10 right there. It helps where it doesn't: skis for five days cost 104 euros, not 112.
- **Three answers under "Now" have the right amount with a wrong explanation,** such as "4 × 1 + 2 × 3 = 12". The right calculation stands below them.
- **Still wrong:** some answers have the right calculation in view and argue against it ("3 years is over 4 years, so the child pays"). "Two children of a family" pay 74 × 2 / 2 instead of 74 + 37.

**The price:** answers to these questions take 51 seconds on average with the last version run on each set, from 41. Most of it is the model's reasons for each condition, not reading the prompt again: that stays in Ollama's cache. After these runs, checks for groups that are too small were dropped, which the saved calculations didn't notice.

Results: `eval/results/everyday_terms.jsonl`.

### Answers that argue against a right calculation

**Why:** asked what two adults and a 3-year-old pay, the app had the right calculation, 8 * 2 + 0 (child, free) = 16. The answer said "16 euros", then "the 3-year-old is over 4 years old", and ended with 21.

**What changed** (`rag/terms.py`, `rag/formula.py`):
- **Code compares the ages.** "Children under 4", "visitors over 65", "children between 4 and 12": whether such a rule is for someone in the question is no longer asked. The answer is told the outcome, "Children under 4 skate for free (3 is under 4)." or "5 is not under 5, so this is not for them: ...".
- **It stands at the very end of the request.** Next to the calculation, a 5-year-old still got in for free with "children under 5"; at the end, that question and two others tried were right.
- **A free child is set to 0 by code.** Asked to calculate again, the model wrote 19 + 11 for two adults and a child.
- **A discount for students is left out** if the question names no student.
- **An answer that comes to another result gets the calculation below it,** with a sentence that says so. That is when it gives the program's result and then another one, or when code has checked the ages or days that the calculation goes by.

| Full answers, right (read by hand) | Before | First run | Now |
|---|---|---|---|
| 14 new questions (`argued-new`) | 9 | 10 | 11 |
| 14 more, written at the same time (`argued-last`) | 9 | 10 | 11 |
| 10 more, written after the changes that these led to (`argued-final`) | 6 | 7 | 8 |
| All | 24 | **27** of 38 | 30 |

- **The first runs are the fair numbers,** and the gain is small: one question in each set, which can be chance. "Before" is the version of the section above. After each first run, the code was improved for what had gone wrong, so "Now" is partly tuning. Not all sets were run again with the very last version, which only adds that any group of people can have an age limit ("riders under 16").
- **The line below,** tried on 268 saved answers: it appears under 7. Six of them are wrong. The seventh has the right result and a sum that comes to something else.
- **It can be wrong itself.** At the first run of `argued-last`, a wrong 16 stood below a right 10, because "children under 7 jump for 5 euros" was not recognized as a condition. Now every rule about an age is, and the line needs the price of that rule in the calculation.
- **Still wrong:** "What does the bus cost for a member who is 16?" gets the full price, because the model names one number and no calculation. Socks that nobody asked about are added to the trampoline hall. "6 euros per person" is added once for three people, a limit of 9 euros a day is overlooked, and two children of a family still pay 74 instead of 111 euros.

**Tried and dropped:** telling the answer also how the days are divided ("so 3 days at the first price and 2 at this one"). The small car for five days, right before, became 114 instead of 192 euros.

Answers take 47 seconds on average, from 45.

Results: `eval/results/everyday_argued.jsonl`.

### Fewer made-up claims

**Why:** most inventions follow one pattern: the documents don't say something, and the model turns that into a fact. "Your dog does not need a ticket", "You cannot bring your dog to the campsite", "you can pause your membership".

**The change** is one sentence at the start of the instruction for detailed answers: "If the passages do not say something that was asked, write that they do not say it." The system prompt already asked for nearly the same, further away from the question.

**Questions** (`eval/silence.py`): 37 new ones about seven made-up documents, with the expected answers, written before any answer. Some ask what the documents don't say. The others ask what they do settle, often by a small step, to see whether the model gets too careful. Together with the 20 questions of the previous section, 34 were used to choose a wording. The other 23 were answered once with each of the two prompts. All answers were read by hand by one person, who knew which prompt wrote them; some are close calls.

| Held out, run once | Before | Now |
|---|---|---|
| Made something up, where the documents are silent | 4 of 13 | **1 of 13** |
| Wrong, where the documents settle it | 2 of 10 | 3 of 10 |

| Development, 34 answers | Before | Now |
|---|---|---|
| Wrong or made up | 11 | 8 |

- **Gone:** "You will be charged for the late return of the skis" and "visitors can participate without prior reservation".
- **Newly wrong:** when a dog may last eat before an operation at 14:00. The price for two adults with a tour (26 euros) is wrong both times, and "12 seats, but not exactly ten" is in both.
- **Ordinary answers keep their facts** (`eval/q_facts.jsonl`, `q_facts_confirm.jsonl`): 76 of 80 before and now, in 9% fewer words. They are not the same facts: four were lost and four gained.

**Tried and dropped:**

- **Four longer wordings:** a warning that silence means neither yes nor no, the same with an example, "do not conclude it from other facts", and "for each thing asked, look for the passage that says it". They made up about as much. Three of them calculated 30 euros for a pitch that costs 66, or repeated one line until the answer was stopped.
- **Letting the model correct its draft,** shown the sentences that the check of the previous section marks. It fixed most inventions, but also gave in where it was right: "You cannot pay with a 10 euro note" became "I don't know", although the document says "no notes".
- **Asking first whether the passages settle a marked sentence,** to correct only the others. On 40 sentences, half of them made up, the best of three ways to ask called 11 of the 20 made-up ones and 4 of the 20 sound ones "not said". That is too little to change an answer on, and each correction takes 10 to 40 seconds.

**Left:** the model still makes things up, above all when a question takes something for granted ("does it need a ticket?"). The numbers are small, with one answer per question. Concise answers and lists keep their old instruction.
