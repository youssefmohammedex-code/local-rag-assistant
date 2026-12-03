# Changelog

## Unreleased

- **Fix: correct sections were rewritten as unsupported:** 1.1.0 judged whether a section's citations check out before correcting wrong citation numbers, so a right sentence citing the wrong passage counted as unsupported. In the 12-question benchmark this replaced a correct Typer section with text from a different part of the README, and shortened the charset-normalizer Changelog section from 13 bullets to 6. Sections are now judged after correction, as the final answer is. Saved answers are recomputed (cache version 5).

## 1.1.0 (2026-12-02)

- **Nested lists decided by the question's wording:** when the list chooser can't decide between a list and one nested inside it (a changelog and one release's changes), the question's wording picks one. On the undecided cases it was measured on, it decided 7 of 8 correctly and left the 8th undecided, as it should.
- **Sections no citation supports are rewritten:** a list section where no checked sentence is backed by its citation is regenerated from its own passages, like filler, and the rewrite is kept only if its citations check out. This catches invented text that no filler pattern names. One httpcore answer had 28 sections of "This is the latest version as of <date>"; after the fix, 93 of its 106 cited sentences pass the check, up from 28 of 68. Saved answers are recomputed (cache version 4).

## 1.0.0 (2026-12-02)

First release: a fully offline document assistant for a laptop CPU, with every design decision measured. See [docs/EVALUATION.md](docs/EVALUATION.md) for how each number was obtained, including what didn't work.

### Features

- **Offline question answering** over PDF, Markdown and text files: local embeddings (`nomic-embed-text`) and a local LLM (`qwen2.5:7b` by default) through Ollama, a Chroma vector store, a command-line interface and the Streamlit chat UI "DocChat".
- **Hybrid search:** embeddings plus a from-scratch BM25 with identifier and heading boosting, merged with Reciprocal Rank Fusion.
- **Cross-encoder re-ranking** of the top 20 results (MiniLM, ONNX on CPU).
- **Complete list answers:** list expansion, a list chooser that cancels position bias, an answer outline, and closing notes for lists too long to fit.
- **Answers you can check:** a citation checker, correction of wrong passage numbers, filler repair, loop detection, and restoring links the model broke.
- **Real-world documents:** PDF headings from font size and weight, running headers and footers removed, heading-aware Markdown chunks, file-encoding quirks handled.
- **Fast updates and repeat questions:** incremental re-indexing and saved answers.

### Measured results

| What was measured | Result |
|---|---|
| Passage retrieval, 20 held-out questions on private docs (hit@4) | vector 70% → hybrid **100%** |
| Passage retrieval, 30 blind questions on third-party docs (hit@4) | vector 80% → hybrid **87%** |
| Re-ranking, 57 questions not used to choose it (hit@1) | 84% → **95%** |
| List answers, reproducible benchmark (12 public questions, 7 held out) | **12 of 12 at 100%** coverage; 167 of 172 cited sentences pass the check |
| Same questions at the app's real setting (temperature 0.1, 3 runs each) | **100%** coverage in every run |
| End-to-end answers on documents never tuned on | 11 of 13 correct with citations, **0 made up**, 3 of 3 unanswerable refused |
| Updating the index after editing 1 of 9 files | 248 s → **26 s** |
| Asking a question again | 116 s → **under 4 s** |

196 tests run on GitHub Actions (Linux and Windows) without Ollama.

### Known limits

- About 3–4 tokens/s on a laptop CPU: a long list answer takes 3–5 minutes.
- The list chooser stays undecided on some nested lists (5 of 12 whole-changelog phrasings).
- Items written inside a section's text (such as FAQ questions in bold) benefit less from list handling.
- The citation checker uses word overlap, not meaning.
- Question sets are small (12–30 questions per benchmark): treat the numbers as evidence, not guarantees.

The full list is in the README.
