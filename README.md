# 📚 Local RAG Assistant

[![tests](https://github.com/youssefmohammedex-code/local-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/youssefmohammedex-code/local-rag-assistant/actions/workflows/tests.yml)

Ask questions about your own documents (PDF, Markdown, text) and get cited answers, **100% offline**.
Everything runs on a laptop CPU: local embeddings and a local LLM through [Ollama](https://ollama.com), a [Chroma](https://www.trychroma.com) vector store, and a Streamlit chat UI. No API keys, no cloud and no cost.

Every design decision is backed by a measurement, usually on question sets written before the code was tuned and on documents it was never tuned on. The full story, including what didn't work, is in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

**In short:**
- **Finds the right passage:** hybrid search (embeddings + a from-scratch BM25) plus a cross-encoder puts the right passage first in 95% of 57 questions it wasn't tuned on, up from 84%.
- **Answers "list every X" completely:** 12 of 12 benchmark list questions at 100% coverage, including 7 held out while building it.
- **Shows its sources and checks them:** every sentence cites a passage, and a checker flags citations the passage doesn't support. On documents never tuned on, 0 of 13 answers made anything up, and 3 of 3 unanswerable questions were refused.
- **Measured honestly:** held-out questions, reproducible runs, changed answers read by hand, and the fixes that didn't work are documented too.

![DocChat answering "What changed in httpcore 1.0.0?" from a PDF with hybrid search and re-ranking, with citations, a passing citation check, the cited source passages, and the saved answer returned when the question is asked again](docs/demo.gif)

*A question answered from httpcore's PDF documentation with hybrid search and re-ranking: every claim cites a passage, the citation check passes, and the cited passages are highlighted in Sources. Asked again, the saved answer comes back without calling the model. The generation part is sped up; the real answer took 117 s on a laptop CPU.*

![DocChat asked "What scholarships does the university offer?" about the sample student handbook and lab rules, answering that the documents don't say, with 0 of 10 retrieved passages cited](docs/demo_refusal.gif)

*When the documents don't have the answer, it says so instead of inventing one. The sample handbook never mentions scholarships (generation sped up 3x; the real answer took 12 s).*

## Highlights

- **Hybrid search:** embeddings plus a from-scratch BM25 with identifier and heading boosting, merged with Reciprocal Rank Fusion. Embeddings alone can't tell "decision D13" from "D21".
- **Cross-encoder re-ranking:** a small model (MiniLM, ONNX on CPU) reads the question and each of the top 20 results together and re-orders them. On questions not used to set it up, the right passage comes first 95% of the time instead of 84%, for about 1 s per question.
- **Complete answers to "list every X" questions:**
  - **List expansion:** retrieval adds one passage per sub-section of the section being listed. Top-k alone clusters on a few items.
  - **List chooser:** the model picks which of two candidate lists the question means. It's asked in both orders to cancel position bias, falls back to naming the list's heading when its letters disagree. When it's still unsure between a list and one nested inside it (a changelog and one release's changes), the question's wording decides.
  - **Answer outline:** the answer is written against an outline, so the model can't silently skip items.
- **Answers you can check:**
  - **Citation checker:** every cited sentence is matched against the passage it cites. Wrong passage ids, invented sentences and facts moved between sections are flagged in the UI.
  - **Meaning check:** a small inference model (ONNX, CPU) reads the passage line each supported sentence copies, and flags the sentence if that line says the opposite. On held-out documents it caught 202 of 257 sentences edited to say something false with the same words (negations, antonyms, swapped versions), and flagged 0 of 457 real sentences.
  - **Citation correction:** a wrong passage number is replaced when exactly one passage of that section contains the whole sentence. On 32 fresh answers, cited sentences that pass the check went from 77% to 92%, and all 22 corrections were right.
  - **Filler repair:** sections the model leaves empty ("No specific versions mentioned"), skips, copies from another item or fills with sentences no citation supports are regenerated from their own passages.
  - **Very long lists:** items that don't fit in the context are named in a closing note, so the answer doesn't look complete when it isn't.
  - **Loop detection:** answers that start repeating are stopped.
- **Follow-up questions:** "Which Python version does it need?" after a question about httpcore is rewritten by the model into a standalone question before searching, from the earlier questions and the start of the last answer, so "What does the last one do?" works too. The app shows what it searched for. A guard keeps every word the user typed except words pointing back at the conversation ("it", "the second one"), so a switch to a new topic can't be turned back into the old one. The answer model sees the question as typed and the earlier questions, so a wrong rewrite can't steer the answer on its own. On held-out conversations the right passage reached the top 5 for 15 of 16 follow-ups, against 12 when searching the question as typed.
- **Real-world documents:** PDF headings recovered from font size and weight; running headers and footers removed; heading-aware Markdown chunks; encoding, BOM, front-matter and other file quirks handled.
- **Fast updates and repeat questions:** re-indexing embeds only new and edited files (one edited file: 26 s instead of 4 minutes for the whole library), and a repeated question gets its saved answer instantly until the documents or settings change.
- **Reproducible benchmarks:** one command per document set reruns the list benchmark with a fixed seed, temperature 0 and no cached prompts. Answers are usually identical between runs but not always: in one rerun, 2 first drafts came out different. There are 228 tests, and they run on GitHub Actions without Ollama.

## Results at a glance

| What was measured | Result |
|---|---|
| Passage retrieval, 20 held-out questions on private docs (hit@4) | vector 70% → **hybrid 100%** |
| Passage retrieval, 30 blind questions on third-party docs (hit@4) | vector 80% → **hybrid 87%** |
| Cross-encoder re-ranking, 57 questions not used to choose it (hit@1) | hybrid 84% → **hybrid + re-ranking 95%** (PDFs 71% → 94%) |
| Retrieved coverage of list items, 29 list questions over 4 document sets | 68% → **97%** with list expansion |
| Whole-changelog lists (35–48 releases) | retrieved coverage over 41 list questions 87% → **96%**; 3 changelogs answered at **100%** coverage, with details for every release that fits and the rest named in a note |
| List answers, reproducible benchmark (12 public questions, 7 held out) | **12 of 12 at 100%** coverage (one was at 67% until a chooser fix); 160 of 165 cited sentences pass the check, every changed answer read by hand |
| Same list questions at the app's real setting (temperature 0.1, 3 runs each, 33 answers) | **100%** coverage in every run; 358 of 382 cited sentences pass the check, **372 of 389** after the link fix (replayed) |
| End-to-end answers on documents never tuned on (13 answerable, 3 unanswerable) | 11 correct with citations, **0 made up**, 3 of 3 refused |
| Citation checker on answers not used to build it | **22 of 24** flags are real errors |
| Meaning check on held-out documents: sentences edited to say something false with the same words / real sentences | **202 of 257** caught / **0 of 457** wrongly flagged |
| Follow-up questions, 20 held-out conversations (expected passage in the top 5) | as typed 16 → **rewritten 19**; previous question pasted in front: 18, and it broke 1 of 4 topic switches |
| Correcting wrong passage numbers, 32 fresh answers | cited sentences passing the check 77% → **92%**; 22 of 22 corrections right |
| Filler repair on 3 answers never used to build it | **102 of 102** empty sections filled, all citations checked |
| Rewriting sections no citation supports, replayed on the 8 saved answers it flags | every answer kept or improved; the invented httpcore answer went from 28 of 68 cited sentences passing to **93 of 106**, with nothing invented in any rewrite (checked by hand) |
| Updating the index after editing 1 of 9 files (777 passages) | full rebuild 248 s → **26 s**; result identical to a full rebuild |
| Asking a question again | 116 s → **under 4 s** (saved answer) |
| Loop detector, replayed on 124 saved answers | stopped the 3 runaways, **0** of 121 normal answers |

Everything runs on a Ryzen 7 4750U laptop with 16 GB RAM and no GPU.

## Known limits

- **Speed:** qwen2.5:7b reads a prompt at about 35–40 tokens/s and writes about 3–4 tokens/s on a laptop CPU, so a list answer spends 2–3 minutes before its first word. Ollama's thread and batch settings didn't change that measurably, and qwen2.5:3b halved the time but fell to 7 of 12 list answers complete (see EVALUATION.md, "Where the time goes"). A long list answer takes 3–5 minutes, and repairing a 45-item list with filler adds about 15. Only exact repeats (same question, settings and documents) come from the cache; a reworded question is answered again.
- **Very long lists only get details for what fits:** about 30 releases fit in the context budget for retrieved passages. The rest are named in a closing note from the document's headings, without details.
- **The list chooser sometimes can't decide, or picks the wrong list:** in 2 of 16 unseen list questions it keeps both candidate lists, so the answer can include unrelated sections. Between nested lists, the question's wording now decides (7 of 8 undecided cases, all correct). On 3 held-out changelog questions the chooser itself picked one release's sub-list instead of the changelog, and the wording rule never overrides it.
- **How-to answers with code cite less:** on held-out how-to questions, 37% of sentences carry a citation (up from 15%), against about 60% for factual questions. Citations the model writes inside code are moved out so copied code still runs.
- **Re-ranking can also push a right passage down:** on the 30 questions it was chosen on, it moved 5 answers up to rank 1 and 2 down. One of them fell out of the top 10.
- **Wrong passage numbers are corrected only when the choice is unique:** one passage of the sentence's section (or, without a heading, the only matching passage) must contain the whole sentence. Near misses keep their flag, and a fact written under the wrong heading is flagged, not renumbered.
- **Lists are kept to the document the question is about by its name:** a list is dropped if its document never mentions a word of the question that names another found document. "List every fsspec release" used to get httpcore's releases; now it says there are none. This relies on documents having distinct names. When the name and the search disagree, the search's top result wins.
- **Broken links are restored only from the passages:** in 1 of 33 answers at the app's real setting, the model replaced every link with a passage number (`https://12`). The clean-up puts back the URL a passage gives that link text. When no passage has one (text extracted from a PDF usually loses its links), the link is shown as plain text with its citation.
- **The citation checker mostly compares words:** the meaning check only catches a sentence its passage line contradicts, and misses most swapped version numbers (31 of 78 caught on held-out documents). A sentence its passage simply doesn't contain can still pass on shared words: one invented httpcore bullet, "This is the latest version as of November 11th, 2021", did, because its passage contains that date. It also can't tell a true sentence from the wrong section: in 1.1.0 a Typer section rewritten from another section's passages passed the check (fixed in 1.1.1, found by reading the answers). Nor does it see what an answer leaves out. `eval/compare_answers.py` flags sections that got shorter between two runs, so those are read.
- **A summary section's length can vary:** charset-normalizer's top-level Changelog summary came out with 13, 6 or 3 bullets, all correct, from the same passages. It depends on which other section is repaired in the same call and, in the app (which doesn't use `--cold`), on Ollama's prompt cache. Benchmark runs use `--cold`, so their answers don't depend on question order.
- **Follow-up rewrites can pick the wrong item:** on held-out conversations, 2 of 6 references to the previous answer were resolved to the wrong thing ("the second one" became pandas instead of python-dateutil). Only the start of the last answer is used. Showing the answer model the conversation fixed every wrong rewrite on development (19 of 19 answers right, against 16 when answering the rewrite alone), but tied on held-out (19 of 21 each). The app shows the searched question so you can rephrase. Each follow-up adds about 10 s on a laptop CPU (`RAG_FOLLOWUPS=0` turns it off).
- **Items written inside a section's text,** such as FAQ questions as bold lines, benefit less from list handling than items that are headings.
- **Small question sets:** 12–30 questions per benchmark, hand-graded where it matters. Treat the numbers as evidence, not guarantees.

## Architecture

```
            ┌────────────── ingest ──────────────┐
 data/docs ─► load (pypdf) ─► chunk ─► embed ─► Chroma
                                     (nomic-embed-text)
                                                   │
 question ─► embed query ─► top-k similarity search┘
                                   │
                    numbered context + question
                                   ▼
                     LLM (qwen2.5:7b via Ollama)
                                   ▼
                     answer with [n] citations
```

| Component | Choice | Why |
|---|---|---|
| Embeddings | `nomic-embed-text` (137M params) | Strong retrieval quality, fast on CPU, uses task prefixes |
| Vector store | Chroma (persistent, cosine) | Zero setup, stores metadata for citations |
| Hybrid search | Embeddings + BM25 keyword search (Snowball-stemmed), merged with Reciprocal Rank Fusion | Embeddings blur exact IDs ("D13" vs "D21"); keywords catch them. BM25 is written from scratch with identifier boosting and heading boosting |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` cross-encoder (22M params, ONNX) re-orders the top 20 | Reads question and passage together, so it judges relevance better than two separate embeddings. `bge-reranker-base` was tried: weaker here and 3–9× slower |
| PDF structure | Headings detected from font size/weight, running headers/footers removed, sections that continue across pages | PDF text has no markup, so without this PDF passages had no headings and were cited only by page |
| Tiny sections | A section under 400 characters ("Requirements: Python 3.8+") borrows the following text for context but keeps its own heading | A 20-character passage is a weak match next to longer passages that mention the same words |
| LLM | `qwen2.5:7b` (swappable; `llama3.2:3b` for speed) | Most accurate in the model comparison below; fits in 16 GB RAM without a GPU |
| Chunking | Custom boundary-aware sliding window | Cuts at paragraph, sentence or word boundaries, with overlap |
| Markdown structure | Heading-aware sections + contextual headers | Each chunk is prefixed with its heading path (e.g. `Guide > 7. Modules > Module C`), so a passage keeps its meaning after it is cut out |
| List questions | Additive section expansion: *"describe every module"* keeps the normal top-k and adds one passage per sub-section, within a ~20k-character budget | Top-k similarity returns the k most similar passages, which cluster on a few items, so it can't answer "every X" |
| Answer modes | **Detailed** (k=10, structured Markdown) / **Concise** (k=4, 1–3 sentences) | Broad questions ("describe every module…") need more context and room to answer |
| Context window | `num_ctx=8192` | Ollama's default is too small for 10 passages plus a long answer |
| UI | Streamlit "DocChat": streaming answers, citation badges, source cards with match scores, document upload, model picker | |

**Example of the impact:** for *"Describe every module, who owns it, and what it is responsible for"* over a 110 KB set of architecture docs, the first version gave a 79-word answer covering 3 of 9 modules. With heading-aware chunks, Detailed mode and the larger context window, it gave 559 words covering all 9 modules and their owners.

## Quickstart

### With Docker (one command)

```bash
git clone https://github.com/youssefmohammedex-code/local-rag-assistant.git
cd local-rag-assistant
docker compose up
```

Then open <http://localhost:8501>. This starts Ollama and DocChat in containers, indexes `data/docs/` (a sample handbook is included) and serves the app. Put your own PDF, Markdown or text files in `data/docs/` and click **Update index**, or upload them in the app.

- **The first start downloads about 5 GB:** qwen2.5:7b and the embedding model. They're kept in Docker volumes, so later starts are quick and work offline.
- **Another chat model:** `RAG_LLM_MODEL=llama3.2:3b docker compose up` (smaller and faster, but less accurate). In PowerShell, run `$env:RAG_LLM_MODEL="llama3.2:3b"` first.
- **The CLI works too:** `docker compose exec app python -m rag ask "How much does late registration cost?"`.
- **Your documents stay out of the image:** only the code is copied into it, and `data/` is mounted when the container runs. GitHub Actions runs this whole setup on every push, with a small model, and asks it a question.
- **It runs on the CPU:** the compose file doesn't give Ollama a GPU, and Docker Desktop on macOS can't. Every timing in this README is CPU-only anyway.

### Without Docker

**1. Install Ollama** from <https://ollama.com/download> and pull the models:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b        # default (4.7 GB)
ollama pull llama3.2:3b       # optional: ~2.5x faster, less accurate (2.0 GB)
```

**2. Set up Python (3.10+):**

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

The re-ranking model (~91 MB) and the citation meaning-check model (~87 MB) are downloaded from Hugging Face the first time they're needed, and used offline after that. Set `RAG_RERANK=off` or `RAG_ENTAILMENT=0` to skip them.

**3. Add documents** to `data/docs/` (a sample handbook is included), then index them:

```bash
python -m rag ingest
```

Run `python -m rag ingest` again after adding or editing documents: only the changed files are embedded (`--full` re-embeds everything).

**4. Ask questions:**

```bash
python -m rag ask "What GPA do I need for the Dean's Honor List?"            # detailed answer
python -m rag ask --mode concise "How much does late registration cost?"
python -m rag ask --retrieval vector "..."   # compare against meaning-only search
python -m rag ask --after "What is httpcore?" "Which Python version does it require?"   # a follow-up
streamlit run app.py          # or use the DocChat UI (upload files, pick model and answer length)
```

## Evaluation

Retrieval metrics (hit@k, MRR, latency, optional LLM-judged faithfulness) and the end-to-end list-answer benchmark:

```bash
python -m eval.run_eval              # retrieval metrics on the sample documents
python -m eval.run_eval --judge      # plus answer quality (slower)
python -m eval.list_answers --help   # reproducible list-answer benchmark
```

Results, method and every finding: **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## Configuration

Set these as environment variables, or pass the CLI flags `--chunk-size`, `--chunk-overlap`, `-k`, `--model`, `--mode`, `--retrieval` and `--list-answers`:

| Variable | Default |
|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:7b` |
| `RAG_EMBED_MODEL` | `nomic-embed-text` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1000` / `150` (best config in the eval) |
| `RAG_ANSWER_MODE` | `detailed` (or `concise`) |
| `RAG_RETRIEVAL` | `hybrid` (or `vector`) |
| `RAG_ANSWER_CACHE` | `1`: a repeated question (same settings and documents) gets its saved answer; `0` turns it off. `ask --no-cache` or the app's **Regenerate** writes a new one |
| `RAG_RERANK` / `RAG_RERANK_POOL` | `minilm` (or `bge`, `off`) / `20` results re-ordered; the model (~91 MB) is downloaded on first use, and search keeps its own ranking if that fails |
| `RAG_ENTAILMENT` | `1`: the citation check also flags sentences their passage contradicts; the model (~87 MB) is downloaded on first use, and the word check runs alone if that fails. `0` turns it off |
| `RAG_FOLLOWUPS` | `1`: a question after the first is rewritten into a standalone one before searching (one short model call); `0` searches it as typed |
| `RAG_EXPAND_LISTS` / `RAG_LIST_CHAR_BUDGET` | `1` / `20000` (set `0` to disable list expansion) |
| `RAG_LIST_ANSWERS` | `checklist` (or `single`, `per-item`; see [list answers](docs/EVALUATION.md#long-list-answers-helping-the-7b-model-not-skip-items)) |
| `RAG_TOP_K` | per mode: `10` detailed, `4` concise |
| `RAG_NUM_CTX` | `8192` |
| `RAG_MAX_ANSWER_TOKENS` | `3000` (stops a model stuck repeating itself; see "Reliability") |
| `RAG_SEED` | unset (random); set an integer, with temperature 0, for reproducible answers |
| `RAG_COLD_CALLS` | `0`; `1` unloads the model after every call so answers repeat exactly (slow, for benchmarks) |
| `RAG_DOCS_DIR` | `data/docs` |

## Project structure

```
rag/
  config.py      settings (env-overridable)
  loaders.py     PDF / Markdown / text loading
  chunking.py    boundary-aware overlapping chunker
  store.py       Chroma + Ollama embeddings, hybrid search
  rerank.py      cross-encoder re-ranking (ONNX, CPU)
  cache.py       saved answers, keyed on question, settings and indexed files
  pipeline.py    retrieve → prompt → generate
  followup.py    rewrites a follow-up question into a standalone one
  loops.py       stops an answer once the model starts repeating itself
  citations.py   checks each cited sentence against the passages it cites
  entailment.py  meaning check: does the cited line say the opposite? (ONNX, CPU)
  filler.py      finds the filler sections of a list answer (regenerated by the pipeline)
  cli.py         `python -m rag ingest | ask`
app.py           Streamlit chat UI
Dockerfile       the app image (code only); docker-compose.yml adds Ollama and the models
eval/            question sets, benchmarks and results
docs/            EVALUATION.md: measurements and findings
.github/         CI: tests and lint on every push
tests/           unit tests (pytest, no Ollama needed)
```

## Reliability

- **Re-indexing is safe and incremental:** each file is fingerprinted, and only new, edited and removed files are processed. All embeddings are computed before the index is touched. If Ollama is down mid-way, or the docs folder is empty or misconfigured, the existing index is kept. This was a real bug found by testing failure cases: a failed re-index used to wipe the index.
- **Nothing fails silently:** files with no extractable text (empty files, corrupt PDFs, scanned PDFs that need OCR) and unsupported files (.docx, .html, …) are reported, and replacing an uploaded file is announced.
- **Real-world file quirks:** an edge-case audit of 23 crafted files found and fixed:
  - Windows-1252 text that was silently losing every accented letter and smart quote
  - setext headings (`Title` + `===`) that weren't recognized
  - UTF-8 BOMs that hid the first heading
  - YAML front matter that was indexed as content
  - Office lock files (`~$x.md`) and hidden folders (`.obsidian/`) that were indexed

  The fixes were checked to leave every existing document's output unchanged.
- **Answers can't run forever:** answers are capped at 3,000 tokens (`RAG_MAX_ANSWER_TOKENS`). Without a cap, qwen2.5:7b fell into repetition on long list questions twice in benchmarks. One answer ran for 55 minutes, past 8,600 tokens, until it was cancelled. Another took 8.8 hours and produced 345,000 characters. The longest normal answer in every benchmark run is about 6,500 characters (~1,700 tokens), well under the cap.
- **Loops are stopped as soon as they start:** the streamed answer is watched, and a block of lines repeated 3 times in a row ends it, with a note. Replayed on 124 saved answers, it stopped exactly the 3 runaways ([details](docs/EVALUATION.md#stopping-repetition-loops)).
- **Actionable errors:** the CLI and the app show messages like *"Can't reach Ollama…"* or *"The model `x` isn't installed. Run `ollama pull x`"* instead of stack traces.

## Tests

```bash
pytest          # 228 tests, no Ollama, re-ranking or meaning-check model needed (fakes stand in for them)
```

GitHub Actions runs them on Linux (Python 3.10 and 3.12) and Windows (3.12), plus `ruff` and the Docker setup end to end, on every push.

## Roadmap

- [x] Hybrid search (BM25 + vectors) and compare against pure vector search
- [x] Citation checking, filler repair and loop detection for long answers
- [x] Reproducible end-to-end benchmark for list answers
- [x] Very long lists: list every item name from the document outline, with details for as many as fit
- [ ] Treat items written inside a section's text (FAQ-style bold lines) as list items
- [x] Measure run-to-run spread at the app's real temperature (`--temperature 0.1 --seed none --runs 3`)
- [x] Cross-encoder re-ranking of the top search results
- [ ] Arabic document support (multilingual embedding model) and evaluation
- [x] Answer caching and incremental re-indexing
- [x] One-command setup with Docker Compose
- [x] Follow-up questions in a conversation

Release notes: [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
