# 📚 Local RAG Assistant

[![tests](https://github.com/youssefmohammedex-code/local-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/youssefmohammedex-code/local-rag-assistant/actions/workflows/tests.yml)

Ask questions about your own documents (PDF, Word, web pages, Markdown, text) and get answers with citations you can check, **100% offline on a laptop CPU**. [Ollama](https://ollama.com) runs the models (qwen2.5:7b and nomic-embed-text), [Chroma](https://www.trychroma.com) stores the index, and DocChat is the web app you use it in, written by hand in HTML, CSS and JavaScript. No API keys, no cloud, no cost; `docker compose up` starts all of it.

![DocChat asked "What are the rules for registering late, and what does it cost?": the answer on the left cites passage 1, and next to it that passage of the student handbook with the two sentences that prove the answer highlighted](docs/app_answer.png)

*Every answer stands next to its evidence: the passages it cites, with the sentences that back it marked. "Read it in the document" opens the whole document there.*

**Measured on questions and documents it wasn't tuned on** (method and every finding in **[docs/EVALUATION.md](docs/EVALUATION.md)**):

| What was measured | Result |
|---|---|
| Right passage ranked first | **95%** of 57 questions (84% without re-ranking) |
| "List every X" answers covering every item | **12 of 12** benchmark questions, 7 of them held out |
| Answers that made something up | **0 of 13** on documents never tuned on; **3 of 3** unanswerable questions refused |
| Sentences edited to say something false, caught by the meaning check | **202 of 257**, with **0 of 457** real sentences wrongly flagged |
| Follow-up questions finding the right passage | **15 of 16**, against 12 when searched as typed |

Every design decision is backed by a measurement like these, usually on question sets written before the code was tuned. Fixes that didn't work are documented too.

<table>
<tr>
<td width="50%"><img src="docs/app_start.png" alt="The start page of DocChat: a large question line on top, three topics to ask about and earlier questions below it, and the documents of the library as a row of coloured book spines filling the rest of the page"></td>
<td width="50%"><img src="docs/app_reader.png" alt="The answer on the left and the student handbook opened next to it, scrolled to the two sentences that prove the answer, which are highlighted"></td>
</tr>
<tr>
<td><em>Every document is a book on the shelf, and its colour comes back wherever it is quoted. Drop files anywhere on the page to add them, and click a book to read it.</em></td>
<td><em>An answer opens its document next to it, at the sentences that prove it.</em></td>
</tr>
</table>

## Highlights

- **Search:** embeddings plus a from-scratch BM25 (with identifier and heading boosts), merged with Reciprocal Rank Fusion, then re-ordered by a cross-encoder (MiniLM, ONNX on CPU, about 1 s). Embeddings alone can't tell "decision D13" from "D21".
- **Complete "list every X" answers:** retrieval adds a passage for every sub-section being listed, the model picks which candidate list the question means (asked in both orders to cancel position bias), and the answer follows an outline so no item is silently skipped. Lists too long for the context name the rest in a closing note.
- **Answers you can check:**
  - every cited sentence is matched against its passage, and wrong ids, invented sentences and facts moved between sections are flagged in the UI;
  - the document opens at the proof, a PDF as its real pages; only a sentence that stands there letter by letter is highlighted;
  - where the documents are silent, the model is told to say so (made up in 4 of 13 held-out answers → 1 of 13);
  - what the model adds of its own is pointed out: sentences that name no source are underlined, and a citation is yellow only when its passage clearly says the sentence (false sentences shown as proven: 7 of 16 → 1 of 16 on held-out documents);
  - a small inference model points out sentences their passage may contradict;
  - wrong passage numbers are corrected when only one passage fits (cited sentences passing the check: 77% → 92%);
  - empty, skipped or unsupported sections of long answers are regenerated, and answers that start looping are stopped.
- **Conversations:** a follow-up is rewritten into a standalone question from the earlier questions and answers, so "What does the last one do?" and "the third option you mentioned earlier" work. A guard stops a topic switch from being rewritten back into the old topic, and the answer model sees the question as typed.
- **Real-world documents:** PDF headings recovered from font size and weight, tables rebuilt from the positions of their cells, running headers and footers removed, heading-aware Markdown chunks, and encoding, BOM and front-matter quirks handled.
- **Fast updates and repeat questions:** re-indexing embeds only new and edited files (26 s instead of 4 minutes after editing one file), and a repeated question gets its saved answer instantly. Ordinary answers are 11–27% faster on held-out questions: passages skip lines an earlier passage already showed, and the models load when the app starts instead of on the first question. List answers are 27% faster, because only the chosen list's passages are read.
- **Engineering:** 1614 tests run on GitHub Actions without Ollama, plus lint, type checking and an end-to-end Docker job; the list benchmark reruns with one command per document set, with a fixed seed and no cached prompts (answers usually repeat exactly; in one rerun, 2 first drafts came out different).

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
| Follow-ups about an item of a long list or an older answer, 14 held out (right item named) | 4 → **13** |
| Follow-ups about an item that the answer lists in a sentence, 22 held out (right item named) | 14 → **22** |
| Final answers to follow-ups, 22 held out, and 8 unseen ones worded like "And the other one?" (read by hand) | 19 → **20**, and 2 → **7** |
| "And the third one?" after a question about the first one, 10 unseen conversations (right answer) | 4 → **10** |
| Faster list answers, 10 held-out questions | 1,821 s → **1,330 s** (−27%); 8 → 9 complete, but one answer got worse (wrong release) |
| Questions about one release, 35 held out (its own list chosen) | 24 → **35** |
| Lines from other releases in a release's list answer, 35 held out | 224 → **8** |
| A release's change lines the model sees, 35 held out | 57% → **72%** |
| Correcting wrong passage numbers, 32 fresh answers | cited sentences passing the check 77% → **92%**; 22 of 22 corrections right |
| Filler repair on 3 answers never used to build it | **102 of 102** empty sections filled, all citations checked |
| Rewriting sections no citation supports, replayed on the 8 saved answers it flags | every answer kept or improved; the invented httpcore answer went from 28 of 68 cited sentences passing to **93 of 106**, with nothing invented in any rewrite (checked by hand) |
| Updating the index after editing 1 of 9 files (777 passages) | full rebuild 248 s → **26 s**; result identical to a full rebuild |
| Asking a question again | 116 s → **under 4 s** (saved answer) |
| Shorter prompts, 29 held-out questions (concise / detailed answer time) | PDFs 47 → **39 s** / 93 → **83 s**; handbook 30 → **26 s** / 55 → **40 s**; the expected fact cited as often or more |
| Highest or lowest value of a table, 10 questions on unseen tables | 2 → **9** right, compared by code |
| Totals, averages, counts and rows above a limit, 11 questions on unseen tables | 1 → **11** right, worked out by code |
| Results per group and between two limits, 10 questions on unseen tables | 1 → **9** right, worked out by code |
| Second highest, top 3, medians and two groups at once, 9 questions on unseen tables | 0 → **8** right, worked out by code |
| Results over some of the rows ("the average cost of trips over 5 days"), 8 questions on an unseen table | 1 → **8** right, worked out by code |
| Real tables and questions by other people (Spider benchmark), the 16 questions that the code could work out | 7 → **16** right |
| The same benchmark, 26 lists and counts such as "not from the USA" or "sorted by age", put together by code | 5 → **25** right |
| 834 more questions from that benchmark, none read before: results worked out by code | 132 of 142 right (93%) at the first run; the mistakes it found are fixed |
| First and latest dates ("the most recent security contract"), 8 questions on an unseen table | 1 → **8** right |
| Shares ("what percentage of the trips were by train?"), 14 questions on unseen tables | 0 → **13** right, worked out by code |
| Two groups compared ("how many more jars of honey than jam were sold?"), 14 questions on unseen tables | 0 → **13** right, worked out by code |
| Deadlines, weekdays and days between dates, 39 unseen questions about made-up everyday documents | 11 → **29** right, counted by code |
| Limits that don't name their column ("judo members over 60", "earned over €80,000"), 12 questions on unseen tables | 1 → **11** right, worked out by code |
| Columns that say yes or no ("how many orders were not paid?"), 12 questions on unseen tables | 0 → **11** right at the first run, 12 now |
| Two versions of one document in the folder, 5 questions on an unseen one | 1 → **5** right |
| Tables read back exactly from unseen PDFs, 24 tables | 9 → **24**, with every row under the right heading |
| Expected facts found in 12 ordinary answers on unseen questions | 35 → **38 of 40**, with **27% fewer words** |
| Loop detector, replayed on 124 saved answers | stopped the 3 runaways, **0** of 121 normal answers |

Everything runs on a Ryzen 7 4750U laptop with 16 GB RAM and no GPU.

## Known limits

- **A list question can be answered from the wrong list:** search offers two candidate lists, and the answer uses only the one the model picks. A question that names one release by its version gets that release's list first (35 of 35 held out, from 24), and so does "the latest release" or "the first release" (4 of 4 held out, from 0). Other wordings ("the previous release") still depend on similarity, and when neither list is right, the answer describes the wrong one with citations that check out.
- **Calculations over a table only happen for clear questions:** highest, lowest, "the second highest", "the top 3", total, average, median, count, share and the difference between two groups, also per group ("per city and year"), rows or groups above, below or between limits, and all of these over some of the rows ("trips over 5 days", "since 2022"), when every word of the question fits the table. Anything else ("how many times more", two tables together) is left to the model, which can't be trusted with it.
- **Applying a rule to your situation is unreliable:** of 60 yes/no questions about rules with exceptions or conditions, 16 were answered wrongly or left open, with correct quotes. When the rule has a wording like "unless", "does not apply" or "only after", it is shown under the answer to check yourself; that happens for 11 of the 16, twice with a rule that doesn't matter.
- **Versions of one document are recognised by title and wording:** a new version with another title, or one that is mostly rewritten, is treated as a different document, and the answer may not say which rule is current. A list follows the newest version and says below it which parts the others word differently. "What changed?" is answered by comparing sentences, so a sentence that was only reworded is shown as a change too.
- **Speed:** qwen2.5:7b reads a prompt at about 35–40 tokens/s and writes about 3–4 tokens/s on a laptop CPU, so a list answer spends 1–2 minutes before its first word. Ollama's thread and batch settings didn't change that measurably, and qwen2.5:3b halved the time but fell to 7 of 12 list answers complete (see EVALUATION.md, "Where the time goes"). Ordinary answers read about 14–23% fewer prompt tokens since passages skip repeated lines, list answers read only the list they are about, and the models load in the background when the app starts. A long list answer takes 2–5 minutes, and repairing a 45-item list with filler adds about 15. Only exact repeats (same question, settings and documents) come from the cache; a reworded question is answered again.
- **Very long lists only get details for what fits:** about 30 releases fit in the context budget for retrieved passages. The rest are named in a closing note from the document's headings, without details.
- **Unrelated documents are told apart by their titles:** a question that names what a document is about ("the gym") is answered without documents that never mention it. If a general document holds the answer without naming it, you get "I don't know" with that sentence quoted below. A question that names no title can still get facts of the wrong document. Similar documents, such as the manuals of two models, are told apart when their titles differ in one word or number and their headings match.
- **The list chooser sometimes can't decide, or picks the wrong list:** in 2 of 16 unseen list questions it keeps both candidate lists, so the answer can include unrelated sections. Between nested lists, the question's wording now decides (7 of 8 undecided cases, all correct). On 3 held-out changelog questions the chooser itself picked one release's sub-list instead of the changelog, and the wording rule never overrides it.
- **How-to answers with code cite less:** on held-out how-to questions, 37% of sentences carry a citation (up from 15%), against about 60% for factual questions. Citations the model writes inside code are moved out so copied code still runs.
- **Re-ranking can also push a right passage down:** on the 30 questions it was chosen on, it moved 5 answers up to rank 1 and 2 down. One of them fell out of the top 10.
- **Wrong passage numbers are corrected only when the choice is unique:** one passage of the sentence's section (or, without a heading, the only matching passage) must contain the whole sentence. Near misses keep their flag, and a fact written under the wrong heading is flagged, not renumbered.
- **Lists are kept to the document the question is about by its name:** a list is dropped if its document never mentions a word of the question that names another found document. "List every fsspec release" used to get httpcore's releases; now it says there are none. This relies on documents having distinct names. When the name and the search disagree, the search's top result wins.
- **Broken links are restored only from the passages:** in 1 of 33 answers at the app's real setting, the model replaced every link with a passage number (`https://12`). The clean-up puts back the URL a passage gives that link text. When no passage has one (text extracted from a PDF usually loses its links), the link is shown as plain text with its citation.
- **The citation checker mostly compares words:** the meaning check only catches a sentence its passage line contradicts, is often wrong about ordinary answers (11 of 13 warnings were on true sentences, so it asks you to compare), and misses most swapped version numbers (31 of 78 caught on held-out documents). A sentence its passage simply doesn't contain passes this check on shared words. Most are now shown in grey instead of as proven, and so are about a fifth of all citations, many of them fair rewordings. What reuses the passage's words can still look proven: "The night bus also runs on Sundays" does. It also can't tell a true sentence from the wrong section: in 1.1.0 a Typer section rewritten from another section's passages passed the check (fixed in 1.1.1, found by reading the answers). Nor does it see what an answer leaves out. `eval/compare_answers.py` flags sections that got shorter between two runs, so those are read.
- **Calculations can start from a misread condition:** for a question about an amount, the model says what to calculate and code does it (18 of 18 questions right, 14 without this step). If the model misreads a condition, the result is wrong too: on 48 unseen questions about prices with conditions (children who are free, group discounts, a lower price from the fourth day on), 39 answers were right at the first run, from 35 in 1.16.0. Ages are compared by code since then: on 38 more such questions, 27 were right at the first run, from 24. Calculations that an answer writes out are done again, and the right result is put next to a wrong one.
- **Dates are counted, but not every rule is understood:** of 39 unseen questions about deadlines, weekdays and days between dates, 29 were answered rightly at the first run (11 without counting). Where a document has one rule for each case ("members until 10 days before, guests until 4 weeks before"), the answer uses the one for the case in the question, or gives every date if the question doesn't say; 21 of 25 unseen questions of this kind were right at the first run, from 18. When a rule names its event in other words than the date does ("before departure", "the choir leaves on 3 June"), 23 of 26 unseen questions were right at the first run, from 17 in 1.16.0. What is left is mostly a wrong start, or an exception that the answer doesn't mention. The date stands next to its calculation, so compare it with the rule. Working days are not counted, because no document says which days are holidays, and the app doesn't use today's date.
- **A summary section's length can vary:** charset-normalizer's top-level Changelog summary came out with 13, 6 or 3 bullets, all correct, from the same passages. It depends on which other section is repaired in the same call and, in the app (which doesn't use `--cold`), on Ollama's prompt cache. Benchmark runs use `--cold`, so their answers don't depend on question order.
- **Follow-up rewrites can pick the wrong item:** items of a bulleted, numbered or headed answer are counted in code, and so are items listed in one clear sentence ("NumPy, python-dateutil and tzdata"). With two such lists in an answer, or an unclear one, the model decides, and it sometimes picks the wrong item. Only the last 3 questions and their answers are considered. The app shows the searched question so you can rephrase. Each follow-up adds about 10 s on a laptop CPU (`RAG_FOLLOWUPS=0` turns it off).
- **Long releases are shown in part:** a release's kinds of changes get a passage each, so a long one (Fixes, with 40+ changes) is cut short: 72% of the change lines of 35 held-out releases reach the model, and the answer lists 1-3 per kind.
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
| Context window | `num_ctx=8192` | Ollama's default is too small for 10 passages plus a long answer. Prompts are kept inside it: Ollama silently cuts one that doesn't fit |
| UI | DocChat, a hand-written web app without a framework or build step, on a small Starlette server: answers next to their highlighted evidence, documents opened at the proof (PDFs as their real pages, drawn by PDFium), saved conversations, drag and drop, light and dark theme, phone layout | |

**Example of the impact:** for *"Describe every module, who owns it, and what it is responsible for"* over a 110 KB set of architecture docs, the first version gave a 79-word answer covering 3 of 9 modules. With heading-aware chunks, Detailed mode and the larger context window, it gave 559 words covering all 9 modules and their owners.

## Quickstart

### With Docker (one command)

```bash
git clone https://github.com/youssefmohammedex-code/local-rag-assistant.git
cd local-rag-assistant
docker compose up
```

Then open <http://localhost:8501>. This starts Ollama and DocChat in containers, indexes `data/docs/` (a sample handbook is included) and serves the app. Put your own PDF, Word (.docx), HTML, Markdown or text files in `data/docs/` and click **Update the shelf**, or drop them on the page.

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

**4. Open DocChat**, which starts at <http://localhost:8500>:

```bash
python -m rag serve
```

Or ask from the command line:

```bash
python -m rag ask "What GPA do I need for the Dean's Honor List?"            # detailed answer
python -m rag ask --mode concise "How much does late registration cost?"
python -m rag ask --retrieval vector "..."   # compare against meaning-only search
python -m rag ask --after "What is httpcore?" "Which Python version does it require?"   # a follow-up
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
| `RAG_ENTRY_SEARCH` | `1`: also show the model the closest single entries of long lists, such as one option of a reference. `0` turns it off |
| `RAG_SECOND_SEARCH` | `1`: after an "I don't know", search once more in the words the documents may use, and answer again (about a minute more). `0` turns it off |
| `RAG_ENTAILMENT` | `1`: the citation check also flags sentences their passage contradicts; the model (~87 MB) is downloaded on first use, and the word check runs alone if that fails. `0` turns it off |
| `RAG_REWRITE_MODEL` | Chat model that rewrites follow-ups; empty: the answer model. `qwen2.5:3b` saves 6–9 s per follow-up and found one fewer passage in 23 ([details](docs/EVALUATION.md#a-smaller-model-for-the-rewrite)) |
| `RAG_FOLLOWUPS` | `1`: a question after the first is rewritten into a standalone one before searching (one short model call); `0` searches it as typed |
| `RAG_EXPAND_LISTS` / `RAG_LIST_CHAR_BUDGET` | `1` / `20000` (set `0` to disable list expansion) |
| `RAG_LIST_ANSWERS` | `checklist` (or `single`, `per-item`; see [list answers](docs/EVALUATION.md#long-list-answers-helping-the-7b-model-not-skip-items)) |
| `RAG_TOP_K` | per mode: `10` detailed, `4` concise |
| `RAG_NUM_CTX` | `8192` |
| `RAG_MAX_ANSWER_TOKENS` | `3000` (stops a model stuck repeating itself; see "Reliability") |
| `RAG_SEED` | unset (random); set an integer, with temperature 0, for reproducible answers |
| `RAG_COMPACT_PROMPT` | `1`: passages skip text another passage already shows ([details](docs/EVALUATION.md#faster-answers-shorter-prompts-and-loading-the-models-early)); `0` sends them whole |
| `RAG_KEEP_ALIVE` | `30m`: how long Ollama keeps the models loaded after a call (loading qwen2.5:7b takes about 10 s) |
| `RAG_COLD_CALLS` | `0`; `1` unloads the model after every call so answers repeat exactly (slow, for benchmarks) |
| `RAG_DOCS_DIR` | `data/docs` |

## Project structure

```
rag/
  config.py      settings (env-overridable)
  loaders.py     PDF / Word / HTML / Markdown / text loading
  convert.py     Word and HTML to Markdown (headings, lists, tables), standard library only
  chunking.py    boundary-aware overlapping chunker
  store.py       Chroma + Ollama embeddings, hybrid search
  entries.py     single entries of long lists, searched next to the passages
  rerank.py      cross-encoder re-ranking (ONNX, CPU)
  cache.py       saved answers, keyed on question, settings and indexed files
  budget.py      token estimate that keeps a prompt inside the context window
  rows.py        the table rows a question asks about, shown again next to it
  tables.py      column names for every part of a long table
  extremes.py    highest and lowest values, compared over the whole table
  totals.py      totals, averages, medians, counts and rows within limits, also per group
  ranks.py       reads "the second highest" and "the top 3" in a question
  conditions.py  reads "trips over 5 days" and "since 2022", for results over some of the rows
  worked_out.py  gives the model such a result as a passage to cite
  pdf_tables.py  tables in PDFs, from where their cells stand on the page
  pdf_pages.py   pictures of a PDF's pages, and where on them a sentence stands
  subject.py     leaves unrelated documents out of an answer about one of them
  similar.py     two documents of one kind: keeps their facts apart
  pipeline.py    index → retrieve → generate → check, the core flow
  prompts.py     the system prompt, answer modes and the prompt for one answer
  lists.py       "list every X": find the list, expand retrieval, choose between lists, outline
  repair.py      regenerates filler, skipped and unsupported sections of list answers
  followup.py    rewrites a follow-up question into a standalone one
  series.py      finds the items that an answer lists in a sentence
  loops.py       stops an answer once the model starts repeating itself
  citations.py   checks each cited sentence against the passages it cites
  entailment.py  meaning check: does the cited line say the opposite? (ONNX, CPU)
  formula.py     asks what to calculate for an amount, and does the calculation
  terms.py       conditions of a price that the calculation leaves out: prices by age, months without a fee, a lower price from the fourth day on
  deadlines.py   the same for dates: deadlines, weekdays, days between two dates
  sums.py        does the calculations in an answer again
  unsourced.py   what the model adds of its own: sentences without a source, citations that don't clearly say it
  filler.py      finds the filler sections of a list answer (regenerated by the pipeline)
  display.py     an answer as the app shows it: citations as links to their passages, no images
  answering.py   one question from start to finish, as the events the web app shows
  conversations.py  saved conversations (SQLite, next to the index)
  web/           the web app: server.py, markup.py (Markdown to safe HTML), static/ (page, styles, JavaScript modules, fonts)
  ui.py, ui.css  the marked passages next to an answer; the look of the Streamlit app
  cli.py         `python -m rag ingest | ask | serve`
app.py           the earlier interface: `streamlit run app.py`
Dockerfile       the app image (code only); docker-compose.yml adds Ollama and the models
eval/            question sets, benchmarks and results
docs/            EVALUATION.md: measurements and findings
.github/         CI: tests, lint and type check on every push; releases from version tags; Dependabot
scripts/         release notes from CHANGELOG.md (used by the release workflow)
tests/           unit tests (pytest, no Ollama needed)
```

## Reliability

- **Re-indexing is safe and incremental:** each file is fingerprinted, and only new, edited and removed files are processed. All embeddings are computed before the index is touched. If Ollama is down mid-way, or the docs folder is empty or misconfigured, the existing index is kept. This was a real bug found by testing failure cases: a failed re-index used to wipe the index.
- **Nothing fails silently:** files with no extractable text (empty files, corrupt PDFs, scanned PDFs that need OCR) and unsupported files (.pptx, .xlsx, …) are reported, and replacing an uploaded file is announced. A document another program holds open is named and keeps what was indexed of it; the others are indexed. Passages the model had no room for and answers cut at the length limit are marked.
- **Real-world file quirks:** an edge-case audit of 23 crafted files found and fixed:
  - Windows-1252 text that was silently losing every accented letter and smart quote
  - setext headings (`Title` + `===`) that weren't recognized
  - UTF-8 BOMs that hid the first heading
  - YAML front matter that was indexed as content
  - Office lock files (`~$x.md`) and hidden folders (`.obsidian/`) that were indexed

  The fixes were checked to leave every existing document's output unchanged.
- **Answers can't run forever:** answers are capped at 3,000 tokens (`RAG_MAX_ANSWER_TOKENS`). Without a cap, qwen2.5:7b fell into repetition on long list questions twice in benchmarks. One answer ran for 55 minutes, past 8,600 tokens, until it was cancelled. Another took 8.8 hours and produced 345,000 characters. The longest normal answer in every benchmark run is about 6,500 characters (~1,700 tokens), well under the cap.
- **Loops are stopped as soon as they start:** the streamed answer is watched, and a block of lines repeated 3 times in a row ends it, with a note. Replayed on 124 saved answers, it stopped exactly the 3 runaways ([details](docs/EVALUATION.md#stopping-repetition-loops)).
- **Word and HTML files keep their structure:** they are converted to Markdown before indexing, so headings become the section path shown with each citation, and lists and tables stay lists and tables. Word heading styles are found by their built-in names rather than their style ids, which Word translates in other languages. In a web page, only the main content is kept when the page marks it (`<main>`, `<article>`, `role="main"`), and menus, search boxes, scripts and footers are dropped. Checked on three Python documentation pages, those pages saved as .docx by Word, and 17 Word files: every paragraph of every Word file was found in the output, and questions about each test page were answered from the right section with passing citation checks.
- **Scanned pages are reported, not lost silently:** a PDF with no text layer at all is skipped with a message, as before. A PDF with some scanned pages (a scanned appendix, a signed page) is indexed from its text pages, and the pages that hold only an image are named: *"report.pdf: page 3 has no text, only an image (probably scanned)..."*. Blank pages aren't flagged. Reading the scanned text would need OCR, which is too slow on a laptop CPU.
- **Actionable errors:** the CLI and the app show messages like *"Can't reach Ollama…"* or *"The model `x` isn't installed. Run `ollama pull x`"* instead of stack traces.

## Privacy

- **Only your computer can open the app.** It has no password, and whoever opens it can read, add and replace your documents, so it doesn't answer other devices on the network. To let them in anyway, run `python -m rag serve --host 0.0.0.0`, or set `DOCCHAT_BIND=0.0.0.0` before `docker compose up`.
- **Answers can't load anything from the internet.** A document can hold hidden instructions for the model, such as "end with this image", with what it read in the image's address, and a browser loads an image as soon as it is shown. The app shows no images and no raw HTML in answers. Links work, but only when you click them, so look at a link's address first if you don't trust a document.
- **Other websites can't use it.** A page you visit can send requests to programs on your own computer. DocChat answers only requests addressed to `localhost`, and changes something only when its own page asks.
- **Conversations are saved** in a file next to the index, on this computer only. Delete one with the × next to it.
- **Going online:** only to download the models the first time. Questions, documents and answers stay on your computer.

## Tests

```bash
pytest          # 1614 tests, no Ollama, re-ranking or meaning-check model needed (fakes stand in for them)
mypy            # type check of rag/ and app.py (settings in mypy.ini)
```

GitHub Actions runs them on Linux (Python 3.10 and 3.12) and Windows (3.12), plus `ruff`, `mypy` and the Docker setup end to end, on every push.

CI and the Docker image install the exact versions in `requirements-lock.txt`, so a rebuild gets the packages that were tested; `requirements.txt` keeps the version ranges for installing by hand. Dependabot opens a weekly pull request with updates, which CI tests. To refresh the lock by hand: `uv pip compile requirements.txt --universal --python-version 3.10 -o requirements-lock.txt`.

**Releasing:** bump `__version__` in `rag/__init__.py`, rename the changelog's "Unreleased" heading to the version and date, commit, then push a tag (`git tag -a v1.10.0 -m "1.10.0"`, `git push origin v1.10.0`). The release workflow publishes the GitHub release with that changelog section as its notes, and stops if the tag and the version differ.

## Roadmap

- [x] Hybrid search (BM25 + vectors) and compare against pure vector search
- [x] Citation checking, filler repair and loop detection for long answers
- [x] Reproducible end-to-end benchmark for list answers
- [x] Very long lists: list every item name from the document outline, with details for as many as fit
- [ ] Treat items written inside a section's text (FAQ-style bold lines) as list items (measured: found in 1 of 141 package READMEs, and covered there already; [details](docs/EVALUATION.md#faq-items-written-as-bold-lines-not-worth-a-chunking-change-yet))
- [x] Measure run-to-run spread at the app's real temperature (`--temperature 0.1 --seed none --runs 3`)
- [x] Cross-encoder re-ranking of the top search results
- [ ] Arabic document support (multilingual embedding model) and evaluation
- [x] Answer caching and incremental re-indexing
- [x] One-command setup with Docker Compose
- [x] Follow-up questions in a conversation

Release notes: [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
