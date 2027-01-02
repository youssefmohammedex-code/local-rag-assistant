# Changelog

## 1.17.0 (2027-01-02)

- **Deadlines are counted from the right day more often.** A document may say "3 days before departure" in one place and "the choir leaves on 3 June" in another. If the model names no day, or a doubtful one, it now gets a short question about just that. On 26 unseen questions of this kind, 23 answers were right at the first run, from 17.
- **The counted date is never lost.** If the answer only repeats the rule, the calculation is added below it: "Counted from the passages: 11 June 2027 (premiere) - 25 days = Monday, 17 May 2027."
- **Fixed: a wrong month put in place of another day.** "2 April (arrival)" became 2 February, the puppy's birthday, in 1.16.0.
- **Conditions of a price are looked up.** If the model's calculation leaves out a sentence next to the price ("children under 6 climb for free", "groups of ten or more get 10% off"), it is asked whether that sentence applies, and calculates again if it does. Code itself takes off months without a fee and divides the days when the price changes "from the fourth day on". On 48 unseen questions, 39 answers were right at the first run, from 35. Such answers take about 10 seconds longer.
- **The calculation stands below a bare result.** "They pay 56 euros" now gets "Calculated from the passages: 24 (adult) × 2 + 8 (child) = 56."
- **Fewer wrong warnings on right amounts.** Of 208 right answers about amounts, 54 have a sentence marked as unsupported, wrongly cited or without a source, from 136. A sum that is right for its numbers is now described as that: check that they are the right numbers for your question.
- **Ages are compared by code.** An answer said that a 3-year-old is "over 4 years old" and charged the child. Code now compares the ages in the question with "under 4", "over 65" or "between 4 and 12", and the answer is told the outcome. On 38 unseen questions, 27 answers were right at the first run, from 24.
- **An answer with two results says so.** If an answer gives the program's result and then works out another one, or goes against ages or days that code has checked, the calculation stands below it with "The answer above comes to another result. Compare both with the passages."
- **Fixed: a calculation with "0 (child, free)" was thrown away** if no passage has a zero in it.

## 1.16.0 (2026-12-31)

- **"By when do I have to register?"** gets a date. If the documents only say "10 days before the first evening", the model names the date and the period, and code counts. That also works for weekdays, the days between two dates, "Is it still in time on 20 August?" and a date in your question ("I arrive on 10 March. Until when can I cancel?"). On 39 unseen questions, 29 answers were right at the first run, from 11.
- **The right one of two rules.** "Longer holidays 3 months ahead, shorter ones 2 weeks ahead": the date is counted by the rule for the case in your question. If you don't say which case it is, you get the date for each. On 25 unseen questions, 21 answers were right at the first run, from 18.
- **Fixed: no date when the model misread the month.** It wrote "3 March" for 3 June, and the answer only repeated the rule. The date is now put right from the documents.
- **Fixed: dates added up as numbers.** "14 September 2026 + 10 weeks" got the note "2026 + 10 = 2,036". Dates counted in an answer are now checked as dates.
- **Right dates no longer look wrong.** "You can cancel until 25 August" was marked as unsupported, because the documents only say "14 days before the first evening". A date that is counted right is now one to compare yourself. Of 88 right answers with dates, 13 still have a sentence marked as unsupported, wrongly cited or without a source, from 46.
- **"What do two adults and one child pay?"** gets a calculated result: the model says what to calculate, and code does it before the answer is written. On 18 unseen questions about amounts, all answers are right, from 14. The model also says what each number is, so it misreads fewer conditions ("three months' rent without heating"): 7 of 10 held-out questions right, from 5 without that. The answer sees what the numbers stand for and the step before the result, so it can tell whether a calculation fits. On 20 older questions about amounts, 18 are right, from 12 in 1.15.0; some of them were used to choose the wording.
- **"What do we pay for all the rooms?"** and "What does all the food cost?" ask for one amount. Such a question is no longer answered as a list. On 10 new questions with long sums, 7 answers are right, from 5.
- **Right calculations no longer look wrong:** "26 × 60 = 1,560 euros" was marked as unsupported, because no passage has the number 1,560. Now it is a sentence to compare yourself.
- **Wrong calculations with a step in the middle are caught:** "18 × 75 + 600 = 1800 + 600 = 2400" gets the note "1,950, not 2400".
- **Fixed: a right result called wrong,** when the answer explained it as adding some amounts and then subtracting others.

## 1.15.0 (2026-12-29)

- **The shelf stays with you:** when you ask, it sinks to the bottom edge of the window. The books being read rise from it, and the ones that prove the answer stay up. Point at one for its name, or click it to open it.
- **When the documents don't say,** the answer shows where it looked, so you can check for yourself.
- **Shorter examples on the start page:** a topic and its document, such as "Descaling, Brio 2 coffee machine", instead of three questions of the same form.
- **More room on phones:** the box for the next question takes one line until you use it, and the keyboard goes away when you ask.
- **Open a book and keep asking:** a document opened from the start page no longer covers the question and the shelf. It stands beside them, and its place on the shelf stays empty until you close it.
- **Conversations show their documents:** a small bar in the colours of the books that proved the answers, on the start page and in the list.
- **What the model adds of its own is pointed out:** a sentence that names no source, and that no passage clearly says, is underlined with dots. A citation is yellow only when its passage clearly says the sentence. When it doesn't, the number is grey and the passage shows what comes closest, so you can compare. The command line and the Streamlit app list both kinds.
- **Fewer made-up answers where the documents are silent:** asked something they don't say, the model now says so more often instead of answering "no" or "it's free" (made up in 1 of 13 held-out answers, 4 before).
- **"The second highest price", "the top 3 trips by cost", "the median price per genre", "the average by genre and language" and "which cities have an average cost above $4,600?"** are now worked out by code over the whole table, like totals and averages before. On 9 questions about an unseen table, 8 are right, from 0.
- **"The average cost of trips over 5 days", "homes in Ghent with more than 3 rooms and a rent below €2,000", "the cheapest trip after 2022":** results over some of the rows of a table are worked out by code too. On 8 questions about an unseen table, all are right, from 1.
- **Real tables with IDs, several tables in one document and names such as "North America"** are read properly. "How many poker players are there?" counted the rows of another table, and "the year that had the most concerts" was the highest year. Tested with questions by other people, from the public Spider benchmark: 16 of 16 answers right, from 7.
- **"What percentage of the trips were by train?"** and "What is Oslo's share of the total cost?" are worked out by code, also for each group. On 14 questions about unseen tables, 13 answers are right, from 0, in a third of the time.
- **"How many more trips went to Oslo than to Lima?"**, "How much did the total cost rise from 2021 to 2022?" and "Were there more trips by train or by plane?" are worked out by code. If there were fewer, the answer says so. On 14 questions about unseen tables, 13 answers are right, from 0, in a third of the time.
- **"How many members over 60 are there?"** and "Which comedies earned over €80,000?" are worked out by code, although they don't name the column with the ages or the money. On 12 questions about unseen tables, 11 answers are right, from 1.
- **Fixed: columns that say yes or no were ignored.** "Which customer has the most paid orders?" counted all orders. Now "paid", "not delivered", "without a balcony" or "uninsured" choose the right rows. On 12 questions about unseen tables, 12 answers are right, from 0.
- **Lists of table rows are complete and in order.** "List the employees by age", "Which conductors are not from the USA?", "homes in Ghent or Bruges with 4 rooms": code picks and sorts the rows, where the model left some out. On 26 such questions from the Spider benchmark, 25 answers are right, from 5.
- **More wordings of table questions, and fewer wrong results.** "Which offices have at least two employees?", "the grades and the number of students in each", "the horsepower of the car with the highest weight". A test with 834 unseen questions by other people found 10 wrong or unhelpful results among 142, for example "cartoons directed by Ben Jones" listing the director; their causes are fixed.
- **"What does the second one do?"** picks the right item when the answer listed them in a sentence, such as "NumPy, python-dateutil and tzdata". In 22 held-out conversations it is right in all, from 14.
- **"And the other one?", "And the second to last?", "How much is the last?"** are understood too. On 8 unseen conversations, 7 answers are right, from 2.
- **Calculations are checked.** When an answer writes "980 + 140 + 55 = 1,675 euros", the right result is put next to it: "Calculated again: 980 + 140 + 55 = 1,175, not 1,675." In answers from earlier evaluations, 16 of 39 lines with a calculation had a wrong result.
- **"And the third one?"** asks the last question again about the third thing on the list, also when the list came two answers earlier. Code does this, so there is no wait for the model to rewrite the question. On 10 unseen conversations, all are right, from 4.
- **First and latest dates.** "When was the drill last visited?", "the five latest contracts", "the first contract signed in 2022": code compares the dates. On an unseen table, 8 of 8 answers are right, from 1.
- **A citation written as "(1)" behind every name of a list** gets its square brackets. It read like a number that belongs to the name.
- **"The youngest", "older than 30", "over 100 million" and "the average, minimum and maximum age"** are understood.
- **"How many days did trips over $500 take in total?"** compared the days with 500, and "the cost between 2021 and 2022" was read as dollars. The first gets the right result now, and the second is left to the model.
- **"Which year had more than 3 trips?" and "Which cities have trips of more than 5 days?"** got a wrong result: the year was compared with 3, and trips were named instead of cities. Both are right now.
- **An answer that gets stuck inside a line** ("2, 2, 2, ...") is stopped after a few hundred characters. One had run for 16 minutes. So is one that goes on counting ("KX-476, KX-477, KX-478, ...").
- **Where you are in a document:** the list of sections says which section or page you are reading.
- A passage that proves nothing no longer has a yellow number: yellow means proven. A sentence too short to be checked has a grey one.
- A saved answer comes so fast that it stopped the page on its way to the new question. It now gets there.

## 1.14.0 (2026-12-26)

- **DocChat is now a web app of its own,** written by hand in HTML, CSS and JavaScript. Start it with `python -m rag serve`; Docker starts it too. The Streamlit app is still there (`streamlit run app.py`).
- **Read a document where it proves an answer:** every document is a book on a shelf, and its colour comes back wherever the document is quoted or opened. Click it to read it, or open it from an answer: it opens next to the answer, at the highlighted sentences. A large library can be searched by name.
- **PDFs open as their real pages,** with the proof highlighted on the page itself: in columns, tables and turned pages too. Only a sentence that stands there letter by letter is marked, so a fine of 45 euros never proves one of 46. "Text" shows the words instead, to copy them or for a screen reader. This needs one new package: `pip install -r requirements.txt`.
- **Conversations are saved,** on your computer only, and can be searched once there are many, and an answer is finished even when you close the page meanwhile.
- **Drop documents anywhere on the page** to add them.
- **Two seconds faster to start answering on Windows:** connecting to Ollama as `localhost` tried an address first where it doesn't listen. The default is now `127.0.0.1`.
- **Answers next to their proof:** level with each sentence stands a short piece of the passage that proves it, with the proof highlighted. Clicking a citation number leads to its passage, and the passage's number leads back. A citation that didn't pass the check is marked in the sentence itself. While the model writes, the two best passages already lie open next to your question, so you can start reading, and the clock says how long answers usually take on your computer.
- **Only what proves a sentence is highlighted:** a neighbouring line that shared a single word with the answer was marked as proof too.
- **A start page of your own:** a question line, the library as a shelf of books, and example questions about sections your documents really have, instead of the same three for everyone. Point at one and its book steps forward.
- **Calmer answers:** when the documents don't say, the answer no longer gets a citation warning and a list of sources that prove nothing. Times, token counts and corrections are one click away.
- Light and dark theme, and a layout for phones.
- The Streamlit app needs Streamlit 1.51 or newer.

## 1.13.3 (2026-12-26)

- **Only your computer can open the app.** It has no password, and it used to answer every device on the same network: with the firewall open for Python, anyone on the Wi-Fi could read, add and replace your documents. To let others in on purpose: `streamlit run app.py --server.address 0.0.0.0`, or `DOCCHAT_BIND=0.0.0.0` with Docker.
- **Answers can't load anything from the internet.** A document with hidden instructions could make the model end an answer with an image whose address held text from your other documents, and the browser sent it by loading the image. Images and raw HTML in answers are no longer shown; links still work when clicked.
- **Fixed: numbers in code shown as citations.** `argv[1]` inside a code sample was turned into a citation badge's HTML.
- **One locked file no longer stops the rest:** when another program held a document open, indexing failed for all of them. Now the others are indexed, the locked one is named, and what was indexed of it before is kept. An upload that can't replace a file open in Word says so instead of crashing, and leaves the old file whole.
- **Fixed: "1 file(s) not indexed yet" while a document is open in Word.** The app counted Word's hidden lock file.
- **Broken files can't hang indexing:** a 4 KB Markdown file with a long run of spaces in a heading, HTML with thousands of unclosed tags, and tiny files with absurd tables or list levels took minutes or gigabytes. They now take under a second.
- **UTF-16 text without its marker is read:** it was indexed with a zero byte between its letters, so no search found it.
- **Headings:** "C#" keeps its "#" in Markdown headings, and a whole paragraph in a heading style (over 200 characters) is read as text instead of being repeated in every passage below it.
- **A damaged index or answer cache no longer stops the app on every start:** the cache, which only holds copies, starts again; for the index the app names the file to delete. A full disk or a locked cache file no longer costs a finished answer, and a setting that should be a number is named.
- **Tables of numbers no longer push the best passage out:** numbers take about four times as many tokens as prose, so ten passages of a price list or a statistics file could overflow the model's context window. Ollama then silently dropped the instructions and the best passages, and the model answered wrongly or said "I don't know". The weakest passages are now left out instead, list answers shorten theirs, and the app says so. Questions as long as a document are refused with advice.
- **The right row of a table:** asked for one number out of a dense table, the model sometimes gave another row's, which the citation check can't see. The rows that match the question are now shown to it again next to the question. On 78 questions about unseen tables, 78 are right, from 74.
- **Long tables keep their column names:** a table over 1,000 characters is split over passages, and only the first one named the columns, so the model could give a number from the wrong column. Every part now shows the names, and rows cut in half are whole. On 12 questions about unseen tables, 12 are right, from 9. No need to index again.
- **Rows named by their code are found:** the re-ranker could push the only passage with "P-673" out of the first few, because it can't read tables of codes. It may no longer move such a passage down. In 12 questions comparing two codes, both rows are now found every time, from 8.
- **Fixed: tables of numbers deleted from long PDFs.** In a PDF of 3 pages or more, rows of codes and numbers were taken for page numbers and left out of the index, sometimes the whole table. **Click Update index once: your PDFs are read again.**
- **Tables in PDFs are read as tables:** empty cells stay in their column, wrapped text stays in its cell, and every page's part of a table names its columns. Before, "KX-102 A1" didn't say which column A1 was in.
- **Two tables under each other in a PDF stay two**, also when they have the same columns, and tables of two columns are read as tables as well. Rows that run onto the next page stay with their table, and the date and address a browser prints below each page are left out.
- **"office" is found in PDFs that join its letters** ("oﬃce").
- **"Which part has the lowest stock?" is worked out, not guessed:** for the highest or lowest value of a table, the whole table is now compared by code and the row found is given to the model, which used to pick a wrong one with confidence. On 10 questions about unseen tables, 9 are right, from 2, and the answers come faster. It only steps in when every word of the question fits the table.
- **Totals, averages, counts and "which parts have a stock below 50?"** are worked out by code over the whole table too. The model can't add up a column: on 11 questions about unseen tables, 11 are right, from 1. Counting how many of a thing you have is left alone when the table has a stock or quantity column.
- **"What is the average price per genre?" and "Which books have between 300 and 340 pages?"** are worked out by code as well: a result for each group, the group with the highest or lowest one, and ranges. On 10 questions about unseen tables, 9 are right, from 1.
- **Two versions of one document:** with the handbooks of 2022 and 2025 in one folder, answers gave both rules without saying which one counts, or only the outdated one. Now the newest rule comes with its date, followed by what the older one says, and "under the rules of 2019" is answered from that version. If the documents give no date, the answer says so. The source cards name the file and version.
- **Facts of unrelated documents stay out of an answer:** "At what times is the gym open?" got the opening times of a nursery, because the gym's document doesn't say. Now the answer is "I don't know", with the closest sentences of other documents quoted below it and named. On 12 such questions, 5 answers were false before and none is now.
- **Two similar products or contracts no longer lend each other their facts:** asked how to clean the milk frother of the Brio 2, which has none, the answer described the one of the Brio 5. When you name one of two such documents, the other is left out, and a comparison knows which sections only one of them has. On 13 unseen questions, 11 are right, from 9.
- **"The passages do not mention a deposit" is treated as "I don't know":** the model sometimes refuses in its own words. Such an answer now gets the second search and the quotes from other documents too, and it no longer counts as an answer found when it comes out of the second search.
- **"What changed between the versions of 2020 and 2025?"** is answered by comparing the two documents sentence by sentence, in 1 to 4 seconds and without the model, which said "I don't know" or "nothing changed" when it had. Also for one part: "Has the notice period changed?" On 17 questions, 16 are right, from 7.
- **Fixed: correct dates flagged by the citation check** when an answer named the version it follows.
- **Lists follow one version of a document:** with the handbooks of 2022 and 2025 in the folder, "List all rules" could give the rules of 2022 without a word, or a mix of both. The list now follows the newest version, or the one you name, and says below it which parts the other version words differently, lacks or has besides. On 18 questions, 17 are right, from 5.
- **Rules with exceptions are shown under the answer:** asked "The train takes ten hours. May I fly?", the model can quote "you take the train, unless it takes more than eight hours" and still conclude the opposite: 10 of 36 such answers were wrong, and no other prompt did better. The rule now stands under the answer in the document's own words, with a note to check it. Exceptions in other words are found too, such as "this does not apply if", "can only borrow a camera after" or "pupils are exempt from this fee".
- **"How much can I spend each year?"** is no longer read as a request for a list.
- **A new question in a conversation stays a new question** when it names its table and can be worked out: "What was the average reading at the North station?" was tied to the document of the question before.
- **An answer cut at the length limit says so** instead of just ending.
- Needs Streamlit 1.44 or newer.

## 1.13.2 (2026-12-23)

- **"How do I ... all ...?" is no longer read as a list question:** "How do I make node-gyp compile on all processor cores?" got a whole list's passages and ended in "I don't know"; it now gets the right answer. The same goes for "Which flag silences all output?" and similar. On 20 unseen ordinary questions with "all", "every" or "each", 2 are still mistaken for lists, from 18, and none of 20 list questions is missed. Saved answers are written again once after this update.

## 1.13.1 (2026-12-23)

- **Settings inside long lists are found:** each entry of a long list, such as a reference's options, is now also searched on its own, and the closest ones are shown to the model after the passages. On 24 unseen questions about settings, the text that answers them was found for 21, from 15. **Your documents need indexing once more after this update,** and indexing takes up to half as long again. `RAG_ENTRY_SEARCH=0` leaves the entries out of answers.
- **Fewer and fairer warnings in the citation check:** in ordinary answers, 11 of 13 warnings that "the passage seems to say otherwise" were on true sentences. The warning now shows the passage's line and asks you to compare. `orjson.JSONDecodeError` is recognised where the documents write `JSONDecodeError`, and sentences like "Here is the relevant code snippet" are no longer judged.
- **A second search after "I don't know":** people often ask in other words than the documents use. When nothing is found, DocChat now searches once more with the words a manual would use, and answers from what that finds. Of 5 questions it wrongly refused, 3 are now answered; on 10 questions the documents can't answer, it invented nothing. It takes about a minute more, only after a refusal; `RAG_SECOND_SEARCH=0` turns it off.
- **Less padding in ordinary answers:** the model is told to leave out what wasn't asked: remarks about the passages, reasons they don't give, closing summaries. On 12 unseen questions the answers are 27% shorter and hold as many of the expected facts (38 of 40, from 35).
- **No "I don't know" after a correct answer:** the sentence is removed when it follows an answer that cites passages. Real refusals are unchanged.
- **Fewer ordinary questions mistaken for list questions:** "What GPA do I need for the Dean's Honor List?" or "Why do the bars overlap each other?" was read as a request for a whole list, and the model got up to 44 passages instead of 10. The same goes for yes/no questions: "Is it safe to share one httpcore pool between all threads?" took 300 s and ended in "I don't know"; it now takes 87 s and is answered. On 76 fresh wordings, 38 of them ordinary questions, all 38 used to be mistaken for lists and none is now.
- **A few more wrong passage numbers corrected:** when only one passage backs a sentence, its number is now corrected even if the sentence adds an ordinary word, such as "qualify". Numbers and code must still all match.
- **Fixed: old saved answers after updating to 1.13.0.** Its changes to list answers didn't reset the answer cache, so a question asked before the update could still get its old answer. Saved answers from earlier versions are no longer used.

## 1.13.0 (2026-12-21)

- **Citation check and word forms:** a correct sentence is no longer flagged for using another form of its passage's words ("fail" for "failure", "dismissed" for "dismissal", "used" for "use"). Plurals and -ed/-ing are now handled the same way every time. On 1,256 cited sentences 1 false flag was removed and 4 short or borderline sentences that the old check caught only through those inconsistencies now pass.
- **A release's kinds of changes, a level down:** "the kinds of changes in the latest pydantic release" named 2 of its 11 changes, because the kinds (Packaging, Fixes, …) sit under "What's Changed". A named release's list now goes a level deeper there, and a chosen list's passages use the space the other list left: on 35 held-out releases, 72% of their change lines reach the model, from 57%.
- **List answers keep to the chosen list:** a passage that runs on past its section into another release no longer brings that release's changes into the answer: on 35 held-out questions, 224 such lines reached the model before, 8 now (bare headings).
- **"The latest release" and "the first release":** a list question naming a release by its place gets that release's list, found by version number (4 of 4 held-out questions, from 0).
- **Questions about one release:** "List all the kinds of changes in httpcore 0.13.0" now answers from that release's own list: on 35 held-out questions, one for each release, the right list was chosen 35 times instead of 24. A version in a link's address (`compare/2.1.0...2.1.1`) no longer counts as the release's name.
- **Faster list answers:** 27% less time on 10 held-out list questions (1,821 s → 1,330 s). The model reads only the passages of the list it picked, and text a short section borrowed from the next one is shown once. Coverage and citations held, but when neither candidate list is the right one, the answer no longer has the other search results to fall back on.
- **Follow-ups about a long list or an older answer:** "the sixth one", "the second to last option" and "the third dependency you named earlier" now find the right item. List answers are shown to the rewrite as numbered items, counting is done in code, and the two answers before the last one are used too. On 14 held-out references, the right item was named in 13 instead of 4. Other follow-ups are rewritten exactly as before.
- **Updated dependencies:** 32 Python packages (minor and patch versions, including ollama 0.6.5, streamlit 1.68 and pypdf 7.4), the Ollama image (0.40.22) and the GitHub Actions (checkout 7, setup-python 7). Packages that dropped Python 3.10 keep an older version there, so CI on 3.10 still installs. The Python 3.15 Docker image waits for onnxruntime to support it.
- **Command line tests:** `ingest` and `ask` are tested end to end (10 tests instead of 2).

## 1.12.0 (2026-12-18)

- **Faster answers:** passages in ordinary answers skip lines an earlier passage already showed (a note such as "(… 5 lines repeated from passage 3 …)" takes their place) and drop a first line that repeats their section path. On 29 held-out questions, prompts are 14–23% shorter and answers 11–27% faster, with the expected fact cited as often or more. List answers and repairs keep the full passages. `RAG_COMPACT_PROMPT=0` turns it off.
- **No wait for the first question:** the app loads the answer, embedding, re-ranking and meaning-check models in the background when it starts, and Ollama keeps them loaded for 30 minutes instead of 5 (`RAG_KEEP_ALIVE`).

## 1.11.0 (2026-12-17)

- **Word (.docx) and HTML files:** indexed like Markdown files, after conversion to Markdown (`rag/convert.py`, standard library only, no new dependency). Headings become the section path shown with citations; bulleted and numbered lists, tables and code blocks are kept. Word: heading styles by their built-in names (so localized Word files work) or outline level, list type from the numbering definitions, deleted tracked changes and field codes left out; a corrupt .docx is skipped with a message. HTML: only the main content when the page marks it, otherwise the page without menus, search boxes, scripts, footers and hidden elements; heading link marks (¶) dropped; the page title becomes the top heading if there is no `<h1>`. Before release, an audit with crafted files fixed: Strict Open XML files, text boxes read twice, moved text read twice, headings in custom styles based on a heading style, tables of contents indexed as text, body text such as "# of students" or "`" read as Markdown (a stray ` hid every heading after it), web pages that leave out `</head>` (their whole body was lost), line breaks inside headings, and headings inside layout tables.
- **UTF-16 text files:** .txt, .md and .html files saved as "Unicode" (UTF-16, as Notepad calls it) were read as garbage; they are now decoded from their byte-order mark. HTML pages that aren't UTF-8 are decoded with the charset they declare.

## 1.10.0 (2026-12-17)

- **Reproducible installs:** the Docker image and CI install exact versions from `requirements-lock.txt` (made with `uv pip compile --universal`, keeping the versions the project was tested with); `requirements.txt` keeps the ranges. The Ollama image is pinned too (0.40.21) instead of `latest`.
- **Dependabot:** weekly pull requests for Python packages (minor and patch updates grouped), GitHub Actions and the Docker images; CI tests each one.
- **Releases from tags:** pushing a `v*` tag publishes the GitHub release, with that version's changelog section as its notes (`scripts/release_notes.py`). It stops if the tag doesn't match `rag/__init__.py`.
- **Scanned pages inside a PDF are reported:** pages that give no text but hold an image are named after indexing, in the CLI and the app ("page 3 has no text, only an image (probably scanned)..."); before, they were left out without a word. The rest of the file is indexed as before, and PDFs with no text at all are still skipped with a message.

## 1.9.0 (2026-12-11)

- **`RAG_REWRITE_MODEL`:** a separate, smaller model can rewrite follow-up questions. With qwen2.5:3b a follow-up takes 6–9 s less (the rewrite drops from a median of 9.1 s to 2.9 s, and switching models costs nothing), but on development the expected passage was found for 21 of 23 conversations instead of 22, so the default stays the answer model. New: `eval/followup_timing.py` times a follow-up end to end.
- **FAQ items as bold lines, measured before building:** only 1 of 141 package READMEs writes FAQ items that way (sqlglot), and DocChat already covers all 6 of its items, so the chunking change wasn't made. Notes in docs/EVALUATION.md.

## 1.8.0 (2026-12-05)

- **Type checking:** `mypy` now checks `rag/` and `app.py` in CI (settings in `mypy.ini`). It found no wrong behaviour, only spots where a value could be `None` as far as the types say (a missing regex match, a model not loaded yet) and the mixins' use of the pipeline's attributes; those are now handled or declared. Answers are unchanged: the 228 tests pass as before.
- **`rag/pipeline.py` split up:** list questions (`rag/lists.py`), answer repair (`rag/repair.py`) and prompts (`rag/prompts.py`) are now their own modules, and `pipeline.py` went from 885 to about 340 lines. Nothing changes: on all 19 public list questions the old and new code return the same hits, send the model the same 85 requests and produce the same answers (checked with a fake model).
- **A shorter README opening:** what it is, the main demo, five headline numbers measured on questions and documents it wasn't tuned on, and two smaller demos side by side, including a new one of a follow-up question. Highlights are one line each; the details stay in docs/EVALUATION.md.

## 1.7.0 (2026-12-04)

- **Follow-ups that refer to the answer:** the rewrite now also sees the start of the last answer, so "What does the last one do?" after an answer listing three orjson options is searched as "What does the OPT_UTC_Z option do?". Words that point at an item of the answer ("the second one", "the last one") may be replaced, like "it".
- **A wrong rewrite no longer steers the answer on its own:** a rewritten follow-up is answered with the question as typed and the earlier questions in view, and the searched question as a hint. A follow-up's saved answer is keyed on its conversation.
- **Measured:** 14 new conversations (12 that refer to the answer), and the 36 earlier ones now come with a real model answer. On development, the right passage reached the top 5 in 22 of 23 conversations (20 before), and answers were right 19 of 19 (16 before). On the new held-out conversations the gain was smaller: 5 of 6 found (4 before) and 19 of 21 answers right for both. A follow-up costs about 3 s more. See docs/EVALUATION.md.

## 1.6.0 (2026-12-04)

- **Follow-up questions:** a question after the first is rewritten by the chat model into a standalone one before searching ("Which Python version does it require?" after "What is httpcore?" becomes "Which Python version does httpcore require?"). A guard keeps every word the user typed, so a topic switch can't be turned back into the old topic. The app shows "Searched for: ..." under the question; the CLI takes earlier questions with `ask --after "..."`. On 20 held-out conversations the right passage reached the top 5 in 19, against 16 searched as typed and 18 with the previous question pasted in front (which broke a topic switch). It costs 6–10 s per follow-up on a laptop CPU; `RAG_FOLLOWUPS=0` turns it off. See docs/EVALUATION.md.

## 1.5.0 (2026-12-04)

- **One-command setup with Docker:** `docker compose up` starts Ollama and DocChat, pulls the models once into volumes, indexes `data/docs` and serves the app on port 8501. Only the code is copied into the image; documents and indexes are mounted from `./data`. A CI job runs the whole setup on every push with `qwen2.5:0.5b`: it checks the image holds no data and answers a question from the sample documents.

## 1.4.0 (2026-12-04)

- **The citation check reads meaning, not only words:** a small inference model (`cross-encoder/nli-deberta-v3-xsmall`, ~87 MB, ONNX on CPU) reads the passage line each supported sentence copies, and marks the sentence "contradicted" when that line says the opposite. Given whole passages, the model called copied changelog bullets contradictions of their own lists, so it gets only the best-matching 1–3 lines. Chosen on dev documents, then measured once on held-out ones: it caught 202 of 257 sentences edited to say something false with the same words and flagged 0 of 457 real sentences. It changes no current benchmark answer. It runs only in the check shown with an answer, never in generation; `RAG_ENTAILMENT=0` turns it off. See docs/EVALUATION.md.

## 1.3.0 (2026-12-04)

- **A refusal demo:** the README shows DocChat declining a question the documents don't answer.
- **Where the time goes, measured:** `eval/profile_answer.py` logs every model call of an answer. Reading the prompt takes 40–65% of the time, writing the rest; retrieval and checks take seconds. Ollama's thread and batch settings made no difference beyond run-to-run noise. `qwen2.5:3b` halved the benchmark's time but completed only 7 of 12 list answers, so `qwen2.5:7b` stays the default. See docs/EVALUATION.md.

## 1.2.0 (2026-12-03)

- **A check for answers that got shorter:** `eval/compare_answers.py` compares two benchmark runs section by section and flags sections that went missing, lost list items or lost most of their words. The citation check can't see what an answer leaves out.
- **charset-normalizer's shorter Changelog traced:** no step drops bullets. Since 1.1.0 the section is repaired in the same call as the flagged "For Enterprise" section, and that call writes 6 correct bullets instead of 13. Benchmark runs (`--cold`) reproduce it regardless of question order. With a warm prompt cache, as in the app, the same call wrote 13 or 3. It's documented as a known limit, with no rule tuned to it; see docs/EVALUATION.md.

## 1.1.1 (2026-12-03)

- **Fix: a rewritten section could get another section's passages:** a section to rewrite is matched to its list item by heading, and the first match was taken. "An example with two subcommands" also contains "example", so it matched the README's outer "Example" section, and 1.1.0 replaced a correct Typer section with text from that section. An exact heading match now wins, then the most specific one. Saved answers are recomputed (cache version 5).
- **Benchmark on 1.1.1:** 12 of 12 list questions at 100% coverage, 160 of 165 cited sentences pass the check, and every changed answer was read against the documents. python-dotenv's whole-changelog answer is at 86 of 87. A first fix, judging sections after citation correction, was reverted because it lost the 1.1.0 gains on python-dotenv and httpcore; see docs/EVALUATION.md.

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
