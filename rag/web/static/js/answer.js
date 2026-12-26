// A question with its answer on the left, and on the right the pages it was taken from.

import { h, plural, smooth, toast } from "./dom.js";
import { lying, paint } from "./library.js";

const heading = (question, searched) => [
  h("h2", { class: question.length > 110 ? "question long" : "question" }, question),
  searched && searched !== question && h("p", { class: "searched" }, `Understood as: ${searched}`),
];

/** "… cites [1], but passage [2] matches it", with the numbers as links. */
const linked = (text, name) => text.split(/((?<=cites |passage |\[\d+, |, )\[?\d+(?:, \d+)*\])/).flatMap((part, i) => (i % 2
  ? part.match(/\d+/g).map((n) => h("a", { class: "cite", href: `#${name}-${n}`, "aria-label": `Passage ${n}` }, n)) : part));

/** Passages of one document belong on one sheet, under one tab. */
function byDocument(passages) {
  const sheets = new Map();
  for (const p of passages) sheets.set(p.source, [...(sheets.get(p.source) ?? []), p]);
  return [...sheets.values()];
}

/** A finished answer. `open(source, {section, page, marks})` opens a document; `again` writes a new answer. */
export function turnView(turn, { open, again }) {
  const show = (p) => open(p.source, { section: p.section, page: p.page, marks: p.marks });
  const answer = h("div", { class: "answer" }, h("div", { class: "prose", html: turn.html }));
  for (const link of answer.querySelectorAll(".cite")) {
    link.setAttribute("aria-label", link.classList.contains("doubt") ? `Passage ${link.textContent}, which may not prove this` : `Passage ${link.textContent}`);
    if (link.classList.contains("doubt")) link.title = "This passage may not prove the sentence";
  }
  if (turn.issues.length) {
    answer.append(h("section", { class: "caution" }, h("h3", {}, turn.verdict), h("ul", {}, turn.issues.map((i) => h("li", {}, linked(i, turn.name))))));
  }
  if (turn.rules.length) {
    answer.append(h("section", { class: "caution" }, h("h3", {}, "This rule has an exception, so check it yourself"), h("p", {}, "The model often draws the wrong conclusion from one."),
      turn.rules.map((r) => h("blockquote", {}, r.text, " ", h("a", { class: "cite", href: `#${turn.name}-${r.n}`, "aria-label": `Passage ${r.n}` }, r.n)))));
  }
  const copy = h("button", {
    type: "button", class: "plain", onclick: async () => {
      try {
        await navigator.clipboard.writeText(turn.text);
        copy.textContent = "Copied";
        setTimeout(() => { copy.textContent = "Copy"; }, 1600);
      } catch {
        toast("warning", "The browser didn't allow copying. Select the text instead.");
      }
    },
  }, "Copy");
  answer.append(h("div", { class: "foot" },
    turn.verdict && !turn.issues.length && h("p", {}, turn.verdict),
    copy, again && h("button", { type: "button", class: "plain", onclick: again }, "Write a new answer"),
    turn.took && h("details", {}, h("summary", {}, turn.took), h("ul", {}, turn.details.map((d) => h("li", {}, d))))));

  const sheet = (passages) => paint(h("article", { class: "sheet" },
    h("h3", {}, h("button", { type: "button", class: "tab", title: `Open ${passages[0].title}`, onclick: () => open(passages[0].source) }, passages[0].title)),
    h("div", { class: "page" }, passages.map((p) => h("section", { class: "passage", id: `${turn.name}-${p.n}` },
      h("p", { class: "place" }, h("span", { class: "number" }, p.n), p.place),
      h("div", { class: "quote", html: p.html }),
      !p.marks.length && h("p", { class: "unmarked" }, "No single sentence here proves it."),
      h("button", { type: "button", class: "plain read", "aria-label": `Read passage ${p.n} in the document`, onclick: () => show(p) }, "Read it in the document"))))), passages[0].source);
  const others = turn.others.length > 0 && h("details", { class: "others" },
    h("summary", {}, turn.cited.length ? `${plural(turn.others.length, "more passage")} it read` : `${plural(turn.others.length, "passage")} it read`),
    h("ul", {}, byDocument(turn.others).map((passages) => h("li", {}, lying(passages[0].source, passages[0].title),
      h("ul", {}, passages.map((p) => h("li", { id: `${turn.name}-${p.n}` }, h("button", { type: "button", class: "plain read", onclick: () => show(p) }, p.place || "Beginning"))))))));

  return h("article", { class: "turn", id: turn.name }, heading(turn.question, turn.searched),
    h("div", { class: "spread" }, answer, h("aside", { class: "evidence", "aria-label": "Where the answer comes from" }, byDocument(turn.cited).map(sheet), others)));
}

/** An answer while it is written. */
export function draftView(question) {
  const top = h("div", {}, heading(question));
  const prose = h("div", { class: "prose" });
  const status = h("span", { role: "status" }, "Looking at your question");
  const clock = h("span", { class: "clock", "aria-hidden": "true" });
  const beside = h("aside", { class: "evidence", "aria-label": "What is being read" });
  const line = h("p", { class: "working" }, h("i", { class: "pen" }), status, clock);
  const node = h("article", { class: "turn draft" }, top, h("div", { class: "spread" }, h("div", { class: "answer" }, prose, line), beside));
  const start = performance.now();
  const timer = setInterval(() => { clock.textContent = `${Math.round((performance.now() - start) / 1000)} s`; }, 1000);

  return {
    node,
    receive(message) {
      if (message.kind === "status") status.textContent = message.text;
      else if (message.kind === "understood") top.replaceChildren(...heading(question, message.text).filter(Boolean));
      else if (message.kind === "draft") {
        prose.innerHTML = message.html; // made safe by the server
        status.textContent = "Writing the answer";
      } else if (message.kind === "reading") {
        status.textContent = `Reading ${plural(message.passages, "passage")}`;
        beside.replaceChildren(...message.documents.map((d, i) => {
          const pulled = lying(d.source, d.title, d.places.slice(0, 4).join(", ") + (d.places.length > 4 ? " and more" : ""));
          pulled.classList.add("pulled");
          pulled.style.setProperty("--i", i);
          return pulled;
        }));
      }
    },
    fail(text, retry) {
      clearInterval(timer);
      line.replaceWith(h("div", { class: "caution", role: "alert" }, h("p", {}, text), h("button", { type: "button", class: "outlined", onclick: retry }, "Try again")));
    },
    end() { clearInterval(timer); },
  };
}

/** Clicking a citation number leads to its passage: next to the answer, or in the document when one is open. */
export function linkCitations(turns) {
  const passageOf = (event) => {
    const link = event.target.closest?.("a.cite");
    return link && document.getElementById(link.getAttribute("href").slice(1));
  };
  turns.addEventListener("click", (event) => {
    if (!event.target.closest?.("a.cite")) return;
    event.preventDefault();
    const passage = passageOf(event);
    if (!passage) return;
    if (document.body.classList.contains("beside")) {
      passage.querySelector(".read")?.click();
      return;
    }
    const folded = passage.closest("details");
    if (folded) folded.open = true;
    for (const old of turns.querySelectorAll(".found")) old.classList.remove("found");
    void passage.offsetWidth; // restarts the animation when the same number is clicked again
    passage.classList.add("found");
    passage.scrollIntoView({ block: "nearest", behavior: smooth() });
  });
  for (const [type, on] of [["mouseover", true], ["mouseout", false], ["focusin", true], ["focusout", false]]) {
    turns.addEventListener(type, (event) => passageOf(event)?.classList.toggle("pointed", on));
  }
}

/** The pages stay in view next to a long answer, but only where all of them fit: otherwise the last ones couldn't be reached. */
export function keepInView(turns, room) {
  for (const evidence of turns.querySelectorAll(".evidence")) evidence.classList.toggle("stays", evidence.offsetHeight < room);
}
