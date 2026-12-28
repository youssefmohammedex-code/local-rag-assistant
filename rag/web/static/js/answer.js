// A question with its answer on the left, and on the right, level with each sentence, the passage that proves it.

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

/** An open book: its title on the cover, and below it passages on a tint of its colour. `more`: the sheet above it is of the same book. */
const sheet = (passages, open, inside, more = false) => paint(h("article", { class: more ? "sheet more" : "sheet" },
  h("h3", { class: more && "sr" }, more ? passages[0].title : h("button", { type: "button", class: "tab", title: `Open ${passages[0].title}`, onclick: () => open(passages[0].source) }, passages[0].title)),
  h("div", { class: "page" }, passages.map(inside))), passages[0].source);

/** A finished answer. `open(source, {section, page, marks, near})` opens a document; `again` writes a new answer. */
export function turnView(turn, { open, again }) {
  const show = (p) => open(p.source, { section: p.section, page: p.page, marks: p.marks, near: p.near });
  const answer = h("div", { class: "answer" }, h("div", { class: "prose", html: turn.html }));
  for (const link of answer.querySelectorAll(".cite")) {
    const [note, title] = link.classList.contains("doubt") ? [", which may not prove this", "This passage may not prove the sentence"]
      : link.classList.contains("open") ? [", which doesn't clearly say this", "This passage doesn't clearly say the sentence"] : ["", ""];
    link.setAttribute("aria-label", `Passage ${link.textContent}${note}`);
    if (title) link.title = title;
  }
  const unproven = new Set(turn.cited.filter((p) => !p.marks.length).map((p) => `#${turn.name}-${p.n}`));
  for (const link of answer.querySelectorAll(".cite:not(.doubt)")) if (unproven.has(link.hash)) link.classList.add("open"); // too short a sentence to check
  if (turn.issues.length) {
    answer.append(h("section", { class: "caution" }, h("h3", {}, turn.verdict), h("ul", {}, turn.issues.map((i) => h("li", {}, linked(i, turn.name))))));
  }
  for (const sentence of answer.querySelectorAll(".unsourced")) {
    sentence.title = "Names no source";
    sentence.append(h("span", { class: "sr" }, " (names no source)"));
  }
  if (turn.unsourced) answer.append(h("p", { class: "ownwords" }, turn.unsourced));
  if (turn.rules.length) {
    answer.append(h("section", { class: "caution" }, h("h3", {}, "This rule has a condition or an exception, so check it yourself"), h("p", {}, "The model often draws the wrong conclusion from one."),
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

  // In the order of the sentences they prove: a citation in doubt counts only where there is no other
  const links = [...answer.querySelectorAll(".prose .cite")];
  const firstUse = (p) => {
    const own = links.filter((link) => link.hash === `#${turn.name}-${p.n}`);
    return links.indexOf(own.find((link) => !link.classList.contains("doubt")) ?? own[0]);
  };
  const cited = turn.cited.map((p) => [firstUse(p), p]).sort(([a], [b]) => a - b).map(([, p]) => p);
  const like = (p) => {
    const own = links.filter((link) => link.hash === `#${turn.name}-${p.n}`).map((link) => link.classList);
    return ["", "open"].find((kind) => own.some((c) => !c.contains("doubt") && c.contains("open") === Boolean(kind)))?.replace(/^/, "number ").trim() ?? "number doubt";
  };
  const proof = (p) => h("section", { class: "passage", id: `${turn.name}-${p.n}` },
    h("p", { class: "place" }, h("a", { class: like(p), href: `#${turn.name}`, "aria-label": `Passage ${p.n}: back to the sentence that cites it`, title: "Back to the sentence" }, p.n), h("span", {}, p.place)),
    h("div", { class: "quote", html: p.html }),
    p.near && h("p", { class: "nearly" }, "The closest it comes to that sentence is underlined."),
    !p.marks.length && h("p", { class: "unmarked" }, "No single sentence here proves it."),
    h("button", { type: "button", class: "plain read", "aria-label": `Read passage ${p.n} in the document`, onclick: () => show(p) }, "Read it in the document"));
  const read = byDocument(turn.others);
  // Without any proof, where it looked is all there is to go on
  const others = turn.others.length > 0 && h("details", { class: "others", open: !cited.length && read.length < 5 },
    h("summary", {}, turn.cited.length ? `${plural(turn.others.length, "more passage")} it read` : `${plural(turn.others.length, "passage")} it read`),
    h("ul", {}, read.map((passages) => h("li", {}, lying(passages[0].source, passages[0].title),
      h("ul", {}, passages.map((p) => h("li", { id: `${turn.name}-${p.n}` }, h("button", { type: "button", class: "plain read", onclick: () => show(p) }, p.place || "Beginning"))))))));

  const node = h("article", { class: "turn", id: turn.name }, heading(turn.question, turn.searched),
    h("div", { class: "spread" }, answer, h("aside", { class: "evidence", "aria-label": "Where the answer comes from" }, cited.map((p, i) => sheet([p], open, proof, cited[i - 1]?.source === p.source)), others)));
  node.books = turn.books; // they stand up from the ledge
  return node;
}

/** An answer while it is written. On a laptop that takes a while, so the best passages lie open to be read meanwhile.
    `usual`: the seconds an answer takes most of the time, or 0. */
export function draftView(question, { open, usual = 0 }) {
  const top = h("div", {}, heading(question));
  const prose = h("div", { class: "prose" });
  const status = h("span", { role: "status" }, "Looking at your question");
  const clock = h("span", { class: "clock", "aria-hidden": "true" });
  const beside = h("aside", { class: "evidence", "aria-label": "What is being read" });
  const line = h("p", { class: "working" }, h("i", { class: "pen" }), status, clock);
  const node = h("article", { class: "turn draft" }, top, h("div", { class: "spread" }, h("div", { class: "answer" }, prose, line), beside));
  const start = performance.now();
  const timer = setInterval(() => { 
    const seconds = Math.round((performance.now() - start) / 1000);
    clock.textContent = `${seconds} s${usual >= 10 && seconds <= usual ? ` of about ${usual}` : ""}`;
  }, 1000);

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
        node.books = message.documents.map((d) => d.source);
        const opened = byDocument(message.best).map((passages) => sheet(passages, open, (p) => h("section", { class: "passage" },
          h("p", { class: "place" }, p.place), h("div", { class: "quote", html: p.html }))));
        const closed = message.documents.filter((d) => !message.best.some((p) => p.source === d.source));
        beside.replaceChildren(...[...opened, closed.length && h("div", { class: "pile" }, closed.map((d) => lying(d.source, d.title)))].filter(Boolean).map((pulled, i) => {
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

const flash = (nodes, turns) => {
  for (const old of turns.querySelectorAll(".found")) old.classList.remove("found");
  for (const node of nodes) {
    void node.offsetWidth; // restarts the animation when the same number is clicked again
    node.classList.add("found");
  }
  nodes[0].scrollIntoView({ block: "nearest", behavior: smooth() });
};

/** The citations of a passage in the answer, those in doubt last. */
const citing = (passage) => [...passage.closest(".turn").querySelectorAll(`.answer .prose .cite[href="#${passage.id}"]`)]
  .sort((a, b) => a.classList.contains("doubt") - b.classList.contains("doubt"));

/** Citation numbers lead to their passage, next to the answer or in the document when one is open, and the passage's number leads back. */
export function linkCitations(turns) {
  const passageOf = (link) => link && document.getElementById(link.getAttribute("href").slice(1));
  turns.addEventListener("click", (event) => {
    const back = event.target.closest?.("a.number");
    const link = event.target.closest?.("a.cite");
    if (!back && !link) return;
    event.preventDefault();
    if (back) {
      const links = citing(back.closest(".passage"));
      if (!links.length) return;
      links[0].focus({ preventScroll: true });
      flash(links, turns);
      return;
    }
    const passage = passageOf(link);
    if (!passage) return;
    if (document.body.classList.contains("beside")) {
      passage.querySelector(".read")?.click();
      return;
    }
    const folded = passage.closest("details");
    if (folded) folded.open = true;
    flash([passage], turns);
  });
  for (const [type, on] of [["mouseover", true], ["mouseout", false], ["focusin", true], ["focusout", false]]) {
    turns.addEventListener(type, ({ target }) => {
      passageOf(target.closest?.("a.cite"))?.classList.toggle("pointed", on);
      const passage = target.closest?.(".passage[id]");
      if (passage) for (const link of citing(passage)) link.classList.toggle("pointed", on);
    });
  }
}

/** Puts each passage level with the first sentence it proves, or below the passage before it. One that proves the whole answer
    stays in view instead, where it fits in `room`. */
export function placeProofs(turns, room) {
  for (const evidence of turns.querySelectorAll(".turn:not(.draft) .evidence")) {
    const sheets = [...evidence.querySelectorAll(":scope > .sheet")];
    for (const sheet of sheets) sheet.style.marginTop = "";
    evidence.classList.toggle("stays", sheets.length < 2 && evidence.offsetHeight < room);
    const answer = evidence.previousElementSibling;
    if (sheets.length < 2 || !evidence.offsetHeight || evidence.offsetTop !== answer.offsetTop) continue; // closed, or below the answer
    for (const sheet of sheets) {
      const block = citing(sheet.querySelector(".passage"))[0]?.closest("p, li, tr, blockquote, :is(h1, h2, h3, h4, h5, h6)");
      const down = block ? block.getBoundingClientRect().top - sheet.getBoundingClientRect().top : 0;
      if (down > 0) sheet.style.marginTop = `${Math.round(down)}px`;
    }
  }
}
