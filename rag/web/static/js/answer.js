// A question with its answer on the left and what proves it on the right.

import { h, plural, smooth, toast } from "./dom.js";
import { colourOf } from "./library.js";

const heading = (question, searched) => [
  h("h2", { class: "question" }, question),
  searched && searched !== question && h("p", { class: "searched" }, `Understood as: ${searched}`),
];

/** A finished answer. `open(source, {section, marks})` opens a document; `again` writes a new answer. */
export function turnView(turn, { open, again }) {
  const answer = h("div", { class: "answer" }, h("div", { class: "prose", html: turn.html }));
  if (turn.rules.length) {
    answer.append(h("section", { class: "rules" },
      h("b", {}, "This rule has an exception, so check it yourself"), h("p", {}, "The model often draws the wrong conclusion from one."),
      turn.rules.map((r) => h("blockquote", {}, r.text, " ", h("a", { class: "cite", href: `#${turn.name}-${r.n}` }, r.n)))));
  }
  const copy = h("button", {
    type: "button", class: "quiet", onclick: async () => {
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
    turn.verdict && (turn.issues.length
      ? h("details", { class: "verdict bad" }, h("summary", {}, turn.verdict), h("ul", {}, turn.issues.map((i) => h("li", {}, i))))
      : h("span", { class: "verdict good" }, turn.verdict)),
    turn.took && h("details", {}, h("summary", {}, turn.took), h("ul", {}, turn.details.map((d) => h("li", {}, d)))),
    h("span", { class: "actions" }, copy, again && h("button", { type: "button", class: "quiet again", onclick: again }, "Write a new answer"))));

  const card = (p) => {
    const show = () => open(p.source, { section: p.section, page: p.page, marks: p.marks });
    return h("article", { class: `proof ${colourOf(p.source)}`, id: `${turn.name}-${p.n}` },
      h("header", {}, h("span", { class: "tab" }, p.n), h("span", {}, h("b", {}, p.title), h("small", {}, p.place))),
      h("div", { class: "quote", html: p.html }),
      h("button", { type: "button", class: "quiet", onclick: show }, "Read it in the document"));
  };
  const others = turn.others.length > 0 && h("details", { class: "others" },
    h("summary", {}, plural(turn.others.length, turn.cited.length ? "other passage" : "passage"), " it read"),
    h("ul", {}, turn.others.map((p) => h("li", { id: `${turn.name}-${p.n}` },
      h("button", { type: "button", onclick: () => open(p.source, { section: p.section, page: p.page, marks: [] }) },
        h("i", { class: `tick ${colourOf(p.source)}` }), h("span", {}, h("b", {}, p.title), h("small", {}, p.place)))))));

  return h("article", { class: "turn", id: turn.name }, heading(turn.question, turn.searched),
    h("div", { class: "spread" }, answer, h("aside", { class: "evidence", "aria-label": "Where the answer comes from" }, turn.cited.map(card), others)));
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
        status.textContent = "Reading";
        beside.replaceChildren(h("p", { class: "reading" }, `Reading ${plural(message.passages, "passage")}`),
          ...message.documents.map((d) => h("div", { class: `pulled ${colourOf(d.source)}` }, h("b", {}, d.title),
            h("small", {}, d.places.slice(0, 4).join("; "), d.places.length > 4 && " and more"))));
      }
    },
    fail(text, retry) {
      clearInterval(timer);
      line.replaceWith(h("div", { class: "failed" }, h("p", {}, text), h("button", { type: "button", onclick: retry }, "Try again")));
    },
    end() { clearInterval(timer); },
  };
}

/** Clicking or pointing at a citation number leads to its passage. */
export function linkCitations(turns) {
  const cardOf = (event) => {
    const link = event.target.closest?.("a.cite");
    return link && document.getElementById(link.getAttribute("href").slice(1));
  };
  turns.addEventListener("click", (event) => {
    if (!event.target.closest?.("a.cite")) return;
    event.preventDefault();
    const card = cardOf(event);
    if (!card) return;
    const folded = card.closest("details");
    if (folded) folded.open = true;
    for (const old of turns.querySelectorAll(".found")) old.classList.remove("found");
    void card.offsetWidth; // restarts the animation when the same number is clicked again
    card.classList.add("found");
    card.scrollIntoView({ block: "nearest", behavior: smooth() });
  });
  for (const [type, on] of [["mouseover", true], ["mouseout", false], ["focusin", true], ["focusout", false]]) {
    turns.addEventListener(type, (event) => cardOf(event)?.classList.toggle("pointed", on));
  }
}
