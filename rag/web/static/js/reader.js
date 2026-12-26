// An opened binder: the whole document, at the passage that proves an answer. It stands beside the answer where there is room.

import { getDocument } from "./api.js";
import { $, h, smooth, toast, transition } from "./dom.js";
import { colourOf } from "./library.js";

const panel = $("reader");
let cameFrom = null; // gets the focus back when the document is closed
let latest = 0;
let current = null; // {source, parts, paper} of the open document
let proofs = []; // the ranges marked in it
let at = 0;

export async function openDocument(source, { section, page, marks = [], from } = {}) {
  const request = ++latest;
  if (current?.source === source && !panel.hidden) { // the same document, at another place
    find({ section, page, marks }, smooth());
    return;
  }
  let doc;
  try {
    doc = await getDocument(source);
  } catch (error) {
    toast("error", error.message);
    return;
  }
  if (request !== latest) return; // another one was opened meanwhile
  const wasOpen = !panel.hidden;
  const turn = document.activeElement?.closest?.(".turn");
  if (!wasOpen) cameFrom = document.activeElement;
  if (from) from.style.viewTransitionName = "binder";
  build(doc);
  await transition(() => {
    if (from) from.style.viewTransitionName = "";
    panel.hidden = false;
    document.body.classList.add("beside");
    current.paper.style.setProperty("--head", `${current.paper.firstElementChild.offsetHeight}px`); // long titles take two lines
    find({ section, page, marks }, "auto");
    panel.focus({ preventScroll: true }); // only now: what is hidden can't have the focus
    if (!wasOpen) turn?.scrollIntoView({ block: "start" }); // the answer got narrower, so it moved
  });
}

export function closeDocument() {
  latest++;
  if (panel.hidden) return;
  const turn = cameFrom?.closest?.(".turn");
  transition(() => {
    panel.hidden = true;
    current = null;
    document.body.classList.remove("beside");
    turn?.scrollIntoView({ block: "start" });
    if (cameFrom?.isConnected) cameFrom.focus({ preventScroll: true }); // only now: next to an open document it is hidden
  });
  globalThis.CSS?.highlights?.delete("proof");
}

function build(doc) {
  const text = h("div", { class: "text" });
  const contents = h("select", { "aria-label": "Go to a section" }, h("option", { value: "" }, "Go to a section"));
  let lastPage = 0;
  const parts = doc.sections.map((s, i) => {
    const node = h("section", {},
      doc.pdf && s.page !== lastPage && h("p", { class: "page-number" }, `Page ${s.page}`),
      s.name && s.name !== doc.title && h(`h${Math.min(s.depth + 1, 5)}`, {}, s.name),
      h("div", { class: "prose", html: s.html }));
    lastPage = s.page;
    text.append(node);
    if (s.name && s.name !== doc.title) contents.append(h("option", { value: i }, `${"\u2003".repeat(Math.max(0, s.depth - 1))}${s.name}`));
    return { ...s, node };
  });
  contents.addEventListener("change", () => {
    if (contents.value) parts[contents.value].node.scrollIntoView({ behavior: smooth(), block: "start" });
    contents.value = "";
  });
  const next = h("button", { type: "button", class: "outlined", id: "next-proof", hidden: true, onclick: () => { at = (at + 1) % proofs.length; reveal(proofs[at], smooth()); } });
  const paper = h("div", { class: "paper" },
    h("header", {},
      h("div", { class: "title" }, h("h2", {}, doc.title), h("small", {}, doc.source)),
      h("button", { type: "button", class: "outlined", onclick: closeDocument }, "Close"),
      h("div", { class: "tools" }, contents.childElementCount > 3 && contents, next)),
    text);
  panel.className = `reader ${colourOf(doc.source)}`;
  panel.replaceChildren(h("div", { class: "cover", "aria-hidden": "true" }, h("i", { class: "ring" }), h("i", { class: "ring" })), paper);
  current = { source: doc.source, parts, paper, text };
}

// ---------- finding the passage again ----------

// The search index keeps text without Markdown and with its own spacing, so only the letters are compared.
const SKIP = /[\s|*_`…\u200b]/;

function lettersOf(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const places = [];
  let text = "";
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (let i = 0; i < node.data.length; i++) {
      if (!SKIP.test(node.data[i])) {
        text += node.data[i];
        places.push([node, i]);
      }
    }
  }
  return { text, places };
}

/** The ranges in `root` that hold the marked sentences. */
function rangesOf(root, marks) {
  const { text, places } = lettersOf(root);
  const ranges = [];
  for (const mark of marks) {
    const wanted = [...mark].filter((c) => !SKIP.test(c)).join("");
    const start = wanted ? text.indexOf(wanted) : -1;
    if (start < 0) continue;
    const range = document.createRange();
    range.setStart(...places[start]);
    const [last, offset] = places[start + wanted.length - 1];
    range.setEnd(last, offset + 1);
    ranges.push(range);
  }
  return ranges;
}

function find({ section, page, marks }, behavior) {
  const { parts, paper, text } = current;
  const highlights = globalThis.CSS?.highlights;
  highlights?.delete("proof");
  proofs = [];
  at = 0;
  if (section === undefined && page === undefined) paper.scrollTo({ top: 0, behavior });
  else {
    const named = parts.filter((p) => p.section === section && p.section);
    const part = named.find((p) => p.page === page) ?? named[0] ?? parts.find((p) => p.page === page);
    if (part) proofs = rangesOf(part.node, marks);
    if (!proofs.length) proofs = rangesOf(text, marks); // a passage can hold the end of the section before it
    if (proofs.length && highlights) highlights.set("proof", new Highlight(...proofs));
    if (proofs.length || part) reveal(proofs[0] ?? part.node, behavior);
  }
  const next = $("next-proof");
  next.hidden = proofs.length < 2;
  next.textContent = `Next of ${proofs.length} marks`;
}

function reveal(target, behavior) {
  const { paper } = current;
  const top = target.getBoundingClientRect().top - paper.getBoundingClientRect().top + paper.scrollTop;
  paper.scrollTo({ top: top - Math.max(paper.firstElementChild.offsetHeight + 24, paper.clientHeight * 0.28), behavior });
}
