// An opened binder: the whole document, at the passage that proves an answer.

import { getDocument } from "./api.js";
import { $, h, smooth, toast, transition } from "./dom.js";
import { colourOf } from "./library.js";

const panel = $("reader");
let cameFrom = null; // gets the focus back when the document is closed
let latest = 0;

export async function openDocument(source, { section, page, marks = [], from } = {}) {
  const request = ++latest;
  let doc;
  try {
    doc = await getDocument(source);
  } catch (error) {
    toast("error", error.message);
    return;
  }
  if (request !== latest) return; // another one was opened meanwhile
  if (panel.hidden) cameFrom = document.activeElement;
  if (from) from.style.viewTransitionName = "binder";
  const { parts, body } = build(doc);
  const moved = transition(() => {
    if (from) from.style.viewTransitionName = "";
    panel.hidden = false;
    document.body.classList.add("reading-open");
    const paper = body.closest(".paper");
    paper.style.setProperty("--head", `${paper.firstElementChild.offsetHeight}px`); // long titles take two lines
    find(parts, body, { section, page, marks });
    panel.focus({ preventScroll: true }); // only now: what is hidden can't have the focus
  });
  await moved;
}

export function closeDocument() {
  if (panel.hidden) return;
  latest++;
  transition(() => {
    panel.hidden = true;
    document.body.classList.remove("reading-open");
  });
  globalThis.CSS?.highlights?.delete("proof");
  if (cameFrom?.isConnected) cameFrom.focus({ preventScroll: true });
}

function build(doc) {
  const body = h("div", { class: "pages" });
  const contents = h("ol", {});
  let lastPage = 0;
  const parts = doc.sections.map((s, i) => {
    const level = Math.min(s.depth + 2, 5);
    const node = h("section", { id: `part-${i}` },
      doc.pdf && s.page !== lastPage && h("p", { class: "page" }, `Page ${s.page}`),
      s.name && s.name !== doc.title && h(`h${level}`, {}, s.name),
      h("div", { class: "prose", html: s.html }));
    lastPage = s.page;
    body.append(node);
    if (s.name && s.name !== doc.title && s.depth <= 2) {
      contents.append(h("li", { class: `d${s.depth}` },
        h("button", { type: "button", onclick: () => node.scrollIntoView({ behavior: smooth(), block: "start" }) }, s.name)));
    }
    return { ...s, node };
  });
  panel.className = `reader ${colourOf(doc.source)}`;
  panel.replaceChildren(
    h("div", { class: "cover" }, h("i", { class: "ring" }), h("i", { class: "ring" })),
    h("div", { class: "paper" },
      h("header", {}, h("div", {}, h("h1", {}, doc.title), h("small", {}, doc.source)),
        h("button", { type: "button", class: "close", onclick: closeDocument }, "Close")),
      h("div", { class: `inside${contents.childElementCount > 2 ? "" : " plain"}` },
        contents.childElementCount > 2 && h("nav", { "aria-label": "Contents of the document" }, contents), body)));
  return { parts, body };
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
export function rangesOf(root, marks) {
  const { text, places } = lettersOf(root);
  const ranges = [];
  for (const mark of marks) {
    const wanted = [...mark].filter((c) => !SKIP.test(c)).join("");
    const at = wanted ? text.indexOf(wanted) : -1;
    if (at < 0) continue;
    const range = document.createRange();
    range.setStart(...places[at]);
    const [last, offset] = places[at + wanted.length - 1];
    range.setEnd(last, offset + 1);
    ranges.push(range);
  }
  return ranges;
}

function find(parts, body, { section, page, marks }) {
  const highlights = globalThis.CSS?.highlights;
  highlights?.delete("proof");
  if (section === undefined && page === undefined) {
    body.closest(".paper").scrollTop = 0;
    return;
  }
  const named = parts.filter((p) => p.section === section && (!section || p.section));
  const part = named.find((p) => p.page === page) ?? named[0] ?? parts.find((p) => p.page === page);
  let ranges = part ? rangesOf(part.node, marks) : [];
  if (!ranges.length) ranges = rangesOf(body, marks); // a passage can hold the end of the section before it
  if (ranges.length && highlights) highlights.set("proof", new Highlight(...ranges));
  const paper = body.closest(".paper");
  const target = ranges[0] ?? part?.node;
  if (!target) return;
  const top = target.getBoundingClientRect().top - paper.getBoundingClientRect().top + paper.scrollTop;
  paper.scrollTop = top - (ranges.length ? paper.clientHeight * 0.3 : 90);
}
