// An opened book: the whole document, at the passage that proves an answer. It stands beside the answer where there is room.
// A PDF shows its real pages, or its text: that can be copied, and read by a screen reader.

import { getDocument, getProof, pagePicture } from "./api.js";
import { $, h, smooth, toast, transition } from "./dom.js";
import { paint, take } from "./library.js";

const panel = $("reader");
let cameFrom = null; // gets the focus back when the document is closed
let latest = 0;
let current = null; // {doc, parts, paper, text, leaves} of the open document
let asText = false; // PDFs are shown as text instead of pages
let place = {}; // where the document was opened: {section, page, marks, near}
let proofs = []; // what is marked in it: ranges of the text, or groups of boxes on the pages
let at = 0;

export async function openDocument(source, { section, page, marks = [], near = false, from } = {}) {
  const request = ++latest;
  let doc = current?.doc;
  const same = doc?.source === source && !panel.hidden; // the same document, at another place
  let places;
  try {
    [doc, places] = await Promise.all([same ? doc : getDocument(source), marks.length && source.toLowerCase().endsWith(".pdf") ? getProof(source, page, marks).catch(() => []) : []]);
  } catch (error) {
    toast("error", error.message);
    return;
  }
  if (request !== latest) return; // another one was opened meanwhile
  place = { section, page, marks, near, places };
  if (same) {
    showPlace(smooth());
    return;
  }
  const wasOpen = !panel.hidden;
  const turn = document.activeElement?.closest?.(".turn");
  if (!wasOpen) cameFrom = document.activeElement;
  if (from) from.style.viewTransitionName = "book";
  build(doc);
  await transition(() => {
    if (from) from.style.viewTransitionName = "";
    panel.hidden = false;
    document.body.classList.add("beside");
    take(doc.source);
    current.paper.style.setProperty("--head", `${current.paper.firstElementChild.offsetHeight}px`); // long titles take two lines
    showPlace("auto");
    panel.focus({ preventScroll: true }); // only now: what is hidden can't have the focus
    if (!wasOpen) turn?.scrollIntoView({ block: "start" }); // the answer got narrower, so it moved
  });
}

export function closeDocument() {
  latest++;
  if (panel.hidden) return;
  const turn = cameFrom?.closest?.(".turn");
  let spine = null;
  transition(() => {
    panel.hidden = true;
    current = null;
    document.body.classList.remove("beside");
    spine = take(null);
    if (spine?.checkVisibility()) spine.style.viewTransitionName = "book"; // back to its place on the shelf
    turn?.scrollIntoView({ block: "start" });
    const back = cameFrom?.isConnected ? cameFrom : cameFrom?.matches?.(".spine") && spine?.checkVisibility() ? spine : $("question"); // the shelf can be a new one
    back.focus({ preventScroll: true }); // only now: next to an open document it is hidden
  }).then(() => { if (spine) spine.style.viewTransitionName = ""; });
  globalThis.CSS?.highlights?.delete("proof");
}

function build(doc) {
  const text = h("div", { class: "text" });
  const contents = h("select", { "aria-label": "Go to a section" }, h("option", { value: "", hidden: true }, "Go to a section")); // it says where you are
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
  contents.addEventListener("change", async () => {
    const part = parts[contents.value];
    contents.value = "";
    if (!part) return;
    if (text.hidden) {
      const [heading] = await getProof(doc.source, part.page, [part.name]).catch(() => []);
      if (current?.doc === doc && text.hidden) goTo(heading?.page ?? part.page, heading?.boxes[0][1]);
    } else part.node.scrollIntoView({ behavior: smooth(), block: "start" });
  });
  const next = h("button", { type: "button", class: "outlined", id: "next-proof", hidden: true, onclick: () => { at = (at + 1) % proofs.length; reveal(proofs[at], smooth()); } });
  text.prepend(h("div", { class: "title" }, h("h2", {}, doc.title), h("small", {}, doc.source)));
  const leaves = doc.pages && h("div", { class: "leaves" }, doc.pages.map(([width, height], i) => leaf(doc, i + 1, width / height)));
  const choice = (label, value) => h("button", { type: "button", "data-text": String(value), onclick: () => choose(value) }, label);
  const paper = h("div", { class: "paper" },
    h("header", {}, doc.pages && h("div", { class: "choice", role: "group", "aria-label": "Show the document as" }, choice("Pages", false), choice("Text", true)), contents.childElementCount > 3 && contents, next, h("button", { type: "button", class: "outlined close", onclick: closeDocument }, "Close")),
    leaves, text);
  paint(panel, doc.source).replaceChildren(h("div", { class: "cover", "aria-hidden": "true" }, h("span", { class: doc.title.length > 40 && "long" }, doc.title)), paper);
  current = { doc, parts, paper, text, leaves };
  let looking = 0;
  const look = () => { looking ||= requestAnimationFrame(() => { looking = 0; showWhere(contents); }); };
  paper.addEventListener("scroll", look, { passive: true });
  new ResizeObserver(look).observe(paper);
}

/** The closed list of sections says which page or section is being read. */
function showWhere(contents) {
  if (!current) return;
  const { doc, parts, paper, text, leaves } = current;
  const line = paper.getBoundingClientRect().top + paper.clientHeight * 0.35;
  const above = (node) => node.getBoundingClientRect().top < line;
  const here = text.hidden ? `Page ${Math.max(1, [...leaves.children].findLastIndex(above) + 1)} of ${leaves.childElementCount}`
    : parts.findLast((p) => p.name && p.name !== doc.title && above(p.node))?.name;
  contents.options[0].textContent = here ?? "Go to a section";
}

const inPages = () => Boolean(current.leaves) && !asText;

/** Pages or text, at the page that was being read. */
function choose(value) {
  const { paper, text, leaves, parts } = current;
  if (value === leaves.hidden) return;
  const line = paper.getBoundingClientRect().top + paper.clientHeight / 2;
  const above = (node) => node.getBoundingClientRect().top < line;
  const page = leaves.hidden ? parts.findLast((p) => above(p.node))?.page ?? 1 : [...leaves.children].findLastIndex(above) + 1;
  asText = value;
  showPlace("auto", true);
  if (place.marks.length && page === place.page) return; // the proof is on it, and in view
  if (text.hidden) goTo(page, 0, "auto");
  else parts.find((p) => p.page >= page)?.node.scrollIntoView({ block: "start" });
}

/** A place on a page of the PDF; `share` is how far down it. */
function goTo(page, share = 0, behavior = smooth()) {
  const { paper, leaves } = current;
  const box = leaves.children[page - 1].firstChild.getBoundingClientRect();
  paper.scrollTo({ top: box.top + box.height * share - paper.getBoundingClientRect().top + paper.scrollTop - paper.firstElementChild.offsetHeight - 24, behavior });
}

/** One page as a picture, which is only fetched when it is about to be seen. */
function leaf(doc, number, ratio) {
  const node = h("figure", { class: "leaf" }, h("div", { class: "sheet-of-paper" }), h("figcaption", {}, `Page ${number}`));
  node.firstChild.style.aspectRatio = ratio;
  nearby.observe(node);
  node.draw = () => {
    const width = Math.round(node.firstChild.clientWidth * devicePixelRatio);
    const picture = h("img", { alt: `Page ${number} of ${doc.title}. Its words are under “Text”.`, src: pagePicture(doc.source, number, width, doc.version) });
    picture.addEventListener("error", () => picture.replaceWith(h("p", { class: "small" }, "This page can't be drawn. Its words are under “Text”.")), { once: true });
    node.firstChild.prepend(picture);
  };
  return node;
}
const nearby = new IntersectionObserver((entries) => {
  for (const { isIntersecting, target } of entries) {
    if (!isIntersecting) continue;
    nearby.unobserve(target);
    target.draw();
  }
}, { rootMargin: "100% 0px" });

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

/** Marks the proof and brings it into view. `chosen`: the reader picked pages or text, so that is what they get. */
function showPlace(behavior, chosen = false) {
  const { section, page, marks, near, places } = place;
  const { parts, paper, text, leaves } = current;
  const highlights = globalThis.CSS?.highlights;
  highlights?.delete("proof");
  paper.classList.toggle("near", near); // what is marked comes close to the sentence, but doesn't prove it
  for (const old of paper.querySelectorAll(".marker")) old.remove();
  proofs = [];
  at = 0;
  // A sentence that can't be found on the pages, such as a table's row put together from two of them, is marked in the text
  const pages = inPages() && (chosen || !marks.length || places.length > 0);
  if (leaves) leaves.hidden = !pages;
  text.hidden = pages;
  for (const button of paper.querySelectorAll(".choice button")) button.setAttribute("aria-pressed", String((button.dataset.text === "true") !== pages));
  if (section === undefined && page === undefined) paper.scrollTo({ top: 0, behavior });
  else if (pages) {
    proofs = places.map((found) => {
      const markers = found.boxes.map(([left, top, width, height]) => {
        const marker = h("i", { class: "marker" });
        for (const [side, share] of Object.entries({ left, top, width, height })) marker.style[side] = `${share * 100}%`;
        return marker;
      });
      leaves.children[found.page - 1].firstChild.append(...markers);
      return markers[0];
    });
    const target = proofs[0] ?? leaves.children[page - 1];
    if (target) reveal(target, behavior);
  } else {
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
