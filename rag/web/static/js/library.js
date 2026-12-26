// The library: every document is a book with a colour of its own, on the shelf and wherever else it turns up.

import { $, h, plural } from "./dom.js";

const SPECTRUM = ["#43307f", "#26479c", "#1c75ae", "#12806f", "#3f8a3c", "#94ab2b", "#e3ab22", "#ea8326", "#c93d22", "#ad2146", "#742352"];
const GONE = [91, 97, 102]; // for a document that has left the library
const NARROWEST = 27; // pixels of a spine whose title can still be read
const MANY = 18; // from here on they can be searched by name
let colours = new Map();
let spines = []; // {name, source, node} of every document, in the order of the shelf
let coming = [];
let taken = null; // the document that is open, whose book has left the shelf
let up = new Set(); // the documents whose books stand up from the ledge
let settled = false; // the books slide onto the shelf once, when the page opens

// ---------- colours ----------

const channels = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** The colour at `t` (0 to 1) of the spectrum. */
function colourAt(t) {
  const place = t * (SPECTRUM.length - 1);
  const i = Math.min(Math.floor(place), SPECTRUM.length - 2);
  const [a, b] = [channels(SPECTRUM[i]), channels(SPECTRUM[i + 1])];
  return a.map((v, k) => Math.round(v + (b[k] - v) * (place - i)));
}

const light = (rgb) => rgb.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
  .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);

/** Gives `node` the colour of a document (--b), and black or white for text on it (--on), whichever is easier to read. */
export function paint(node, source) {
  const rgb = colours.get(source) ?? GONE;
  node.style.setProperty("--b", `rgb(${rgb.join(" ")})`);
  node.style.setProperty("--on", light(rgb) > 0.179 ? "#000" : "#fff");
  return node;
}

/** The books behind a conversation as a small bar in their colours; empty when nothing was proven. */
export const bar = (sources) => h("i", { class: "books", "aria-hidden": "true" }, sources.slice(0, 5).map((source) => paint(h("i"), source)));
export const nameOf = (source) => spines.find((s) => s.source === source)?.name ?? source;

// ---------- the shelf ----------

/** A long name without its middle: names often differ only at the end, by a year or a version. */
function short(name, most) {
  const words = name.split(" ");
  let kept = words.length;
  let text = name;
  while (text.length > most && kept > 2) { // the last words are kept as long as the first ones
    kept--;
    text = `${words.slice(0, Math.ceil(kept / 2)).join(" ")} … ${words.slice(words.length - Math.floor(kept / 2)).join(" ")}`;
  }
  return text.length <= most ? text : `${name.slice(0, most - 6).trimEnd()}…${name.slice(-5).trimStart()}`;
}

const tooLong = (label) => label.scrollWidth > label.parentElement.clientWidth - 6 || label.scrollHeight > label.clientHeight + 1;

/** Puts the books in as many rows as they need, with the titles in the largest size that suits nearly all of them. */
function arrange() {
  const shelf = $("shelf");
  if (!shelf.clientWidth) return; // not laid out yet
  const wanted = $("find").value.trim().toLowerCase();
  const shown = spines.filter((s) => `${s.name}\n${s.source}`.toLowerCase().includes(wanted));
  const nodes = [...coming, ...shown.map((s) => s.node)];
  if (!nodes.length && !spines.length) nodes.push(...Array.from({ length: 13 }, () => h("li", { class: "nothing" })));
  const rows = Math.max(1, Math.ceil(nodes.length / Math.max(1, Math.floor(shelf.clientWidth / NARROWEST))));
  const each = Math.ceil(nodes.length / rows);
  const focused = document.activeElement;
  shelf.replaceChildren(...Array.from({ length: rows }, (_, r) => h("ul", { class: "row", "aria-hidden": spines.length || coming.length ? undefined : "true" }, nodes.slice(r * each, (r + 1) * each))));
  if (shelf.contains(focused)) focused.focus({ preventScroll: true });
  if (wanted) $("count").textContent = shown.length ? `${plural(shown.length, "document")} found` : "No document with that name";
  else $("count").textContent = spines.length ? plural(spines.length, "document") : "";

  let labels = [...shelf.querySelectorAll(".name")];
  for (const label of labels) label.textContent = label.dataset.name;
  const sizes = [40, 36, 32, 29, 26, 23, 21, 19, 17, 15, 13.5];
  const suits = (size, lines) => {
    shelf.style.setProperty("--size", `${size}px`);
    return labels.filter((label) => tooLong(label) || label.clientWidth > size * 1.2 * lines).length <= labels.length * 0.1;
  };
  if (!sizes.filter((size) => size >= 19).some((size) => suits(size, 1))) sizes.some((size) => suits(size, 3)); // one line each, unless that gets small
  for (const most of [60, 44, 34, 26, 20, 14]) { // all are measured before any is changed, so the page is laid out once per round
    labels = labels.filter(tooLong);
    for (const label of labels) label.textContent = short(label.dataset.name, most);
  }
}
$("find").addEventListener("input", arrange);
let measured = "";
new ResizeObserver(([{ contentRect: { width, height } }]) => { // also when the stylesheet arrives after the page
  const now = `${Math.round(width)} ${Math.round(height)}`;
  if (now !== measured) requestAnimationFrame(arrange);
  measured = now;
}).observe($("shelf"));
document.fonts.addEventListener("loadingdone", arrange);

function book(d, i, kind, open) {
  const spine = h("button", { type: "button", class: "spine", title: d.name, "aria-label": `Open ${d.name}`, onclick: () => open(d.source, { from: spine }) },
    h("span", { class: "name", "data-name": d.name }, d.name), kind && h("small", {}, kind));
  const node = paint(h("li", {}, spine), d.source);
  // Thicker for longer documents. Heights differ a little, always the same for the same name.
  node.style.setProperty("--w", Math.min(1.7, 0.85 + Math.sqrt(d.passages) * 0.07));
  node.style.setProperty("--lower", [...d.name].reduce((sum, c) => (sum * 31 + c.codePointAt(0)) % 997, 7) % 6);
  node.style.setProperty("--i", Math.min(i, 40));
  return { name: d.name, source: d.source, node };
}

/** Beside a conversation the shelf has sunk to the edge of the window, and the books that prove an answer stand up.
    A shortcut for the mouse only: "Documents" in the bar leads to the same books. */
function showLedge(open) {
  $("ledge").replaceChildren(...spines.map(({ name, source, node }) => {
    const top = paint(h("li", { title: name, onclick: () => (top.offsetWidth < 24 ? $("documents-panel").showPopover() : open(source)) }, h("i")), source);
    for (const size of ["--w", "--lower"]) top.style.setProperty(size, node.style.getPropertyValue(size));
    return top;
  }));
  standUp(up);
}

/** Lets the books of these documents stand up from the ledge. */
export function standUp(sources) {
  up = new Set(sources);
  [...$("ledge").children].forEach((top, i) => top.classList.toggle("up", up.has(spines[i].source)));
}

/** A book lying on its side: its title can be read without tilting your head. */
export function lying(source, title, note, open) {
  const inside = [h("b", {}, title), note && h("small", {}, note)];
  return paint(open ? h("button", { type: "button", class: "lying", onclick: open }, inside) : h("div", { class: "lying" }, inside), source);
}

/** Takes the book of the opened document off the shelf, or with null puts it back. Returns the spine. */
export function take(source) {
  const spine = (name) => spines.find((s) => s.source === name)?.node;
  const back = spine(taken);
  back?.classList.remove("taken");
  taken = source;
  spine(source)?.classList.add("taken");
  arrange(); // the shelf has another width now
  return (back ?? spine(source))?.firstElementChild;
}

export function showLibrary(library, { open, waiting = [] }) {
  colours = new Map(library.map((d, i) => [d.source, colourAt((i + 0.5) / library.length)]));
  const kinds = library.map((d) => d.kind);
  const usual = kinds.find((kind) => kinds.filter((k) => k === kind).length > kinds.length / 2); // only what differs from most is worth saying
  const kindOf = (d) => d.kind !== usual && d.kind;
  $("documents").replaceChildren(...library.map((d) => h("li", {}, lying(d.source, d.name, kindOf(d), () => { $("documents-panel").hidePopover(); open(d.source); }))));
  $("find-box").hidden = library.length <= MANY;
  if ($("find-box").hidden) $("find").value = "";
  spines = library.map((d, i) => book(d, i, kindOf(d), open));
  spines.find((s) => s.source === taken)?.node.classList.add("taken");
  coming = waiting.map((name) => h("li", { class: "coming" }, h("div", { class: "spine" }, h("span", { class: "name", "data-name": name }, name))));
  $("shelf").classList.toggle("settle", !settled && library.length > 0);
  settled ||= library.length > 0;
  arrange();
  showLedge(open);
}

/** Example questions, each with the colour of its book, which steps forward while you point at the question. */
export function showStarters(starters, ask) {
  $("starters").replaceChildren(...starters.map(({ question, topic, title, source }) => {
    const button = h("button", { type: "button", title: question, onclick: () => ask(question) }, h("span", {}, topic), " ", h("small", {}, title));
    const lift = (on) => spines.find((s) => s.source === source)?.node.classList.toggle("lifted", on);
    for (const [type, on] of [["mouseenter", true], ["mouseleave", false], ["focus", true], ["blur", false]]) button.addEventListener(type, () => lift(on));
    return paint(h("li", {}, button), source);
  }));
}

/** What is out of step between the library and the folder on disk, in one sentence. */
export function outOfStep({ pending, missing }) {
  const parts = [];
  if (pending) parts.push(`${plural(pending, "new file")} in your folder can't be searched yet`);
  if (missing) parts.push(`${plural(missing, "document")} on the shelf ${missing === 1 ? "is" : "are"} no longer in your folder`);
  return parts.length ? `${parts.join(", and ")}.` : "";
}
