// The library: every document is a binder with a colour of its own, on the shelf and wherever else it turns up.

import { $, h, plural } from "./dom.js";

const COLOURS = 6; // .c0 to .c5 in app.css
const MANY = 18; // from here on they can be searched by name
let colours = new Map();
let settled = false; // the binders slide onto the shelf once, when the page opens

export const colourOf = (source) => `c${colours.get(source) ?? 4}`; // 4: grey, for a document that has left the library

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

/** Lower shelves with smaller binders when they don't fit on one: the question box below has to stay in sight. */
function arrange() {
  const shelf = $("shelf");
  const room = shelf.clientWidth - 2 * parseFloat(getComputedStyle(shelf).paddingLeft);
  if (room <= 0) return;
  shelf.classList.remove("many");
  const taken = [...shelf.children].filter((item) => !item.hidden && !item.matches(".gap")).reduce((sum, item) => sum + item.offsetWidth, 0);
  const slides = getComputedStyle(shelf).flexWrap === "nowrap"; // on a phone a few binders slide sideways instead
  shelf.classList.toggle("many", shelf.children.length > MANY || (taken > room && !slides));
  fitLabels();
}

/** Shortens the names that don't fit on their label. The whole name is in the tooltip and in what screen readers say. */
function fitLabels() {
  let labels = [...$("shelf").querySelectorAll("[data-name]:not([hidden]) .label > span")];
  if (!labels[0]?.clientWidth) return; // not laid out yet
  for (const label of labels) label.textContent = label.closest("[data-name]").dataset.name;
  for (const most of [60, 44, 34, 26, 20, 14]) { // all are measured before any is changed, so the page is laid out once per round
    labels = labels.filter((label) => label.scrollWidth > label.parentElement.clientWidth || label.scrollHeight > label.clientHeight + 1);
    for (const label of labels) label.textContent = short(label.closest("[data-name]").dataset.name, most);
  }
}

/** A binder lying on its side, so its title can be read. */
export function lying(source, title, note, open) {
  const label = h("span", { class: "label" }, h("b", {}, title), note && h("small", {}, note));
  return open ? h("button", { type: "button", class: `lying ${colourOf(source)}`, onclick: open }, label) : h("div", { class: `lying ${colourOf(source)}` }, label);
}

function binder(d, i, kinds, open) {
  const spine = h("button", { type: "button", class: `spine ${colourOf(d.source)}`, title: d.name, "aria-label": `Open ${d.name}`, onclick: () => open(d.source, { from: spine }) },
    h("span", { class: "label" }, h("span", {}, d.name), kinds && h("small", {}, d.kind)), h("i", { class: "ring" }));
  // Thicker for longer documents. Heights differ a little, always the same for the same name.
  spine.style.setProperty("--w", Math.min(1.5, 1 + Math.sqrt(d.passages) * 0.045));
  spine.style.setProperty("--lower", [...d.name].reduce((sum, c) => sum + c.codePointAt(0), 0) % 5);
  spine.style.setProperty("--i", Math.min(i, 24));
  return h("li", { "data-name": d.name }, spine);
}

export function showLibrary(library, { open, waiting = [] }) {
  colours = new Map(library.map((d, i) => [d.source, i % COLOURS]));
  const many = library.length > MANY;
  const kinds = new Set(library.map((d) => d.kind)).size > 1; // when all are the same kind, it needn't be said
  $("documents").replaceChildren(...library.map((d) => h("li", {}, lying(d.source, d.name, kinds && d.kind, () => { $("documents-panel").hidePopover(); open(d.source); }))));
  $("count").textContent = library.length ? plural(library.length, "document") : "";
  $("find-box").hidden = !many;
  if (!many) $("find").value = "";

  const shelf = $("shelf");
  const coming = waiting.map((name) => h("li", {}, h("div", { class: "spine coming" }, h("span", { class: "label" }, h("span", {}, short(name, 48))))));
  const empty = !library.length && !waiting.length
    && h("li", { class: "gap", "aria-hidden": "true" }, Array.from({ length: 7 }, () => h("i")));
  const at = shelf.scrollTop;
  shelf.classList.toggle("settle", !settled && library.length > 0);
  settled ||= library.length > 0;
  shelf.replaceChildren(...coming, ...library.map((d, i) => binder(d, i, kinds, open)), ...(empty ? [empty] : []));
  shelf.scrollTop = at;
  filterShelf();
}

/** Leaves only the binders whose name holds what was typed. */
export function filterShelf() {
  const wanted = $("find").value.trim().toLowerCase();
  let shown = 0;
  for (const item of $("shelf").querySelectorAll("li[data-name]")) {
    item.hidden = !item.dataset.name.toLowerCase().includes(wanted);
    shown += !item.hidden;
  }
  if (wanted) $("count").textContent = shown ? `${plural(shown, "document")} found` : "No document with that name";
  arrange();
}

let width = 0;
new ResizeObserver(([{ contentRect }]) => { // also when the stylesheet arrives after the page
  if (contentRect.width !== width) requestAnimationFrame(arrange);
  width = contentRect.width;
}).observe($("shelf"));
document.fonts.addEventListener("loadingdone", arrange);

/** What is out of step between the library and the folder on disk, in one sentence. */
export function outOfStep({ pending, missing }) {
  const parts = [];
  if (pending) parts.push(`${plural(pending, "new file")} in your folder can't be searched yet`);
  if (missing) parts.push(`${plural(missing, "document")} on the shelf ${missing === 1 ? "is" : "are"} no longer in your folder`);
  return parts.length ? `${parts.join(", and ")}.` : "";
}
