// The library: every document is a binder with a colour of its own, on the shelf and wherever else it turns up.

import { $, h, plural } from "./dom.js";

const COLOURS = 6; // .c0 to .c5 in app.css
let colours = new Map();
let settled = false; // the binders slide onto the shelf once, when the page opens

export const colourOf = (source) => `c${colours.get(source) ?? 4}`; // 4: grey, for a document that has left the library

export function showLibrary(library, { open, add, waiting = [] }) {
  colours = new Map(library.map((d, i) => [d.source, i % COLOURS]));

  $("documents").replaceChildren(...library.map((d) => h("li", {},
    h("button", { type: "button", title: d.source, onclick: () => open(d.source) }, h("i", { class: `tick ${colourOf(d.source)}` }), h("span", {}, d.name)))));

  const binders = library.map((d, i) => {
    const spine = h("button", {
      type: "button", class: `spine ${colourOf(d.source)}`, title: `Open ${d.source}`, "data-source": d.source, onclick: () => open(d.source, { from: spine }),
    }, h("span", { class: "label" }, h("span", {}, d.name)), h("i", { class: "ring" }));
    // Thicker for longer documents. Heights differ a little, always the same for the same name.
    spine.style.setProperty("--w", `${Math.min(96, 52 + Math.round(Math.sqrt(d.passages) * 3.2))}px`);
    spine.style.setProperty("--h", `${232 + ([...d.name].reduce((sum, c) => sum + c.codePointAt(0), 0) % 5) * 9}px`);
    spine.style.setProperty("--i", Math.min(i, 24));
    return h("div", { role: "listitem" }, spine);
  });
  const coming = waiting.map((name) => h("div", { role: "listitem" }, h("div", { class: "spine coming" }, h("span", { class: "label" }, h("span", {}, name)))));
  const empty = library.length || waiting.length ? [] : [1, 2, 3].map(() => h("div", { class: "spine gap", "aria-hidden": "true" }));
  const plus = h("div", { role: "listitem" }, h("button", { type: "button", class: "spine plus", onclick: add }, h("span", {}, "Add documents")));

  const shelf = $("shelf");
  shelf.classList.toggle("settle", !settled && library.length > 0);
  settled ||= library.length > 0;
  shelf.replaceChildren(...binders, ...coming, ...empty, plus);
}

/** What is out of step between the library and the folder on disk, in one sentence. */
export function outOfStep({ pending, missing }) {
  const parts = [];
  if (pending) parts.push(`${plural(pending, "new file")} in your folder can't be searched yet`);
  if (missing) parts.push(`${plural(missing, "document")} on the shelf ${missing === 1 ? "is" : "are"} no longer in your folder`);
  return parts.length ? `${parts.join(", and ")}.` : "";
}
