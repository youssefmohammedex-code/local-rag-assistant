// Small helpers for building the page.

export const $ = (id) => document.getElementById(id);

/** An element: h("p", {class: "note", onclick: f}, "text", child). Text is never read as HTML; only `html` is, for what the server made safe. */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (name === "html") node.innerHTML = value;
    else if (name === "data") Object.assign(node.dataset, value);
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== undefined && c !== null && c !== false));
  return node;
}

export const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

const calm = matchMedia("(prefers-reduced-motion: reduce)");
export const smooth = () => (calm.matches ? "auto" : "smooth");

/** Change the page with a view transition where the browser has them. `named` elements move from their old place to their new one.
    Resolves when that is over, or with `until: "updateCallbackDone"` as soon as the page has changed. */
export function transition(change, until = "finished") {
  if (!document.startViewTransition || calm.matches || document.hidden) {
    change();
    return Promise.resolve();
  }
  return document.startViewTransition(change)[until].catch(() => {});
}

export function toast(kind, text) {
  const close = h("button", { type: "button", "aria-label": "Close this message", onclick: () => note.remove() }, "×");
  const note = h("div", { class: `toast ${kind}` }, h("p", {}, text), close);
  $("toasts").append(note);
  if (kind === "success") setTimeout(() => note.remove(), 6000);
}
