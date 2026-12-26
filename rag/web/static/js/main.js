// DocChat's page: what is shown, and what happens when something is clicked, typed or dropped.

import * as api from "./api.js";
import { draftView, linkCitations, placeProofs, turnView } from "./answer.js";
import { $, h, smooth, toast, transition } from "./dom.js";
import { bar, nameOf, outOfStep, showLibrary, showStarters, standUp } from "./library.js";
import { closeDocument, openDocument } from "./reader.js";

let state = null; // what the server last said about the library, conversations and models
let conversation = null; // the open conversation's id
let turns = [];
let writing = null; // the answer being written on this page
let adding = []; // names of the documents being read
let visit = 0; // goes up when another conversation is opened, so late results of the one before are dropped

const box = $("question");

// ---------- settings, kept in this browser ----------

const settings = (() => {
  try { return JSON.parse(localStorage.getItem("settings")) ?? {}; } catch { return {}; }
})();
function setSetting(name, value) {
  settings[name] = value;
  try { localStorage.setItem("settings", JSON.stringify(settings)); } catch { /* storage is turned off: kept until the page closes */ }
}
const mode = () => settings.mode ?? state.mode;
const model = () => (state.models.includes(settings.model) ? settings.model : state.model);

function showSettings() {
  for (const radio of document.querySelectorAll("input[name=mode]")) radio.checked = radio.value === mode();
  $("model").replaceChildren(...state.models.map((m) => h("option", { value: m, selected: m === model() }, m)));
  $("top-k").value = settings.top_k ?? state.passages[mode()];
  $("top-k-value").textContent = $("top-k").value;
  $("retrieval").value = settings.retrieval ?? state.retrieval;
  $("rerank").checked = state.rerank && (settings.rerank ?? true);
  $("rerank").disabled = !state.rerank;
  $("theme").value = document.documentElement.dataset.theme ?? "";
}

for (const radio of document.querySelectorAll("input[name=mode]")) {
  radio.addEventListener("change", () => { setSetting("mode", radio.value); setSetting("top_k", null); showSettings(); });
}
$("model").addEventListener("change", (e) => setSetting("model", e.target.value));
$("top-k").addEventListener("input", (e) => {
  $("top-k-value").textContent = e.target.value;
  setSetting("top_k", Number(e.target.value) === state.passages[mode()] ? null : Number(e.target.value));
});
$("retrieval").addEventListener("change", (e) => setSetting("retrieval", e.target.value));
$("rerank").addEventListener("change", (e) => setSetting("rerank", e.target.checked));
$("theme").addEventListener("change", (e) => {
  if (e.target.value) document.documentElement.dataset.theme = e.target.value;
  else delete document.documentElement.dataset.theme;
  try { localStorage.setItem("theme", e.target.value); } catch { /* as above */ }
});
$("rebuild").addEventListener("click", () => { $("settings").hidePopover(); readDocuments([], true); });

// ---------- what is shown ----------

async function refresh() {
  state = await api.getState();
  show();
}

let failed = false; // the last question got no answer, and the page says why

function show() {
  const home = !conversation && !turns.length && !writing && !failed;
  document.body.dataset.view = home ? "home" : "conversation";
  $("home").hidden = !home;
  $("turns").hidden = $("dock").hidden = $("ledge").hidden = home;
  const slot = $(home ? "home-slot" : "dock");
  if ($("composer").parentElement !== slot) { // the same box, on the desk or below the conversation
    const typing = document.activeElement === box;
    slot.append($("composer"));
    if (typing) box.focus({ preventScroll: true });
  }
  showLibrary(state.library, { open: openDocument, waiting: adding });
  $("files").accept = state.supported.join(",");
  const ready = state.library.length > 0;
  const empty = !ready && !adding.length;
  $("first").hidden = !empty;
  $("home-slot").hidden = $("add").hidden = empty;
  $("headline").classList.toggle("sr", !empty); // the question box says it already
  $("headline").textContent = ready || adding.length ? "Ask your documents" : "Put your first document on the shelf";
  $("lead").textContent = ready || adding.length ? "" : "Drop PDFs, Word files, web pages, Markdown or text anywhere on this page, or choose them here. They stay on this computer.";
  $("lead").hidden = !$("lead").textContent;
  showStarters(state.starters, ask);
  $("try").hidden = !$("starters").childElementCount;
  showPast();
  showNotice();
  showSettings();
  box.disabled = !ready;
  box.placeholder = !ready ? "Add a document first" : home ? "What do you want to know?" : "Ask a follow-up";
  const busy = Boolean(writing || state.writing);
  $("send").hidden = busy;
  $("send").disabled = !ready;
  $("stop").hidden = !busy;
}

const MANY = 12; // conversations, from where on they can be searched
const DAY = 86400;
function when(updated) {
  const midnight = new Date().setHours(0, 0, 0, 0) / 1000;
  if (updated >= midnight) return "Today";
  if (updated >= midnight - DAY) return "Yesterday";
  return new Date(updated * 1000).toLocaleDateString("en", { day: "numeric", month: "long", year: updated < midnight - 300 * DAY ? "numeric" : undefined });
}

function linkTo(c, ...inside) {
  return h("a", { href: `/c/${c.id}`, title: [c.title, ...c.books.map(nameOf)].join("\n"), "aria-current": c.id === conversation ? "page" : undefined, onclick: (e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    go(c.id);
  } }, ...inside);
}

function showPast() {
  $("recent").hidden = !state.conversations.length;
  const once = [...new Map(state.conversations.toReversed().map((c) => [c.title, c])).values()].sort((a, b) => b.updated - a.updated);
  $("recent-list").replaceChildren(...once.slice(0, 3).map((c) => h("li", {}, linkTo(c, bar(c.books), h("span", {}, c.title), h("small", {}, when(c.updated))))));
  $("conversations-button").hidden = !state.conversations.length;
  $("find-past-box").hidden = state.conversations.length <= MANY;
  if ($("find-past-box").hidden) $("find-past").value = "";
  const wanted = $("find-past").value.trim().toLowerCase();
  const found = state.conversations.filter((c) => c.title.toLowerCase().includes(wanted));
  $("none-past").hidden = found.length > 0;
  const days = new Map();
  for (const c of found) days.set(when(c.updated), [...(days.get(when(c.updated)) ?? []), c]);
  $("past").replaceChildren(...[...days].map(([day, list]) => h("section", {}, h("h3", {}, day), h("ul", {}, list.map((c) => {
    const remove = h("button", { type: "button", class: "remove", "aria-label": `Delete the conversation “${c.title}”`, onclick: () => {
      if (!remove.classList.contains("sure")) { // the second click deletes
        remove.classList.add("sure");
        remove.textContent = "Really delete?";
        remove.setAttribute("aria-label", `Really delete the conversation “${c.title}”?`);
        remove.addEventListener("blur", () => { remove.classList.remove("sure"); remove.textContent = "Delete"; }, { once: true });
        return;
      }
      forget(c.id);
    } }, "Delete");
    return h("li", {}, linkTo(c, bar(c.books), h("span", {}, c.title)), c.id !== state.writing?.conversation && remove);
  })))));
}

$("find-past").addEventListener("input", showPast);

function showNotice() {
  const text = adding.length || state.indexing ? "" : outOfStep(state);
  $("notice").hidden = !text;
  $("notice").replaceChildren(text, " ", h("button", { type: "button", class: "plain", onclick: () => readDocuments() }, "Update the shelf"));
}

function showTurns() {
  $("turns").replaceChildren(...turns.map((t, i) => turnView(t, {
    open: openDocument, again: i === turns.length - 1 && !writing && (() => ask(t.question, true)),
  })));
  settle();
}

function settle() {
  placeProofs($("turns"), $("ledge").offsetTop - $("dock").offsetHeight - 48);
  showBooks();
}
addEventListener("resize", settle);

/** The books of the answer in view stand up from the ledge. */
function showBooks() {
  const inView = [...$("turns").children].findLast((turn) => turn.querySelector(".question").getBoundingClientRect().top < innerHeight / 2) ?? $("turns").firstElementChild;
  standUp(inView?.books ?? []);
}
let looking = 0;
addEventListener("scroll", () => { looking ||= requestAnimationFrame(() => { looking = 0; showBooks(); }); }, { passive: true });
document.fonts.addEventListener("loadingdone", settle);
let across = 0;
new ResizeObserver(([{ contentRect: { width } }]) => { // a document was opened or closed next to the answers
  if (width !== across) requestAnimationFrame(settle);
  across = width;
}).observe($("turns"));
$("turns").addEventListener("toggle", settle, true); // unfolding something changes the height

// ---------- conversations ----------

async function go(id, { push = true } = {}) {
  const mine = ++visit;
  let loaded = [];
  if (id) {
    try {
      ({ turns: loaded } = await api.getConversation(id));
    } catch (error) {
      toast("error", error.message);
      return;
    }
    if (mine !== visit) return;
  }
  const elsewhere = !loaded.length && state.writing?.conversation !== id;
  closeDocument();
  for (const open of document.querySelectorAll(":popover-open")) open.hidePopover();
  writing?.view.end();
  writing = null; // the server keeps writing and saves the answer
  failed = false;
  conversation = elsewhere ? null : id;
  turns = loaded;
  if (push) history.pushState({}, "", conversation ? `/c/${conversation}` : "/");
  document.title = turns.length ? `${turns[0].question} – DocChat` : "DocChat";
  await transition(() => { show(); showTurns(); scrollTo(0, 0); });
  try { await refresh(); } catch { /* the page already shows what it had */ }
  if (state.writing) wait(mine);
  if (!conversation && matchMedia("(hover: hover)").matches) box.focus();
}

/** An answer is being written that this page doesn't follow, after a reload for example: look again until it is there. */
async function wait(mine) {
  const { conversation: id, question } = state.writing;
  let view = null;
  if (id === conversation) {
    view = draftView(question, { open: openDocument });
    $("turns").append(view.node);
  }
  while (mine === visit && state.writing) {
    await new Promise((resolve) => { setTimeout(resolve, 1500); });
    if (mine !== visit || writing) break;
    try { await refresh(); } catch { break; }
  }
  view?.end();
  if (mine === visit && view && !writing) go(id, { push: false });
}

async function forget(id) {
  try {
    await api.deleteConversation(id);
    if (id === conversation) await go(null);
    else await refresh();
  } catch (error) {
    toast("error", error.message);
  }
}

// ---------- asking ----------

/** How long answers take on this computer: the middle one of the last times, once there are three. */
function usualTime() {
  const times = [...(settings.times ?? [])].sort((a, b) => a - b);
  return times.length > 2 ? times[times.length >> 1] : 0;
}

async function ask(question, fresh = false) {
  question = question.trim();
  if (!question || writing || state.writing || !state.library.length) return;
  const mine = visit;
  const asked = performance.now();
  const view = draftView(question, { open: openDocument, usual: usualTime() });
  if (fresh) turns = turns.slice(0, -1);
  writing = { view, question, stopping: new AbortController() };
  failed = false;
  const { signal } = writing.stopping;
  box.value = "";
  fit();
  const turnTo = () => {
    show();
    showTurns();
    $("turns").append(view.node);
    if (turns.length) view.node.scrollIntoView({ block: "start", behavior: smooth() });
    else scrollTo(0, 0);
  };
  if (document.body.dataset.view === "home") await transition(turnTo, "updateCallbackDone"); // the shelf sinks to the edge of the window
  else turnTo();

  let finished = null;
  let failure = "";
  try {
    const request = { conversation, question, fresh, mode: mode(), model: model(), top_k: settings.top_k ?? null,
      retrieval: settings.retrieval ?? state.retrieval, rerank: $("rerank").checked };
    for await (const message of api.ask(request, signal)) {
      if (mine !== visit) return; // the reader went elsewhere; the server finishes the answer
      if (message.kind === "started") {
        if (!conversation) {
          conversation = message.conversation;
          history.pushState({}, "", `/c/${conversation}`);
        }
      } else if (message.kind === "done") finished = message.turn;
      else if (message.kind === "error") failure = message.text;
      else {
        view.receive(message);
        if (message.kind === "reading") showBooks();
      }
    }
  } catch (error) {
    if (!signal.aborted) failure = error.message;
  }
  if (mine !== visit) return;
  view.end();
  writing = null;
  if (finished) {
    turns.push(finished);
    if (!finished.saved) setSetting("times", [...(settings.times ?? []), Math.round((performance.now() - asked) / 1000)].slice(-9));
    document.title = `${turns[0].question} – DocChat`;
    const at = scrollY;
    const saved = performance.now() - asked < 1500; // so quick that the page is still on its way to the question
    showTurns();
    if (saved && turns.length > 1) $("turns").lastElementChild.scrollIntoView({ block: "start", behavior: smooth() });
    else scrollTo(0, at);
    try { await refresh(); } catch { show(); }
  } else if (failure) {
    failed = true;
    view.fail(failure, () => {
      if (state.writing) return toast("warning", "Another answer is still being written. Ask again in a moment.");
      view.node.remove();
      return ask(question, fresh);
    });
    try { await refresh(); } catch { show(); }
    if (state.writing) wait(mine); // another tab's answer
  } else { // stopped: the question goes back to where it was typed
    if (!box.value) box.value = question;
    fit();
    const id = turns.length || fresh ? conversation : null;
    await go(id, { push: id !== conversation });
    box.focus();
  }
}

function fit() {
  if (!CSS.supports("field-sizing", "content")) {
    box.style.height = "auto";
    box.style.height = `${box.scrollHeight}px`;
  }
  $("composer").classList.toggle("long", box.value.length > 70); // a long question in smaller type
}
box.addEventListener("input", fit);
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!box.value.trim() || matchMedia("(hover: hover)").matches) box.focus();
  else box.blur(); // puts the keyboard of a phone away, so the answer can be seen
  ask(box.value);
});
$("stop").addEventListener("click", async () => {
  $("stop").disabled = true;
  try {
    await api.stop();
    writing?.stopping.abort(); // the model only notices with its next word: don't wait for it
  } catch (error) {
    toast("error", error.message);
  }
  $("stop").disabled = false;
});

// ---------- adding documents ----------

const pickFiles = () => $("files").click();

async function readDocuments(files = [], full = false) {
  if (adding.length || state.indexing) {
    toast("warning", "Your documents are already being read. Try again in a moment.");
    return;
  }
  const readable = [];
  for (const file of files) {
    const known = state.supported.some((suffix) => file.name.toLowerCase().endsWith(suffix));
    if (known) readable.push(file);
    else toast("warning", `DocChat can't read ${file.name}. It reads ${state.supported.join(", ")}.`);
  }
  if (files.length && !readable.length) return;
  adding = readable.length ? readable.map((f) => f.name.replace(/\.[^.]+$/, "")) : ["Reading"];
  show();
  try {
    let saved = files.length ? 0 : 1;
    for (const file of readable) {
      try {
        const { replaced } = await api.upload(file);
        if (replaced) toast("success", `${file.name} was on the shelf already and is replaced by the new version.`);
        saved++;
      } catch (error) {
        toast("error", error.message);
      }
    }
    if (saved) for (const { kind, text } of (await api.updateIndex(full)).messages) toast(kind, text);
  } catch (error) {
    toast("error", error.message);
  }
  adding = [];
  try { await refresh(); } catch { show(); }
}

$("files").addEventListener("change", () => {
  const files = [...$("files").files];
  $("files").value = ""; // so the same file can be picked again
  if (files.length) readDocuments(files);
});

let inside = 0; // dragenter and dragleave also fire for every element on the way
const hasFiles = (e) => e.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (e) => { if (hasFiles(e)) { inside++; $("drop").hidden = false; } });
addEventListener("dragleave", (e) => { if (hasFiles(e) && --inside <= 0) { inside = 0; $("drop").hidden = true; } });
addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  inside = 0;
  $("drop").hidden = true;
  const files = [...e.dataTransfer.files];
  if (files.length) readDocuments(files);
});

// ---------- the rest of the page ----------

for (const link of document.querySelectorAll("[data-home]")) link.addEventListener("click", (e) => { e.preventDefault(); go(null); });
for (const button of document.querySelectorAll("[data-add]")) button.addEventListener("click", () => { $("documents-panel").hidePopover(); pickFiles(); });
addEventListener("popstate", () => go(location.pathname.match(/^\/c\/([0-9a-f]{32})$/)?.[1] ?? null, { push: false }));
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !document.querySelector(":popover-open") && !e.target.closest("select, input[type=search]")) closeDocument();
  else if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.target.closest("input, textarea, select")) {
    e.preventDefault();
    box.focus();
  }
});
linkCitations($("turns"));

try {
  await refresh();
  const id = location.pathname.match(/^\/c\/([0-9a-f]{32})$/)?.[1];
  if (id) await go(id, { push: false });
  else if (state.writing) wait(visit);
} catch (error) {
  $("headline").textContent = "DocChat can't open your library";
  $("lead").textContent = error.message;
}
document.body.classList.add("ready");
