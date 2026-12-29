// Small DOM helpers. Text always goes in as text nodes, never as HTML.
import { audioUrl } from "./api.js";

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  append(el, children);
  return el;
}

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

const PATHS = {
  mark: '<path d="M4 12h1M8 8v8M12 4v16M16 7v10M20 11v2"/>',
  back: '<path d="M19 12H5M11 18l-6-6 6-6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z"/>',
  play: '<path d="M8 5v14l11-7z" fill="currentColor" stroke="none"/>',
  pause: '<path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor" stroke="none"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  download: '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
  warn: '<path d="M12 4 2.5 20h19z"/><path d="M12 10v4M12 17h.01"/>',
  mic: '<path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z"/><path d="M19 11a7 7 0 0 1-14 0M12 18v3"/>',
  history: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 3"/>',
  screen: '<rect x="3" y="5" width="18" height="13" rx="2"/><path d="M9 21h6"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
  prev: '<path d="m15 6-6 6 6 6"/>',
  next: '<path d="m9 6 6 6-6 6"/>',
  list: '<path d="M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01"/>',
  calendar: '<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M4 10h16M9 3v4M15 3v4"/>',
  music: '<path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>',
  person: '<circle cx="12" cy="8" r="4"/><path d="M4 20a8 8 0 0 1 16 0"/>',
  walk: '<circle cx="12" cy="5" r="2"/><path d="M10 22l1-7-2-3 3-4 3 4-2 3 1 7"/>',
  turn: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
  upload: '<path d="M12 20V9M7 14l5-5 5 5M5 4h14"/>',
  tune: '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
  cut: '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M20 4 8.12 15.88M14.47 14.48 20 20M8.12 8.12 12 12"/>',
  github: '<path fill="currentColor" stroke="none" d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.8 1.19 1.83 1.19 3.09 0 4.42-2.7 5.4-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5z"/>',
  coffee: '<path d="M10 2v2M14 2v2M6 2v2M16 8a1 1 0 0 1 1 1v8a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4V9a1 1 0 0 1 1-1h14a4 4 0 1 1 0 8h-1"/>',
  eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  face: '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M8 14s1.5 2 4 2 4-2 4-2M9 9h.01M15 9h.01"/>',
  backup: '<rect x="3" y="4" width="18" height="5" rx="1"/><path d="M5 9v11h14V9M10 13h4"/>',
  fleet: '<circle cx="12" cy="12" r="3"/><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="19" cy="18" r="2"/><path d="m9.7 10.1-3.1-2.6M14.3 10.1l3.1-2.6M9.7 13.9l-3.1 2.6M14.3 13.9l3.1 2.6"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  people: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
  more: '<circle cx="12" cy="5" r="1.6" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.6" fill="currentColor" stroke="none"/><circle cx="12" cy="19" r="1.6" fill="currentColor" stroke="none"/>',
  moon: '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  speaker: '<rect x="6" y="3" width="12" height="18" rx="3"/><circle cx="12" cy="14" r="3"/><path d="M12 7h.01"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2-2.4 3.6M12 16.8h.01"/>',
  close: '<path d="M6 6l12 12M18 6 6 18"/>',
  open: '<path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
  star: '<path d="m12 4 2.4 5 5.6.7-4.1 3.8 1.1 5.5-5-2.8-5 2.8 1.1-5.5L4 9.7l5.6-.7z"/>',
};

export function icon(name, size = 22) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("width", size);
  s.setAttribute("height", size);
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("fill", "none");
  s.setAttribute("stroke", "currentColor");
  s.setAttribute("stroke-width", "1.8");
  s.setAttribute("stroke-linecap", "round");
  s.setAttribute("stroke-linejoin", "round");
  s.setAttribute("aria-hidden", "true");
  s.innerHTML = PATHS[name] || "";
  return s;
}

// Each person's Home Assistant picture, fetched once per page load.
const pictures = new Map();

/** The picture's address names the linked Home Assistant person too, so a new
 * link never shows the picture the browser kept for the old one. */
function picture(person) {
  const entity = person.things?.person || "";
  const key = `${person.id}:${entity}`;
  if (!pictures.has(key)) {
    pictures.set(key, audioUrl(`api/people/${encodeURIComponent(person.id)}/picture?entity=${encodeURIComponent(entity)}`)
      .catch(() => null));
  }
  return pictures.get(key);
}

function showPicture(el, person) {
  if (!person.picture || !person.id) return;
  picture(person).then((url) => {
    if (!url) return;
    el.classList.add("pic");
    el.replaceChildren(h("img", { src: url, alt: "" }));
  });
}

/** A person's circle: their Home Assistant picture in a rim of their color, or their initial. */
export function disc(person, cls = "") {
  if (!person || !person.name) return h("span", { class: `disc unk ${cls}` }, "?");
  const el = h("span", { class: `disc ${cls}`, "data-person": person.id || null, style: { background: person.color || "var(--fill)" } },
    person.name.slice(0, 1).toUpperCase());
  showPicture(el, person);
  return el;
}

export function chip(text, kind = "", extra = null) {
  return h("span", { class: `chip ${kind}` }, extra, text);
}

/** Run a control's change and put the control back if it wasn't saved. */
async function tried(run, undo) {
  try {
    if ((await run()) === false) undo();
  } catch (err) {
    undo();
    toast(err.message);
  }
}

/** ``onChange`` returns false, or fails, when the change wasn't saved. */
export function toggle(on, label, onChange, { disabled = false } = {}) {
  const b = h("button", { class: "sw", type: "button", role: "switch", "aria-checked": String(!!on), "aria-label": label, disabled }, h("span"));
  const set = (v) => b.setAttribute("aria-checked", String(v));
  b.addEventListener("click", () => {
    const next = b.getAttribute("aria-checked") !== "true";
    set(next);
    tried(() => onChange(next), () => set(!next));
  });
  return b;
}

/** One choice out of a few, side by side. ``options``: [key, label] pairs, ``offered``: the keys that can be picked. */
export function seg(label, options, current, onPick, offered = null) {
  let now = current;
  const buttons = options.map(([key, text]) => h("button", { type: "button", disabled: offered && !offered.includes(key),
    onclick: () => {
      if (key === now) return;
      const was = now;
      now = key;
      draw();
      tried(() => onPick(key, text), () => { now = was; draw(); });
    } }, text));
  const draw = () => buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(options[i][0] === now)));
  draw();
  return h("div", { class: "seg", role: "group", "aria-label": label }, buttons);
}

/** A slider with its number, which can be typed too. ``ends``: what each end means. */
export function range(label, value, { min, max, step, ends }, onSave) {
  let saved = value;
  const slide = h("input", { type: "range", min, max, step, value: String(value), "aria-label": label });
  const num = h("input", { class: "fld num", inputmode: "decimal", value: String(value), "aria-label": `${label}, number` });
  const show = (v) => { slide.value = String(v); num.value = String(v); };
  const save = (v) => {
    if (!Number.isFinite(v)) { show(saved); return; }
    if (v === saved) { show(saved); return; }
    const was = saved;
    saved = v;
    show(v);
    tried(() => onSave(v), () => { saved = was; show(was); });
  };
  slide.addEventListener("input", () => { num.value = slide.value; });
  slide.addEventListener("change", () => save(Number(slide.value)));
  num.addEventListener("change", () => save(num.value.trim() ? Number(num.value.replace(",", ".")) : NaN));
  return h("div", { class: "rng" }, h("div", { class: "rngl" }, slide, num),
    h("div", { class: "rnge", "aria-hidden": "true" }, h("span", {}, ends[0]), h("span", {}, ends[1])));
}

// ── What opens over the page ────────────────────────────────────────────

let layer = null;
let layers = 0;
const NARROW = "(max-width: 860px)";

/** Close the explanation or menu that is open, if any. */
export function closeLayer(refocus = false) {
  if (!layer) return;
  const { anchor, panel, off } = layer;
  layer = null;
  off.abort();
  panel.remove();
  anchor.setAttribute("aria-expanded", "false");
  if (refocus) anchor.focus();
}

function openLayer(anchor, panel, { sheet = false, right = false } = {}) {
  closeLayer();
  const off = new AbortController();
  layer = { anchor, panel, off };
  anchor.setAttribute("aria-expanded", "true");
  document.body.append(panel);
  // On a phone an explanation is a sheet at the bottom, placed by the stylesheet.
  if (!sheet || !matchMedia(NARROW).matches) {
    const a = anchor.getBoundingClientRect();
    const w = panel.offsetWidth, ht = panel.offsetHeight;
    const wide = document.documentElement.clientWidth;
    const x = Math.max(12, Math.min(right ? a.right - w : a.left - 16, wide - w - 12));
    const below = a.bottom + 6 + ht <= window.innerHeight || a.top - 6 - ht < 0;
    panel.style.left = `${x + window.scrollX}px`;
    panel.style.top = `${(below ? a.bottom + 6 : a.top - 6 - ht) + window.scrollY}px`;
  }
  const on = { signal: off.signal };
  document.addEventListener("pointerdown", (e) => {
    if (!panel.contains(e.target) && !anchor.contains(e.target)) closeLayer();
  }, { ...on, capture: true });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); closeLayer(true); } }, on);
  window.addEventListener("resize", () => closeLayer(), on);
  window.addEventListener("hashchange", () => closeLayer(), on);
}

/** The "?" next to a title: the whole explanation, a paragraph per entry of ``text``. */
export function tip(about, text) {
  const id = `tip-${++layers}`;
  const b = h("button", { class: "help", type: "button", "aria-label": `About ${about}`, "aria-expanded": "false", "aria-controls": id }, icon("help", 18));
  b.addEventListener("click", (e) => {
    e.preventDefault();
    if (layer?.anchor === b) { closeLayer(); return; }
    openLayer(b, h("div", { class: "pop tipbox", id, role: "note", tabindex: "-1" }, [text].flat().filter(Boolean).map((t) => h("p", {}, t))), { sheet: true });
    layer.panel.focus({ preventScroll: true });
  });
  return b;
}

/** The three dots: ``items`` are { label, icon, onclick or href, danger, disabled }. */
export function menu(items, label = "More") {
  const list = items.filter(Boolean);
  const b = h("button", { class: "ib", type: "button", "aria-label": label, "aria-haspopup": "menu", "aria-expanded": "false" }, icon("more"));
  b.addEventListener("click", () => {
    if (layer?.anchor === b) { closeLayer(); return; }
    const entries = list.map((it) => {
      const attrs = { class: it.danger ? "danger" : "", role: "menuitem", tabindex: "-1" };
      return it.href ? h("a", { ...attrs, href: it.href, ...(it.newTab ? { target: "_blank", rel: "noreferrer" } : {}), onclick: () => closeLayer() }, icon(it.icon, 18), it.label)
        : h("button", { ...attrs, type: "button", disabled: it.disabled, onclick: () => { closeLayer(true); it.onclick(); } }, icon(it.icon, 18), it.label);
    });
    const panel = h("div", { class: "pop menu", role: "menu", "aria-label": label }, entries);
    panel.addEventListener("keydown", (e) => {
      const can = entries.filter((x) => !x.disabled);
      const at = can.indexOf(document.activeElement);
      const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: can.length - 1 }[e.key];
      if (e.key === "Tab") closeLayer(true);
      if (to === undefined) return;
      e.preventDefault();
      can[(to + can.length) % can.length].focus();
    });
    openLayer(b, panel, { right: true });
    entries.find((x) => !x.disabled)?.focus({ preventScroll: true });
  });
  return b;
}

// ── The parts of a page ─────────────────────────────────────────────────

/** The top of a page: a back arrow or the section's icon, the title, a line under it and what can be done. */
export function pageHead(title, { icon: ico = null, back = null, lead = null, sub = null, actions = null } = {}) {
  return h("header", { class: "head" },
    back ? h("a", { class: "ib back", href: back, "aria-label": "Back" }, icon("back")) : ico ? icon(ico, 26) : null,
    lead,
    h("div", { class: "headt" }, h("h1", {}, title), sub ? h("div", { class: "heads" }, sub) : null),
    actions ? h("div", { class: "acts" }, actions) : null);
}

/** Tabs under a page's head. ``items``: [href, label, key]. */
export function tabs(label, items, on) {
  const nav = h("nav", { class: "tabs", "aria-label": label },
    items.map(([href, text, key]) => h("a", { href, "aria-current": key === on ? "page" : null }, text)));
  // The open tab in view on a phone, where they don't all fit.
  requestAnimationFrame(() => {
    const cur = nav.querySelector("[aria-current]");
    if (cur) nav.scrollLeft = cur.offsetLeft - nav.offsetLeft - (nav.clientWidth - cur.offsetWidth) / 2;
  });
  return nav;
}

/** A group: its heading, with an explanation and an action on the right, and what goes under it. */
export function section(title, body, { help = null, action = null } = {}) {
  return h("section", { class: "sec" },
    h("div", { class: "sech" }, h("h2", {}, title), help ? tip(title, help) : null, action), body);
}

export const card = (...rows) => h("div", { class: "card" }, rows);

/** A setting: its name, a few words under it, the whole explanation behind "?" and its control. */
export function row(title, { sub = null, warn = false, help = null, control = null, id = null } = {}) {
  return h("div", { class: "row" },
    h("div", { class: "grow" },
      h("div", { class: "rt" }, id ? h("label", { for: id }, title) : h("span", {}, title), help ? tip(title, help) : null),
      sub ? h("div", { class: `rd ${warn ? "warn" : ""}` }, sub) : null),
    control);
}

/** Something that opens and closes. ``count`` shows after the title. */
export function fold(title, body, { open = false, count = null, lead = false, before = null, cls = "" } = {}) {
  return h("details", { class: `fold ${lead ? "lead" : ""} ${cls}`, open },
    h("summary", {}, before, h("span", { class: "grow" }, title, count !== null ? h("span", { class: "count" }, ` ${count}`) : null), icon("down", 20)),
    body);
}

/** Something that needs a look, with its actions. */
export function notice({ icon: ico = "warn", title, text = null, tone = "warn", actions = null }) {
  return h("div", { class: `notice ${tone}` }, icon(ico, 24),
    h("div", { class: "grow" }, h("div", { class: "nt" }, title), text ? h("div", { class: "nd" }, text) : null),
    actions ? h("div", { class: "acts" }, actions) : null);
}

/** The first ``n`` of a long list and a button for the rest. */
export function firstOf(items, n, what) {
  if (items.length <= n + 2) return items;
  const more = h("button", { class: "more", type: "button", onclick: () => more.replaceWith(...items.slice(n)) }, `Show all ${items.length} ${what}`);
  return [...items.slice(0, n), more];
}

export function download(url, name) {
  const a = h("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export async function copy(text) {
  try { await navigator.clipboard.writeText(text); }
  catch {
    // Inside the Home Assistant panel's frame the clipboard API can be off.
    const area = h("textarea", { style: { position: "fixed", opacity: "0" } });
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  toast("Copied");
}

/** Draw the open page again, after something on it changed. */
export const again = () => window.dispatchEvent(new Event("gc-again"));

export const size = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`);
export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/**
 * An in-page dialog. Resolves to the field's value (with ``field``), true
 * (confirmed) or null (cancelled). A field with ``options``, [value, label]
 * pairs, is a list to pick from.
 */
export function ask({ title, text = null, field = null, ok = "OK", danger = false }) {
  return new Promise((resolve) => {
    const input = !field ? null : field.options ? h("select", { class: "fld", id: "dlg-field" },
      field.options.map(([value, label]) => h("option", { value, selected: value === field.value }, label))) : h("input", { class: "fld", id: "dlg-field", value: field.value || "",
      placeholder: field.placeholder || "", autocomplete: "off" });
    const dlg = h("dialog", { class: "dlg", "aria-labelledby": "dlg-title" });
    const done = (value) => { dlg.close(); dlg.remove(); resolve(value); };
    const submit = () => {
      if (!input) return done(true);
      const v = input.value.trim();
      if (!v) { input.focus(); return; }
      done(v);
    };
    append(dlg, [
      h("h2", { class: "dlgt", id: "dlg-title" }, title),
      text ? h("p", { class: "dlgx" }, text) : null,
      input ? h("label", { class: "dlgl", for: "dlg-field" }, field.label) : null,
      input,
      h("div", { class: "dlgb" },
        h("button", { class: "btn txt", onclick: () => done(null) }, "Cancel"),
        h("button", { class: `btn ${danger ? "fill danger-fill" : "fill"}`, onclick: submit }, ok))]);
    input?.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); done(null); });
    dlg.addEventListener("click", (e) => { if (e.target === dlg) done(null); });
    document.body.append(dlg);
    dlg.showModal();
    (input || dlg.querySelector(".btn.fill")).focus();
    input?.select?.();
  });
}

/** A dialog that only tells: ``content`` and a Close button. */
export function inform({ title, content }) {
  const dlg = h("dialog", { class: "dlg", "aria-labelledby": "dlg-title" });
  const done = () => { dlg.close(); dlg.remove(); };
  append(dlg, [
    h("h2", { class: "dlgt", id: "dlg-title" }, title),
    content,
    h("div", { class: "dlgb" }, h("button", { class: "btn fill", onclick: done }, "Close"))]);
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); done(); });
  dlg.addEventListener("click", (e) => { if (e.target === dlg) done(); });
  document.body.append(dlg);
  dlg.showModal();
  dlg.querySelector(".btn.fill").focus();
}

let toastTimer = null;
export function toast(text) {
  document.querySelector(".toast")?.remove();
  const t = h("div", { class: "toast", role: "status" }, text);
  document.body.append(t);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.remove(), 3500);
}

export function ago(seconds) {
  const d = Date.now() / 1000 - seconds;
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.round(d / 60)} min ago`;
  if (d < 86400) { const n = Math.round(d / 3600); return `${n} hour${n === 1 ? "" : "s"} ago`; }
  const n = Math.round(d / 86400);
  return `${n} day${n === 1 ? "" : "s"} ago`;
}

/** ``ago`` for a narrow column: "12 min". */
export function agoShort(seconds) {
  const d = Date.now() / 1000 - seconds;
  if (d < 60) return "Just now";
  if (d < 3600) return `${Math.round(d / 60)} min`;
  if (d < 86400) return `${Math.round(d / 3600)} h`;
  return plural(Math.round(d / 86400), "day");
}

export function clock(seconds) {
  const d = new Date(seconds * 1000);
  const today = new Date();
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (d.toDateString() === today.toDateString()) return time;
  return `${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${time}`;
}

export function secs(s) {
  return s === null || s === undefined ? "" : `${Number(s).toFixed(1)} s`;
}

/** live, gated or follow, as the pages name it. */
export function modeLabel(mode, trimming = true) {
  if (mode === "follow" && trimming === false) return "Recognition only (Trimming off)";
  return mode === "gated" ? "Gated" : mode === "follow" ? "Follow" : "Live";
}

/** Who a session's kiosk answers, from its policy and allowed users. */
export function answersLabel(record, people = []) {
  if (record?.policy === "enrolled") return "Enrolled voices only";
  if (record?.policy === "people") {
    const byId = Object.fromEntries(people.map((p) => [p.id, p.name]));
    const names = (record.people || []).map((id) => byId[id]).filter(Boolean);
    const missing = missingPeople(record, people);
    const gone = missing ? `${missing === 1 ? "1 person" : `${missing} people`} not on this Ground Control` : "";
    if (names.length) return `Only ${listOf(names)}${gone ? ` and ${gone}` : ""}`;
    return gone || "Allowed users only";
  }
  return "Anyone";
}

/** How many of the people a kiosk answers aren't here, as after moving to another Ground Control. */
export function missingPeople(record, people = []) {
  if (record?.policy !== "people") return 0;
  const ids = new Set(people.map((p) => p.id));
  return (record.people || []).filter((id) => !ids.has(id)).length;
}

/** Who a kiosk answers: what it says it has on, or else its last session. */
export function kioskAnswers(k, lastSession, people = []) {
  const f = k.features || {};
  if (f.policy) return answersLabel({ policy: f.policy, people: f.people }, people);
  return lastSession?.policy ? answersLabel(lastSession, people) : null;
}

/** "Ana", "Ana and Leo", "Ana, Leo and Mia". */
export function listOf(names) {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** What ended a session, in a few words. */
export function outcome(stats) {
  const name = stats?.speaker?.name;
  if (stats?.mode === "follow" && stats?.end === "other_voice") {
    return `${stats.dropped_s ?? 0} s of other voices left out`;
  }
  switch (stats?.end) {
    case "silence": return name ? `Ended when ${name} stopped talking` : "Ended when the speaker stopped talking";
    case "other_voice": return "Ended when another voice started";
    case "rejected": return "Rejected because this kiosk doesn't answer this voice";
    // Kept for sessions saved by Ground Control 2026.12.4 to 2026.12.7, which had a Wake Word Verifier.
    case "false_positive": return "False positive: the wake word wasn't said";
    case "max_length": return "Stopped at the 30 s limit";
    default: return "Ended by the kiosk";
  }
}

/** A session's result as a chip, or null when there is nothing special to say. */
export function outcomeChip(stats) {
  switch (stats?.end) {
    case "other_voice": return chip(stats.mode === "follow" ? "Other voices cut" : "Cut short", "c-info");
    case "rejected": return chip("Rejected", "c-err");
    // Only in sessions saved by Ground Control 2026.12.4 to 2026.12.7.
    case "false_positive": return chip("False positive", "c-warn");
    default: return null;
  }
}

/** Who a voice session was with, for a list. */
export const speakerOf = (s, byId) => (s.speaker?.id ? byId[s.speaker.id] || s.speaker : null);

/** Who a camera session recognized first. */
export const seenIn = (s, byId) => (s.people?.length ? byId[s.people[0].id] || s.people[0] : null);

/** A session's circle: who it was, with an eye on it when a camera recognized them. */
export function sessionDisc(s, byId, cls = "") {
  if (s.kind !== "vision") return disc(speakerOf(s, byId), cls);
  const seen = seenIn(s, byId);
  if (!seen) return h("span", { class: `disc vis ${cls}` }, icon("eye", 20));
  return h("span", { class: "seen" }, disc(seen, cls), h("span", { class: "eye" }, icon("eye", 12)));
}

/** What a session was about in a few words: what was said, or who it was when that isn't known. */
export function sessionTitle(s, person) {
  if (s.kind === "vision") {
    const words = s.summary || [];
    // A gesture's action says the most, then what else the kiosk did, then what was seen.
    return words.find((w) => w.includes("\u2192")) || words.find((w) => !/ recognized$|^Face |^Hand |^Looked /.test(w)) || words[0] || "Nothing kept";
  }
  if (s.heard) return `\u201c${s.heard}\u201d`;
  if (person?.name) return person.name;
  if (s.speaker?.by === "answer") return "Short answer";
  return s.end === "rejected" ? "Rejected voice" : "Unknown voice";
}

/** A session in a short list. ``where``: show the kiosk's name. */
export function sessionRow(s, byId, { where = true } = {}) {
  const person = s.kind === "vision" ? seenIn(s, byId) : speakerOf(s, byId);
  const title = sessionTitle(s, person);
  const sub = [s.kind === "vision" ? (person && !title.startsWith(person.name) ? person.name : null) : s.heard ? person?.name || "Unknown voice" : null, where ? s.device_name || s.device_id : null,
    where ? null : secs(s.kind === "vision" ? s.duration_s : s.audio_s)].filter(Boolean).join(", ");
  return h("a", { class: "row srow", href: `#/sessions/${s.id}` },
    sessionDisc(s, byId),
    h("div", { class: "grow" }, h("div", { class: "rt one", title: s.kind === "vision" ? (s.summary || []).join(", ") : null }, title), h("div", { class: "rd" }, sub)),
    h("span", { class: "time" }, agoShort(s.started)));
}

/** A camera kiosk or a speaker without a screen, by its model's name. */
export const kioskIcon = (k) => (/\b(dot|speaker|input|studio|flex|pop|mini)\b/i.test(k.model || "") && !/show|tab|view|pad/i.test(k.model || "") ? "speaker" : "screen");
