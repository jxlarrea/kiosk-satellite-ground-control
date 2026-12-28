// Sessions: every voice and vision session that is kept, a page at a time.
import { api } from "../api.js";
import { clock, h, icon, outcomeChip, pageHead, plural, secs, seenIn, seg, sessionDisc, sessionTitle, speakerOf, toast } from "../ui.js";

const PAGE = 25;
// What the buttons pick: the kind of session or how it ended.
const TYPES = [["all", "All"], ["voice", "Voice"], ["vision", "Vision"], ["cut", "Voices cut"], ["rej", "Rejected"]];

function line(s, byId) {
  const vision = s.kind === "vision";
  const person = vision ? seenIn(s, byId) : speakerOf(s, byId);
  const words = s.summary || [];
  const where = s.device_name || s.device_id || "Unknown kiosk";
  const title = sessionTitle(s, person);
  const also = vision ? [person && !title.startsWith(person.name) ? person.name : null, words.length > 1 ? `+${words.length - 1}` : null].filter(Boolean).join(" ") : s.heard ? person?.name || "Unknown voice" : null;
  const href = `#/sessions/${s.id}`;
  return h("tr", { title: vision && words.length > 1 ? words.join(", ") : null,
    onclick: (e) => { if (!e.target.closest("a")) location.hash = href; } },
  h("td", {}, h("a", { class: "what", href }, sessionDisc(s, byId, "sm"),
    h("span", {}, title, also ? h("span", { class: "also" }, ` ${also}`) : null, h("span", { class: "where" }, where)))),
  h("td", {}, where), h("td", {}, outcomeChip(s)), h("td", {}, secs(vision ? s.duration_s : s.audio_s)), h("td", {}, clock(s.started)));
}

export async function render({ filters = {} }) {
  const [{ people }, settings] = await Promise.all([api("api/people"), api("api/settings")]);
  const byId = Object.fromEntries(people.map((p) => [p.id, p]));
  const state = { type: TYPES.some(([k]) => k === filters.type) ? filters.type : "all", kiosk: filters.kiosk || "", person: filters.person || "",
    q: filters.q || "", page: Math.max(0, (Number.parseInt(filters.page, 10) || 1) - 1) };

  const body = h("tbody");
  const count = h("span");
  const go = (label, ico, by) => h("button", { class: "ib", type: "button", "aria-label": label, onclick: () => { state.page += by; draw(); } }, icon(ico));
  const prev = go("Previous page", "prev", -1), next = go("Next page", "next", 1);
  const kiosk = h("select", { class: "fld", "aria-label": "Kiosk", onchange: () => { state.kiosk = kiosk.value; redraw(); } });
  const person = h("select", { class: "fld", "aria-label": "Person", onchange: () => { state.person = person.value; redraw(); } },
    h("option", { value: "" }, "Everyone"), people.map((p) => h("option", { value: p.id }, p.name)), h("option", { value: "unknown" }, "Unknown voices"));
  person.value = state.person;
  let asked = 0;

  async function draw() {
    const mine = ++asked;
    const vision = state.type === "vision";
    // A camera session has no speaker to pick.
    person.hidden = vision;
    const q = new URLSearchParams({ limit: PAGE, offset: state.page * PAGE });
    if (state.type === "voice" || vision) q.set("kind", state.type);
    else if (state.type !== "all") q.set("show", state.type);
    if (state.kiosk) q.set("device", state.kiosk);
    if (state.person && !vision) q.set("person", state.person);
    if (state.q) q.set("q", state.q);
    // The address keeps the filters, so going back from a session finds them again.
    const kept = new URLSearchParams(Object.entries({ type: state.type === "all" ? "" : state.type, kiosk: state.kiosk, person: state.person, q: state.q,
      page: state.page ? state.page + 1 : "" }).filter(([, v]) => v));
    history.replaceState(null, "", `#/sessions${kept.size ? `?${kept}` : ""}`);
    let page;
    try { page = await api(`api/sessions?${q}`); }
    catch (err) { if (mine === asked) toast(err.message); return; }
    if (mine !== asked) return; // a newer filter is on its way
    const pages = Math.max(1, Math.ceil(page.total / PAGE));
    if (state.page > pages - 1) { state.page = pages - 1; draw(); return; }
    const names = [...new Set([...page.kiosks, state.kiosk].filter(Boolean))];
    kiosk.replaceChildren(h("option", { value: "" }, "All kiosks"), ...names.map((k) => h("option", { value: k }, k)));
    kiosk.value = state.kiosk;
    body.replaceChildren(...(page.sessions.length ? page.sessions.map((s) => line(s, byId))
      : [h("tr", { class: "none" }, h("td", { colspan: "5" }, h("div", { class: "empty" }, "No sessions match.")))]));
    count.textContent = page.total ? `${state.page * PAGE + 1} to ${Math.min(page.total, (state.page + 1) * PAGE)} of ${page.total.toLocaleString()}` : "";
    prev.disabled = state.page === 0;
    next.disabled = state.page >= pages - 1;
  }
  const redraw = () => { state.page = 0; draw(); };

  let typing = null;
  const search = h("input", { type: "search", placeholder: "Search", "aria-label": "Search what was said, kiosks and people", value: state.q });
  search.addEventListener("input", () => {
    clearTimeout(typing);
    typing = setTimeout(() => { state.q = search.value.trim(); redraw(); }, 250);
  });
  const bar = h("div", { class: `filters ${state.kiosk || state.person || state.q ? "" : "shut"}` },
    seg("Type", TYPES, state.type, (k) => { state.type = k; redraw(); }),
    h("label", { class: "search" }, icon("search", 20), search), kiosk, person);
  const more = h("button", { class: "ib onlyph", type: "button", "aria-label": "Search and filters", "aria-expanded": String(!bar.classList.contains("shut")),
    onclick: () => more.setAttribute("aria-expanded", String(!bar.classList.toggle("shut"))) }, icon("search"));
  await draw();

  return {
    title: "Sessions",
    nodes: [
      pageHead("Sessions", { icon: "history", actions: more }),
      bar,
      h("div", { class: "card listcard" }, h("table", { class: "slist" },
        h("thead", {}, h("tr", {}, ["What", "Kiosk", "Result", "Length", "Time"].map((t) => h("th", { scope: "col" }, t)))), body)),
      h("div", { class: "pager" }, h("span", {}, `Kept for ${plural(settings.keep_days, "day")}`), count, prev, next),
    ],
    cleanup: () => { clearTimeout(typing); asked++; },
  };
}
