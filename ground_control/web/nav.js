// The list of sections: down the left side, or along the bottom on a phone.
// Under each name is a live fact about it.
import { api } from "./api.js";
import { notices } from "./notices.js";
import { h, icon, plural } from "./ui.js";

const EVERY_MS = 30000;
const SECTIONS = [
  ["overview", "#/", "Overview", "grid", "--d1"],
  ["kiosks", "#/kiosks", "Kiosks", "screen", "--d2"],
  ["people", "#/people", "People", "people", "--d3"],
  ["sessions", "#/sessions", "Sessions", "history", "--d4"],
  ["settings", "#/settings", "Settings", "tune", "--d5"],
];

export const midnight = () => new Date().setHours(0, 0, 0, 0) / 1000;

const links = {};
const facts = {};
const state = h("b", {});
const version = h("span");
const theme = h("button", { class: "ib", type: "button", onclick: () => window.gcTheme.pick(window.gcTheme.dark ? "light" : "dark") });
const drawTheme = () => {
  const label = window.gcTheme.dark ? "Light theme" : "Dark theme";
  theme.replaceChildren(icon(window.gcTheme.dark ? "sun" : "moon", 20));
  theme.setAttribute("aria-label", label);
  theme.title = label;
};
window.addEventListener("gc-theme", drawTheme);
drawTheme();

const node = h("nav", { class: "side", "aria-label": "Sections" },
  h("a", { class: "brand", href: "#/", "aria-label": "Kiosk Satellite Ground Control, Overview" },
    h("img", { src: "static/mark.svg", alt: "" }),
    h("span", { class: "brandtext" }, h("span", { class: "bt1" }, "Kiosk Satellite"), h("span", { class: "bt2" }, "Ground Control"))),
  h("ul", { class: "sections" }, SECTIONS.map(([key, href, label, ico, color]) => {
    facts[key] = h("span", { class: "sf" });
    links[key] = h("a", { href }, h("span", { class: "si", style: { background: `var(${color})` } }, icon(ico, 20)),
      h("span", { class: "sl" }, h("span", { class: "sn" }, label), facts[key]));
    return h("li", {}, links[key]);
  })),
  h("div", { class: "sidefoot" }, h("span", { class: "ready", role: "status" }, state, version), theme,
    h("a", { class: "ib", href: "https://github.com/jxlarrea/kiosk-satellite-ground-control", target: "_blank", rel: "noreferrer", "aria-label": "GitHub", title: "GitHub" }, icon("github", 20))));

/** The list with ``key`` as the open section. */
export function side(key) {
  for (const [k, a] of Object.entries(links)) {
    if (k === key) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  return node;
}

function drawState(ok, text) {
  state.replaceChildren(h("span", { class: "dot", style: { background: ok ? "var(--ok)" : "var(--error)" } }), text);
}

let asked = 0;

/** Ask for the facts again. A page calls this after changing one of them. */
export async function refreshFacts() {
  const mine = ++asked;
  let got;
  try {
    got = await Promise.all([api("api/status"), api("api/kiosks"), api("api/people"), api(`api/sessions/counts?since=${midnight()}`), api("api/settings")]);
  } catch (err) {
    // Signed out or restarting: the page itself says so. Only the state changes here.
    if (mine === asked) drawState(false, "Not connected");
    return;
  }
  if (mine !== asked) return;
  const [status, { kiosks }, { people }, counts, settings] = got;
  const need = notices({ status, kiosks, people, settings }).length;
  facts.overview.textContent = need ? `${need} ${need === 1 ? "needs" : "need"} attention` : status.update ? "Update available" : "All good";
  facts.overview.classList.toggle("att", !!need);
  links.overview.classList.toggle("att", !!need);
  facts.kiosks.textContent = kiosks.length ? `${kiosks.filter((k) => k.connected).length} of ${kiosks.length} connected` : "None yet";
  facts.people.textContent = people.length ? `${people.length} ${people.length === 1 ? "person" : "people"}` : "Nobody yet";
  facts.sessions.textContent = `${plural(counts.voice?.total ?? 0, "command")} today`;
  facts.settings.textContent = "Voice, vision and backups";
  drawState(true, status.rebuilding ? "Updating voiceprints" : "Ready");
  version.textContent = status.version;
}

setInterval(() => { if (!document.hidden && node.isConnected) refreshFacts(); }, EVERY_MS);
