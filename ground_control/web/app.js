// The shell: the sections, the open page, routing and sign-in.
import { HomeAssistantDown, logIn, ServiceDown, SignInNeeded } from "./api.js";
import { refreshFacts, side } from "./nav.js";
import { card, closeLayer, h, notice } from "./ui.js";

const V = "?v=20261228r";
const PAGES = {
  overview: () => import(`./pages/overview.js${V}`),
  kiosks: () => import(`./pages/kiosks.js${V}`),
  kiosk: () => import(`./pages/kiosk.js${V}`),
  people: () => import(`./pages/people.js${V}`),
  person: () => import(`./pages/person.js${V}`),
  enroll: () => import(`./pages/enroll.js${V}`),
  sessions: () => import(`./pages/sessions.js${V}`),
  session: () => import(`./pages/session.js${V}`),
  settings: () => import(`./pages/settings.js${V}`),
  logs: () => import(`./pages/logs.js${V}`),
};
const SECTION = { kiosk: "kiosks", person: "people", enroll: "people", session: "sessions", logs: "settings" };

/** The page and its parameters from the address after "#". */
function route() {
  const [path, query] = (location.hash || "#/").slice(2).split("?");
  const parts = path.split("/").filter(Boolean).map((p) => { try { return decodeURIComponent(p); } catch { return p; } });
  const [first, second, third] = parts;
  switch (first) {
    case "people": return second ? ["person", { id: second }] : ["people", {}];
    case "enroll": return ["enroll", { id: second, device: third }];
    case "sessions": return second ? ["session", { id: second }] : ["sessions", { filters: Object.fromEntries(new URLSearchParams(query || "")) }];
    // Logs used to be a page of its own.
    case "logs": return ["logs", {}];
    case "settings": return second === "logs" ? ["logs", {}] : ["settings", { area: second }];
    // The kiosk pages used to be at #/live/<device>.
    case "kiosks": case "live": return second ? ["kiosk", { id: second, tab: third }] : ["kiosks", {}];
    default: return ["overview", {}];
  }
}

/** The credit under every page but the sign-in, as in Kiosk Satellite's remote admin. */
function footer() {
  const link = (href, text) => h("a", { href, target: "_blank", rel: "noreferrer" }, text);
  return h("footer", { class: "made-by" },
    h("span", {}, "Made with ", h("span", { class: "heart" }, "\u2665"), " by ",
      link("https://github.com/jxlarrea", "Xavier Larrea")),
    " \u00b7 ",
    h("span", {}, "\u2615 ", link("https://buymeacoffee.com/jxlarrea", "Buy me a coffee")));
}

async function signInPage() {
  let info = { login: false };
  try { info = await (await fetch("auth/info")).json(); } catch { /* service restarting */ }
  // HA_TOKEN opens the web UI: say why it didn't, then offer the login instead.
  const token = {
    refused: ["HA_TOKEN was refused", "Set a valid long-lived access token and restart Ground Control or log in below."],
    unreachable: ["HA_TOKEN could not be checked", `Home Assistant didn't answer at ${info.ha_url}. Reload this page once it is up or log in below.`],
  }[info.token];
  return h("main", { class: "signin" },
    h("img", { src: "static/mark.svg", alt: "" }),
    h("div", {}, h("h1", {}, "Ground Control"),
      h("p", {}, info.login ? "Use your Home Assistant account" : "Open Ground Control from the Home Assistant sidebar.")),
    info.login && token ? notice({ title: token[0], text: token[1] }) : null,
    info.login ? h("button", { class: "btn fill", type: "button", title: `You sign in at ${info.ha_url} and come back here.`, onclick: logIn }, "Log in with Home Assistant") : null);
}

const app = document.getElementById("app");
const message = (text) => h("main", { class: "page", tabindex: "-1" }, card(h("div", { class: "empty" }, text)));

let cleanup = null;
let retry = null;
let turn = 0;
let shown = null; // the address of the page on screen

/** Put a page on screen next to the sections, or alone with ``section`` null. */
function show(section, main) {
  closeLayer();
  app.className = section === null ? "out" : "";
  app.replaceChildren(...(section === null ? [main] : [side(section), h("div", { class: "main" }, main, footer())]));
}

const answers = () => fetch("health").then((r) => r.ok, () => false);
const restart = async () => { if (await answers()) location.reload(); else render(); };

async function render() {
  const mine = ++turn;
  clearTimeout(retry);
  const [name, params] = route();
  const section = SECTION[name] || name;
  const address = location.hash;
  let out, main, wait = null;
  try {
    let page;
    // A page that couldn't be loaded stays failed in some browsers until the whole page loads again.
    try { page = await PAGES[name](); } catch (err) {
      if (await answers()) throw err;
      wait = restart;
      throw new ServiceDown("Ground Control can't be reached");
    }
    out = await page.render(params);
    main = h("main", { class: "page", tabindex: "-1" }, out.nodes);
  } catch (err) {
    if (err instanceof SignInNeeded) main = null;
    // Home Assistant restarting: keep the sign-in and come back on our own once it answers.
    else if (err instanceof HomeAssistantDown) { wait = render; main = message(`${err.message}. Trying again in a few seconds. There is no need to log in again.`); }
    else if (err instanceof ServiceDown) { wait ??= render; main = message(`${err.message}. Trying again in a few seconds.`); }
    else main = message(`Something went wrong: ${err.message}`);
  }
  // Another page was opened while this one loaded.
  if (mine !== turn) { out?.cleanup?.(); return; }
  if (cleanup) { try { cleanup(); } catch { /* page already gone */ } }
  cleanup = out?.cleanup || null;
  if (main === null) {
    const page = await signInPage();
    if (mine !== turn) return;
    show(null, page);
    document.title = "Ground Control";
    shown = null;
    return;
  }
  const at = window.scrollY;
  show(section, main);
  document.title = out?.title ? `${out.title} \u00b7 Ground Control` : "Ground Control";
  // The same page drawn again stays where it was. A new one starts at its top.
  window.scrollTo(0, address === shown ? at : 0);
  if (shown !== null && address !== shown) main.focus({ preventScroll: true });
  shown = address;
  if (wait) retry = setTimeout(wait, 5000);
  else refreshFacts();
}

window.addEventListener("hashchange", render);
window.addEventListener("gc-again", render);
render();
