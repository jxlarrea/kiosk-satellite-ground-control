// Overview: what needs a look, every kiosk, today's numbers and the latest sessions.
import { api } from "../api.js";
import { activity, listen } from "../live.js";
import { midnight } from "../nav.js";
import { notices, updateNotice } from "../notices.js";
import { again, card, h, pageHead, section, sessionRow } from "../ui.js";

export async function render() {
  const [status, { kiosks }, { people }, settings, latest, counts] = await Promise.all([
    api("api/status"), api("api/kiosks"), api("api/people"), api("api/settings"), api("api/sessions?limit=8"),
    api(`api/sessions/counts?since=${midnight()}`),
  ]);
  const byId = Object.fromEntries(people.map((p) => [p.id, p]));
  const voice = counts.voice || {};
  const live = activity(people);

  const draws = new Map();
  const tile = (k) => {
    const dot = h("span", { class: "dot" });
    const state = h("span");
    const draw = () => {
      const s = live.state(k);
      dot.style.background = s.color;
      state.className = `ks ${s.live ? "live" : ""}`;
      state.textContent = s.text;
    };
    draw();
    draws.set(k.device_id, { k, draw });
    return h("a", { class: "ktile", href: `#/kiosks/${encodeURIComponent(k.device_id)}` }, dot, h("span", {}, h("span", { class: "kn" }, k.name), state));
  };
  // The ones waiting for approval are above, with their buttons.
  const known = kiosks.filter((k) => k.access !== "pending");
  const stop = listen((e) => {
    const it = draws.get(e.device_id);
    if (e.type === "kiosk") {
      const k = kiosks.find((x) => x.device_id === e.device_id);
      if (!k || k.access !== e.access || k.name !== e.name) { again(); return; }
      Object.assign(k, e);
    } else if (e.type === "kiosk_migrated") { again(); return; }
    if (live.take(e)) it?.draw();
  }, again);

  const stat = (n, label) => h("div", { class: "stat" }, h("b", {}, (n ?? 0).toLocaleString()), h("span", {}, label));
  return {
    title: "Overview",
    nodes: [
      pageHead("Overview", { icon: "grid" }),
      notices({ status, kiosks, people, settings }).map((draw) => draw()),
      status.update ? updateNotice(status.update) : null,
      section("Kiosks", known.length
        ? h("div", { class: "card pad" }, h("div", { class: "ktiles" }, known.map(tile)))
        : card(h("div", { class: "empty" }, "No kiosks yet. Turn on Ground Control in Kiosk Satellite under Settings > Ground Control.")),
      { action: known.length ? h("a", { class: "txtlink", href: "#/kiosks" }, "All kiosks") : null }),
      section("Today", h("div", { class: "card pad stats" }, stat(voice.total, "commands"), stat(voice.other_voice, "with other voices cut"),
        stat(voice.rejected, "rejected"), stat(counts.vision?.total, "vision sessions"))),
      section("Latest sessions", card(latest.sessions.length ? latest.sessions.slice(0, 8).map((s) => sessionRow(s, byId))
        : h("div", { class: "empty" }, "No sessions yet.")), { action: h("a", { class: "txtlink", href: "#/sessions" }, "All sessions") }),
    ],
    cleanup: stop,
  };
}
