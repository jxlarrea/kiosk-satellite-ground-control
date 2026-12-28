// Kiosks: every kiosk that has connected, as tiles with what each is doing.
import { api } from "../api.js";
import { activity, listen } from "../live.js";
import { accessButtons } from "../notices.js";
import { again, h, icon, kioskIcon, pageHead, tip } from "../ui.js";

const feature = (ico, label) => h("span", {}, icon(ico, 16), label);

/** What a kiosk uses Ground Control for, as it last said. */
function features(k) {
  const f = k.features || {};
  const on = [
    Object.keys(f).length && f.voice_match !== false ? feature("mic", "Voice") : null,
    f.vision_match ? feature("eye", "Vision") : null,
    f.fleet_management ? feature("fleet", "Fleet") : null,
  ].filter(Boolean);
  return h("span", { class: "feats" }, on.length ? on : h("span", { class: "none" }, Object.keys(f).length ? "Nothing on" : "Not known yet"));
}

export async function render() {
  const [{ kiosks }, { people }, settings] = await Promise.all([api("api/kiosks"), api("api/people"), api("api/settings")]);
  const live = activity(people);
  const draws = new Map();

  const tile = (k) => {
    const head = h("span", { class: "tileh" }, h("span", { class: `disc ${k.connected && k.access === "approved" ? "vis" : "off"}` }, icon(kioskIcon(k), 23)),
      h("span", {}, h("span", { class: "tilen" }, k.name), h("span", { class: "tiled" }, k.model || "Unknown model")));
    if (k.access === "pending") {
      draws.set(k.device_id, { k, draw: () => {} });
      return h("div", { class: "tile pend" }, head, h("span", { class: "state" }, "Waiting for approval"),
        h("span", { class: "acts" }, accessButtons(k).reverse(), h("a", { class: "btn txt", style: { color: "inherit" }, href: `#/kiosks/${encodeURIComponent(k.device_id)}` }, "Details")));
    }
    const state = h("span");
    const draw = () => {
      const s = live.state(k);
      state.className = `state ${s.live ? "live" : ""}`;
      state.replaceChildren(h("span", { class: "dot", style: { background: s.color } }), s.text);
    };
    draw();
    draws.set(k.device_id, { k, draw });
    return h("a", { class: "tile", href: `#/kiosks/${encodeURIComponent(k.device_id)}` }, head, state, features(k));
  };

  const stop = listen((e) => {
    const it = draws.get(e.device_id);
    if (e.type === "kiosk") {
      const same = it && ["access", "name", "model", "connected"].every((f) => it.k[f] === e[f]) && JSON.stringify(it.k.features) === JSON.stringify(e.features);
      if (!same) { again(); return; }
      Object.assign(it.k, e);
    } else if (e.type === "kiosk_migrated") { again(); return; }
    if (live.take(e)) it?.draw();
  }, again);

  const first = [...kiosks].sort((a, b) => Number(b.access === "pending") - Number(a.access === "pending"));
  const address = `${location.hostname}:${settings.port}`;
  const help = tip("adding a kiosk", ["In Kiosk Satellite, turn on Enable Ground Control under Settings > Ground Control. Kiosks on this network connect with their Home Assistant token, so there is nothing else to enter.",
    `On another network, enter this address there: ${address}`]);
  return {
    title: "Kiosks",
    nodes: [
      pageHead("Kiosks", { icon: "screen", actions: [h("span", { class: "val" }, "Missing a kiosk?"), help] }),
      kiosks.length ? h("div", { class: "tiles" }, first.map(tile))
        : h("div", { class: "card" }, h("div", { class: "empty" }, "No kiosks yet. A kiosk shows up here once it connects to Ground Control.")),
    ],
    cleanup: stop,
  };
}
