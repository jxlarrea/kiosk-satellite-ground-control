// People: everyone Ground Control knows, as tiles, and adding a person.
import { api } from "../api.js";
import { ask, disc, h, icon, pageHead, toast } from "../ui.js";
import { deviceKinds, voiceCoverage } from "../voices.js";

const line = (on, ico, text, end = null) => h("span", { class: `pline ${on ? "on" : ""}` }, icon(ico, 18), h("span", { class: "grow" }, text), end);

function tile(p, kinds) {
  const { n, of } = voiceCoverage(p, kinds);
  // A bar per device model says it at a glance while there are few of them.
  const bits = of && of <= 6 ? h("span", { class: "bits", "aria-hidden": "true" }, Array.from({ length: of }, (_, i) => h("i", { class: i < n ? "on" : "" }))) : null;
  return h("a", { class: "tile", href: `#/people/${encodeURIComponent(p.id)}` },
    h("span", { class: "tileh" }, disc(p, "big"), h("span", { class: "tilen" }, p.name)),
    h("span", { class: "plines" },
      p.has_voice ? line(true, "mic", of ? `Voice on ${n} of ${of} ${of === 1 ? "model" : "models"}` : "Voice enrolled", bits) : line(false, "mic", "No voice yet"),
      p.has_face ? line(true, "face", "Face enrolled", icon("check", 18)) : line(false, "face", "No face yet")));
}

export async function render() {
  const [{ people }, { kiosks }] = await Promise.all([api("api/people"), api("api/kiosks")]);
  const kinds = deviceKinds(kiosks);
  const add = async () => {
    const name = await ask({ title: "Add a person", field: { label: "Name", placeholder: "Name" }, ok: "Add" });
    if (!name) return;
    try {
      const p = await api("api/people", { method: "POST", json: { name } });
      location.hash = `#/people/${encodeURIComponent(p.id)}`;
    } catch (err) { toast(err.message); }
  };
  return {
    title: "People",
    nodes: [
      pageHead("People", { icon: "people" }),
      h("div", { class: "tiles" }, people.map((p) => tile(p, kinds)),
        h("button", { class: "tile addtile", type: "button", onclick: add }, icon("plus", 26), "Add a person")),
    ],
  };
}
