// Enrollment always records through a kiosk's own microphone: a voice is
// recognized best on the device models it was enrolled on. This page shows
// the text to read, the same the kiosk shows (an Echo Dot has no screen),
// with the sentence to read filling as it is spoken, and follows the progress.
import { api, socket } from "../api.js";
import { card, h, icon, pageHead, row, toast } from "../ui.js";

const TARGET_S = 45;
// Why a kiosk couldn't start, by the code it sends back.
const KIOSK_ERRORS = {
  busy: "The kiosk is busy with a voice command or an alarm. Try again in a moment.",
  off: "Allow enrollment here is off on that kiosk.",
  no_mic: "The kiosk's microphone isn't available. Enrollment needs Voice Satellite's native runtime with wake word detection on.",
  muted: "The kiosk's microphone is muted.",
  lost: "The kiosk lost its connection to Ground Control.",
  stopped: "Stopped on the kiosk.",
};

const label = (k) => (k.model && k.model !== k.name ? `${k.name} (${k.model})` : k.name);

export async function render({ id, device }) {
  const [{ people }, { kiosks }] = await Promise.all([api("api/people"), api("api/kiosks")]);
  const existing = people.find((p) => p.id === id);
  const connected = kiosks.filter((k) => k.connected && k.access === "approved");
  const live = connected.filter((k) => k.enroll);
  const box = h("div", { class: "stack" });
  const home = (p) => (p ? `#/people/${encodeURIComponent(p.id)}` : "#/people");
  let stop = () => {};

  // ── Name and kiosk ──────────────────────────────────────────────────────
  function pickKiosk() {
    const head = pageHead(existing ? `Enroll ${existing.name}'s voice` : "Enroll a voice", { back: home(existing) });
    if (!live.length) {
      box.replaceChildren(head, card(h("div", { class: "empty" }, connected.length
        ? "No connected kiosk allows enrollment. Turn on Allow enrollment here on a kiosk under Settings > Ground Control > Voice Match."
        : "No kiosk is connected. A voice is recorded with a kiosk's own microphone.")));
      return;
    }
    const covered = new Set(existing?.models || []);
    const pick = live.find((k) => k.device_id === device) || live.find((k) => k.model && !covered.has(k.model)) || live[0];
    const name = h("input", { class: "fld", id: "name", placeholder: "Name", autocomplete: "off" });
    const where = h("select", { class: "fld", id: "where" }, live.map((k) => h("option", { value: k.device_id, selected: k === pick },
      `${label(k)}${k.model && covered.has(k.model) ? ", enrolled" : ""}`)));
    const start = h("button", { class: "btn fill", type: "button" }, "Start");
    start.addEventListener("click", async () => {
      let person = existing;
      if (!person) {
        if (!name.value.trim()) { name.focus(); return; }
        start.disabled = true;
        try { person = await api("api/people", { method: "POST", json: { name: name.value.trim() } }); }
        catch (err) { start.disabled = false; toast(err.message); return; }
      }
      read(person, live.find((k) => k.device_id === where.value));
    });
    box.replaceChildren(head, card(
      existing ? null : row("Name", { id: "name", control: name }),
      row("Record on", { id: "where", sub: "Enroll once on each device model", control: where,
        help: "The kiosk's own microphone records. A voice is recognized best on the device models it was enrolled on, since an Echo Show and an Echo Dot hear the same voice differently." }),
      row("Reading aloud", { sub: `About ${TARGET_S} seconds`, control: start })));
  }

  // ── Read aloud ──────────────────────────────────────────────────────────
  function read(person, kiosk) {
    const seconds = h("span", { class: "secs" }, "0 s");
    const ring = h("div", { class: "ring", role: "img", "aria-label": `0 of ${TARGET_S} seconds of speech` },
      h("div", { class: "ringin" }, seconds, h("span", { class: "of" }, `of ${TARGET_S} s`)));
    const status = h("span", { role: "status" }, `Starting on ${kiosk.name}`);
    const levels = Array(24).fill(4);
    const bars = h("div", { class: "level", "aria-hidden": "true" }, levels.map((v) => h("span", { style: { height: `${v}px` } })));
    const warn = h("div", { class: "aside", role: "status", hidden: true });
    // Ground Control paces the passage: which sentence to read and how much
    // of it was spoken, the same on the kiosk.
    const passage = h("div", { class: "passage" }, "Waiting for the kiosk");
    let sentences = [];
    let at = -1;
    const now = h("div", { class: "line" });
    const color = `color-mix(in srgb, ${person.color || "var(--fill)"} 32%, var(--surface))`;
    // The sentences read so far, the one to read on a line of its own, filling
    // as it is spoken, then the rest.
    const drawSentence = (index, fill) => {
      if (!sentences.length) return;
      if (index !== at) {
        at = index;
        now.textContent = sentences[at];
        passage.replaceChildren(at ? h("span", { class: "said" }, sentences.slice(0, at).join(" ")) : "", now,
          h("span", {}, sentences.slice(at + 1).join(" ")));
        // Only the passage scrolls, never the page under the reader.
        passage.scrollTo({ top: now.offsetTop - passage.offsetTop - (passage.clientHeight - now.offsetHeight) / 2, behavior: "smooth" });
      }
      const pct = Math.round(Math.min(1, fill) * 100);
      now.style.background = `linear-gradient(90deg, ${color} ${pct}%, var(--s2) ${pct}%)`;
    };
    const useText = (list) => {
      if (!Array.isArray(list) || !list.length) return;
      sentences = list;
      at = -1;
      drawSentence(0, 0);
    };
    const progress = (e) => {
      seconds.textContent = `${Math.floor(e.speech_s)} s`;
      const pct = Math.min(100, (e.speech_s / TARGET_S) * 100);
      ring.style.background = `conic-gradient(var(--fill) 0 ${pct}%, var(--s2) ${pct}% 100%)`;
      ring.setAttribute("aria-label", `${Math.floor(e.speech_s)} of ${TARGET_S} seconds of speech`);
      levels.push(Math.max(4, Math.min(32, (e.level + 60) * 0.65)));
      levels.shift();
      bars.replaceChildren(...levels.map((v) => h("span", { style: { height: `${v}px` } })));
      if (typeof e.sentence === "number") drawSentence(e.sentence, e.sentence_fill || 0);
      status.textContent = `Recording ${person.name} on ${kiosk.name}`;
    };
    const otherVoice = () => {
      warn.hidden = false;
      warn.replaceChildren(icon("warn", 18), `Another voice was heard at ${new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" })}. That part was left out.`);
    };
    let over = false;
    const finished = (e) => { if (over) return; over = true; stop(); done(person, kiosk, e); };
    const failed = (e) => { if (over) return; over = true; stop(); toast(KIOSK_ERRORS[e.code] || e.message || "Nothing was saved"); pickKiosk(); };

    // One socket for one recording. It must not come back on its own: that would start over.
    const events = socket("api/events", { type: "listen" });
    events.addEventListener("message", (m) => {
      const e = JSON.parse(m.data);
      if (e.person_id !== person.id) return;
      if (e.type === "enroll_start") useText(e.passage);
      if (e.type === "enroll_progress") progress(e);
      if (e.type === "enroll_other_voice") otherVoice();
      if (e.type === "enroll_saved") finished(e);
      if (e.type === "enroll_error") failed(e);
    });
    events.addEventListener("open", () => api(`api/kiosks/${encodeURIComponent(kiosk.device_id)}/enroll`, {
      method: "POST", json: { person_id: person.id, target_s: TARGET_S },
    }).then(() => { status.textContent = `Read near ${kiosk.name}`; }).catch((err) => failed(err)));
    stop = () => events.close();

    const reminder = (ico, text) => h("span", {}, icon(ico, 20), text);
    box.replaceChildren(
      pageHead("Read this aloud", { back: home(person), sub: status, actions: h("a", { class: "btn out", href: home(person) }, "Cancel") }),
      h("div", { class: "card record" }, passage, h("div", { class: "meter" }, ring, bars)), warn,
      h("div", { class: "reminders" }, reminder("walk", "Walk around the room"), reminder("turn", "Face away now and then"), reminder("mic", "Use your normal voice")));
  }

  // ── Done ────────────────────────────────────────────────────────────────
  async function done(person, kiosk, e) {
    let next = null;
    try {
      const [{ kiosks: all }, { people: now }] = await Promise.all([api("api/kiosks"), api("api/people")]);
      const covered = new Set(now.find((p) => p.id === person.id)?.models || []);
      next = all.find((k) => k.connected && k.access === "approved" && k.enroll && k.model && !covered.has(k.model));
    } catch { /* the recording is saved, only the next kiosk is unknown */ }
    box.replaceChildren(
      pageHead(`${person.name} is enrolled on ${kiosk.name}`, { back: home(person) }),
      card(row(`${e.added_s} s of speech added`, { sub: `${e.speech_s} s in total` }),
        e.dropped_s ? row(`${e.dropped_s} s left out`, { sub: "It sounded like someone else" }) : null,
        next ? row(`Next: ${next.name}`, { sub: `Not enrolled on ${next.model} yet`,
          control: h("a", { class: "btn out", href: `#/enroll/${person.id}/${encodeURIComponent(next.device_id)}` }, "Enroll") }) : null),
      h("div", { class: "ctl" }, h("a", { class: "btn fill", href: home(person) }, "Done")));
  }

  pickKiosk();
  return { title: existing ? `Enroll ${existing.name}` : "Enroll", nodes: box, cleanup: () => stop() };
}
