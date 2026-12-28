// One vision session: what the camera saw, what the kiosk did and how long it took.
import { audioUrl } from "../api.js";
import { chip, disc, fold, h, menu, pageHead, plural, secs, section } from "../ui.js";

const FRAMES = 8;
// Looks further apart than this don't belong to the same stretch.
const GAP_S = 2.5;

const ENDS = {
  idle: "Ended when nothing was seen for 10 s",
  closed: "Ended when the kiosk's camera stopped",
  long: "Went on in a new session after 30 minutes",
};

const REASONS = {
  first: "First look", facing: "Looking at the kiosk", reading: "New finger reading", last: "Last look", look: "Look",
  gesture: "Gesture", screensaver_dismissed: "Screensaver dismissed", face_light: "Face light on",
};

/** A face looking at the kiosk, on a frame: green, like a connected kiosk. */
const FACING = "#4f9a55";

/** The session's models: "Accurate models", or which feature used which when they differ. */
const modelsText = (record) => {
  const label = (k) => (k === "accurate" ? "Accurate" : "Light");
  if (!record.models) return `${label(record.model)} models`;
  const names = { face: "Face Detection", hands: "Hand Gestures", recognition: "Face Recognition" };
  const by = {};
  for (const f of ["face", "hands", "recognition"]) {
    const k = record.models[f];
    if (k) (by[k] = by[k] || []).push(names[f]);
  }
  const and = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0]);
  return Object.entries(by).map(([k, fs]) => `${label(k)} ${and(fs)}`).join(", ");
};

const OUTCOMES = ["screensaver_dismissed", "screensaver_postponed", "gesture", "pin_skipped", "lockdown_off", "lockdown_on", "face_light"];

function outcomeLabel(e) {
  if (e.type === "gesture") return `${fingers(e.fingers ?? 0)}${e.action ? ` → ${e.action}` : ""}`;
  if (e.type === "pin_skipped") return `${e.mode === "lockdown" ? "Lockdown" : "Kiosk"} PIN skipped`;
  if (e.type === "lockdown_off") return "Lockdown off";
  if (e.type === "lockdown_on") return "Lockdown on";
  if (e.type === "face_light") return "Face light on";
  return e.type === "screensaver_dismissed" ? "Screensaver dismissed" : "Screensaver postponed";
}

const ms = (v) => (v === null || v === undefined ? "" : `${Number(v).toFixed(v < 10 ? 1 : 0)} ms`);
const fingers = (n) => plural(n, "finger");

// ── Timeline ────────────────────────────────────────────────────────────

/** Looks in a row that saw the same thing as one stretch: { from, to, ...what }. */
function stretches(looks, total, what) {
  const out = [];
  looks.forEach((lk, i) => {
    const next = looks[i + 1]?.t ?? total;
    const to = Math.min(next, lk.t + GAP_S);
    const now = what(lk);
    const last = out[out.length - 1];
    if (!now) return;
    if (last && last.key === now.key && last.to >= lk.t) { last.to = to; last.text = now.text; }
    else out.push({ ...now, from: lk.t, to });
  });
  return out;
}

/** Call ``fit(width)`` once ``el`` is on screen and each time its width changes. */
function onWidth(el, fit) {
  let last = 0;
  new ResizeObserver(() => {
    const width = el.clientWidth;
    if (width && width !== last) { last = width; fit(width); }
  }).observe(el);
}

function spanLane(label, spans, total) {
  const track = h("div", { class: "spant" }, spans.map((s) => h("span", { class: `span ${s.cls}`, title: `${s.from.toFixed(1)} to ${s.to.toFixed(1)} s: ${s.text}`,
    style: { left: `${(s.from / total) * 100}%`, width: `${((s.to - s.from) / total) * 100}%` } }, h("b", {}, s.text))));
  // Words only where they fit. The others still have them on hover.
  onWidth(track, (width) => spans.forEach((s, i) => {
    const span = track.children[i];
    const b = span.firstChild;
    b.style.visibility = b.offsetWidth > span.clientWidth ? "hidden" : "";
    span.classList.toggle("thin", ((s.to - s.from) / total) * width < 3);
  }));
  return h("div", { class: "lane" }, h("span", { class: "lanel" }, label), track);
}

/** What the kiosk did, as labels at their times. A label that would run into
 * the one before it drops to a second row. */
function kioskLane(outcomes, total) {
  const track = h("div", { class: "pills" }, outcomes.map((e) => h("span", { class: `vpill ${e.type === "gesture" ? "g" : ""}`,
    title: `${e.t} s: ${outcomeLabel(e)}` }, outcomeLabel(e))));
  onWidth(track, (width) => {
    const ends = [-Infinity, -Infinity];
    outcomes.forEach((e, i) => {
      const pill = track.children[i];
      const w = pill.offsetWidth;
      let x = Math.max(0, Math.min((e.t / total) * width, width - w));
      let at = ends.findIndex((end) => x >= end + 6);
      if (at < 0) {
        at = ends[0] <= ends[1] ? 0 : 1;
        x = Math.max(0, Math.min(Math.max(x, ends[at] + 6), width - w));
      }
      ends[at] = x + w;
      pill.style.left = `${x}px`;
      pill.style.top = `${at * 32}px`;
    });
    track.classList.toggle("one", ends[1] === -Infinity);
  });
  return h("div", { class: "lane" }, h("span", { class: "lanel" }, "Kiosk"), track);
}

/** Hand readings the look before or after agrees with. One on its own is
 * most likely a hand moving between two shapes. */
function heldReadings(looks) {
  const hands = looks.filter((lk) => lk.want.includes("h"));
  return new Set(hands.filter((lk, i) => lk.hand && [hands[i - 1], hands[i + 1]].some((o) => o?.hand && o.hand.fingers === lk.hand.fingers)));
}

/** One lane with a mark at each look's time. */
function lane(label, looks, total, mark, tall = false) {
  return h("div", { class: `lane ${tall ? "tall" : ""}` }, h("span", { class: "lanel" }, label), h("div", { class: "lanet" }, looks.map((lk) => {
    const m = mark(lk);
    return m ? h("span", { class: `vm ${m.cls}`, title: m.title, style: { left: `${(lk.t / total) * 100}%`, ...m.style } }, m.text || null) : null;
  })));
}

/** Every look on its own, with how long it took. */
function everyLook(looks, total, held) {
  // A look's stages overlap, so newer looks carry their total.
  const gc = (lk) => lk.ms?.total ?? Object.values(lk.ms || {}).reduce((a, b) => a + b, 0);
  const top = Math.max(1, ...looks.map((lk) => Math.max(gc(lk), lk.rtt || 0)));
  const swatch = (background, text, opacity = 1) => h("span", {}, h("i", { class: "swb", style: { background, opacity } }), text);
  return [h("div", { class: "legend" }, swatch("var(--fill)", "Looking at the kiosk"), swatch("var(--other)", "Turned away"),
    swatch("var(--warn)", "Fingers, faded when uncertain"), swatch("var(--fill)", "Time each look took", 0.7)),
  h("div", { class: "lanes" },
    lane("Face", looks, total, (lk) => (lk.face
      ? { cls: lk.face.frontal ? "on" : "away", title: `${lk.t} s: ${plural(lk.face.count, "face")} ${lk.face.frontal ? "looking at the kiosk" : "turned away"}` }
      : lk.want.includes("f") ? { cls: "none", title: `${lk.t} s: no face` } : null)),
    lane("Hand", looks, total, (lk) => (lk.hand
      ? { cls: `hand ${held.has(lk) ? "" : "brief"}`, text: lk.hand.fingers ?? "",
        title: `${lk.t} s: ${lk.hand.gesture}${lk.hand.fingers != null ? `, ${fingers(lk.hand.fingers)}` : ""}${held.has(lk) ? "" : " (only on this look)"}` }
      : lk.want.includes("h") ? { cls: "none", title: `${lk.t} s: no hand` } : null)),
    lane("Time", looks, total, (lk) => ({ cls: "lat", title: `${lk.t} s: Ground Control ${ms(gc(lk))}${lk.rtt ? `, round trip ${ms(lk.rtt)}` : ""}`,
      style: { height: `${Math.max(2, (gc(lk) / top) * 44)}px`, "--rtt": `${lk.rtt ? Math.max(2, (lk.rtt / top) * 44) : 0}px` } }), true))];
}

function timeline(record, total) {
  const looks = record.looks || [];
  const events = record.events || [];
  const held = heldReadings(looks);
  const known = events.filter((e) => e.type === "recognized" && e.name && e.at_kiosk !== false);
  const face = stretches(looks.filter((lk) => lk.want.includes("f")), total, (lk) => {
    if (!lk.face) return null;
    if (!lk.face.frontal) return { key: "away", cls: "away", text: "Turned away" };
    const name = known.findLast((e) => e.t <= lk.t)?.name;
    return { key: "on", cls: "on", text: name || "Looking at the kiosk" };
  });
  const hand = stretches(looks.filter((lk) => lk.want.includes("h")), total, (lk) => {
    if (!lk.hand) return null;
    const n = held.has(lk) ? lk.hand.fingers : null;
    return { key: `h${n}`, cls: "hand", text: n != null ? fingers(n) : "Hand" };
  });
  const outcomes = events.filter((e) => OUTCOMES.includes(e.type));
  const all = h("div", {});
  const deep = looks.length ? fold("Every look", all) : null;
  // A long session has thousands of them, so they are only drawn once asked for.
  deep?.addEventListener("toggle", () => { if (deep.open && !all.children.length) all.append(...everyLook(looks, total, held)); });
  return h("div", { class: "card tl" },
    h("div", { class: "spans" }, spanLane("Face", face, total), looks.some((lk) => lk.want.includes("h")) ? spanLane("Hand", hand, total) : null,
      outcomes.length ? kioskLane(outcomes, total) : null),
    h("div", { class: "axis spanaxis" }, h("span", {}, "0 s"), h("span", {}, secs(total / 2)), h("span", {}, secs(total))), deep);
}

function steps(record) {
  const out = [];
  const events = record.events || [];
  // Sessions saved before readings needed two looks carry the reading on the hand step.
  const handAt = new Set(events.filter((e) => e.type === "hand" && e.gesture).map((e) => e.t));
  for (const e of events) {
    // A first face already looking at the kiosk, or a first hand already
    // with a count, is one step.
    if (e.type === "face" && e.frontal) continue;
    if (e.type === "fingers" && handAt.has(e.t)) continue;
    if (e.type === "face") out.push(["Face seen", e.frontal ? "Looking at the kiosk." : "Turned away from the kiosk.", e.t]);
    if (e.type === "facing") out.push(["Looking at the kiosk", `The face took ${Math.round(e.width * 100)}% of the frame's width.`, e.t]);
    if (e.type === "hand") {
      out.push(["Hand seen", e.gesture ? `Read as ${e.gesture}${e.fingers != null ? `, ${fingers(e.fingers)}` : ""}.` : "A hand came up in front of the kiosk.", e.t]);
    }
    if (e.type === "fingers") out.push([`${fingers(e.fingers)} read`, `Read as ${e.gesture} on two looks in a row.`, e.t]);
    if (e.type === "screensaver_dismissed") out.push(["Screensaver dismissed", "The kiosk woke the screen for the face looking at it.", e.t]);
    if (e.type === "screensaver_postponed") out.push(["Screensaver postponed", "Someone was still in front of the kiosk.", e.t]);
    if (e.type === "pin_skipped") {
      out.push([outcomeLabel(e), `${e.name || "A chosen person"} was recognized at the kiosk, so ${e.mode === "lockdown"
        ? "Lockdown Mode was turned off" : "the menu opened"} after the exit gesture without the PIN.`, e.t]);
    }
    if (e.type === "lockdown_off") out.push(["Lockdown off", `${e.name || "A chosen person"} was recognized at the kiosk, so Lockdown Mode was turned off.`, e.t]);
    if (e.type === "lockdown_on") out.push(["Lockdown on", "Nobody chosen was recognized for 10 seconds, so Lockdown Mode was turned on.", e.t]);
    if (e.type === "face_light") {
      out.push(["Face light on", `The face looking at the kiosk was too dark to recognize, so the kiosk turned on its ${
        e.light === "flashlight" ? "flashlight" : "screen light"}.`, e.t]);
    }
    if (e.type === "gesture") out.push([`${fingers(e.fingers ?? 0)} gesture`, e.action ? `${e.action}.` : "The kiosk ran the gesture's action.", e.t]);
    if (e.type === "recognized") out.push([`${e.name || "Someone"} recognized`, `Score ${e.score} against their enrolled face.${e.at_kiosk === false ? " They were in view while someone else was at the kiosk." : ""}`, e.t]);
    if (e.type === "end") out.push(["End", `${ENDS[e.reason] || "Ended"}.`, e.t]);
  }
  return out.sort((a, b) => a[2] - b[2]);
}

// ── Speed ───────────────────────────────────────────────────────────────

const TIMES = [
  ["ground_control", "Ground Control", "The whole look on Ground Control: reading the frame and running the models."],
  ["decode", "Reading the frame", "Decoding the JPEG and turning it upright."],
  ["face", "Face Detection", "The face model."],
  ["hands", "Hand Gestures", "The hand model."],
  ["recognize", "Face Recognition", "Lining the face up and the model that tells who it is."],
  ["encode", "Kiosk encoding", "The kiosk turning the camera frame into a JPEG."],
  ["round_trip", "Round trip", "The time from the kiosk sending a frame until its result comes back over the network."],
];

/** How long each gesture took: from the first look in a row that read its
 * finger count to the kiosk running its action (the hold time included). */
function gestureTimes(record) {
  const looks = (record.looks || []).filter((lk) => lk.want.includes("h"));
  return (record.events || []).filter((e) => e.type === "gesture").map((e) => {
    let first = null;
    for (let i = looks.length - 1; i >= 0; i--) {
      const lk = looks[i];
      if (lk.t > e.t) continue;
      if (lk.hand?.fingers !== e.fingers) break;
      first = lk.t;
    }
    return { e, s: first === null ? null : e.t - first };
  });
}

function speed(record) {
  const stats = record.stats || {};
  const t = stats.ms || {};
  const kept = TIMES.filter(([k]) => t[k]?.p50 != null);
  const gestures = gestureTimes(record);
  const took = gestures.find((g) => g.s !== null);
  const big = [[t.ground_control?.p50 != null ? ms(t.ground_control.p50) : null, "typical look"], [t.round_trip?.p50 != null ? ms(t.round_trip.p50) : null, "round trip"],
    [took ? `${took.s.toFixed(2)} s` : null, "hand to action"]].filter(([v]) => v);
  const lost = [stats.dropped ? `${plural(stats.dropped, "frame")} dropped for a newer one` : null,
    stats.failed ? `${plural(stats.failed, "frame")} that couldn't be read` : null].filter(Boolean);
  const table = h("table", { class: "mini" },
    h("thead", {}, h("tr", {}, ["Step", "Typical", "95%", "Slowest"].map((x) => h("th", { scope: "col" }, x)))),
    h("tbody", {}, kept.map(([k, label, about]) => h("tr", { title: about }, h("td", {}, label), [t[k].p50, t[k].p95, t[k].max].map((v) => h("td", {}, ms(v)))))));
  return section("Speed", h("div", { class: "card" },
    big.length ? h("div", { class: "stats spd" }, big.map(([v, label]) => h("div", { class: "stat" }, h("b", {}, v), h("span", {}, label))))
      : h("div", { class: "empty" }, "No times for this session."),
    gestures.length > 1 || gestures.some((g) => g.s === null) ? gestures.map(({ e, s }) => h("div", { class: "row slim nowrap" }, h("div", { class: "grow" }, h("div", { class: "rt" }, outcomeLabel(e)),
      s === null ? h("div", { class: "rd" }, "Read on the kiosk with its own model") : null), s === null ? null : h("span", { class: "val" }, `${s.toFixed(2)} s`))) : null,
    kept.length ? fold("Time for each step", table) : null,
    h("div", { class: "row slim" }, h("div", { class: "rd" }, `${plural(stats.looks ?? 0, "look")}, ${stats.face_looks ?? 0} for faces and ${stats.hand_looks ?? 0} for hands. ${
      lost.length ? `${lost.join(" and ")}.` : "No frames lost."}`))),
  { help: ["Typical look: how long Ground Control took to read a frame and run the models.", "Round trip: from the kiosk sending a frame until its result came back.",
    "Hand to action: from the first look that read the finger count until the action ran, with the gesture's hold time."] });
}

/** A kept frame, upright, with the faces and the hand drawn on it. */
function frame(id, f, styles) {
  const canvas = h("canvas", { role: "img", "aria-label": `${REASONS[f.reason] || "Look"} at ${f.t} s` });
  audioUrl(`api/sessions/${id}/frames/${f.n}`).then((url) => {
    const img = new Image();
    img.onload = () => {
      const turn = ((f.rotation || 0) % 360 + 360) % 360;
      const side = turn === 90 || turn === 270;
      const w = side ? img.height : img.width;
      const ht = side ? img.width : img.height;
      canvas.width = w;
      canvas.height = ht;
      const c = canvas.getContext("2d");
      c.save();
      c.translate(w / 2, ht / 2);
      c.rotate((turn * Math.PI) / 180);
      c.drawImage(img, -img.width / 2, -img.height / 2);
      c.restore();
      c.lineWidth = Math.max(2, w / 220);
      c.font = `600 ${Math.max(14, w / 30)}px system-ui, sans-serif`;
      for (const [x, y, bw, bh, frontal] of f.faces || []) {
        c.strokeStyle = frontal ? FACING : styles.other;
        c.strokeRect(x * w, y * ht, bw * w, bh * ht);
      }
      if (f.hand) {
        const [x, y, bw, bh, n] = f.hand;
        c.strokeStyle = styles.warn;
        c.strokeRect(x * w, y * ht, bw * w, bh * ht);
        if (n != null) {
          c.fillStyle = styles.warn;
          c.fillText(String(n), x * w, Math.max(16, y * ht - 6));
        }
      }
      URL.revokeObjectURL(url);
    };
    img.src = url;
  }).catch(() => canvas.replaceWith(h("div", { class: "empty" }, "This frame is gone.")));
  return h("figure", { class: "frame" }, canvas,
    h("figcaption", {}, h("span", {}, REASONS[f.reason] || "Look"), h("span", {}, `${Number(f.t).toFixed(1)} s`)));
}

/** The kept frames, the first few at once and the rest when asked for. */
function framesCard(record) {
  const frames = record.frames || [];
  if (!frames.length) return section("Frames", h("div", { class: "card" }, h("div", { class: "empty" }, "No frames were kept for this session.")), { help: "Keep frames is under Settings > Vision Match." });
  const css = getComputedStyle(document.documentElement);
  const styles = { other: css.getPropertyValue("--other").trim(), warn: css.getPropertyValue("--warn").trim() };
  const some = frames.length > FRAMES + 2 ? frames.slice(0, FRAMES) : frames;
  const grid = h("div", { class: "frames" }, some.map((f) => frame(record.id, f, styles)));
  if (some.length < frames.length) {
    const more = h("button", { class: "more", type: "button", onclick: () => more.replaceWith(...frames.slice(FRAMES).map((f) => frame(record.id, f, styles))) }, `Show all ${frames.length} frames`);
    grid.append(more);
  }
  return section("Frames", grid, { help: "Faces looking at the kiosk are outlined in green, faces turned away in gray and the hand in amber with its finger count." });
}

export async function renderVision(record, people, { startedAt, stepList, downloadButton, deleteItem }) {
  const stats = record.stats || {};
  const total = Math.max(0.5, stats.duration_s || 0);
  const where = record.device_name || record.device_id || "Unknown kiosk";
  const seen = (record.people || []).map((p) => people.find((x) => x.id === p.id) || p);
  const who = seen.length ? seen[0].name : "Vision";
  const lines = [["Models", modelsText(record)], ["Runs on", record.on_gpu ? "GPU" : "CPU"],
    ["Recognized", seen.length ? seen.map((p, i) => [i ? ", " : null, h("a", { href: `#/people/${p.id}` }, p.name)]) : null],
    ["Continues", record.continues ? h("a", { href: `#/sessions/${record.continues}` }, "The session before this one") : null]].filter(([, v]) => v);
  return {
    title: `${who} on ${where}`,
    nodes: [
      pageHead(`${who} on ${where}`, { back: "#/sessions", lead: seen.length ? disc(seen[0], "mid") : null, sub: `${startedAt(record.started)}, ${secs(stats.duration_s)}`,
        actions: [downloadButton(record.id), menu([deleteItem(record.id, "Its frames are deleted too.")])] }),
      record.summary?.length ? h("div", { class: "chips" }, record.summary.map((w) => chip(w, /dismissed|→/.test(w) ? "c-ok" : "c-info"))) : null,
      framesCard(record),
      section("Timeline", timeline(record, total)),
      h("div", { class: "cols" }, section("What happened", stepList(steps(record))),
        h("div", { class: "stack" }, speed(record),
          section("Details", h("div", { class: "card" }, h("dl", { class: "facts" }, lines.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))))))),
    ],
  };
}
