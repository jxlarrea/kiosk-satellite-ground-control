// One voice session: what was said, what was heard and what Ground Control made of it.
import { api, audioBytes, audioUrl, fileUrl } from "../api.js";
import { loudness } from "../loudness.js";
import { analyze, draw } from "../spectrogram.js";
import { answersLabel, ask, card, chip, clock, disc, download, firstOf, fold, h, icon, menu, modeLabel, outcome, outcomeChip, pageHead, plural, section, secs, tip, toast } from "../ui.js";
import { renderVision } from "./vision_session.js";

const BARS = 104;

function pcm(buffer) {
  // Our WAVs are 16 kHz mono PCM16 with a 44-byte header.
  return new Int16Array(buffer.slice(44));
}

/** Follow mode: the stretches that went to the assistant in the speaker's
 * color, everything left out in the other voice's. */
function followWave(samples, total, released, color) {
  const per = Math.max(1, Math.floor(samples.length / BARS));
  const bars = [];
  for (let i = 0; i < BARS; i++) {
    let peak = 0;
    for (let j = i * per; j < Math.min(samples.length, (i + 1) * per); j++) peak = Math.max(peak, Math.abs(samples[j]));
    const t = ((i + 0.5) / BARS) * total;
    const sent = released.some(([a, b]) => t >= a && t < b);
    bars.push(h("span", { style: { height: `${Math.max(3, Math.round((peak / 32768) * 84))}px`,
      background: sent ? color : "var(--other)", opacity: sent ? 1 : 0.45 } }));
  }
  return bars;
}

function waveform(samples, total, events, color) {
  const start = events.find((e) => e.type === "speech_start")?.t ?? 0;
  const cut = events.find((e) => e.type === "other_voice")?.cut;
  const end = events.find((e) => e.type === "end_of_speech")?.t;
  const per = Math.max(1, Math.floor(samples.length / BARS));
  const bars = [];
  for (let i = 0; i < BARS; i++) {
    let peak = 0;
    for (let j = i * per; j < Math.min(samples.length, (i + 1) * per); j++) peak = Math.max(peak, Math.abs(samples[j]));
    const t = ((i + 0.5) / BARS) * total;
    let c = color, o = 1;
    if (t < start) o = 0.55;
    if (cut !== undefined && t >= cut) c = "var(--other)";
    if (end !== undefined && t > end) o = 0.3;
    bars.push(h("span", { style: { height: `${Math.max(3, Math.round((peak / 32768) * 84))}px`, background: c, opacity: o } }));
  }
  return bars;
}

// What each point on the chart is. Who is speaking is judged against the
// Recognized line, whether it is still the user's voice against Other voice.
const POINT = {
  anchor: "The wake word: who said it",
  identify: "Who is speaking",
  check: "Still the user's voice",
  word: "Still the user's voice",
};

/** Every voice check of the session against the two thresholds. */
function scores(record, total, color) {
  const all = (record.timeline || []).filter((p) => p.t !== undefined && p.score !== undefined && p.kind !== "face"
    && (record.mode === "follow" || p.turn === 0 || p.turn === undefined));
  const pts = all.map((p) => {
    const who = p.kind === "anchor" || p.kind === "identify";
    const label = p.kind === "identify" && p.isolated ? "Who is speaking, scored on the command after Isolation"
      : p.kind === "identify" && p.room ? "Who is speaking, scored on the turn and the room around it"
      : p.kind === "identify" && p.wake_word ? "Who is speaking, scored on the wake word and the command"
      : p.kind === "check" && p.low ? "Not the user's voice" : POINT[p.kind] || "Check";
    const raw = p.raw_score !== undefined && p.raw_score !== p.score ? ` (raw ${p.raw_score})` : "";
    return h("span", { class: `pt ${who ? "who" : ""}`, title: `${label} at ${p.t} s: ${p.score}${raw}`, style: {
      left: `${(p.t / total) * 100}%`, bottom: `${Math.max(0, Math.min(1, p.score)) * 100}%`,
      background: p.kind === "check" && p.low ? "var(--error)" : who ? "var(--primary)" : color } });
  });
  const line = (v, label, under) => h("div", { class: "thr", style: { bottom: `${v * 100}%` } }, h("span", { class: `thrlbl ${under ? "under" : ""}` }, `${label} ${v}`));
  const key = (cls, background, text) => h("span", {}, h("span", { class: `pt key ${cls}`, style: { background } }), text);
  const shown = new Set(all.map((p) => (p.kind === "anchor" || p.kind === "identify" ? "who" : p.kind === "check" && p.low ? "low" : "same")));
  return [
    h("div", { class: "chart", role: "img", "aria-label": `${plural(all.length, "voice check")} over the session` },
      line(record.threshold, "Recognized"), line(record.other_threshold, "Other voice", true), pts),
    axis(total),
    h("div", { class: "legend" }, shown.has("who") ? key("who", "var(--primary)", "Who is speaking") : null,
      shown.has("same") ? key("", color, "Still the user's voice") : null, shown.has("low") ? key("", "var(--error)", "Not the user, left out") : null)];
}

const axis = (total) => h("div", { class: "axis" }, h("span", {}, "0 s"), h("span", {}, secs(total / 2)), h("span", {}, secs(total)));

/** The words that went both ways, as the kiosk reported them. */
function conversation(record, person) {
  const said = (record.signals || []).filter((s) => (s.name === "transcript" || s.name === "answer_text") && s.text).sort((a, b) => a.t - b.t);
  if (!said.length) return null;
  return h("div", { class: "card pad talk" }, said.map((s) => (s.name === "transcript"
    ? h("div", { class: "say" }, disc(person, "sm"), h("p", {}, s.text))
    : h("div", { class: "say them" }, h("span", { class: "disc sm unk", title: "The assistant" }, icon("mark", 19)), h("p", {}, s.text)))));
}

// What a kiosk can say about itself as a session starts (the record's `kiosk`), and how each is shown.
const FACTS = {
  device: ["Device", (v) => String(v)],
  app_version: ["Kiosk Satellite", (v) => String(v)],
  echo_cancellation: ["Echo cancellation", (v) => ({ ks_aec: "KS-AEC", gtcrn: "GTCRN", aec3: "AEC3", auto: "Automatic", off: "Off" })[v] || String(v)],
  noise_suppression: ["Noise suppression", (v) => (v ? "On" : "Off")],
  gain_db: ["Microphone gain", (v) => `${v} dB`],
  talk_over: ["Talk over answers", (v) => (v ? "On" : "Off")],
};
// Why a kiosk closed a session (the record's `ended_by`).
const ENDED = {
  done: "The turn or the answer was over.",
  silence: "Nobody spoke for the time set in Kiosk Satellite.",
  stopped: "It was closed at the kiosk.",
  goodbye: "The assistant ended the conversation.",
  timeout: "The conversation reached its length limit.",
  closed: "The assistant's service closed the conversation.",
  error: "Something failed at the kiosk or the assistant.",
  lost: "The connection to Home Assistant was lost.",
  rejected: "Ground Control turned the voice away.",
};
const spaced = (name) => String(name).replaceAll("_", " ");

/** The stretches where the assistant's voice played on the kiosk, from its answer_start and answer_end signals. */
function answers(record, total) {
  const out = [];
  let from = null;
  for (const s of [...(record.signals || [])].sort((a, b) => a.t - b.t)) {
    if (s.name === "answer_start" && from === null) from = s.t;
    if (s.name === "answer_end" && from !== null) { out.push([from, s.t]); from = null; }
  }
  if (from !== null) out.push([from, total]);
  return out.filter(([a, b]) => b > a);
}

/** What the kiosk said happened during the session, as steps. A signal this version doesn't know is shown as it came. */
function signalSteps(record, total) {
  const ends = (record.events || []).filter((e) => e.type === "turn_end").map((e) => e.t);
  const out = [];
  for (const s of record.signals || []) {
    const more = Object.entries(s).filter(([k]) => k !== "t" && k !== "name").map(([k, v]) => `${spaced(k)}: ${v}`).join(", ");
    if (s.name === "response_start") {
      const after = ends.filter((t) => t <= s.t).pop();
      out.push(["The assistant started on its answer", after !== undefined ? `${(s.t - after).toFixed(2)} s after the user stopped talking.` : "Before anyone had finished a turn.", s.t]);
    } else if (s.name === "answer_start") {
      out.push(["The assistant started talking", "The kiosk played the answer from here. Some of its sound can reach the microphone.", s.t]);
    } else if (s.name === "answer_end") {
      const heard = typeof s.heard_ms === "number" ? ` after ${(s.heard_ms / 1000).toFixed(1)} s of it` : "";
      out.push(["The assistant stopped talking", s.reason === "interrupted" ? `The user talked over the answer${heard}.`
        : s.reason === "stopped" ? "The answer was stopped." : s.reason === "finished" ? "The answer played to its end." : more || "The answer ended.", s.t]);
    } else if (s.name === "transcript" && s.text) {
      out.push(["What the assistant heard", `"${s.text}"`, s.t]);
    } else if (s.name === "answer_text" && s.text) {
      out.push(["What the assistant answered", `"${s.text}"`, s.t]);
    } else {
      out.push([`Kiosk: ${spaced(s.name)}`, more || "Reported by the kiosk.", s.t]);
    }
  }
  if (record.ended_by) out.push(["The kiosk closed the session", ENDED[record.ended_by] || `Reason: ${spaced(record.ended_by)}.`, total]);
  return out;
}

function steps(record) {
  // The end of the wake word first: the user's own first word can start right at it.
  const out = (record.timeline || []).filter((p) => p.kind === "wake_word").map((p) => wakeWordStep(p, record.wake?.wake_word));
  out.push(...signalSteps(record, record.stats?.audio_s || 0));
  out.push(...(record.followups || []).map((t) => ["Follow-up", "The assistant asked something and the user answered. This part is the answer.", t]));
  for (const e of record.events || []) {
    if (e.type === "speech_start") out.push(["Speech started", "The voice check starts here.", e.t]);
    if (e.type === "speaker" && e.name) {
      const both = (record.timeline || []).some((p) => p.kind === "identify" && p.wake_word && p.score === e.score);
      const isolated = (record.timeline || []).some((p) => p.kind === "identify" && p.isolated && p.score === e.score);
      const calibrated = (record.timeline || []).find((p) => (p.kind === "anchor" || p.kind === "identify") && p.score === e.score && p.raw_score !== undefined && p.raw_score !== p.score);
      const rawNote = calibrated ? ` Calibrated against the reference cohort from ${calibrated.raw_score}.` : "";
      out.push([`${e.name} recognized`, e.by === "only_person" ? "The only person enrolled. There was no voice to compare."
        : e.by === "conversation" ? "Recognized earlier in this conversation. Only their voice goes on."
        : e.by === "face" ? `Score ${e.score} is under the threshold. ${e.name}'s face was recognized at the kiosk, so the voice was taken for them.${rawNote}`
        : isolated ? `Score ${e.score} on the command after Isolation. With another voice over it, the command as the kiosk heard it was under the threshold.${rawNote}`
        : both ? `Score ${e.score} from the wake word and the command together. The command alone was too short.${rawNote}` : `Score ${e.score}.${rawNote}`, e.t]);
    }
    if (e.type === "speaker" && !e.name && e.by === "answer") {
      out.push(["Short answer taken", `The answer was scored together with the room around it: ${e.score} against the closest of the people this kiosk answers. With no wake word, an answer this short needs ${e.line}. It is too short to say who is speaking.`, e.t]);
    } else if (e.type === "speaker" && !e.name) {
      const calibrated = (record.timeline || []).find((p) => (p.kind === "anchor" || p.kind === "identify") && p.score === e.score && p.raw_score !== undefined && p.raw_score !== p.score);
      const rawNote = calibrated ? ` (calibrated from ${calibrated.raw_score})` : "";
      out.push(["Unknown voice", `The best score of ${e.score}${rawNote} is under the threshold.`, e.t]);
    }
    if (e.type === "other_voice" && record.mode === "follow") {
      out.push(["Another voice left out", "It never reached the assistant.", e.t]);
    } else if (e.type === "other_voice") {
      out.push(["Speaker's last word", "Everything after it was left out.", e.cut]);
      out.push(["Another voice", `Two checks in a row under ${record.other_threshold}.`, e.t]);
    }
    if (e.type === "turn_start") out.push([e.turn > 1 ? `Turn ${e.turn}` : "The user started talking", "What they say goes to the assistant.", e.t]);
    if (e.type === "turn_end") out.push(["The user stopped", `${e.speech_s ?? 0} s of speech. The command ended here.`, e.t]);
    // A session saved by Ground Control 2026.12.4 to 2026.12.7, whose Wake Word Verifier stopped it.
    if (e.type === "rejected" && e.reason === "wake_word") out.push(["False positive", "The Wake Word Verifier of an earlier Ground Control found that the wake word wasn't said and stopped the session.", e.t]);
    else if (e.type === "rejected") out.push(["Rejected", "This kiosk answers enrolled voices only.", e.t]);
    if (e.type === "end_of_speech" && e.reason === "silence") out.push(["Speaker stopped", "Silence after the speech.", e.t]);
  }
  for (const p of record.timeline || []) {
    if (p.kind === "voices" && p.kept_out) out.push(["Another voice kept out", `Speech here could have started a new turn by the voiceprint alone. Compared with the voices of this session, it was closer to the other voice heard in it (${p.other}) than to the user as heard in it (${p.user}), so no turn started.`, p.t]);
    if (p.kind === "judged" && p.unheard) { out.push(["Another voice left out", "Speech here was held as a possible turn. Its voice checks were closer to the other voice heard in this session than to the user, so Isolation was not run on it and nothing went to the assistant.", p.t]); continue; }
    if (p.kind === "judged" && p.left_out) { out.push(["Another voice left out", `Speech here was held as a possible turn and scored ${p.score} as a whole, under the ${p.line} it needs. Nothing went to the assistant.`, p.t]); continue; }
    if (p.kind === "isolated" && p.opening && p.left_out) {
      out.push(["Another voice left out", `Isolation reduced this clip by ${Math.abs(p.kept_db)} dB. Without the wake word, the clip scored ${p.score}, below ${p.line}. The stream stayed open for the command.`, p.t]);
      continue;
    }
    if (p.kind === "isolated" && p.left_out) { out.push(["Another voice left out", p.kept_db != null
      ? `Speech here was held as a possible turn. Isolation found none of the user's voice in it and returned it ${Math.abs(p.kept_db)} dB quieter. As a whole it scored ${p.score}, under the ${p.line} it needs. Nothing went to the assistant.`
      : `Speech here was held as a possible turn. What Isolation returned for it was not closer to the user than to the other voice heard in this session by the ${p.line} it needs (${p.score}). Nothing went to the assistant.`, p.t]); continue; }
    if (p.kind === "isolated" && p.failed) out.push(["Isolation not used", `The GPU didn't answer, so this part went to the assistant as Trimming left it, with other voices still under the user's words. Ground Control starts Isolation on the GPU again for the next command.`, p.t]);
    else if (p.kind === "isolated" && p.skipped) out.push(["Isolation not used", `Isolation returned this part ${Math.abs(p.kept_db)} dB quieter, as if the user wasn't talking in it. It went to the assistant as Trimming left it, with other voices still under the user's words. Isolation took ${p.ms} ms.`, p.t]);
    else if (p.kind === "isolated") {
      const muted = p.muted_s ? ` Muted ${p.muted_s} s of background audio before the first word.` : "";
      const after = p.muted_after_s ? ` Muted ${p.muted_after_s} s of background audio after the last word.` : "";
      const ending = p.ending_retry ? " A second pass with less background audio preserved a clearer ending." : "";
      out.push(["Isolation", `Processed the command in ${p.ms} ms.${muted}${after}${ending}`, p.t]);
    }
    if (p.kind === "loudness") {
      out.push(["Speech level", p.gain_db > 0
        ? `Quiet speech was raised by +${num(p.gain_db)} dB (${num(p.from_db)} to ${num(p.to_db)} dBFS) while pauses stayed at their original level.`
        : `Speech was already at ${num(p.from_db)} dBFS${p.peak_db !== undefined ? ` (peak ${num(p.peak_db)} dBFS)` : ""}, so no boost was needed.`, p.t]);
    }
  }
  return out.sort((a, b) => a[2] - b[2]);
}

/** What the Wake Word Aligner found at the start of the stream and what was done with it. */
function wakeWordStep(p, word) {
  const name = word ? `"${word}"` : "the wake word";
  const title = "Wake Word Aligner";
  if (!p.found) return [title, `The end of ${name} wasn't clear enough to tell from the command, so nothing was left out.`, 0];
  if (p.from_clip_s) return [title, `The command began ${Number(p.from_clip_s).toFixed(2)} s before its audio did, right after ${name}. That start was taken from the wake word's recording and put in front, so the first word is whole. Finding it took ${p.ms} ms.`, 0];
  if (!p.t) return [title, `${name[0].toUpperCase()}${name.slice(1)} was over before the command's audio started. Nothing to leave out.`, 0];
  const how = p.rule === "pause" ? "The user paused after it." : "The command started right after it.";
  return [title, `The first ${Number(p.t).toFixed(2)} s was still ${name} and was left out. Finding it took ${p.ms} ms. ${how}`, p.t];
}

/** A recording to play with its spectrogram, which ``analysis`` draws. */
function player(path, title, length, note = null) {
  const audio = new Audio();
  const btn = h("button", { class: "play", type: "button", "aria-label": `Play ${title.toLowerCase()}` }, icon("play", 20));
  const head = h("div", { class: "ph" });
  const canvas = h("canvas", { role: "img", "aria-label": `Spectrogram of ${title.toLowerCase()}` });
  const info = { path, title, audio, canvas, spec: h("div", { class: "spec" }, canvas, head), at: null };
  const show = (on) => {
    btn.replaceChildren(icon(on ? "pause" : "play", 20));
    btn.setAttribute("aria-label", `${on ? "Pause" : "Play"} ${title.toLowerCase()}`);
  };
  // A line on the spectrogram follows playback.
  const follow = () => {
    if (audio.duration) head.style.left = `${(info.at ? info.at(audio.currentTime) : audio.currentTime / audio.duration) * 100}%`;
    if (!audio.paused) requestAnimationFrame(follow);
  };
  btn.addEventListener("click", async () => {
    if (!audio.src) {
      try {
        // The spectrogram's copy when it is here, else a download.
        audio.src = info.buf ? URL.createObjectURL(new Blob([info.buf], { type: "audio/wav" })) : await audioUrl(path);
      } catch { toast("That audio wasn't kept"); return; }
    }
    if (audio.paused) { audio.play().catch(() => show(false)); show(true); info.spec.classList.add("on"); requestAnimationFrame(follow); }
    else { audio.pause(); show(false); }
  });
  audio.addEventListener("ended", () => { show(false); info.spec.classList.remove("on"); });
  info.row = h("div", { class: "row nowrap audio" }, btn, h("div", { class: "grow" },
    h("div", { class: "ahead" }, h("span", { class: "rt" }, title), h("span", { class: "val" }, length)), note ? h("div", { class: "rd" }, note) : null, info.spec));
  return info;
}

// Keep the original stream for playback. Exclude the inserted silence only
// when lining up the spectrogram and its playhead with the microphone.
function withoutPadding(all, padding) {
  if (!padding.length) return all;
  const out = new Int16Array(all.length);
  let from = 0, to = 0;
  for (const [start, length] of padding) {
    out.set(all.subarray(from, start), to);
    to += start - from;
    from = start + length;
  }
  out.set(all.subarray(from), to);
  return out.subarray(0, to + all.length - from);
}

function speechTime(t, padding) {
  const sample = t * 16000;
  let skipped = 0;
  for (const [start, length] of padding) {
    if (sample <= start) break;
    skipped += Math.min(sample - start, length);
  }
  return (sample - skipped) / 16000;
}

/** What went to the assistant, put back where it was in what the kiosk heard,
 * with silence for what was left out, when the pieces add up to it. ``lead``:
 * seconds of silence at the start of it that the kiosk never sent. */
function placed(all, released, total, lead = 0) {
  const samples = all.subarray(Math.round(lead * 16000));
  const sum = released.reduce((n, [a, b]) => n + (b - a), 0);
  if (!released.length || Math.abs(sum * 16000 - samples.length) > 800) return all;
  const out = new Int16Array(Math.round(total * 16000));
  let from = 0;
  for (const [a, b] of released) {
    const n = Math.round((b - a) * 16000);
    out.set(samples.subarray(from, from + n).subarray(0, Math.max(0, out.length - Math.round(a * 16000))), Math.round(a * 16000));
    from += n;
  }
  return out;
}

/** Where ``t`` seconds into the sent audio was in what the kiosk heard. */
function heardAt(t, released, lead = 0) {
  t = Math.max(0, t - lead);
  for (const [a, b] of released) {
    if (t <= b - a) return a + t;
    t -= b - a;
  }
  return released.length ? released[released.length - 1][1] : 0;
}

// The levels under the recordings and what each means.
const LEVELS = [
  ["over", "Speech over noise", "dB", "How far the speech stood over the noise floor. The higher it is, the clearer the voice was over the room."],
  ["peak", "Peak", "dBFS", "The loudest single sample. At 0 dBFS the audio clipped, which distorts it."],
  ["speech", "Speech", "dBFS", "How loud the voice was: the average of the 10 loudest 20 ms stretches."],
  ["average", "Average", "dBFS", "The level across the whole recording, speech and pauses together. Silence put in for what was left out doesn't count."],
  ["floor", "Noise floor", "dBFS", "How loud it was between words: the room, a TV, a fan. It's the level 20% of the way up from the quietest 20 ms stretches."],
];

// One decimal, with a real minus sign and no minus on a zero.
function num(v) {
  const r = Math.round(v * 10) / 10;
  return r < 0 ? `\u2212${(-r).toFixed(1)}` : r.toFixed(1);
}

/** Draw each recording's spectrogram, all against the loudest sound the kiosk heard, so
 * what was left out or removed shows up dark. Returns their levels side by side. */
async function analysis(rows, raw) {
  const got = await Promise.all(rows.map((r) => (r.path.endsWith("/audio/raw") && raw ? raw : audioBytes(r.path)).then((buf) => {
    r.buf = buf;
    // The levels of the audio itself, not of the silence it's placed in.
    return { r, l: loudness(pcm(buf)), a: analyze(r.place ? r.place(pcm(buf)) : pcm(buf)) };
  }).catch(() => null)));
  const kept = got.filter(Boolean);
  const top = Math.max(-Infinity, ...kept.map((x) => x.a.max));
  const drawn = Number.isFinite(top) ? kept : [];
  for (const { r, a } of drawn) draw(r.canvas, a, top);
  // No strip for a recording that wasn't kept.
  for (const r of rows) if (!drawn.some((x) => x.r === r)) r.spec.remove();
  const cols = kept.filter((x) => x.l);
  const cell = (key, unit, l) => h("td", { class: key === "peak" && l.clipped ? "bad" : "" },
    `${key === "over" && Math.round(l.over * 10) > 0 ? "+" : ""}${num(l[key])} ${unit}`, key === "peak" && l.clipped ? ", clipped" : null);
  if (!cols.length) return null;
  return h("table", { class: "mini levels" },
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Levels ", tip("the levels", [...LEVELS.map(([, label, , about]) => `${label}: ${about}`),
      "dBFS counts down from 0, the loudest a recording can be."])), cols.map(({ r }) => h("th", { scope: "col" }, r.short)))),
    h("tbody", {}, LEVELS.map(([key, label, unit]) => h("tr", {}, h("td", {}, label), cols.map(({ l }) => cell(key, unit, l))))));
}

// How a turn started, when it wasn't a wake word.
// ask_question and start_conversation reach a kiosk the same way. It says
// which one as soon as Home Assistant's pipeline starts. A session that only
// says "question" never got that far and shows neither.
const STARTED = {
  ask_question: "Ask Question", start_conversation: "Start Conversation", follow_up: "Follow-up", manual: "Started by hand",
};

const ENGINES = { vswakeword: "vsWakeWord", microwakeword: "microWakeWord", openwakeword: "openWakeWord", pryon: "Amazon" };

/** The session's setup and numbers, a line each. */
function details(record, people) {
  const stats = record.stats || {}, wake = record.wake || {};
  const engine = wake.wake_word_engine ? ENGINES[wake.wake_word_engine.toLowerCase()] || wake.wake_word_engine : null;
  const lines = [
    ["Result", outcome(stats)],
    ["Wake word", [wake.wake_word, engine].filter(Boolean).join(", "), wake.wake_word_model],
    ["Assistant", wake.assistant ? (wake.assistant === "realtime" ? "Realtime" : "Assist pipeline") : null],
    ["Started by", STARTED[wake.interaction]],
    ["Talk right after the wake word", wake.seamless ? "On" : null],
    ["Answers", answersLabel(record, people)],
    ["Mode", modeLabel(record.mode, record.trimming)],
    ["Speaker model", record.model === "light" ? "Light" : "Accurate"],
    ...Object.entries(record.kiosk || {}).map(([key, value]) => {
      const [title, show] = FACTS[key] || [spaced(key)[0].toUpperCase() + spaced(key).slice(1), (v) => String(v)];
      return [title, show(value)];
    }),
    ["Voice checks", `${stats.checks ?? 0}, ${stats.cpu_ms ?? 0} ms of CPU`],
    ["Isolation", stats.isolated_ms !== undefined ? `${stats.isolated_ms} ms` : null],
  ].filter(([, v]) => v);
  return h("div", { class: "card" }, h("dl", { class: "facts" }, lines.map(([k, v, more]) => h("div", {}, h("dt", {}, k),
    h("dd", { title: more ? `Wake word model: ${more}` : null }, v)))));
}

/** When a session started: "Today at 9:41 AM" or its date. */
export function startedAt(t) {
  return new Date(t * 1000).toDateString() === new Date().toDateString() ? `Today at ${clock(t)}` : clock(t);
}

/** The steps of a session, each opening to its details. */
export const stepList = (items) => (items.length ? card(firstOf(items.map(([title, text, t]) => fold(title, h("p", {}, text),
  { before: h("span", { class: "t" }, `${Number(t).toFixed(2)} s`), cls: "step" })), 7, "steps")) : card(h("div", { class: "empty" }, "Nothing to show.")));

/** Everything about a session in one zip, for an issue report. */
export const downloadButton = (id) => h("button", { class: "ib", type: "button", "aria-label": "Download the session", title: "Download the session", onclick: async () => {
  try { download(await fileUrl(`api/sessions/${id}/download`), `ground-control-session-${id}.zip`); }
  catch (err) { toast(`Couldn't download the session: ${err.message}`); }
} }, icon("download"));

export const deleteItem = (id, text) => ({ label: "Delete session", icon: "trash", danger: true, onclick: async () => {
  if (!await ask({ title: "Delete this session?", text, ok: "Delete", danger: true })) return;
  try {
    await api(`api/sessions/${id}`, { method: "DELETE" });
    location.hash = "#/sessions";
  } catch (err) { toast(err.message); }
} });

export async function render({ id }) {
  let record, people;
  try { [record, { people }] = await Promise.all([api(`api/sessions/${encodeURIComponent(id)}`), api("api/people")]); }
  catch (err) {
    if (err.status !== 404) throw err;
    return { title: "Sessions", nodes: [pageHead("Session", { back: "#/sessions" }), card(h("div", { class: "empty" }, "This session isn't here anymore."))] };
  }
  const parts = { startedAt, stepList, downloadButton, deleteItem };
  if (record.kind === "vision") return renderVision(record, people, parts);
  const stats = record.stats || {};
  const speaker = stats.speaker || {};
  const person = people.find((p) => p.id === speaker.id) || (speaker.name ? speaker : null);
  const color = person?.color || "var(--fill)";
  const total = stats.audio_s || 1;
  const where = record.device_name || record.device_id || "Unknown kiosk";
  const end = (record.events || []).find((e) => e.type === "end_of_speech");
  const sent = end && end.reason !== "silence" ? end.t : total;
  const follow = record.mode === "follow";
  const trimmed = follow && record.trimming !== false;
  const at = (t) => `${(t / total) * 100}%`;

  // ── Timeline ────────────────────────────────────────────────────────────
  const wave = h("div", { class: "wave", role: "img", "aria-label": "Waveform of the session" });
  const raw = record.has_audio ? audioBytes(`api/sessions/${id}/audio/raw`) : null;
  raw?.then((buf) => wave.replaceChildren(...(trimmed ? followWave(pcm(buf), total, record.released || [], color)
    : follow ? followWave(pcm(buf), total, [[0, total]], color)
    : waveform(pcm(buf), total, record.events || [], color)))).catch(() => wave.closest(".wavebox")?.remove());
  const spoke = answers(record, total);
  const marks = [...(end && !follow ? [[sent, `Stopped, ${secs(sent)}`]] : []), ...(record.followups || []).map((t) => [t, "Follow-up"])];
  const swatch = (background, text, opacity = 1) => h("span", {}, h("i", { class: "swb", style: { background, opacity } }), text);
  const legend = h("div", { class: "legend" }, trimmed
    ? [swatch(color, "Sent to the assistant"), swatch("var(--other)", "Left out", 0.45), spoke.length ? swatch("var(--outline)", "The assistant talking", 0.5) : null]
    : follow
      ? [swatch(color, speaker.name || "As heard"), spoke.length ? swatch("var(--outline)", "The assistant talking", 0.5) : null]
      : [swatch(color, "Before speech", 0.55), swatch(color, speaker.name || "Speaker"), swatch("var(--other)", "Other voice, left out"), swatch("var(--other)", "After the end", 0.3)]);
  const timeline = h("div", { class: "card tl" }, legend,
    record.has_audio ? h("div", { class: `wavebox ${marks.length ? "marked" : ""}` },
      spoke.map(([a, b]) => h("div", { class: "ans", style: { left: at(a), width: at(b - a) } })), wave,
      marks.map(([t, text]) => h("div", { class: "mk", style: { left: at(t) } },
        h("span", { class: "mklbl", style: t / total > 0.8 ? { left: "auto", right: "0", paddingRight: "6px" } : null }, text)))) : null,
    trimmed ? h("div", { class: "sent", "aria-hidden": "true" }, (record.released || []).map(([a, b]) => h("i", { style: { left: at(a), width: at(b - a), background: color } }))) : null,
    axis(total), fold("Voice scores", h("div", {}, scores(record, total, color))));

  // ── Audio ───────────────────────────────────────────────────────────────
  const audios = [];
  const about = [];
  if (record.wake_s) {
    // Kept apart from the rest: the kiosk heard it before the session began.
    // With the command's start taken from this recording, it plays up to where the wake word ended.
    const wakeEnd = (record.timeline || []).find((p) => p.kind === "wake_word" && p.clip_end_s)?.clip_end_s;
    audios.push(Object.assign(player(`api/sessions/${id}/audio/wake`, "Wake word", secs(wakeEnd || record.wake_s)), { short: "Wake word" }));
    about.push(`Wake word: the wake word as the kiosk recorded it. Whoever says it is the user for this command.${wakeEnd ? " The recording went on into the command. That part is in the other recordings." : ""}`);
  }
  if (record.has_audio) {
    audios.push(Object.assign(player(`api/sessions/${id}/audio/raw`, "As heard", secs(total)), { short: "Heard" }));
    about.push(follow && !trimmed
      ? "As heard: what the kiosk's microphone recorded and streamed directly to the assistant."
      : "As heard: what the kiosk's microphone recorded.");
    if (!follow || trimmed) {
      const padding = record.sent_padding || [];
      const lead = record.lead_in_s || 0;
      const exact = record.sent_samples != null;
      const cleaned = !follow && record.mode !== "gated";
      const length = !follow ? sent : exact ? record.sent_samples / 16000 : (stats.released_s ?? 0) + lead;
      const clean = Object.assign(player(`api/sessions/${id}/audio/clean`, cleaned ? "Cleaned" : "Sent to the assistant", secs(length),
        follow && !exact && record.tail_s ? `Without the ${record.tail_s} s of silence after the command` : null), { short: cleaned ? "Cleaned" : "Sent" });
      audios.push(clean);
      about.push(cleaned || !follow ? `${clean.title}: the same audio with other voices replaced with silence.`
        : exact ? "Sent to the assistant: what is left after Trimming and any Isolation, with the silence that keeps the stream open or finishes a command."
          : "Sent to the assistant: what is left after Trimming and any Isolation.");
      if (lead) about.push(`The command started right after the wake word, so ${lead} s of silence was added before it.`);
      // In follow mode, the sent audio lines up with what was heard.
      if (trimmed) {
        clean.place = (samples) => {
          const speech = withoutPadding(samples, padding);
          const out = placed(speech, record.released || [], total, lead);
          if (out === speech) return samples;
          clean.at = (t) => heardAt(speechTime(t, padding), record.released, lead) / total;
          return out;
        };
      }
    }
  }
  const levels = h("div");
  // After the page is on screen: it downloads every recording.
  if (audios.length) setTimeout(async () => levels.replaceChildren(...[await analysis(audios, raw?.catch(() => audioBytes(`api/sessions/${id}/audio/raw`)))].filter(Boolean)));

  // ── Use this voice ──────────────────────────────────────────────────────
  const addTo = async (personId) => {
    try {
      const r = await api(`api/sessions/${id}/enroll`, { method: "POST", json: { person_id: personId } });
      toast(`Added ${r.added_s} s of speech to ${r.name}`);
    } catch (err) { toast(err.message); }
  };
  const known = people.find((p) => p.id === speaker.id);
  const others = people.filter((p) => p !== known);
  const addOther = async () => {
    const to = await ask({ title: "Add to a person's voice", text: follow ? "Only the user's speech is added, without the voices that were left out." : "Only the speech before another voice is added.",
      field: { label: "Person", options: others.map((p) => [p.id, p.name]) }, ok: "Add" });
    if (to) addTo(to);
  };
  const unknown = speaker.by === "answer" ? "Short answer" : "Unknown voice";
  const score = speaker.score ? `, ${speaker.score}` : "";
  return {
    title: `${speaker.name || unknown} on ${where}`,
    nodes: [
      pageHead(`${speaker.name || unknown} on ${where}`, { back: "#/sessions", sub: `${startedAt(record.started)}, ${secs(total)}`, actions: [downloadButton(id), menu([
        record.has_audio && known ? { label: `Add to ${known.name}'s voice`, icon: "mic", onclick: () => addTo(known.id) } : null,
        record.has_audio && others.length ? { label: known ? "Add to someone else" : "Add to a person's voice", icon: "person", onclick: addOther } : null,
        deleteItem(id, "Its audio is deleted too.")])] }),
      conversation(record, person),
      h("div", { class: "chips" }, speaker.name ? chip(`${speaker.name} recognized${score}`, "c-ok", icon("check", 15)) : chip(`${unknown}${score}`, "c-off"), outcomeChip(stats)),
      section("Timeline", timeline),
      h("div", { class: "cols" },
        section("What happened", stepList(steps(record))),
        h("div", { class: "stack" },
          section("Audio", card(audios.length ? audios.map((a) => a.row) : h("div", { class: "empty" }, "No audio was kept for this session."), levels), { help: about.length ? about : null }),
          section("Details", details(record, people)))),
    ],
    cleanup: () => audios.forEach(({ audio }) => { audio.pause(); if (audio.src) URL.revokeObjectURL(audio.src); }),
  };
}
