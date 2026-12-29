// One kiosk, in four tabs: what it hears and sees right now, the features it
// has on, its history and the backups of its settings.
import { api, fileUrl } from "../api.js";
import { activity, listen } from "../live.js";
import { accessButtons, setAccess } from "../notices.js";
import { again, answersLabel, ago, ask, card, chip, disc, download, h, icon, kioskAnswers, menu, missingPeople, notice, pageHead, plural, section, sessionRow, size, tabs, toast } from "../ui.js";

const WINDOW_S = 10;
const EVENTS = 8;
const TABS = [["live", "Live"], ["features", "Features"], ["history", "History"], ["backups", "Backups"]];
const fingers = (n) => plural(n, "finger");

export async function render({ id, tab }) {
  const [{ kiosks }, { people }] = await Promise.all([api("api/kiosks"), api("api/people")]);
  const kiosk = kiosks.find((k) => k.device_id === id);
  if (!kiosk) {
    return { title: "Kiosks", nodes: [pageHead("Kiosk", { back: "#/kiosks" }), card(h("div", { class: "empty" }, "This kiosk isn't here anymore."))] };
  }
  const on = TABS.some(([key]) => key === tab) ? tab : "live";
  const path = `#/kiosks/${encodeURIComponent(id)}`;
  const live = activity(people);

  const title = h("span", {}, kiosk.name);
  const dot = h("span", { class: "dot" });
  const state = h("span");
  const about = h("span", {}, kiosk.model || "Unknown model");
  const version = h("span");
  const drawHead = () => {
    const s = live.state(kiosk);
    title.textContent = kiosk.name;
    dot.style.background = s.color;
    state.textContent = s.text;
    state.title = kiosk.connected ? `Connected ${ago(kiosk.connected_at)}` : "";
    about.textContent = kiosk.model || "Unknown model";
    version.textContent = `Kiosk Satellite ${kiosk.version || "version unknown"}`;
  };
  drawHead();

  const removeAccess = async () => {
    const yes = await ask({ title: `Remove ${kiosk.name}'s access?`, ok: "Remove access", danger: true,
      text: "It stops using Ground Control until you approve it again." });
    if (yes !== null) setAccess(kiosk, "declined");
  };
  const remove = async () => {
    const yes = await ask({ title: `Delete ${kiosk.name}?`, ok: "Delete", danger: true,
      text: `Its approval and look counts are deleted. Its sessions stay until they expire. ${kiosk.connected
        ? "This kiosk is connected, so it will show up again as waiting for approval. To prevent that, turn off Enable Ground Control on the kiosk first."
        : "If it connects again, it will have to be approved again."}` });
    if (yes === null) return;
    try {
      await api(`api/kiosks/${encodeURIComponent(id)}`, { method: "DELETE" });
      toast(`${kiosk.name} deleted`);
      location.hash = "#/kiosks";
    } catch (err) {
      toast(`Couldn't delete ${kiosk.name}: ${err.message}`);
    }
  };

  const body = await { live: liveTab, features: featuresTab, history: historyTab, backups: backupsTab }[on](kiosk, people);
  const stop = listen((e) => {
    if (e.type === "kiosk_migrated" && e.old_id === id) { location.hash = `#/kiosks/${encodeURIComponent(e.device_id)}`; return; }
    if (e.type === "fleet") { body.fleet?.(); return; }
    if (e.device_id !== id) return;
    if (e.type === "kiosk") {
      const access = kiosk.access;
      const was = JSON.stringify([kiosk.features, kiosk.enroll, kiosk.connected]);
      Object.assign(kiosk, e);
      if (kiosk.access !== access) { again(); return; }
      if (JSON.stringify([kiosk.features, kiosk.enroll, kiosk.connected]) !== was) body.changed?.();
    }
    if (live.take(e)) drawHead();
    body.event?.(e);
  }, again);

  return {
    title: kiosk.name,
    nodes: [
      pageHead(title, { back: "#/kiosks", sub: [dot, state, about, version], actions: menu([
        kiosk.admin_url ? { label: "Open remote admin", icon: "open", href: kiosk.admin_url, newTab: true } : null,
        kiosk.access === "approved" ? { label: "Remove access", icon: "close", onclick: removeAccess } : null,
        { label: "Delete kiosk", icon: "trash", danger: true, onclick: remove }]) }),
      kiosk.access === "approved" ? null : notice({ icon: "info",
        title: kiosk.access === "pending" ? "Waiting for approval" : "This kiosk was declined",
        text: kiosk.access === "pending" ? "It gets no names, voices or faces until you approve it." : "It can't use Ground Control until you approve it.",
        actions: accessButtons(kiosk) }),
      tabs(kiosk.name, TABS.map(([key, label]) => [key === "live" ? path : `${path}/${key}`, label, key]), on),
      body.nodes,
    ],
    cleanup: () => { stop(); body.cleanup?.(); },
  };
}

// ── Live ────────────────────────────────────────────────────────────────

async function liveTab(kiosk, people) {
  const status = await api("api/status");
  const byId = Object.fromEntries(people.map((p) => [p.id, p]));

  // Who is talking, and the voice checks of the last 10 seconds of the session.
  const talk = h("div", { class: "now" });
  const drawTalk = (person, title, sub, score = null) => talk.replaceChildren(
    person ? disc(person, "mid") : h("span", { class: "disc mid unk" }, icon("mic", 24)),
    h("div", { class: "grow" }, h("div", { class: "big" }, title), h("div", { class: "rd" }, sub)),
    ...(score ? [chip(String(score), person ? "c-ok" : "c-off")] : []));
  const quiet = () => drawTalk(null, "Nobody", "Waiting for the next command");
  quiet();
  const points = [];
  let current = null;
  const chart = h("div", { class: "chart live", role: "img", "aria-label": "Voice checks in the last 10 seconds" });
  const line = (v, label, under) => h("div", { class: "thr", style: { bottom: `${v * 100}%` } }, h("span", { class: `thrlbl ${under ? "under" : ""}` }, label));
  const drawChart = () => {
    const end = points.length ? points[points.length - 1].t : 0;
    chart.replaceChildren(line(status.threshold, "Recognized"), line(status.other_threshold, "Other voice", true),
      ...points.filter((p) => p.t > end - WINDOW_S).map((p) => h("span", { class: "pt", title: String(p.score), style: {
        left: `${100 - ((end - p.t) / WINDOW_S) * 100}%`, bottom: `${Math.max(0, Math.min(1, p.score)) * 100}%`,
        background: p.low ? "var(--error)" : current?.color || "var(--fill)" } })));
  };
  drawChart();

  // What the camera sees, while a vision session goes on: the last 10 seconds of looks.
  const seen = [];
  let viewer = null, others = [];
  const see = h("div", { class: "now" });
  const lanes = h("div", { class: "lanes", role: "img", "aria-label": "Looks in the last 10 seconds" });
  const mark = (lk, end, cls, text = null) => h("span", { class: `vm ${cls}`, style: { left: `${100 - ((end - lk.at) / WINDOW_S) * 100}%` } }, text);
  const drawSeen = () => {
    const lk = seen[seen.length - 1];
    // Face and hand looks are paced apart: each says what its own last look found.
    const faceLook = seen.findLast((x) => (x.want || "f").includes("f"));
    const handLook = seen.findLast((x) => (x.want || "h").includes("h"));
    const face = faceLook?.face ? (faceLook.face.frontal ? "Looking at the kiosk" : "Face turned away") : null;
    const hand = handLook?.hand ? (handLook.hand.fingers != null ? fingers(handLook.hand.fingers) : "Hand up") : null;
    const ms = lk ? (lk.ms?.total ?? Object.values(lk.ms || {}).reduce((a, b) => a + b, 0)) : null;
    const what = [face, hand].filter(Boolean).join(", ");
    const also = others.length ? `With ${others.map((p) => p.name).join(", ")}` : null;
    see.replaceChildren(viewer ? disc(byId[viewer.id] || viewer, "mid") : h("span", { class: "disc mid unk" }, icon("eye", 24)),
      h("div", { class: "grow" }, h("div", { class: "big" }, viewer ? viewer.name : what || "Nobody"),
        h("div", { class: "rd" }, [viewer ? what : null, also].filter(Boolean).join(". ") || (lk ? "Checking the camera" : "Nobody in front of the kiosk"))),
      ...(ms != null ? [chip(`${ms.toFixed(0)} ms`)] : []));
    const end = Date.now() / 1000;
    const recent = seen.filter((x) => x.at > end - WINDOW_S);
    lanes.replaceChildren(
      h("div", { class: "lane" }, h("span", { class: "lanel" }, "Face"), h("div", { class: "lanet" },
        recent.filter((x) => (x.want || "f").includes("f")).map((x) => mark(x, end, x.face ? (x.face.frontal ? "on" : "away") : "none")))),
      h("div", { class: "lane" }, h("span", { class: "lanel" }, "Hand"), h("div", { class: "lanet" },
        recent.filter((x) => (x.want || "h").includes("h")).map((x) => (x.hand ? mark(x, end, "hand", x.hand.fingers ?? "") : mark(x, end, "none"))))));
  };
  drawSeen();
  const timer = setInterval(() => { if (seen.length) drawSeen(); }, 1000);

  const log = h("div", { class: "card" }, h("div", { class: "empty" }, "Nothing yet. Events show up here as they happen."));
  const entries = [];
  const add = (what, more = "") => {
    entries.unshift([new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" }), what, more]);
    entries.length = Math.min(entries.length, EVENTS);
    log.replaceChildren(...entries.map(([t, a, b]) => h("div", { class: "evrow" }, h("span", { class: "t" }, t),
      h("div", { class: "grow" }, a, b ? h("span", { class: "rd" }, b) : null))));
  };

  const event = (e) => {
    switch (e.type) {
      case "session_start":
        points.length = 0; current = null; drawChart();
        drawTalk(null, "Listening", "Waiting for a voice");
        add("Started listening"); break;
      case "speech_start": add("Speech started"); break;
      case "speaker":
        current = e.id ? byId[e.id] || e : null;
        drawTalk(current, current?.name || (e.by === "answer" ? "Short answer" : "Unknown voice"), "Talking now", e.score);
        drawChart();
        add(e.name ? `${e.name} recognized by voice` : e.by === "answer" ? "Short answer taken" : "Unknown voice", e.score ? `Score ${e.score}` : ""); break;
      case "signal":
        if (e.name === "transcript" && e.text) drawTalk(current, current?.name || "Unknown voice", `\u201c${e.text}\u201d`);
        break;
      case "score": points.push(e); drawChart(); break;
      case "other_voice": add("Another voice left out"); break;
      case "rejected": add("Voice rejected", "This kiosk doesn't answer it"); break;
      case "end_of_speech": add("Speech ended", e.reason === "silence" ? "The speaker stopped talking" : e.reason === "other_voice" ? "Another voice started" : "The session limit"); break;
      case "session_end": if (current) drawTalk(current, current.name, "Last to talk"); else quiet(); break;
      case "enroll_start": add(`Enrolling ${e.name}`); break;
      case "enroll_saved": add("Enrollment saved", `${e.added_s} s of speech added`); break;
      case "vision_person":
        viewer = e.person?.id ? e.person : null;
        others = (e.people || []).filter((p) => p.id !== viewer?.id);
        drawSeen();
        if (viewer) add(`${viewer.name} recognized by face`, `Score ${viewer.score}${others.length ? `. Also in view: ${others.map((p) => p.name).join(", ")}` : ""}`);
        break;
      case "vision_start": seen.length = 0; add("Someone in front of the camera"); break;
      case "vision_look":
        seen.push({ ...e, at: Date.now() / 1000 });
        if (seen.length > 200) seen.splice(0, seen.length - 200);
        drawSeen(); break;
      case "vision_outcome":
        if (e.what === "gesture") add(`${fingers(e.fingers ?? 0)}${e.action ? `: ${e.action}` : ""}`);
        else if (e.what === "pin_skipped") add(`${e.mode === "lockdown" ? "Lockdown" : "Kiosk"} PIN skipped`, e.name ? `For ${e.name}` : "");
        else if (e.what === "lockdown_off") add("Lockdown off", e.name ? `${e.name} was recognized` : "");
        else if (e.what === "lockdown_on") add("Lockdown on", "Nobody chosen was recognized for 10 seconds");
        else if (e.what === "face_light") add("Face light on", e.light === "flashlight" ? "Flashlight" : "Screen light");
        else add(e.what === "screensaver_dismissed" ? "Screensaver dismissed" : "Screensaver postponed");
        break;
      case "vision_end":
        seen.length = 0; viewer = null; others = []; drawSeen();
        add("Vision session ended", e.reason === "idle" ? "Nothing seen for 10 s" : e.reason === "long" ? "It goes on in a new session" : "The camera stopped"); break;
      default: break;
    }
  };

  return {
    event,
    nodes: [
      h("div", { class: "cols" },
        section("Talking", h("div", { class: "card pad" }, talk, chart), { help: "Each dot is a voice check from the last 10 seconds of a command. Colored dots are the user. Red dots are someone else and that part is left out." }),
        section("In view", h("div", { class: "card pad" }, see, lanes), { help: "Each mark is one look from the last 10 seconds: a face looking at the kiosk, a face turned away in gray or a hand with its finger count. The time is how long the last look took." })),
      section("Events", log),
    ],
    cleanup: () => clearInterval(timer),
  };
}

// ── Features ────────────────────────────────────────────────────────────

const yes = (text = "On") => h("span", { class: "val on" }, icon("check", 16), text);
const no = (text = "Off") => h("span", { class: "val" }, text);
const onOff = (v) => (v ? yes() : no());
const said = (text) => h("span", { class: "val on" }, text);

function group(ico, color, title, rows, empty) {
  return h("div", { class: "card fgroup" },
    h("div", { class: "fgh" }, h("span", { class: "si", style: { background: `var(${color})` } }, icon(ico, 18)), h("h2", {}, title)),
    empty ? h("div", { class: "row slim" }, h("div", { class: "rd" }, empty)) : rows.map(([name, value, sub]) => h("div", { class: "row slim nowrap" },
      h("div", { class: "grow" }, h("div", { class: "rt" }, name), sub ? h("div", { class: "rd" }, sub) : null), value)));
}

async function featuresTab(kiosk, people) {
  const id = kiosk.device_id;
  const [status, voice, fleetNow] = await Promise.all([api("api/status"),
    api(`api/sessions?limit=1&kind=voice&device_id=${encodeURIComponent(id)}`), api("api/fleet")]);
  const last = voice.sessions[0];
  let fleet = fleetNow;
  const box = h("div", { class: "fgroups" });

  const promote = async (target) => {
    const ok = await ask({ title: `Make ${kiosk.name} the leader of ${target.name}?`, ok: "Make leader",
      text: `${kiosk.name} gets the saved settings, profiles, plugins and Native Dashboards of ${target.name} and turns on Lead this fleet. If ${target.leader.name} connects again, it stops leading.` });
    if (!ok) return;
    try {
      fleet = await api("api/fleet/promote", { method: "POST", json: { device_id: id, vault_id: target.vault_id } });
      toast(`${kiosk.name} now leads ${target.name}`);
      draw();
    } catch (err) { toast(`Couldn't make ${kiosk.name} the leader: ${err.message}`); }
  };

  const voiceGroup = (f) => {
    if (!Object.keys(f).length) return group("mic", "--d4", "Voice Match", [], "Shows once the kiosk connects.");
    if (f.voice_match === false) return group("mic", "--d4", "Voice Match", [["Voice Match", no()]]);
    const needs = (v, here) => (!f.trimming ? no("Needs Trimming") : v === false ? no() : here ? yes() : no("Off in Ground Control"));
    const missing = missingPeople(f, people);
    return group("mic", "--d4", "Voice Match", [
      ["Answers", missing ? chip("Link again", "c-warn") : said(kioskAnswers(kiosk, last, people)?.replace(/^Only /, "") || "Anyone"),
        missing ? `${answersLabel(f, people)}. Update each user's Ground Control person in Kiosk Satellite under Users & Roles.` : null],
      ["Trimming", onOff(f.trimming)],
      ["Isolation", needs(f.isolation, status.isolation)],
      // A kiosk from before this switch doesn't say: it is on there.
      ["Wake Word Aligner", needs(f.wake_word_aligner, status.aligner)],
      ["Speaker sensor", onOff(f.speaker_sensor)],
      ["Show who is talking", onOff(f.show_speaker)],
      ["Enrollment", onOff(kiosk.enroll)],
    ]);
  };
  const visionGroup = (f) => {
    if (!("vision_match" in f)) return group("eye", "--d3", "Vision Match", [], "Shows once the kiosk connects with a version that has Vision Match.");
    const here = (v) => (f.vision_match && v ? yes() : no("On the kiosk"));
    return group("eye", "--d3", "Vision Match", [
      ["Vision Match", onOff(f.vision_match), f.vision_match ? null : "Everything runs on the kiosk's own models."],
      ["Face Detection", here(f.face_detection)],
      ["Hand Gestures", here(f.hand_gestures)],
      ["Face Recognition", onOff(f.vision_match && f.face_recognition)],
      ["Dismiss on face", onOff(f.dismiss_on_face)],
      ["Postpone on face", onOff(f.postpone_on_face && f.dismiss_on_face)],
      ["Finger gestures", f.finger_gestures ? said(`${f.finger_gestures} set up`) : no("None")],
    ]);
  };
  const fleetGroup = (f) => {
    if (!("fleet_management" in f)) return group("fleet", "--d2", "Fleet Management", [], "Shows once the kiosk connects with a version that has Fleet Management.");
    const fleets = fleet?.fleets || [];
    const led = fleets.find((fl) => fl.leader?.device_id === id) || null;
    const followed = led ? null : fleets.find((fl) => fl.followers?.some((m) => m.device_id === id || (kiosk.fleet_id && m.id === kiosk.fleet_id))
      || (f.fleet_follows && fl.fleet_id === f.fleet_follows)) || null;
    const on = f.fleet_management && f.settings_sync;
    const target = followed || (!led && !f.fleet_follows && fleets.length === 1 ? fleets[0] : null);
    const can = on && kiosk.access === "approved" && kiosk.connected && !f.fleet_leader && target;
    const sync = !on ? no() : led || f.fleet_leader ? said("Leader") : followed || f.fleet_follows ? said("Follower") : yes();
    const g = group("fleet", "--d2", "Fleet Management", [
      ["Settings Sync", sync, on && led ? led.name : on && followed ? `${followed.name}, led by ${followed.leader.name}` : null],
      ["Automatic Backups", onOff(f.fleet_management && f.automatic_backups)],
    ]);
    if (can) g.append(h("div", { class: "row slim" }, h("button", { class: "btn out", type: "button", onclick: () => promote(target) }, `Lead ${target.name}`)));
    return g;
  };
  const draw = () => {
    const f = kiosk.features || {};
    box.replaceChildren(voiceGroup(f), visionGroup(f), fleetGroup(f));
  };
  draw();
  return {
    changed: draw,
    fleet: () => api("api/fleet").then((f) => { fleet = f; draw(); }).catch(() => {}),
    nodes: [box, h("div", { class: "aside" }, icon("info", 18), "Change these on the kiosk under Settings > Ground Control.")],
  };
}

// ── History ─────────────────────────────────────────────────────────────

const BARS_PX = 150;

function looksChart(days) {
  const top = Math.max(1, ...days.map((d) => d.looks));
  const today = new Date().toDateString();
  const px = (n) => (n ? Math.max(2, Math.round((n / top) * BARS_PX)) : 0);
  return h("div", { class: "card pad" },
    h("div", { class: "legend" }, h("span", {}, h("i", { class: "swb", style: { background: "var(--fill)" } }), "Face or hand found"),
      h("span", {}, h("i", { class: "swb", style: { background: "var(--outline)", opacity: .55 } }), "Empty")),
    h("div", { class: "bars", role: "list" }, [...days].reverse().map((d) => {
      const at = new Date(`${d.day}T12:00:00`);
      const label = at.toDateString() === today ? "Today" : at.toLocaleDateString([], { weekday: "short" });
      const found = Math.max(0, d.looks - d.empty);
      const words = `${at.toLocaleDateString([], { month: "short", day: "numeric" })}: ${d.looks.toLocaleString()} looks, ${found.toLocaleString()} with a face or hand, ${plural(d.sessions, "session")}`;
      return h("div", { class: "bar", role: "listitem", title: words, "aria-label": words }, h("b", {}, d.looks.toLocaleString()),
        h("span", { class: "stk" }, d.empty ? h("i", { class: "off", style: { height: `${px(d.empty)}px` } }) : null,
          found ? h("i", { style: { height: `${px(found)}px` } }) : null), label);
    })));
}

async function historyTab(kiosk, people) {
  const q = `device_id=${encodeURIComponent(kiosk.device_id)}`;
  const [{ sessions }, looks] = await Promise.all([api(`api/sessions?limit=8&${q}`), api(`api/vision/looks?days=7&${q}`)]);
  const byId = Object.fromEntries(people.map((p) => [p.id, p]));
  const days = looks[kiosk.device_id] || [];
  const all = `#/sessions?${new URLSearchParams({ kiosk: sessions[0]?.device_name || kiosk.name })}`;
  return { nodes: [h("div", { class: "cols" },
    section("Sessions", card(sessions.length ? sessions.map((s) => sessionRow(s, byId, { where: false })) : h("div", { class: "empty" }, "No sessions from this kiosk yet.")),
      { action: sessions.length ? h("a", { class: "txtlink", href: all }, "All from this kiosk") : null }),
    section("Camera looks", days.length ? looksChart(days) : card(h("div", { class: "empty" }, "No looks in the last 7 days.")),
      { help: "How many camera frames Vision Match checked each day. An empty look found no face or hand and is not saved as a session." }))] };
}

// ── Backups ─────────────────────────────────────────────────────────────

async function backupsTab(kiosk) {
  const path = `api/kiosks/${encodeURIComponent(kiosk.device_id)}/backups`;
  let backups = (await api(path)).backups || [];
  const list = h("div", { class: "card" });
  const now = h("button", { class: "btn fill", type: "button" }, "Back up now");
  const why = h("div", { class: "aside", hidden: true });
  let asked = false;

  const one = (b) => {
    const file = `${path}/${encodeURIComponent(b.name)}`;
    const when = new Date(b.created * 1000).toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
    const get = h("button", { class: "ib", type: "button", "aria-label": `Download the backup from ${when}`, title: "Download", onclick: async () => {
      get.disabled = true;
      try {
        const slug = kiosk.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "kiosk";
        download(await fileUrl(file), `kiosk-satellite-${slug}-${b.name.split("-").pop()}`);
      } catch (err) { toast(`Couldn't download the backup: ${err.message}`); }
      get.disabled = false;
    } }, icon("download", 20));
    const del = h("button", { class: "ib", type: "button", "aria-label": `Delete the backup from ${when}`, title: "Delete", onclick: async () => {
      if (!await ask({ title: "Delete this backup?", text: `The backup of ${kiosk.name} from ${when} is deleted from Ground Control.`, ok: "Delete", danger: true })) return;
      try {
        await api(file, { method: "DELETE" });
        backups = backups.filter((x) => x.name !== b.name);
        draw();
      } catch (err) { toast(err.message); }
    } }, icon("trash", 20));
    return h("div", { class: "row nowrap" }, h("div", { class: "grow" }, h("div", { class: "rt" }, when),
      h("div", { class: "rd" }, [b.kind === "manual" ? "Made by hand" : "Automatic", size(b.bytes), b.ks_version ? `Kiosk Satellite ${b.ks_version}` : null].filter(Boolean).join(", "))),
      get, del);
  };
  const draw = () => {
    const f = kiosk.features || {};
    const reason = kiosk.access !== "approved" ? "Approve this kiosk to back it up."
      : !(f.fleet_management && f.automatic_backups) ? "To back up this kiosk, turn on Enable Automatic Backups on it under Settings > Ground Control > Fleet Management."
      : !kiosk.connected ? "This kiosk is offline." : null;
    now.disabled = !!reason || asked;
    now.textContent = asked ? "Asking the kiosk" : "Back up now";
    why.hidden = !reason;
    why.replaceChildren(icon("info", 18), reason || "");
    list.replaceChildren(...(backups.length ? backups.map(one) : [h("div", { class: "empty" }, "No backups yet.")]));
  };
  now.addEventListener("click", async () => {
    asked = true;
    draw();
    try {
      await api(path, { method: "POST", json: {} });
      toast(`Asked ${kiosk.name} for a backup`);
    } catch (err) {
      asked = false;
      draw();
      toast(`Couldn't back up ${kiosk.name}: ${err.message}`);
    }
  });
  draw();
  return {
    changed: draw,
    event: (e) => {
      if (e.type !== "kiosk_backup") return;
      api(path).then((r) => { backups = r.backups || []; asked = false; draw(); }).catch(() => {});
    },
    nodes: [why, section("Saved settings", list, { action: now,
      help: ["Each backup holds all of this kiosk's settings. To restore one, download it and import it in Kiosk Satellite.", "The schedule is under Settings > Backups."] })],
  };
}
