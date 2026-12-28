// Kiosks: every kiosk that has connected, and the one picked with its
// details, its Voice Match features, what it hears and sees right now (the
// live view) and how much it looks for Vision Match.
import { api, socket } from "../api.js";
import { shell } from "../app.js";
import { ago, ask, chip, disc, h, icon, kioskAnswers, kioskChip, missingPeople, modeLabel, pageHead, section, toast } from "../ui.js";

const WINDOW_S = 10;
const fingers = (n) => `${n} finger${n === 1 ? "" : "s"}`;

/** The state in the list: a dot, so the kiosk's name keeps the room. */
function stateDot(k) {
  const [label, color] = k.access === "pending" ? ["Waiting for approval", "var(--warn)"]
    : k.access === "declined" ? ["Declined", "var(--error)"]
    : k.in_session ? ["In a session", "var(--primary)"] : k.connected ? ["Connected", "#4f9a55"] : ["Offline", "var(--outline)"];
  return h("span", { class: "dot", role: "img", "aria-label": label, title: label, style: { background: color, width: "10px", height: "10px" } });
}

function row(title, desc, value) {
  return h("div", { class: "row" },
    h("div", { class: "grow" }, h("div", { class: "rt" }, title), desc ? h("div", { class: "rd" }, desc) : null),
    value);
}

const onOff = (on, yes = "On") => (on ? chip(yes, "c-ok") : chip("Off", "c-off"));

/** Re-render the page, after the kiosk's access changed. */
const again = () => window.dispatchEvent(new HashChangeEvent("hashchange"));

async function setAccess(kiosk, access) {
  try {
    await api(`api/kiosks/${encodeURIComponent(kiosk.device_id)}/access`, { method: "POST", json: { access } });
    toast(access === "approved" ? `${kiosk.name} approved` : `${kiosk.name} declined`);
    again();
  } catch (err) {
    toast(`Couldn't change ${kiosk.name}'s access: ${err.message}`);
  }
}

/** A kiosk that isn't approved: what that means and the buttons to decide. */
function accessCard(kiosk) {
  const pending = kiosk.access === "pending";
  return h("div", { class: "card", style: { marginBottom: "16px" } },
    h("div", { class: "row" },
      h("span", { class: "ico" }, icon("info", 24)),
      h("div", { class: "grow" },
        h("div", { class: "rt" }, pending ? "Waiting for approval" : "Declined"),
        h("div", { class: "rd" }, pending
          ? "This kiosk connected with Kiosk Satellite. Approve it to let it use Voice Match. It gets no names or voices until then."
          : "This kiosk can't use Ground Control until you approve it."))),
    h("div", { class: "row", style: { justifyContent: "flex-end", gap: "8px" } },
      pending ? h("button", { class: "btn out sm", onclick: () => setAccess(kiosk, "declined") }, "Decline") : null,
      h("button", { class: "btn fill sm", onclick: () => setAccess(kiosk, "approved") }, "Approve")));
}

/** The Voice Match settings the kiosk has on, as it last said. */
function featureRows(kiosk, lastSession, people, status) {
  const f = kiosk.features || {};
  if (!Object.keys(f).length) {
    return [h("div", { class: "empty" }, "Not known yet. The kiosk's features show here once it connects.")];
  }
  if (f.voice_match === false) return [row("Voice Match", "Enable Voice Match is off on the kiosk.", onOff(false))];
  const isolation = !f.trimming ? chip("Needs Trimming", "c-off")
    : f.isolation === false ? onOff(false)
    : status.isolation ? chip("On", "c-ok") : chip("Off in Ground Control", "c-off");
  return [
    missingPeople(f, people)
      ? row("Recognition", `Answers: ${kioskAnswers(kiosk, lastSession, people)}. Update their Ground Control person links in Kiosk Satellite under Users & Roles.`,
            chip("Relink users", "c-warn"))
      : row("Recognition", `Answers: ${kioskAnswers(kiosk, lastSession, people) || "Anyone"}.`, onOff(true)),
    row("Trimming", "Other voices cut out between the user's words.", onOff(f.trimming)),
    // A kiosk from before this switch doesn't say: it is on there.
    row("Wake Word Aligner", "The end of the wake word left out of the command.", !f.trimming ? chip("Needs Trimming", "c-off")
      : f.wake_word_aligner === false ? onOff(false)
      : status.aligner ? chip("On", "c-ok") : chip("Off in Ground Control", "c-off")),
    row("Isolation", "Other voices removed under the user's words.", isolation),
    row("Speaker sensor", "Shows who is talking in Home Assistant.", onOff(f.speaker_sensor)),
    row("Show who is talking", "The speaker's name on the voice overlay.", onOff(f.show_speaker)),
    row("Enrollment", "Allow enrollment here.", onOff(kiosk.enroll, "Allowed")),
  ];
}

/** The Vision Match settings the kiosk has on, as it last said. */
function visionRows(kiosk, status) {
  const f = kiosk.features || {};
  if (!("vision_match" in f)) {
    return [h("div", { class: "empty" }, "Not known yet. The features show here once the kiosk connects with a Kiosk Satellite version that has Vision Match.")];
  }
  const where = (on) => (!f.vision_match || !on ? chip("On the kiosk", "c-off") : chip("On Ground Control", "c-ok"));
  const n = f.finger_gestures ?? 0;
  return [
    row("Vision Match", f.vision_match ? "Face Detection and Hand Gestures can run on Ground Control." : "Enable Vision Match is off on the kiosk, so everything runs on the kiosk's own models.",
      onOff(f.vision_match)),
    row("Face Detection", "Where faces are found for Dismiss on face and Postpone on face.", where(f.face_detection)),
    row("Hand Gestures", "Where raised fingers are read for Show fingers gestures.", where(f.hand_gestures)),
    row("Dismiss on face", "A face looking at the kiosk dismisses the screensaver.", onOff(f.dismiss_on_face)),
    row("Postpone on face", "A face in front of the kiosk puts off the next screensaver.", onOff(f.postpone_on_face && f.dismiss_on_face)),
    row("Finger gestures", "Gestures set up with Show fingers.", n ? chip(`${n} set up`, "c-ok") : chip("None", "c-off")),
    row("Face Recognition", "Shows who is looking at the kiosk in its Face sensor.", f.vision_match && f.face_recognition ? chip("On Ground Control", "c-ok") : onOff(false)),
  ];
}

/** The Fleet Management settings the kiosk has on, as it last said. */
function fleetRows(kiosk, fleetState, onPromote) {
  const f = kiosk.features || {};
  if (!("fleet_management" in f)) {
    return [h("div", { class: "empty" }, "Not known yet. The features show here once the kiosk connects with a Kiosk Satellite version that has Fleet Management under Ground Control.")];
  }
  const on = f.fleet_management === true;
  const fleets = fleetState?.fleets || [];
  const ledFleet = fleets.find((fl) => fl.leader?.device_id === kiosk.device_id) || null;
  const followedFleet = ledFleet
    ? null
    : (fleets.find((fl) => fl.followers?.some((m) => m.device_id === kiosk.device_id || (kiosk.fleet_id && m.id === kiosk.fleet_id))
        || (f.fleet_follows && fl.fleet_id === f.fleet_follows)) || null);
  const promotableTarget = followedFleet || (!ledFleet && !f.fleet_follows && fleets.length === 1 ? fleets[0] : null);
  const canPromote = on && f.settings_sync && kiosk.access === "approved" && kiosk.connected && !f.fleet_leader && promotableTarget != null;
  const syncChip = !on || !f.settings_sync ? onOff(false)
    : (ledFleet || f.fleet_leader) ? chip(ledFleet ? `Leads ${ledFleet.name}` : "Fleet leader", "c-ok")
    : followedFleet ? chip(`In ${followedFleet.name}`, "c-ok")
    : f.fleet_follows ? chip("Follower", "c-ok")
    : chip("On", "c-ok");
  const syncDesc = ledFleet
    ? `Leads ${ledFleet.name} on Ground Control (${ledFleet.followers.length} follower${ledFleet.followers.length === 1 ? "" : "s"}).`
    : followedFleet
    ? `Follows ${followedFleet.leader.name} in ${followedFleet.name}.`
    : (!ledFleet && !followedFleet && !f.fleet_follows && on && f.settings_sync && fleets.length > 1)
    ? "Syncs fleet settings, profiles, plugins and Native Dashboards through Ground Control. To make this standalone kiosk replace an existing fleet's leader, choose that fleet under Settings > Fleet Management."
    : "Syncs fleet settings, profiles, plugins and Native Dashboards through Ground Control.";
  return [
    row("Fleet Management", on ? "Settings Sync and Automatic Backups can run with Ground Control." : "Enable Fleet Management is off on the kiosk.", onOff(on)),
    row("Settings Sync", syncDesc,
      canPromote ? h("span", { class: "cell" }, syncChip, h("button", { class: "btn out sm", onclick: () => onPromote(promotableTarget) }, "Make fleet leader")) : syncChip),
    row("Automatic Backups", "Allows Ground Control to back up this kiosk's full configuration.", onOff(on && f.automatic_backups)),
  ];
}

export async function render({ id }) {
  const [{ kiosks }, { people }, status] = await Promise.all([api("api/kiosks"), api("api/people"), api("api/status")]);
  const kiosk = kiosks.find((k) => k.device_id === id) || kiosks[0];
  const listChips = new Map();
  const listNames = new Map();
  const listModels = new Map();
  const updateList = (k) => {
    listChips.get(k.device_id)?.replaceChildren(stateDot(k));
    const title = listNames.get(k.device_id);
    if (title) title.textContent = k.name;
    const sub = listModels.get(k.device_id);
    if (sub) sub.textContent = k.model || "Unknown model";
  };

  const list = kiosks.length
    ? kiosks.map((k) => {
        const c = h("span", { class: "ico" }, stateDot(k));
        const title = h("div", { class: "rt" }, k.name);
        const sub = h("div", { class: "rd" }, k.model || "Unknown model");
        listChips.set(k.device_id, c);
        listNames.set(k.device_id, title);
        listModels.set(k.device_id, sub);
        return h("a", { class: `row nowrap ${k === kiosk ? "sel" : ""}`, href: `#/kiosks/${encodeURIComponent(k.device_id)}` },
          h("span", { class: "ico" }, icon("screen", 24)),
          h("div", { class: "grow" }, title, sub),
          c);
      })
    : [h("div", { class: "empty" }, "No kiosks yet. A kiosk shows up here once Kiosk Satellite connects to Ground Control.")];

  const out = kiosk ? await detail(kiosk, people, status, updateList, (id2) => listChips.has(id2)) : null;
  return {
    nodes: [
      shell("kiosks"),
      h("main", { class: "page" },
        pageHead("Kiosks"),
        h("div", { class: "split" },
          h("section", { class: "left", "aria-label": "Every kiosk" },
            h("div", { class: "card" }, list,
              kiosks.length ? h("div", { class: "hint", style: { paddingTop: "14px" } }, icon("info", 18),
                "Change each kiosk's settings in Kiosk Satellite on that kiosk under Ground Control.") : null)),
          out?.node)),
    ],
    cleanup: () => out?.cleanup(),
  };
}

async function detail(kiosk, people, status, onKiosk, hasKiosk) {
  const device = kiosk.device_id;
  const q = `device_id=${encodeURIComponent(device)}`;
  const [{ sessions }, voice, looks, fleetInit, backupsInit] = await Promise.all([
    api(`api/sessions?limit=5&${q}`), api(`api/sessions?limit=1&kind=voice&${q}`), api(`api/vision/looks?days=7&${q}`),
    api("api/fleet"), api(`api/kiosks/${encodeURIComponent(device)}/backups`),
  ]);
  let fleet = fleetInit;
  let kioskBackups = backupsInit.backups || [];
  const byId = Object.fromEntries(people.map((p) => [p.id, p]));
  const last = voice.sessions[0];
  const days = looks[device] || [];

  const headName = h("div", { class: "hname" }, kiosk.name);
  const headModel = h("div", { class: "rd" }, kiosk.model || "Unknown model");
  const versionVal = h("span", { class: "val" }, kiosk.version || "Unknown");
  const state = h("span");
  const connection = h("span", { class: "val" });
  const drawState = () => {
    headName.textContent = kiosk.name;
    headModel.textContent = kiosk.model || "Unknown model";
    versionVal.textContent = kiosk.version || "Unknown";
    state.replaceChildren(kioskChip(kiosk));
    connection.textContent = kiosk.connected
      ? `Connected ${ago(kiosk.connected_at)}.`
      : `Last seen ${ago(kiosk.last_seen)}.`;
    onKiosk(kiosk);
  };
  drawState();

  // Who is talking, and the scores of the current session's last 10 seconds.
  const nowBox = h("div", { class: "now" });
  const drawNow = (speaker, level) => nowBox.replaceChildren(...[
    disc(speaker), h("span", { class: "big" }, speaker?.name || "Nobody yet"),
    level ? h("span", { class: "val" }, level) : null].filter(Boolean));
  drawNow(null);
  const points = [];
  let current = null;
  const chartBox = h("div", { class: "chart", role: "img", "aria-label": "Voice scores in the last 10 seconds" });
  const drawChart = () => {
    const end = points.length ? points[points.length - 1].t : 0;
    chartBox.replaceChildren(
      h("span", { class: "yl", style: { bottom: "100%" } }, "1.0"),
      h("span", { class: "yl", style: { bottom: "0%" } }, "0"),
      h("div", { class: "thr", style: { bottom: `${status.threshold * 100}%` } }, h("span", { class: "thrlbl" }, `Recognized ${status.threshold}`)),
      h("div", { class: "thr", style: { bottom: `${status.other_threshold * 100}%` } }, h("span", { class: "thrlbl" }, `Other voice ${status.other_threshold}`)),
      ...points.filter((p) => p.t > end - WINDOW_S).map((p) => h("span", {
        class: "pt", style: {
          left: `${100 - ((end - p.t) / WINDOW_S) * 100}%`, bottom: `${Math.max(0, Math.min(1, p.score)) * 100}%`,
          background: p.low ? "var(--error)" : current?.color || "var(--primary)",
        },
      })));
  };
  drawChart();

  const log = h("div", { class: "card" }, h("div", { class: "empty" }, "Waiting for the next command or vision session on this kiosk."));
  const entries = [];
  const addLog = (title, desc) => {
    entries.unshift([new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" }), title, desc]);
    entries.length = Math.min(entries.length, 30);
    log.replaceChildren(...entries.map(([t, a, b]) => h("div", { class: "row" }, h("span", { class: "t" }, t),
      h("div", { class: "grow" }, h("div", { class: "rt" }, a), h("div", { class: "rd" }, b)))));
  };

  // What the camera sees, while a vision session goes on: the last 10 seconds of looks.
  const seen = [];
  let viewer = null;
  let others = [];
  const seeBox = h("div", { class: "now" });
  const strip = h("div", { class: "vlanes", style: { marginTop: "4px" } });
  const drawSeen = () => {
    const lk = seen[seen.length - 1];
    // Face and hand looks are paced apart: each says what its own last look found.
    const faceLook = seen.findLast((x) => (x.want || "f").includes("f"));
    const handLook = seen.findLast((x) => (x.want || "h").includes("h"));
    const face = !faceLook ? null : faceLook.face ? (faceLook.face.frontal ? "Looking at the kiosk" : "Face turned away") : "No face";
    const hand = handLook?.hand ? (handLook.hand.fingers != null ? fingers(handLook.hand.fingers) : "Hand") : null;
    const ms = lk ? (lk.ms?.total ?? Object.values(lk.ms || {}).reduce((a, b) => a + b, 0)) : null;
    seeBox.replaceChildren(...[viewer ? disc(byId[viewer.id] || viewer) : h("span", { class: "disc vis" }, icon("eye", 20)),
      viewer ? h("span", { class: "big" }, viewer.name) : null,
      others.length ? h("span", { class: "val" }, `also ${others.map((p) => p.name).join(", ")}`) : null,
      h("span", { class: "big" }, lk ? [face, hand].filter(Boolean).join(", ") || "No face" : "Nobody in front of it"),
      ms != null ? h("span", { class: "val" }, `${ms.toFixed(0)} ms`) : null].filter(Boolean));
    const end = Date.now() / 1000;
    const mark = (lk2, m) => h("span", { class: `vm ${m.cls}`, style: { left: `${100 - ((end - lk2.at) / WINDOW_S) * 100}%` } }, m.text ?? null);
    const recentLooks = seen.filter((x) => x.at > end - WINDOW_S);
    strip.replaceChildren(
      h("div", { class: "vlane" }, h("span", { class: "vll" }, "Face"), h("div", { class: "vlt" },
        recentLooks.filter((x) => (x.want || "f").includes("f")).map((x) => mark(x, { cls: x.face ? (x.face.frontal ? "on" : "away") : "none" })))),
      h("div", { class: "vlane" }, h("span", { class: "vll" }, "Hand"), h("div", { class: "vlt" },
        recentLooks.filter((x) => (x.want || "h").includes("h")).map((x) => mark(x, x.hand ? { cls: "hand", text: x.hand.fingers ?? "" } : { cls: "none" })))));
  };
  drawSeen();
  const seeTimer = setInterval(() => { if (seen.length) drawSeen(); }, 1000);

  const events = socket("api/events", { type: "listen" });
  events.addEventListener("message", (m) => {
    const e = JSON.parse(m.data);
    if (e.type === "kiosk_migrated") {
      if (e.old_id === device) location.hash = `#/kiosks/${encodeURIComponent(e.device_id)}`;
      else again();
      return;
    }
    if (e.type === "kiosk" && e.device_id === device) {
      const wasAccess = kiosk.access;
      const was = [kiosk.access, JSON.stringify(kiosk.features), kiosk.enroll].join();
      Object.assign(kiosk, e);
      if (kiosk.access !== wasAccess) { again(); return; }
      drawState();
      if ([kiosk.access, JSON.stringify(kiosk.features), kiosk.enroll].join() !== was) drawFeatures();
      return;
    }
    if (e.type === "kiosk") {
      if (hasKiosk?.(e.device_id)) onKiosk(e);
      else again();
      return;
    }
    if (e.type === "fleet") {
      api("api/fleet").then((f) => { fleet = f; drawFeatures(); }).catch(() => {});
      return;
    }
    if (e.type === "kiosk_backup" && e.device_id === device) {
      api(`api/kiosks/${encodeURIComponent(device)}/backups`).then((r) => {
        kioskBackups = r.backups || [];
        backupNowBtn.disabled = false;
        backupNowBtn.textContent = "Back up now";
        drawBackups();
      }).catch(() => {});
      return;
    }
    if (e.device_id !== device) return;
    switch (e.type) {
      case "session_start":
        kiosk.in_session = true; drawState(); points.length = 0; current = null; drawChart(); drawNow(null);
        addLog("Session started", `${modeLabel(e.mode)} mode.`); break;
      case "speech_start": addLog("Speech", "Someone started talking."); break;
      case "speaker":
        current = e.id ? byId[e.id] || e : null;
        drawNow(current, e.score ? `score ${e.score}` : null);
        drawChart();
        addLog(e.name ? `${e.name} recognized` : e.by === "answer" ? "Short answer taken" : "Unknown voice", e.score ? `Score ${e.score}.` : "The only person enrolled.");
        break;
      case "score": points.push(e); drawChart(); break;
      case "other_voice": addLog("Someone else", `Two checks under ${status.other_threshold}.`); break;
      case "rejected": addLog("Rejected", "Not a voice this kiosk answers."); break;
      case "end_of_speech": addLog("Speech ended", e.reason === "silence" ? "The speaker stopped talking." : e.reason === "other_voice" ? "Another voice started." : "The session limit."); break;
      case "session_end": kiosk.in_session = false; drawState(); break;
      case "enroll_start": addLog(`Enrolling ${e.name}`, "Started from the app."); break;
      case "enroll_saved": addLog("Enrollment saved", `${e.added_s} s of speech added.`); break;
      case "vision_person":
        viewer = e.person?.id ? e.person : null;
        others = (e.people || []).filter((p) => p.id !== viewer?.id);
        drawSeen();
        if (viewer) addLog(`${viewer.name} recognized`, `Face Recognition, score ${viewer.score}.${others.length
          ? ` Also in view: ${others.map((p) => p.name).join(", ")}.` : ""}`);
        break;
      case "vision_start": seen.length = 0; addLog("Vision session started", "A face or a hand in front of the kiosk."); break;
      case "vision_look":
        seen.push({ ...e, at: Date.now() / 1000 });
        if (seen.length > 200) seen.splice(0, seen.length - 200);
        drawSeen();
        break;
      case "vision_outcome":
        if (e.what === "gesture") addLog(`${fingers(e.fingers ?? 0)} gesture`, e.action ? `${e.action}.` : "");
        else if (e.what === "pin_skipped") addLog(`${e.mode === "lockdown" ? "Lockdown" : "Kiosk"} PIN skipped`, e.name ? `For ${e.name}.` : "");
        else if (e.what === "lockdown_off") addLog("Lockdown off", e.name ? `${e.name} was recognized.` : "");
        else if (e.what === "lockdown_on") addLog("Lockdown on", "Nobody chosen was recognized for 10 seconds.");
        else if (e.what === "face_light") addLog("Face light on", `The kiosk turned on its ${e.light === "flashlight" ? "flashlight" : "screen light"} for a dark face.`);
        else addLog(e.what === "screensaver_dismissed" ? "Screensaver dismissed" : "Screensaver postponed", "");
        break;
      case "vision_end":
        addLog("Vision session ended", e.reason === "idle" ? "Nothing seen for 10 s." : e.reason === "long" ? "It goes on in a new session." : "The camera stopped.");
        seen.length = 0; drawSeen();
        break;
      default: break;
    }
  });

  const recent = sessions.length
    ? sessions.map((s) => {
        if (s.kind === "vision") {
          return h("a", { class: "row", href: `#/sessions/${s.id}` },
            h("span", { class: "disc vis" }, icon("eye", 20)),
            h("div", { class: "grow" }, h("div", { class: "rt" }, "Vision Match"),
              h("div", { class: "rd" }, `${[...(s.summary || []), `${s.duration_s ?? 0} s`].join(". ")}.`)),
            h("span", { class: "time" }, ago(s.started)));
        }
        const person = s.speaker?.id ? byId[s.speaker.id] || s.speaker : null;
        return h("a", { class: "row", href: `#/sessions/${s.id}` },
          disc(person),
          h("div", { class: "grow" }, h("div", { class: "rt" }, person?.name || "Unknown voice"),
            h("div", { class: "rd" }, `${modeLabel(s.mode)} mode. ${s.audio_s ?? 0} s.`)),
          h("span", { class: "time" }, ago(s.started)));
      })
    : [h("div", { class: "empty" }, "No sessions from this kiosk yet.")];

  const features = h("div", { class: "card" });
  const visionFeatures = h("div", { class: "card" });
  const fleetFeatures = h("div", { class: "card" });
  const backupsCard = h("div", { class: "card" });
  const sizeText = (bytes) => (bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`);

  const promoteThisKiosk = async (targetFleet) => {
    if (!targetFleet) return;
    const fleetLabel = targetFleet.name || `${targetFleet.leader?.name || "current"} fleet`;
    const leaderName = targetFleet.leader?.name || "the current leader";
    const yes = await ask({
      title: `Make ${kiosk.name} the leader of ${fleetLabel}?`,
      text: `${kiosk.name} receives the saved fleet settings, profiles, plugins and Native Dashboards for ${fleetLabel} and turns on Lead this fleet. If ${leaderName} reconnects later, it automatically steps down.`,
      ok: "Make fleet leader",
    });
    if (!yes) return;
    try {
      fleet = await api("api/fleet/promote", {
        method: "POST",
        json: { device_id: device, vault_id: targetFleet.vault_id },
      });
      toast(`${kiosk.name} is now the fleet leader`);
      drawFeatures();
    } catch (err) {
      toast(`Couldn't promote ${kiosk.name}: ${err.message}`);
    }
  };

  const backupNowBtn = h("button", { class: "btn out sm" }, "Back up now");
  backupNowBtn.addEventListener("click", async () => {
    backupNowBtn.disabled = true;
    backupNowBtn.textContent = "Asking kiosk";
    try {
      await api(`api/kiosks/${encodeURIComponent(device)}/backups`, { method: "POST", json: {} });
      toast(`Asked ${kiosk.name} for a backup`);
    } catch (err) {
      backupNowBtn.disabled = false;
      backupNowBtn.textContent = "Back up now";
      toast(`Couldn't back up ${kiosk.name}: ${err.message}`);
    }
  });

  const drawBackups = () => {
    const kf = kiosk.features || {};
    const canAsk = kiosk.access === "approved" && kiosk.connected && kf.fleet_management && kf.automatic_backups;
    backupNowBtn.disabled = !canAsk;
    if (!kioskBackups.length) {
      backupsCard.replaceChildren(h("div", { class: "empty" }, "No configuration backups saved for this kiosk yet."));
      return;
    }
    backupsCard.replaceChildren(...kioskBackups.map((b) => {
      const path = `api/kiosks/${encodeURIComponent(device)}/backups/${encodeURIComponent(b.name)}`;
      const when = new Date(b.created * 1000).toLocaleString([], {
        year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
      });
      const dl = h("button", { class: "ib", "aria-label": `Download the backup from ${when}`, title: "Download" }, icon("download"));
      dl.addEventListener("click", async () => {
        dl.disabled = true;
        try {
          const slug = (kiosk.name || device).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "kiosk";
          const stamp = b.name.split("-").pop();
          const url = URL.createObjectURL(await (await api(path)).blob());
          const a = h("a", { href: url, download: `kiosk-satellite-${slug}-${stamp}` });
          document.body.append(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 10000);
        } catch (err) { toast(`Couldn't download the backup: ${err.message}`); }
        dl.disabled = false;
      });
      const del = h("button", { class: "ib", "aria-label": `Delete the backup from ${when}`, title: "Delete" }, icon("trash", 20));
      del.addEventListener("click", async () => {
        if (!await ask({ title: "Delete this kiosk backup?", text: `The backup of ${kiosk.name} from ${when} is deleted from Ground Control.`, ok: "Delete", danger: true })) return;
        try {
          await api(path, { method: "DELETE" });
          kioskBackups = kioskBackups.filter((x) => x.name !== b.name);
          drawBackups();
        } catch (err) { toast(err.message); }
      });
      const meta = [
        b.kind === "manual" ? "Made by hand" : "Automatic",
        b.ks_version ? `Kiosk Satellite ${b.ks_version}` : null,
        sizeText(b.bytes),
      ].filter(Boolean).join(", ");
      return h("div", { class: "row nowrap" },
        h("div", { class: "grow" }, h("div", { class: "rt" }, when), h("div", { class: "rd" }, meta)),
        h("span", { class: "cell" }, dl, del));
    }));
  };

  const drawFeatures = () => {
    features.replaceChildren(...featureRows(kiosk, last, people, status),
      h("div", { class: "hint", style: { paddingTop: "14px" } }, icon("info", 18),
        "Set in Kiosk Satellite on each kiosk under Ground Control > Voice Match."));
    visionFeatures.replaceChildren(...visionRows(kiosk, status),
      h("div", { class: "hint", style: { paddingTop: "14px" } }, icon("info", 18),
        "Set in Kiosk Satellite on each kiosk under Ground Control > Vision Match. Dismiss on face and Postpone on face are under Screensaver > Face Detection and finger gestures are under Gestures."));
    fleetFeatures.replaceChildren(...fleetRows(kiosk, fleet, promoteThisKiosk),
      h("div", { class: "hint", style: { paddingTop: "14px" } }, icon("info", 18),
        "Set in Kiosk Satellite on each kiosk under Ground Control > Fleet Management. Backup schedule and retention are under Settings > Fleet Management."));
    drawBackups();
  };
  drawFeatures();

  const removeAccess = async () => {
    const yes = await ask({ title: `Remove ${kiosk.name}'s access?`, ok: "Remove access", danger: true,
      text: "It stops using Voice Match until you approve it again." });
    if (yes !== null) setAccess(kiosk, "declined");
  };

  const remove = async () => {
    const yes = await ask({ title: `Delete ${kiosk.name}?`, ok: "Delete", danger: true,
      text: `Its approval and look counts are deleted. Its sessions stay on the Sessions page until they expire. ${kiosk.connected
        ? "This kiosk is connected, so it will show up here again as waiting for approval. To prevent that, turn off Enable Ground Control on the kiosk first."
        : "If it connects again, it will have to be approved again."}` });
    if (yes === null) return;
    try {
      await api(`api/kiosks/${encodeURIComponent(device)}`, { method: "DELETE" });
      toast(`${kiosk.name} deleted`);
      if (location.hash === "#/kiosks") again();
      else location.hash = "#/kiosks";
    } catch (err) {
      toast(`Couldn't delete ${kiosk.name}: ${err.message}`);
    }
  };

  const node = h("section", { class: "right", "aria-label": kiosk.name },
    kiosk.access !== "approved" ? accessCard(kiosk) : null,
    h("div", { class: "card" },
      h("div", { class: "head" },
        h("span", { class: "kioskmark" }, icon("screen", 32)),
        h("div", { class: "grow" }, headName, headModel),
        state),
      row("Connection", null, connection),
      row("Kiosk Satellite", null, versionVal)),
    section("Voice Match"),
    features,
    section("Vision Match"),
    visionFeatures,
    section("Fleet Management"),
    fleetFeatures,
    section("Configuration backups", "Full Kiosk Satellite exports saved on Ground Control. Import one in Kiosk Satellite to restore this kiosk.", backupNowBtn),
    backupsCard,
    section("Who is talking"),
    h("div", { class: "card" }, nowBox, h("div", { class: "tl", style: { paddingTop: "4px" } }, chartBox),
      h("p", { class: "hint", style: { margin: 0 } }, "Each check of the current command. A colored dot passed and a red one means someone else.")),
    section("Live vision"),
    h("div", { class: "card" }, seeBox, h("div", { class: "tl", style: { paddingTop: "4px" } }, strip),
      h("p", { class: "hint", style: { margin: 0 } }, "Each look of the current vision session on a kiosk with Vision Match on.")),
    section("Looks", "Vision Match looks a day. An empty look found no face or hand and opened no session."),
    h("div", { class: "card" }, days.length
      ? days.map((d) => h("div", { class: "row" },
        h("div", { class: "grow" }, h("div", { class: "rt" },
          new Date(`${d.day}T12:00:00`).toLocaleDateString([], { weekday: "short", month: "short", day: "numeric" }))),
        h("span", { class: "pvs" },
          ...[[d.looks, "looks"], [d.empty, "empty"], [d.sessions, "sessions"]].map(([v, label]) =>
            h("span", { class: "pv" }, h("b", {}, v.toLocaleString()), h("small", {}, label))))))
      : h("div", { class: "empty" }, "No looks from this kiosk in the last 7 days.")),
    section("Events"),
    log,
    section("Recent sessions", null, h("a", { class: "txtlink", href: "#/sessions" }, "All sessions")),
    h("div", { class: "card" }, recent),
    h("div", { style: { display: "flex", justifyContent: "flex-end", gap: "8px", marginTop: "16px" } },
      kiosk.access === "approved" ? h("button", { class: "btn danger sm", onclick: removeAccess }, "Remove access") : null,
      h("button", { class: "btn out danger sm", onclick: remove }, "Delete kiosk")));
  return { node, cleanup: () => { events.close(); clearInterval(seeTimer); } };
}
