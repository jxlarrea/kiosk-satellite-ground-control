// Settings, one tab per area. Each setting has a few words under it and the
// whole explanation behind its "?".
import { api, fileUrl, loggedIn, logOut } from "../api.js";
import { AREAS, settingsHead } from "../areas.js";
import { listen } from "../live.js";
import { again, ago, ask, card, chip, clock, copy, download, firstOf, fold, h, icon, inform, listOf, menu, notice, plural, range, row, section, seg, size, toast, toggle } from "../ui.js";

// Names these tabs had before.
const OLD = { "fleet-management": "fleet", backup: "backups", general: "system" };
const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const MODELS = [["light", "Light"], ["accurate", "Accurate"]];
const INTERVALS = { 12: "Every 12 hours", 24: "Every day", 72: "Every 3 days", 168: "Every week" };
const REPO = "https://github.com/jxlarrea/kiosk-satellite-ground-control";

const TEMPLATE = [
  "{%- if llm_context.device_id %}",
  "{%- set speaker_entity = device_entities(llm_context.device_id) | select('match', 'sensor\\..*_speaker$') | first | default('') %}",
  "{%- if speaker_entity %}",
  "The person speaking is in the \"{{ state_attr(speaker_entity, 'friendly_name') }}\" sensor. It changes from one request to the next, so whenever the answer depends on who is speaking (their name, \"my\", \"me\", \"mine\"), call GetLiveContext first and read that sensor. Never reuse a name from earlier in the conversation. If the sensor is empty, unknown or unavailable, nobody was identified.",
  "{%- endif %}",
  "{%- endif %}",
].join("\n");

/** Save settings and give back what they are now. Fails when they weren't saved. */
async function save(values, done = "Saved") {
  const now = await api("api/settings", { method: "PATCH", json: values });
  if (done) toast(done);
  return now;
}

const byDefault = (key) => `The default here is ${key === "accurate" ? "Accurate" : "Light"}.`;
const onlyWide = () => !matchMedia("(max-width: 860px)").matches;
const dayTime = (t, extra = {}) => new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", ...extra });
const pick = (label, options, current, onPick, id = null) => {
  let was = current;
  const sel = h("select", { class: "fld", id, "aria-label": label }, options.map(([value, text]) => h("option", { value, selected: value === current }, text)));
  sel.addEventListener("change", async () => {
    try { await onPick(sel.value); was = sel.value; }
    catch (err) { sel.value = String(was); toast(err.message); }
  });
  return sel;
};

// ── Voice Match ─────────────────────────────────────────────────────────

function voiceMatch(s, on) {
  const progress = h("div", { class: "row", role: "status", hidden: !s.rebuilding },
    h("div", { class: "grow" }, h("div", { class: "rt" }, "Updating voiceprints"), h("div", { class: "rd" }, "Kiosks keep using the current model until this finishes")));
  let poll = null;
  const wait = () => {
    progress.hidden = false;
    clearInterval(poll);
    poll = setInterval(async () => {
      let now;
      try { now = await api("api/settings"); } catch { return; /* the service is restarting */ }
      if (now.rebuilding) return;
      clearInterval(poll);
      toast(`Now using ${now.models[now.model]}`);
      again();
    }, 1000);
  };
  if (s.rebuilding) wait();
  on.close.push(() => clearInterval(poll));

  const model = seg("Speaker model", MODELS, s.model, async (key, label) => {
    const now = await save({ model: key }, null);
    if (now.rebuilding) { wait(); return; }
    toast(`Now using ${label}`);
    again();
  }, Object.keys(s.models));

  const usable = s.isolator_available && s.model === s.isolator_model;
  const isolationWhy = !s.isolator_available ? "The isolation model is not in this image" : !usable ? "Needs the Accurate speaker model" : null;
  const isolationTime = s.vulkan_slow ? `It runs on the CPU here: ${s.vulkan} was slower than this machine's CPU when both were timed.`
    : s.vulkan ? `Each command waits for it once the user stops talking. It runs on ${s.vulkan}.`
    : "Each command waits for it once the user stops talking: under a tenth of a second on an NVIDIA GPU and about half a second on a fast x86 CPU. It is too slow on a Raspberry Pi.";
  const alignerWhy = s.aligner_missing === "model" ? "The model is not in this install" : s.aligner_missing ? "Needs espeak-ng, which is not installed" : null;
  const pauses = s.finished_speaking_choices;

  return [
    section("Recognition", card(
      row("Speaker model", { sub: "Accurate suits most machines", control: model, help: [
        "Accurate makes the fewest mix-ups between people and with other voices.",
        "Light uses about a third of the CPU and suits a Raspberry Pi or Home Assistant Green. When another voice cuts in, the turn ends about a second later.",
        `Nobody has to record again when you switch. ${byDefault(s.default_model)}`] }),
      progress,
      row("Take short answers", { sub: "Accept a quick yes or no", control: toggle(s.short_answers, "Take short answers", (v) => save({ short_answers: v })), help: [
        "A one-word reply is too short to tell who is speaking. With this on, it is accepted when the voice is close to someone the kiosk answers. With this off, it is ignored.",
        "Only for kiosks set to answer allowed users."] }))),

    section("Trimming", card(
      row("Finished speaking detection", { sub: `After a pause of ${pauses.default} s or ${pauses.relaxed} s`,
        control: seg("Finished speaking detection", [["default", "Default"], ["relaxed", "Relaxed"]], s.finished_speaking, (key) => save({ finished_speaking: key }), Object.keys(pauses)),
        help: ["Relaxed gives people more time to think. Every reply comes about half a second later.",
          "With a TV on, a command can also end a few seconds late and include some of the TV's speech. Isolation removes most of that speech."] }),
      row("Use Wake Word Aligner", { sub: alignerWhy || "Leaves the end of the wake word out", warn: !!alignerWhy,
        control: toggle(s.aligner && !s.aligner_missing, "Use Wake Word Aligner", (v) => save({ aligner: v }), { disabled: !!s.aligner_missing }),
        help: ["Without it, a command can start with the \"xa\" of \"Alexa\". It works with any wake word and any wake word engine and doesn't delay the command.",
          "The kiosk needs Trimming and Talk right after the wake word on.",
          s.aligner_missing && s.aligner_missing !== "model" ? "The Docker images and the Home Assistant app include espeak-ng." : null] }),
      row("Use Isolation", { sub: isolationWhy || "Removes voices talking over the user", warn: !!isolationWhy,
        control: toggle(s.isolator && usable, "Use Isolation", (v) => save({ isolator: v }), { disabled: !usable }),
        help: ["Uses the user's voiceprint to remove other voices from under their words.", isolationTime, "The kiosk needs Trimming and Isolation on."] }),
      row("Silence after the last word", { sub: "Helps some speech to text engines", control: toggle(s.tail_silence, "Silence after the last word", (v) => save({ tail_silence: v })),
        help: `Sends ${s.tail_silence_s} seconds of silence after each command. Some speech to text, such as Google Cloud's, needs it to return the last word whole. It is plain silence and never the room after the word.` })),
    { help: "Trimming cuts other voices out between the user's words and shortens long pauses. Turn it on or off for each kiosk in Kiosk Satellite under Settings > Ground Control > Voice Match." }),

    card(fold("Fine tuning", [
      row("Recognition threshold", { sub: "How close a voice must be to a voiceprint",
        control: range("Recognition threshold", s.threshold, { min: 0.05, max: 0.95, step: 0.005, ends: ["More matches", "Fewer mix-ups"] }, (v) => save({ threshold: v })),
        help: ["Raise it if people get mixed up. Lower it if enrolled people show up as unknown.", `Each speaker model has its own. The default is ${s.default_threshold}.`] }),
      row("Other voice threshold", { sub: "When a voice stops counting as the user",
        control: range("Other voice threshold", s.other_threshold, { min: 0.05, max: 0.95, step: 0.005, ends: ["Keeps more", "Cuts more"] }, (v) => save({ other_threshold: v })),
        help: `Two checks in a row under this score mean someone else is talking. The default is ${s.default_other_threshold}.` })], { open: onlyWide(), lead: true })),
  ];
}

// ── Vision Match ────────────────────────────────────────────────────────

function visionMatch(s) {
  const names = { face: "Face Detection", hands: "Hand Gestures", recognition: "Face Recognition" };
  const model = (feature, about) => {
    const ms = s.vision_ms?.[feature];
    return row(names[feature], { help: [about, byDefault(s.vision_defaults[feature])], control: h("span", { class: "ctl" },
      ms == null ? null : h("span", { class: "val", title: "On this machine" }, `${ms < 10 ? ms : Math.round(ms)} ms`),
      seg(`${names[feature]} model`, MODELS, s.vision_models[feature], async (key, label) => {
        await save({ vision_models: { [feature]: key } }, `${names[feature]} now uses ${label}`);
        again();
      }, Object.keys(s.vision_choices[feature] || {}))) });
  };

  const saved = h("span", {}, "Counting");
  const removeAll = h("button", { class: "btn out danger", type: "button", disabled: true }, "Delete all");
  const show = (f) => {
    saved.textContent = f.frames ? `${plural(f.frames, "frame")}, ${size(f.bytes)}` : "None";
    removeAll.disabled = !f.frames;
  };
  api("api/frames").then(show).catch(() => { saved.textContent = "Not known"; });
  removeAll.addEventListener("click", async () => {
    if (!await ask({ title: "Delete all frames?", text: "Every frame kept with a vision session is deleted. The sessions keep their timeline, steps and times.", ok: "Delete", danger: true })) return;
    try {
      const gone = await api("api/frames", { method: "DELETE" });
      toast(`Deleted ${plural(gone.frames, "frame")}`);
      show({ frames: 0, bytes: 0 });
    } catch (err) { toast(err.message); }
  });
  const smallest = h("span", {});
  const drawSmallest = (now) => { smallest.textContent = `Smallest hand counted: ${Math.round(now.hand_min_size * 100)}% of the frame`; };
  drawSmallest(s);

  return [
    s.vision_error ? notice({ icon: "eye", title: "Vision Match can't run", text: s.vision_error }) : null,
    section("Models", card(
      model("face", "Both find every face looking at the kiosk. Accurate takes about 3 times as long."),
      model("hands", "Accurate reads the finger count right more often from 3 meters and in dim light. The hand model runs on every look, so on a CPU Accurate lowers how often each kiosk is checked."),
      model("recognition", "Accurate is better with small faces in dim light. It costs little because a known face is checked only every 2 seconds. Nobody has to capture their face again when you switch.")),
    { help: ["The times are how long one look takes on this machine.", "Turn Vision Match on for each kiosk in Kiosk Satellite under Settings > Ground Control > Vision Match."] }),

    section("Camera frames", card(
      row("Keep frames", { sub: "Up to 8 for each vision session", control: toggle(s.keep_frames, "Keep frames", (v) => save({ keep_frames: v })),
        help: `The first look, a face looking at the kiosk, each new finger count and the last look. They are deleted with their session after ${plural(s.keep_days, "day")}.` }),
      row("Saved now", { sub: saved, control: removeAll }))),

    card(fold("Fine tuning", [
      row("Face threshold", { sub: "How close a face must be to an enrolled one",
        control: range("Face threshold", s.face_threshold, { min: 0.05, max: 0.95, step: 0.005, ends: ["More matches", "Fewer mix-ups"] }, (v) => save({ face_threshold: v })),
        help: ["Raise it if people get mixed up. Lower it if enrolled people show up as unknown.", "A name also needs a face looking at the kiosk on two looks in a row or one very close match.",
          `Each Face Recognition model has its own. The default is ${s.default_face_threshold}.`] }),
      row("Hand sensitivity", { sub: smallest,
        control: range("Hand sensitivity", s.hand_sensitivity, { min: 1, max: 100, step: 1, ends: ["Close", "Far"] }, async (v) => drawSmallest(await save({ hand_sensitivity: v }))),
        help: "With a higher value, smaller hands farther away count too. With a lower value, a hand that is only a small part of the frame, such as one cut off at its edge, doesn't count. The default is 50." })], { open: onlyWide(), lead: true })),
  ];
}

// ── Fleet ───────────────────────────────────────────────────────────────

async function fleet(on) {
  let state = await api("api/fleet");
  const box = h("div", { class: "stack" });
  const dot = (color) => h("span", { class: "dot", style: { background: `var(--${color})` } });
  const change = async (run, done) => {
    try { state = await run(); toast(done); draw(); }
    catch (err) { toast(err.message); }
  };

  const rename = async (f) => {
    const name = await ask({ title: "Name this fleet", field: { label: "Fleet name", value: f.name, placeholder: `${f.leader.name} fleet` }, ok: "Save" });
    if (name) change(() => api(`api/fleet/${encodeURIComponent(f.vault_id)}`, { method: "PATCH", json: { name } }), "Saved");
  };
  const lead = async (f) => {
    const can = f.promotable_kiosks || [];
    if (!can.length) {
      inform({ title: "No kiosk can take over", content: h("p", { class: "dlgx" }, "Another kiosk can lead this fleet once it is connected, has Settings Sync on and doesn't lead or follow another fleet.") });
      return;
    }
    const id = await ask({ title: `Change the leader of ${f.name}`, ok: "Make leader",
      text: `The new leader gets the saved settings, profiles, plugins and Native Dashboards and turns on Lead this fleet. If ${f.leader.name} connects again, it stops leading.`,
      field: { label: "New leader", options: can.map((k) => [k.device_id, `${k.name}${k.in_fleet ? "" : " (not in this fleet)"}`]) } });
    const k = can.find((x) => x.device_id === id);
    if (k) change(() => api("api/fleet/promote", { method: "POST", json: { device_id: id, vault_id: f.vault_id } }), `${k.name} now leads ${f.name}`);
  };
  const remove = async (f) => {
    const yes = await ask({ title: `Remove ${f.name}?`, ok: "Remove", danger: true,
      text: "Its saved settings, profiles and Native Dashboards are deleted from Ground Control. Other fleets and the settings on each kiosk are not affected." });
    if (yes) change(async () => { await api(`api/fleet/${encodeURIComponent(f.vault_id)}`, { method: "DELETE" }); return api("api/fleet"); }, `${f.name} removed`);
  };

  const admin = (k) => (k.admin_url ? h("a", { class: "ib", href: k.admin_url, target: "_blank", rel: "noreferrer",
    "aria-label": `Open the remote admin of ${k.name}`, title: "Open remote admin" }, icon("open", 18)) : null);
  const follower = (m) => h("div", { class: "row slim nowrap", title: m.version ? `Kiosk Satellite ${m.version}` : null },
    dot(m.phase === "In sync" ? "ok" : m.phase === "Offline" || m.phase === "Left the fleet" ? "outline" : m.phase === "Declined" ? "error" : "warn"),
    h("div", { class: "grow" }, h("div", { class: "rt" }, m.name), m.profile && m.profile !== "default" ? h("div", { class: "rd" }, m.profile_name) : null),
    h("span", { class: "val" }, m.phase.startsWith("Needs ") ? `${m.phase.replace("Needs ", "Needs version ")}` : m.phase), admin(m));
  const one = (f) => {
    const l = f.leader;
    const holds = listOf([plural(f.profiles_count, "profile"), plural(f.dashboards_count, "dashboard")]);
    return h("div", { class: "card fleet" },
      h("div", { class: "fgh" }, h("span", { class: "si", style: { background: "var(--d1)" } }, icon("fleet", 23)),
        h("div", { class: "grow" }, h("h2", {}, f.name), h("div", { class: "rd" }, [holds, l.updated_at ? `saved ${ago(l.updated_at)}` : null].filter(Boolean).join(", "))),
        menu([{ label: "Rename", icon: "edit", onclick: () => rename(f) }, { label: "Change leader", icon: "star", onclick: () => lead(f) },
          { label: "Remove fleet", icon: "trash", danger: true, onclick: () => remove(f) }], `More for ${f.name}`)),
      h("div", { class: "row slim nowrap", title: l.version ? `Kiosk Satellite ${l.version}` : null }, dot(l.connected ? "ok" : "outline"),
        h("div", { class: "grow" }, h("div", { class: "rt" }, l.name), l.pending_promotion ? h("div", { class: "rd" }, "Taking over") : l.connected ? null : h("div", { class: "rd" }, "Offline")),
        chip("Leader", "c-ok", icon("star", 14)), admin(l)),
      f.followers.length ? firstOf(f.followers.map(follower), 8, "followers")
        : h("div", { class: "row slim" }, h("div", { class: "rd" }, "No followers yet. Add them on the leader under Settings > Fleet Management.")));
  };
  const draw = () => {
    const fleets = state.fleets || [];
    const how = card(fold(fleets.length ? "Add another fleet" : "How to add a fleet", h("ol", { class: "howto" },
      h("li", {}, "Pick the kiosk that will lead it."),
      h("li", {}, "On that kiosk, turn on Lead this fleet under Settings > Fleet Management."),
      h("li", {}, "Turn on Enable Fleet Management and Enable Settings Sync under Settings > Ground Control > Fleet Management.")), { open: !fleets.length, lead: true }));
    box.replaceChildren(section("Synced fleets", fleets.length ? h("div", { class: "cols" }, fleets.map(one)) : card(h("div", { class: "empty" }, "No fleet is synced through Ground Control yet.")),
      { help: ["Each kiosk with Lead this fleet and Settings Sync on has its fleet here, such as one for wall tablets and another for speakers.",
        "Followers keep getting settings and saving Native Dashboard changes here while their leader is offline."] }), how);
  };
  draw();
  let soon = null;
  on.close.push(() => clearTimeout(soon), listen((e) => {
    if (e.type !== "fleet" && e.type !== "kiosk") return;
    clearTimeout(soon);
    soon = setTimeout(() => api("api/fleet").then((now) => {
      if (JSON.stringify(now) === JSON.stringify(state)) return;
      state = now;
      draw();
    }).catch(() => {}), 100);
  }, again));
  return box;
}

// ── Backups ─────────────────────────────────────────────────────────────

async function backups(on) {
  let [state, kiosks] = await Promise.all([api("api/backups"), api("api/fleet")]);
  let poll = null;
  on.close.push(() => clearInterval(poll));

  const next = h("span", {});
  const zone = h("span", {});
  const day = h("select", { class: "fld", "aria-label": "Day", onchange: () => schedule({ day: Number(day.value) }).catch((err) => { toast(err.message); draw(); }) }, DAYS.map((label, i) => h("option", { value: i }, label)));
  const at = h("input", { class: "fld", type: "time", required: true, "aria-label": "Time" });
  const now = h("button", { class: "btn fill", type: "button" });
  const problem = h("div", {});
  const list = h("div", { class: "card" });
  const weekly = toggle(state.schedule.weekly, "Back up every week", (v) => schedule({ weekly: v }));

  const saved = (f) => {
    const path = `api/backups/${encodeURIComponent(f.name)}`;
    const when = dayTime(f.created, { year: "numeric" });
    const get = h("button", { class: "ib", type: "button", "aria-label": `Download the backup from ${when}`, title: "Download", onclick: async () => {
      get.disabled = true;
      try { download(await fileUrl(path), f.name); }
      catch (err) { toast(`Couldn't download the backup: ${err.message}`); }
      get.disabled = false;
    } }, icon("download", 20));
    const del = h("button", { class: "ib", type: "button", "aria-label": `Delete the backup from ${when}`, title: "Delete", onclick: async () => {
      if (!await ask({ title: "Delete this backup?", text: `The backup from ${when} is deleted from Ground Control. Copies you downloaded are not affected.`, ok: "Delete", danger: true })) return;
      try {
        await api(path, { method: "DELETE" });
        state = await api("api/backups");
        draw();
      } catch (err) { toast(err.message); }
    } }, icon("trash", 20));
    return h("div", { class: "row nowrap" }, h("div", { class: "grow" }, h("div", { class: "rt" }, when),
      h("div", { class: "rd" }, `${f.kind === "weekly" ? "Weekly" : "Made by hand"}, ${size(f.bytes)}`)), get, del);
  };
  const draw = () => {
    day.value = String(state.schedule.day);
    at.value = state.schedule.time;
    zone.textContent = state.schedule.timezone ? state.schedule.timezone.replaceAll("_", " ") : "";
    next.textContent = state.next ? `Next on ${dayTime(state.next, { weekday: "long" })}` : "Off";
    now.disabled = !!state.running;
    now.textContent = state.running ? "Backing up" : "Back up now";
    problem.hidden = !state.error;
    problem.replaceChildren(...(state.error ? [notice({ icon: "backup", title: `The backup failed at ${clock(state.error.at)}`, text: state.error.text })] : []));
    list.replaceChildren(...(state.backups.length ? firstOf(state.backups.map(saved), 6, "backups") : [h("div", { class: "empty" }, "No backups yet.")]));
  };
  const schedule = async (values) => {
    // The day and time are meant in this browser's time zone. The service's own is often UTC.
    state = await api("api/backups", { method: "PATCH", json: { ...values, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || null } });
    toast("Saved");
    draw();
  };
  // A time field reports every digit typed: save once it is left.
  at.addEventListener("blur", () => {
    if (!at.value) at.value = state.schedule.time;
    else if (at.value !== state.schedule.time) schedule({ time: at.value }).catch((err) => { toast(err.message); draw(); });
  });
  const watch = () => {
    clearInterval(poll);
    poll = setInterval(async () => {
      try { state = await api("api/backups"); } catch { return; /* the service is restarting */ }
      if (state.running) return;
      clearInterval(poll);
      draw();
      toast(state.error ? "The backup failed" : "Backup done");
    }, 1000);
  };
  now.addEventListener("click", async () => {
    now.disabled = true;
    try {
      state = await api("api/backups", { method: "POST" });
      watch();
    } catch (err) { toast(err.message); }
    draw();
  });
  draw();
  if (state.running) watch();

  const saveKiosks = async (values) => { kiosks = await api("api/fleet/settings", { method: "PATCH", json: values }); toast("Saved"); };
  const cfg = kiosks.config;
  const keep = h("input", { class: "fld num", id: "fbkeep", value: String(cfg.keep_backups), inputmode: "numeric" });
  keep.addEventListener("change", async () => {
    try { await saveKiosks({ keep_backups: keep.value.trim() ? Number(keep.value) : NaN }); }
    catch (err) { toast(err.message); }
    keep.value = String(kiosks.config.keep_backups);
  });
  return [
    problem,
    h("div", { class: "cols" },
      section("Ground Control", card(row("Back up every week", { sub: next, control: weekly }),
        row("Day and time", { sub: zone, control: h("span", { class: "ctl" }, day, at) })),
      { help: ["A zip with the people, their voices and faces, the kiosks and their backups, the settings and the sessions. The audio and frames of sessions are not included.",
        `The last ${state.keep_weekly} weekly backups are kept. If Ground Control is off at that time, the backup is made when it starts again.`] }),
      section("Kiosks", card(row("Back up kiosks", { sub: "The settings of each kiosk that allows it", control: toggle(cfg.auto_backups, "Back up kiosks automatically", (v) => saveKiosks({ auto_backups: v })) }),
        row("How often", { id: "fbint", control: pick("How often", (kiosks.interval_choices || [12, 24, 72, 168]).map((n) => [n, INTERVALS[n] || `Every ${n} hours`]), cfg.interval_hours, (v) => saveKiosks({ interval_hours: Number(v) }), "fbint") }),
        row("Keep for each kiosk", { id: "fbkeep", sub: "From 1 to 30", control: keep })),
      { help: ["For every approved kiosk with Enable Fleet Management and Enable Automatic Backups on. One that is offline when its backup is due is backed up when it connects again.",
        "Find each kiosk's backups on its page. The ones made by hand stay until you delete them."] })),
    section("Saved Ground Control backups", list, { action: now, help: "They are in the backups folder of Ground Control's data folder. Download one to keep a copy somewhere else. The ones made by hand stay until you delete them." }),
  ];
}

// ── System ──────────────────────────────────────────────────────────────

async function system(s) {
  const status = await api("api/status");
  const where = (gpu, what) => chip(gpu ? (s.vulkan ? "GPU (Vulkan)" : s.openvino && what === "vision" ? "Intel GPU (OpenVINO)" : "NVIDIA GPU (CUDA)") : "CPU", gpu ? "c-ok" : "");
  const quiet = (text) => h("span", { class: "val" }, text);
  const some = s.vulkan && !s.vision_on_gpu && s.vision_gpu_models?.length;
  const vision = !s.vision_loaded ? quiet("Loads with the first look") : some ? chip("GPU (Vulkan) and CPU", "c-ok") : where(s.vision_on_gpu, "vision");
  const looks = s.vision_max_looks ? `Up to ${s.vision_max_looks.face} face and ${s.vision_max_looks.hands} hand looks a second for each kiosk` : null;
  const engine = s.openvino ? `In the OpenVINO image, Vision Match runs on ${s.openvino} and voices are checked on the CPU.`
    : s.vulkan ? `In the Vulkan image, each model runs on ${s.vulkan} when that is faster than this machine's CPU. Both are timed when a model loads.`
    : "Set by the CUDA option, available in the Docker image on a machine with an NVIDIA GPU.";
  const host = `${location.hostname}:${s.port}`;
  const keep = [...new Set([1, 7, 30, 90, s.keep_days])].sort((a, b) => a - b).map((d) => [d, plural(d, "day")]);
  const showTemplate = () => inform({ title: "For your agent's instructions", content: h("pre", { class: "code" }, TEMPLATE) });
  return [
    h("div", { class: "cols" },
      section("Performance", card(
        row("Voices", { sub: s.cuda && !s.on_gpu ? "CUDA is on but no GPU is usable" : null, warn: true, control: where(s.on_gpu) }),
        row("Isolation", { control: s.isolator && s.isolator_on_gpu != null ? where(s.isolator_on_gpu) : quiet("Off") }),
        row("Vision", { sub: looks, control: vision })),
      { help: [engine, `Voice checks use ${plural(s.threads, "thread")}, set in the app's options.`, "Kiosks look at most 2 times a second for faces and 4 for hands."] }),
      section("History", card(
        row("Keep sessions for", { id: "keep", control: pick("Keep sessions for", keep, s.keep_days, (v) => save({ keep_days: Number(v) }), "keep"), help: "Older sessions are deleted with their audio and frames." }),
        row("Keep audio", { sub: "Needed to replay a session", control: toggle(s.keep_audio, "Keep audio", (v) => save({ keep_audio: v })), help: "Also needed to add a session to someone's voice." })))),
    section("Home Assistant", card(
      row("Tell your assistant who is speaking", { sub: "Paste this at the end of your agent's instructions",
        control: h("span", { class: "ctl" }, h("button", { class: "btn out", type: "button", onclick: showTemplate }, "View"),
          h("button", { class: "btn fill", type: "button", onclick: () => copy(TEMPLATE) }, icon("copy", 18), "Copy")),
        help: "One copy works for every kiosk. The agent needs the Assist API and each kiosk's Speaker sensor exposed to Assist." }),
      row("Address for kiosks on other networks", { sub: host, control: h("button", { class: "ib", type: "button", "aria-label": "Copy the address", title: "Copy", onclick: () => copy(host) }, icon("copy", 20)),
        help: "Kiosks on the same network connect on their own with their Home Assistant token." }),
      // Standalone only: the browser logged in with Home Assistant.
      loggedIn() ? row("This browser", { sub: "Signed in with Home Assistant", control: h("button", { class: "btn out", type: "button", onclick: logOut }, "Sign out") }) : null)),
    section("Ground Control", card(
      row("Theme", { control: seg("Theme", [["light", "Light"], ["dark", "Dark"], ["system", "System"]], window.gcTheme.picked, (key) => { window.gcTheme.pick(key); }) }),
      row("Version", { sub: status.version, control: h("a", { class: "btn out", href: REPO, target: "_blank", rel: "noreferrer" }, icon("github", 18), "GitHub") }))),
  ];
}

// ── The page ────────────────────────────────────────────────────────────

export async function render({ area } = {}) {
  const asked = OLD[area] || area;
  const current = AREAS.some(([key]) => key === asked) ? asked : "voice-match";
  const s = await api("api/settings");
  const on = { close: [] };
  const content = await { "voice-match": voiceMatch, "vision-match": visionMatch, fleet: () => fleet(on), backups: () => backups(on), system }[current](s, on);
  return {
    title: `${AREAS.find(([key]) => key === current)[1]} settings`,
    nodes: [settingsHead(current), content],
    cleanup: () => on.close.forEach((f) => f()),
  };
}
