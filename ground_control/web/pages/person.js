// One person: their color on the kiosks, their voice on each device model and their face.
import { api, audioUrl } from "../api.js";
import { listen } from "../live.js";
import { again, ago, ask, card, disc, fold, h, icon, menu, pageHead, plural, section, tip, toast } from "../ui.js";
import { deviceKinds } from "../voices.js";

const COLORS = [["#56814F", "Green"], ["#7A5BA6", "Violet"], ["#8A6516", "Ochre"], ["#3D64A8", "Blue"],
  ["#3F7F86", "Teal"], ["#9A4A86", "Magenta"]];

// Face Recognition's guided capture, as Ground Control reports it.
const FACE_STEPS = { look: "Look at the screen", side_a: "Turn your head a little to one side", side_b: "Now a little to the other side",
  far: "Take a step back" };
const FACE_HINTS = { ok: "", no_face: "No face in view", several_faces: "Only one person should be in view",
  closer: "Come a little closer", farther: "Step back a little more", look_at_screen: "Look at the screen",
  turn_more: "Turn a little more", turn_less: "Turn back a little", other_side: "Now to the other side",
  too_dark: "Too dark to see the face", other_face: "That's a different face" };

const trash = (label, onclick) => h("button", { class: "ib", type: "button", "aria-label": label, title: "Delete", onclick }, icon("trash", 20));

/** Ask, delete and draw the page again. */
const removal = (path, question) => async () => {
  if (!await ask({ ...question, ok: "Delete", danger: true })) return;
  try {
    await api(path, { method: "DELETE" });
    again();
  } catch (err) { toast(err.message); }
};

// ── Voice ───────────────────────────────────────────────────────────────

function voiceCard(p, kiosks) {
  const kinds = deviceKinds(kiosks);
  const recordings = p.enrollments || [];
  const covered = new Set(p.models || []);
  const models = kinds.map(([model, ks]) => {
    const on = covered.has(model);
    const seconds = recordings.filter((e) => e.model === model).reduce((a, e) => a + e.seconds, 0);
    const target = ks.find((k) => k.connected && k.enroll);
    const end = on ? h("span", { class: "val" }, seconds ? `${Math.round(seconds)} s` : "Enrolled")
      : target ? h("a", { class: "btn fill", href: `#/enroll/${p.id}/${encodeURIComponent(target.device_id)}`, "aria-label": `Enroll ${p.name} on ${target.name}` }, "Enroll")
        : h("span", { class: "val" }, ks.some((k) => k.connected) ? "Enrollment is off" : "Offline");
    const names = ks.map((k) => k.name).join(", ");
    return h("div", { class: "row slim nowrap" }, h("span", { class: `mk1 ${on ? "on" : ""}` }, icon(on ? "check" : "mic", 16)),
      h("div", { class: "grow" }, h("div", { class: "rt" }, model), names === model ? null : h("div", { class: "rd" }, names)), end);
  });
  const rows = recordings.map((e) => {
    const where = e.device_name || "Uploaded file";
    return h("div", { class: "row slim nowrap" }, h("div", { class: "grow" }, h("div", { class: "rt" }, where),
      h("div", { class: "rd" }, [e.model, `${e.seconds} s of speech`, ago(e.at)].filter(Boolean).join(", "))),
    trash(`Delete the ${where} recording`, removal(`api/people/${p.id}/enrollments/${e.id}`,
      { title: "Delete this recording?", text: `The recording from ${where} has ${e.seconds} s of speech. ${p.name}'s voice is rebuilt without it.` })));
  });
  return section("Voice", card(models.length ? models : h("div", { class: "empty" }, "Connect a kiosk to enroll a voice."),
    rows.length ? fold(plural(rows.length, "recording"), rows) : null),
  { help: [`Every microphone sounds different. Enroll once on each device model ${p.name} talks to. It takes about 45 seconds of reading aloud.`,
    "The kiosk needs Allow enrollment here on under Settings > Ground Control > Voice Match."] });
}

// ── Face ────────────────────────────────────────────────────────────────

/** The face pictures of the newest capture, small. */
function faceThumbs(p) {
  const e = (p.face_enrollments || []).at(-1);
  if (!e) return null;
  return h("div", { class: "facethumbs", role: "list", "aria-label": "Face pictures from the latest capture" },
    (e.crop_names || []).map((name) => {
      const slot = h("span", { role: "listitem" });
      const img = h("img", { alt: "", width: 72, height: 72 });
      slot.append(img);
      audioUrl(`api/people/${p.id}/faces/${e.id}/${name}`).then((url) => { img.src = url; }).catch(() => slot.remove());
      return slot;
    }));
}

/** The capture's live progress: the kiosk, the step, how far and what to fix, and Stop. */
function captureView(onStop) {
  const where = h("div", { class: "cwhere" });
  const step = h("div", { class: "cstep" });
  const segs = h("div", { class: "csegs", "aria-hidden": "true" });
  const have = h("span", {});
  const hint = h("span", { class: "chip c-warn", hidden: true });
  const stop = h("button", { class: "btn out", type: "button", title: "The pictures from finished steps are kept",
    onclick: async () => { stop.disabled = true; if (!await onStop()) stop.disabled = false; } }, "Stop");
  const node = h("div", { class: "capture", role: "status", "aria-live": "polite", hidden: true },
    h("div", { class: "chead" }, h("div", { class: "grow" }, where, step), stop), segs, h("div", { class: "cline" }, have, hint));
  const show = (e, kiosk) => {
    node.hidden = false;
    stop.disabled = false;
    const steps = e.steps || 4;
    const i = Math.min(e.step_index ?? 0, steps - 1);
    where.textContent = `On ${kiosk}, step ${i + 1} of ${steps}`;
    step.textContent = FACE_STEPS[e.step] || "Starting";
    const part = e.need ? Math.min(1, (e.have || 0) / e.need) : 0;
    segs.replaceChildren(...Array.from({ length: steps }, (_, n) =>
      h("span", {}, h("i", { style: { width: `${n < i ? 100 : n === i ? Math.round(part * 100) : 0}%` } }))));
    have.textContent = e.need ? `${e.have || 0} of ${e.need} pictures` : "";
    const text = FACE_HINTS[e.hint] || "";
    hint.hidden = !text;
    hint.textContent = text;
  };
  const starting = (kiosk) => {
    node.hidden = false;
    stop.disabled = false;
    where.textContent = `On ${kiosk}`;
    step.textContent = "Waiting for the kiosk to start";
    segs.replaceChildren();
    have.textContent = "";
    hint.hidden = true;
  };
  return { node, show, starting, hide: () => { node.hidden = true; } };
}

function faceCard(p, kiosks) {
  const captures = p.face_enrollments || [];
  const ready = kiosks.filter((k) => k.connected && k.access === "approved" && k.features?.vision_match && k.features?.face_recognition);
  const name = (id) => kiosks.find((k) => k.device_id === id)?.name || "a kiosk";
  const sel = h("select", { class: "fld", id: "face-kiosk", "aria-label": "Kiosk to capture on" }, ready.map((k) => h("option", { value: k.device_id }, k.name)));
  const go = h("button", { class: `btn ${p.has_face ? "out" : "fill"}`, type: "button" }, p.has_face ? "Capture again" : "Capture face");
  const bar = h("div", { class: "row nowrap" }, ready.length ? [h("div", { class: "grow" }, sel), go]
    : h("div", { class: "rd" }, "Needs a connected kiosk with Face Recognition on."));
  let capturing = null;
  const live = captureView(async () => {
    try {
      await api(`api/kiosks/${encodeURIComponent(capturing)}/enroll_stop`, { method: "POST" });
      return true;
    } catch (err) { toast(err.message); return false; }
  });
  const running = (on) => {
    bar.hidden = on;
    if (!on) live.hide();
  };
  go.addEventListener("click", async () => {
    go.disabled = true;
    const id = sel.value;
    // Set first: the kiosk's first message can be here before the answer.
    capturing = id;
    try {
      await api(`api/kiosks/${encodeURIComponent(id)}/enroll`, { method: "POST", json: { person_id: p.id, kind: "face" } });
      if (live.node.hidden && !bar.hidden) { running(true); live.starting(name(id)); }
    } catch (err) { toast(err.message); }
    go.disabled = false;
  });
  // A capture for this person, started here, on the kiosk or from another browser.
  const event = (e) => {
    if (e.device_id) capturing = e.device_id;
    if (e.type === "face_enroll_start") {
      running(true);
      live.show({ step: "look", step_index: 0, steps: e.steps?.length || 4, have: 0, need: e.steps?.[0]?.need || 0, hint: "ok" }, name(e.device_id));
    } else if (e.type === "face_enroll_progress") {
      running(true);
      live.show(e, name(e.device_id));
    } else if (e.type === "face_enroll_saved") {
      toast(`Saved ${e.crops} face pictures`);
      again();
    } else if (e.type === "face_enroll_error") {
      running(false);
      toast(e.message || "Nothing was saved");
    }
  };
  const rows = captures.map((e) => {
    const where = e.source?.device_name || "Unknown kiosk";
    return h("div", { class: "row slim nowrap" }, h("div", { class: "grow" }, h("div", { class: "rt" }, where),
      h("div", { class: "rd" }, `${e.crops} pictures, ${ago(e.at)}`)),
    trash(`Delete the ${where} capture`, removal(`api/people/${p.id}/faces/${e.id}`,
      { title: "Delete this capture?", text: `The capture from ${where} has ${e.crops} pictures. ${p.name}'s face is rebuilt without them.` })));
  });
  return { event, node: section("Face", card(
    faceThumbs(p) || h("div", { class: "empty" }, "No face yet."),
    rows.length ? fold(plural(rows.length, "capture"), rows) : null, live.node, bar),
  { help: `${p.name} follows four steps on the kiosk's screen for about half a minute. Another capture in different light helps.` }) };
}

// ── The page ────────────────────────────────────────────────────────────

export async function render({ id }) {
  const [{ people }, { kiosks }] = await Promise.all([api("api/people"), api("api/kiosks")]);
  const p = people.find((x) => x.id === id);
  if (!p) return { title: "People", nodes: [pageHead("Person", { back: "#/people" }), card(h("div", { class: "empty" }, "This person isn't here anymore."))] };

  const rename = async () => {
    const name = await ask({ title: "Rename", field: { label: "Name", value: p.name }, ok: "Save" });
    if (!name || name === p.name) return;
    try {
      await api(`api/people/${p.id}`, { method: "PATCH", json: { name } });
      toast("Renamed");
      again();
    } catch (err) { toast(err.message); }
  };
  const forget = async () => {
    if (!await ask({ title: `Forget ${p.name}?`, text: "Their voice and face are deleted with every recording and face picture.", ok: "Forget", danger: true })) return;
    try {
      await api(`api/people/${p.id}`, { method: "DELETE" });
      location.hash = "#/people";
    } catch (err) { toast(err.message); }
  };
  const lead = disc(p, "big");
  const swatches = h("div", { class: "swatches", role: "radiogroup", "aria-label": "Color on the kiosk" });
  const drawColor = () => {
    lead.style.background = p.color || "var(--fill)";
    swatches.replaceChildren(...COLORS.map(([c, label]) => {
      const on = c.toLowerCase() === (p.color || "").toLowerCase();
      return h("button", { class: "swatch", type: "button", role: "radio", "aria-checked": String(on), "aria-label": label, title: label,
        onclick: async () => {
          if (on) return;
          const was = p.color;
          p.color = c;
          drawColor();
          swatches.querySelector("[aria-checked=true]")?.focus();
          try { await api(`api/people/${p.id}`, { method: "PATCH", json: { color: c } }); toast("Color saved"); }
          catch (err) { p.color = was; drawColor(); toast(err.message); }
        } }, h("span", { style: { background: c } }));
    }));
  };
  drawColor();

  const face = faceCard(p, kiosks);
  const stop = listen((e) => {
    if (e.person_id === p.id) {
      if (e.type?.startsWith("face_enroll_")) face.event(e);
      else if (e.type === "enroll_saved") again();
    }
  });
  return {
    title: p.name,
    nodes: [
      pageHead(p.name, { back: "#/people", lead, actions: [swatches,
        tip("the color", `The Echo Dot ring and the Echo Show screen take this color while ${p.name} is talking.`),
        menu([{ label: "Rename", icon: "edit", onclick: rename },
          { label: "Record more voice", icon: "mic", href: `#/enroll/${p.id}` },
          { label: `Forget ${p.name}`, icon: "trash", danger: true, onclick: forget }])] }),
      h("div", { class: "cols" }, voiceCard(p, kiosks), face.node),
    ],
    cleanup: stop,
  };
}
