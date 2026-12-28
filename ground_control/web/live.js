// What the kiosks are doing right now, from the service's events.
import { socket } from "./api.js";
import { ago } from "./ui.js";

/** The service's events, one at a time to ``on``. Comes back on its own after
 * the service restarts and then calls ``back``. Returns how to stop it. */
export function listen(on, back = null) {
  let ws = null, timer = null, gone = false, was = false;
  const open = () => {
    ws = socket("api/events", { type: "listen" });
    ws.addEventListener("open", () => { if (was) back?.(); was = true; });
    ws.addEventListener("message", (m) => {
      let e;
      try { e = JSON.parse(m.data); } catch { return; }
      // First comes every kiosk as it is now, since one may have changed while the page loaded.
      for (const one of e.type === "kiosks" ? e.kiosks.map((k) => ({ ...k, type: "kiosk" })) : [e]) if (!gone) on(one);
    });
    ws.addEventListener("close", () => { if (!gone) timer = setTimeout(open, 3000); });
  };
  open();
  return () => { gone = true; clearTimeout(timer); ws.close(); };
}

/** Who is talking and who is in view at each kiosk. ``take(event)`` keeps it up to date. */
export function activity(people) {
  const byId = Object.fromEntries(people.map((p) => [p.id, p]));
  const talking = new Map(), here = new Map();
  return {
    /** Whether the event changed what a kiosk's state says. */
    take(e) {
      const id = e.device_id;
      switch (e.type) {
        case "session_start": talking.set(id, null); return true;
        case "speaker": if (e.name) talking.set(id, byId[e.id]?.name || e.name); return true;
        case "session_end": talking.delete(id); return true;
        case "vision_person": if (e.person?.name) here.set(id, e.person.name); else here.delete(id); return true;
        case "vision_end": here.delete(id); return true;
        case "kiosk": if (!e.connected) { talking.delete(id); here.delete(id); } return true;
        default: return false;
      }
    },
    /** A kiosk's state: the color of its dot, the words and whether something is going on. */
    state(k) {
      const id = k.device_id;
      if (k.access === "pending") return { color: "var(--warn)", text: "Waiting for approval" };
      if (k.access === "declined") return { color: "var(--error)", text: "Declined" };
      if (!k.connected) return { color: "var(--outline)", text: k.last_seen ? `Last seen ${ago(k.last_seen)}` : "Offline" };
      if (talking.has(id) || k.in_session) {
        const name = talking.get(id);
        return { color: "var(--ok)", text: name ? `${name} is talking` : "In a session", live: true };
      }
      if (here.has(id)) return { color: "var(--ok)", text: `${here.get(id)} is here`, live: true };
      return { color: "var(--ok)", text: "Connected" };
    },
  };
}
