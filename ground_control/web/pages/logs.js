// Logs: what the service has been doing since it started, newest first,
// with the report to attach to an issue.
import { api } from "../api.js";
import { settingsHead } from "../areas.js";
import { copy, download, h, icon, notice, plural, seg, tip, toast, toggle } from "../ui.js";

const POLL_MS = 2000;
const SHOWN = 1000;
const LEVELS = [["DEBUG", "All"], ["INFO", "Info"], ["WARNING", "Warnings"], ["ERROR", "Errors"]];
const RANK = { DEBUG: 10, INFO: 20, WARNING: 30, ERROR: 40, CRITICAL: 50 };
const LABEL = { DEBUG: "Debug", INFO: "Info", WARNING: "Warning", ERROR: "Error", CRITICAL: "Critical" };

function time(t) {
  const d = new Date(t * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

function day(t) {
  return new Date(t * 1000).toLocaleDateString([], { month: "short", day: "numeric" });
}

/** Where a line came from, without the package name every one of them starts with. */
function where(logger) {
  return logger === "ground_control" ? "main" : logger.replace(/^ground_control\./, "");
}

function asText(e) {
  const t = new Date(e.t * 1000);
  const stamp = `${t.toLocaleDateString("en-CA")} ${time(e.t)}`;
  return `${stamp} ${e.level.padEnd(7)} ${e.logger}: ${e.message}${e.exc ? `\n${e.exc}` : ""}`;
}

export async function render() {
  const first = await api("api/logs");
  const entries = first.entries;
  let last = first.last;
  const state = { level: "INFO", q: "" };

  const list = h("div", { class: "logs", role: "log", "aria-live": "off" });
  const count = h("span");

  function shown() {
    const q = state.q.toLowerCase();
    const floor = RANK[state.level];
    const out = [];
    for (let i = entries.length - 1; i >= 0 && out.length < SHOWN; i -= 1) {
      const e = entries[i];
      if ((RANK[e.level] ?? 20) < floor) continue;
      if (q && !`${e.logger} ${e.message} ${e.exc || ""}`.toLowerCase().includes(q)) continue;
      out.push(e);
    }
    return out;
  }

  function row(e) {
    const lv = e.level.toLowerCase();
    return h("div", { class: `logrow lv-${lv}` },
      h("span", { class: "lt", title: day(e.t) }, time(e.t)),
      h("span", { class: `lvl lv-${lv}` }, LABEL[e.level] || e.level),
      h("span", { class: "lw" }, where(e.logger)),
      h("span", { class: "lm" }, e.message,
        e.exc ? h("details", {}, h("summary", {}, "Details"), h("pre", {}, e.exc)) : null));
  }

  function draw() {
    const rows = shown();
    list.replaceChildren(...(rows.length ? rows.map(row)
      : [h("div", { class: "empty" }, state.q ? "No lines match." : "Nothing at this level yet.")]));
    count.textContent = rows.length === SHOWN ? `Newest ${SHOWN} lines` : plural(rows.length, "line");
  }

  // New lines every few seconds, while the page is open and visible.
  let timer = null;
  let gone = false;
  async function poll() {
    if (gone) return;
    if (!document.hidden) {
      try {
        const got = await api(`api/logs?after=${last}`);
        if (got.entries.length) {
          entries.push(...got.entries);
          if (entries.length > 5000) entries.splice(0, entries.length - 5000);
          draw();
        }
        last = got.last;
      } catch {
        // The service restarting: try again on the next round.
      }
    }
    if (!gone) timer = setTimeout(poll, POLL_MS);
  }

  const levels = seg("Show", LEVELS, state.level, (k) => { state.level = k; draw(); });
  const search = h("input", { type: "search", placeholder: "Search", "aria-label": "Search the log" });
  search.addEventListener("input", () => { state.q = search.value; draw(); });

  const detailed = toggle(first.detailed, "Detailed logs", async (on) => {
    await api("api/logs", { method: "PATCH", json: { detailed: on } });
    toast(on ? "Detailed logs on until Ground Control restarts" : "Detailed logs off");
    if (on && RANK[state.level] > RANK.DEBUG) levels.querySelector("button").click();
  });

  async function save() {
    try {
      const r = await api("api/logs/report");
      const name = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "")?.[1] || "ground-control-logs.txt";
      download(URL.createObjectURL(await r.blob()), name);
    } catch (err) {
      toast(`Couldn't download the logs: ${err.message}`);
    }
  }

  draw();
  timer = setTimeout(poll, POLL_MS);

  return {
    title: "Logs",
    nodes: [
      settingsHead("logs"),
      notice({ icon: "info", tone: "info", title: "Reporting an issue?", text: "Download the logs and attach them.",
        actions: h("button", { class: "btn fill", type: "button", onclick: save }, icon("download", 18), "Download") }),
      h("div", { class: "filters" }, levels, h("label", { class: "search" }, icon("search", 20), search),
        h("span", { class: "swlabel" }, detailed, "Detailed", tip("detailed logs", ["To report a problem you can repeat, turn this on and repeat it before you download the logs. It turns off when Ground Control restarts.",
          "The download has the version, the speaker model and every kiosk but never a token."])),
        h("button", { class: "ib", type: "button", "aria-label": "Copy the lines shown", title: "Copy the lines shown", onclick: () => copy(shown().slice().reverse().map(asText).join("\n")) }, icon("copy"))),
      h("div", { class: "card logcard" }, list, h("div", { class: "tfoot" }, count, h("span", {}, `Since Ground Control started on ${day(first.started)} at ${time(first.started)}`))),
    ],
    cleanup: () => { gone = true; clearTimeout(timer); },
  };
}
