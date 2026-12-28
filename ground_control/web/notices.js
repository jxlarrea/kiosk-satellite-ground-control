// What needs a look, for the Overview and the count next to it in the list of sections.
import { api } from "./api.js";
import { again, answersLabel, h, icon, kioskIcon, missingPeople, notice, toast } from "./ui.js";

export async function setAccess(kiosk, access) {
  try {
    await api(`api/kiosks/${encodeURIComponent(kiosk.device_id)}/access`, { method: "POST", json: { access } });
    toast(access === "approved" ? `${kiosk.name} approved` : `${kiosk.name} declined`);
    again();
  } catch (err) {
    toast(`Couldn't change ${kiosk.name}'s access: ${err.message}`);
  }
}

/** The buttons for a kiosk that isn't approved. */
export const accessButtons = (k) => [
  k.access === "pending" ? h("button", { class: "btn txt", type: "button", onclick: () => setAccess(k, "declined") }, "Decline") : null,
  h("button", { class: "btn fill", type: "button", onclick: () => setAccess(k, "approved") }, "Approve")];

const linkTo = (href, label) => h("a", { class: "btn out", href }, label);

/** Every notice as a function that draws it, the most pressing first. */
export function notices({ status, kiosks, people, settings }) {
  const out = [];
  for (const k of kiosks.filter((x) => x.access === "pending")) {
    out.push(() => notice({ icon: kioskIcon(k), title: `${k.name} is waiting for approval`, text: k.model || null, actions: accessButtons(k) }));
  }
  const restored = status.sessions_restored;
  if (restored) {
    out.push(() => notice({ icon: "backup", title: "The sessions database was damaged",
      text: `${restored.backup
        ? `It was restored from the backup made on ${new Date(restored.backup * 1000).toLocaleString([], { month: "long", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit" })}. Sessions saved after that are gone.`
        : "There was no backup to restore, so the list of sessions starts empty."} People, kiosks and settings are not affected. The damaged file was kept in the data folder.` }));
  }
  if (status.backup_error) {
    out.push(() => notice({ icon: "backup", title: "The last backup failed", text: status.backup_error.text, actions: linkTo("#/settings/backups", "Review") }));
  }
  if (settings.cuda && !settings.on_gpu) {
    out.push(() => notice({ icon: "chip", title: "No usable GPU was found", text: "CUDA is on but everything runs on the CPU.", actions: linkTo("#/settings/logs", "Logs") }));
  }
  if (settings.vision_error && kiosks.some((k) => k.access === "approved" && k.features?.vision_match)) {
    out.push(() => notice({ icon: "eye", title: "Vision Match can't run", text: settings.vision_error, actions: linkTo("#/settings/logs", "Logs") }));
  }
  for (const k of kiosks.filter((x) => x.access === "approved" && missingPeople(x.features, people))) {
    out.push(() => notice({ icon: "people", title: `${k.name} has users to link again`, text: `Answers: ${answersLabel(k.features, people)}.`,
      actions: linkTo(`#/kiosks/${encodeURIComponent(k.device_id)}/features`, "Review") }));
  }
  return out;
}

/** A newer Ground Control. Good to know, so it doesn't count as something to fix. */
export const updateNotice = (update) => notice({ icon: "download", tone: "info", title: `Ground Control ${update.version} is available`,
  text: "To update, pull the new image and recreate the container.",
  actions: [h("a", { class: "btn txt", href: update.changelog_url, target: "_blank", rel: "noopener" }, "What's new"),
    h("a", { class: "btn out", href: update.repo_url, target: "_blank", rel: "noopener" }, icon("github", 18), "GitHub")] });
