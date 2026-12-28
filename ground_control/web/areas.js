// The head of Settings and its tabs. Logs is one of them, on a page of its own.
import { pageHead, tabs } from "./ui.js";

export const AREAS = [["voice-match", "Voice Match"], ["vision-match", "Vision Match"], ["fleet", "Fleet"], ["backups", "Backups"], ["system", "System"], ["logs", "Logs"]];

export const settingsHead = (on) => [pageHead("Settings", { icon: "tune" }),
  tabs("Settings", AREAS.map(([key, label]) => [`#/settings/${key}`, label, key]), on)];
