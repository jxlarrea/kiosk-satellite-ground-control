// The theme, set before the page draws so it never flashes the other one:
// the one picked in Ground Control, or the browser's own.
(() => {
  const KEY = "ground-control-theme";
  const system = matchMedia("(prefers-color-scheme: dark)");
  const read = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
  let picked = read();
  if (picked !== "light" && picked !== "dark") picked = null;
  const apply = () => {
    document.documentElement.dataset.theme = picked || (system.matches ? "dark" : "light");
    window.dispatchEvent(new Event("gc-theme"));
  };
  window.gcTheme = {
    /** "light", "dark" or "system". */
    get picked() { return picked || "system"; },
    get dark() { return document.documentElement.dataset.theme === "dark"; },
    pick(name) {
      picked = name === "system" ? null : name;
      try { if (picked) localStorage.setItem(KEY, picked); else localStorage.removeItem(KEY); } catch { /* storage blocked */ }
      apply();
    },
  };
  system.addEventListener("change", apply);
  apply();
})();
