// The device models in the house and which of them know a person's voice.

/** Approved kiosks by model. One that doesn't say its model is on its own, under its name. */
export function deviceKinds(kiosks) {
  const byModel = new Map();
  for (const k of kiosks.filter((x) => x.access === "approved")) {
    const model = k.model || k.name;
    if (!byModel.has(model)) byModel.set(model, []);
    byModel.get(model).push(k);
  }
  return [...byModel.entries()].sort(([a], [b]) => a.localeCompare(b));
}

/** How many of the house's device models a person's voice was enrolled on. */
export function voiceCoverage(p, kinds) {
  // A kiosk that doesn't say its model can't be matched to a recording, so it isn't counted.
  const known = kinds.filter(([, ks]) => ks.some((k) => k.model));
  const covered = new Set(p.has_voice ? p.models || [] : []);
  return { n: known.filter(([model]) => covered.has(model)).length, of: known.length };
}
