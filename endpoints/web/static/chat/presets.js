// Preset ban-regex rules (antislop) for Roleplay Chat — opt-in per chat.
// The four patterns mirror the operator's config.yml sampling.ban_regex
// (the "not X but Y" family). Pure module: Node-testable, no DOM.
// Enabled presets are merged with the chat's custom banRegex and sent as
// ban_regex per request (which REPLACES the server defaults for that chat).

export const BAN_PRESETS = [
  {
    id: "not-x-but-y",
    label: "“not X but Y”",
    desc: "Bans “not (just/only/merely) X but (also) Y” pivots.",
    pattern: String.raw`\bnot\s+(?:just|only|merely)?\s*(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+(?:also\s+)?`,
  },
  {
    id: "not-only-but-also",
    label: "“not only X but also Y”",
    desc: "Bans the “not only … but also …” construction.",
    pattern: String.raw`\bnot\s+only\s+(?:(?!but\b|[.?!]).){1,50}?[,;:—–-]?\s*but\s+also\s+`,
  },
  {
    id: "its-not-x-its-y",
    label: "“it's not X — it's Y”",
    desc: "Bans “it's not (just/only/merely) X — it's Y” reframes.",
    pattern: String.raw`\bit'?s\s+not\s+(?:just|only|merely)?\s*(?:(?!it'?s\b|[.?!]).){1,50}?[,;:—–-]\s*it'?s\s+`,
  },
  {
    id: "x-is-not-about-y",
    label: "“X is not about Y — it's about Z”",
    desc: "Bans “X is not (just/only) (about) Y — it's (about) Z” reframes.",
    pattern: String.raw`\b(?:(?!is\b|[.?!]).){1,50}?is\s+not\s+(?:just\s+|only\s+)?(?:about\s+)?(?:(?!it'?s\b|[.?!]).){1,50}?[,;:—–-]\s*it'?s\s+(?:about\s+)?`,
  },
];

// Enabled preset ids -> patterns (unknown ids ignored, order preserved).
export function presetPatterns(enabledIds) {
  const enabled = new Set(enabledIds || []);
  return BAN_PRESETS.filter((p) => enabled.has(p.id)).map((p) => p.pattern);
}

// Presets first, then the chat's custom patterns; exact duplicates removed.
export function mergedBanRegex(settings) {
  const s = settings || {};
  const out = [];
  for (const p of [...presetPatterns(s.banPresets), ...(s.banRegex || [])]) {
    if (p && !out.includes(p)) out.push(p);
  }
  return out;
}