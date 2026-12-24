// Preset ban-regex rules (antislop) for Roleplay Chat — opt-in per chat.
// The eight patterns mirror the operator's regex.yml banlist (the "not X but Y"
// family + minimizers + comma-splice body-language beats). Pure module: Node-testable, no DOM.
// Enabled presets are merged with the chat's custom banRegex and sent as
// ban_regex per request (which REPLACES the server defaults for that chat).

export const BAN_PRESETS = [
  {
    id: "not-x-but-y",
    label: "“not X but Y”",
    desc: "Bans “not (just/only/merely/simply) X but (also) Y” pivots.",
    pattern: String.raw`\bnot\s+(?:just|only|merely|simply)\s+[^.!?\n]{1,60}?\s*(?:[,;:\u2014\u2013-])?\s*but\s+(?:also\s+)?\w`,
  },
  {
    id: "not-only-but-also",
    label: "“not only X but also Y”",
    desc: "Bans the “not only … but also …” construction.",
    pattern: String.raw`\bnot\s+only\s+[^.!?\n]{1,60}?\bbut\s+also\s+\w`,
  },
  {
    id: "its-not-x-its-y",
    label: "“it’s not X — it’s Y”",
    desc: "Bans “it’s not (just/only/merely/simply) X — it’s Y” reframes.",
    pattern: String.raw`\bit(?:'s|\u2019s|\s+is)\s+not\s+(?:just|only|merely|simply)\s+[^.!?\n]{1,60}?[,;:\u2014\u2013-]\s*it(?:'s|\u2019s|\s+is)\b`,
  },
  {
    id: "x-is-not-about-y",
    label: "“X is not about Y — it’s about Z”",
    desc: "Bans “X is not (just/only) (about) Y — it’s (about) Z” reframes.",
    pattern: String.raw`\b\w+\s+is\s+not\s+(?:just\s+|only\s+|merely\s+)?(?:about\s+)?[^.!?\n]{1,60}?[,;:\u2014\u2013-]\s*it(?:'s|\u2019s|\s+is)\s+(?:about\s+)?\w`,
  },
  {
    id: "more-than-just",
    label: "“more than just X”",
    desc: "Bans “more than just (a/an/the) X” minimizers.",
    pattern: String.raw`\bmore\s+than\s+just\s+(?:a|an|the)?\s*\w+`,
  },
  {
    id: "less-about-more-about",
    label: "“less about X and more about Y”",
    desc: "Bans “less about X and more (so much more) about Y” pivots.",
    pattern: String.raw`\bless\s+about\s+[^.!?\n]{1,40}?\s+and\s+(?:more|so\s+much\s+more)\s+about\s+\w`,
  },
  {
    id: "contraction-comma-splice",
    label: "Contraction comma-splice",
    desc: "Bans “isn’t/aren’t/… , it/he/… ” contraction comma-splice reframes.",
    pattern: String.raw`\b(?:is|are|was|were|does|do|did|has|have|had|can|could|will|would|should)n['\u2019]t\b[^.;!?\n]{0,80}[;.\u2014\u2013-]\s*(?:it|he|she|they|this|that|there|instead|rather)\b`,
  },
  {
    id: "body-language-comma-splice",
    label: "Body-language comma-splice",
    desc: "Bans comma-splice body-language beats (“…, eyes/gaze/hands …ing/…ly”).",
    pattern: String.raw`(?<!said)(?<!says)(?<!say)(?<!asked)(?<!asks)(?<!replied)(?<!replies)(?<!muttered)(?<!murmured)(?<!whispered)(?<!called)(?<!calls)(?<!answered)(?<!told)(?<!added)(?<!began)(?<!continued)(?<!snapped)(?<!growled)(?<!laughed)(?<!sighed),(?!\s*[\"\u201d'\u2019])(?![^,.;!?\n]*\b(?:is|are|was|were|am|be|been|being|has|have|had|do|does|did|will|would|shall|can|could|should|may|might|must|isn['\u2019]t|aren['\u2019]t|wasn['\u2019]t|weren['\u2019]t|don['\u2019]t|doesn['\u2019]t|didn['\u2019]t|won['\u2019]t|can['\u2019]t|couldn['\u2019]t|shouldn['\u2019]t|wouldn['\u2019]t|hasn['\u2019]t|haven['\u2019]t|hadn['\u2019]t)\b)(?![^,.;!?\n]*\b(?:said|says|say|asked|asks|replied|replies|muttered|murmured|whispered|called|calls|answered|told|added|began|continued|snapped|growled|laughed|sighed)\b)[^,.;!?\n]*?(?:\b(?:head|eyes|gaze|hands?|fingers?|lips?|mouth|jaw|breath|shoulders?|chest|back|voice|body|frame|face|brow|hair|legs?|arms?|knees?|pulse|heart|throat)\b|\b\w+ing\b|\b\w+ly\b)`,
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