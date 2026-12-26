// Roleplay Chat — DnD-style dice tool (pure engine, Node-testable).
// The user rolls from the composer tray; the result stays PENDING until
// Send, then commits as a permanent `dice` history message right after the
// user's action (append-only, cache-safe — the lore-message pattern). The
// message carries its own narrator directive, so no system-prompt change is
// ever needed and it works with any endpoint (fork or BeaverNet).
// AUTO MODE (settings.dice.auto, default OFF): when a chat opts in, every sent
// action rolls the chat's saved dice setup automatically at Send time — no tray
// clicks. A manual pending roll takes priority; the tray checkbox toggles it.

export const DICE = [4, 6, 8, 10, 12, 20, 100];
export const DC_PRESETS = [
  { id: "easy", label: "Easy (DC 10)", dc: 10 },
  { id: "medium", label: "Medium (DC 15)", dc: 15 },
  { id: "hard", label: "Hard (DC 20)", dc: 20 },
];

export const OUTCOME_LABEL = {
  critical_success: "CRITICAL SUCCESS",
  success: "SUCCESS",
  failure: "FAILURE",
  critical_failure: "CRITICAL FAILURE",
  roll: "",
};

export function defaultDiceSettings() {
  return { die: 20, count: 1, mod: 0, dc: 15, auto: false };
}

// Per-chat setup (chat.settings.dice); null/missing → defaults. Values are
// clamped to the tray's legal ranges so imported/edited records stay sane.
export function diceSettings(chat) {
  const d = { ...defaultDiceSettings(), ...((chat && chat.settings && chat.settings.dice) || {}) };
  if (!DICE.includes(d.die)) d.die = 20;
  d.count = Math.min(20, Math.max(1, Math.round(Number(d.count) || 1)));
  d.mod = Math.min(20, Math.max(-20, Math.round(Number(d.mod) || 0)));
  d.dc = d.dc === null || d.dc === undefined || d.dc === ""
    ? null
    : Math.min(40, Math.max(1, Math.round(Number(d.dc) || 15)));
  d.auto = d.auto === true;
  return d;
}

// ---------------------------------------------------------------- rolling

const defaultRng = (n) => {
  const a = new Uint32Array(n);
  crypto.getRandomValues(a);
  return a;
};

// Uniform 1..sides via rejection sampling (no modulo bias).
export function randomInt(sides, rng = defaultRng) {
  const limit = Math.floor(0x100000000 / sides) * sides;
  for (;;) {
    const x = rng(1)[0] >>> 0;
    if (x < limit) return (x % sides) + 1;
  }
}

export function roll({ die, count, mod }, rng = defaultRng) {
  const rolls = [];
  for (let i = 0; i < count; i++) rolls.push(randomInt(die, rng));
  const sum = rolls.reduce((a, b) => a + b, 0);
  return { die, count, mod, rolls, sum, total: sum + mod };
}

// Auto mode: roll the chat's saved setup at Send time (no tray interaction).
// Returns the pending-roll shape {roll, judge, dc} the commit path consumes.
export function autoRoll(d, rng = defaultRng) {
  const r = roll({ die: d.die, count: d.count, mod: d.mod }, rng);
  return { roll: r, judge: judge(r, d.dc), dc: d.dc };
}

// DnD check semantics: total >= DC succeeds. A SINGLE d20 keeps the natural
// 20 / natural 1 criticals regardless of modifier or DC. No DC → plain roll.
export function judge(r, dc) {
  const nat = r.count === 1 && r.die === 20 ? r.rolls[0] : null;
  if (dc === null || dc === undefined || dc === "") return { outcome: "roll", nat };
  if (nat === 20) return { outcome: "critical_success", nat };
  if (nat === 1) return { outcome: "critical_failure", nat };
  return { outcome: r.total >= dc ? "success" : "failure", nat };
}

// ---------------------------------------------------------------- formatting

export function notation({ die, count, mod }) {
  return `${count}d${die}${mod > 0 ? "+" + mod : mod < 0 ? String(mod) : ""}`;
}

// Parse dice notation ("2d6+3", "d20", "1d20-2", "4d6") → {die,count,mod}, or
// null when it isn't valid notation. More permissive than the tray (any die
// 2..1000, count 1..100) so {{roll:…}} and /roll accept arbitrary dice. Pure.
export function parseNotation(text) {
  const m = /^\s*(\d*)\s*[dD]\s*(\d+)\s*(?:([+-])\s*(\d+))?\s*$/.exec(String(text == null ? "" : text));
  if (!m) return null;
  const count = m[1] ? parseInt(m[1], 10) : 1;
  const die = parseInt(m[2], 10);
  const mod = m[3] ? (m[3] === "-" ? -1 : 1) * parseInt(m[4], 10) : 0;
  if (!Number.isFinite(die) || die < 2 || die > 1000) return null;
  if (!Number.isFinite(count) || count < 1 || count > 100) return null;
  return { die, count, mod: Math.max(-1000, Math.min(1000, mod)) };
}

// One-line result, e.g. "1d20+5 = 17 vs DC 15 — SUCCESS" / "2d6+3 = 9".
export function summary(r, j, dc) {
  let s = `${notation(r)} = ${r.total}`;
  if (dc !== null && dc !== undefined && dc !== "") s += ` vs DC ${dc}`;
  const label = OUTCOME_LABEL[j.outcome];
  if (label) s += ` — ${label}`;
  return s;
}

// Full roll detail for the tray / chip tooltip.
export function detail(r, j, dc) {
  const bits = [`rolled ${r.rolls.join(", ")}`];
  if (r.mod) bits.push(`modifier ${r.mod > 0 ? "+" : ""}${r.mod}`);
  if (j.nat !== null) bits.push(`natural ${j.nat}`);
  return `${summary(r, j, dc)} (${bits.join(", ")})`;
}

const DIRECTIVE = {
  critical_success:
    "The roll decides the outcome: the attempt SUCCEEDS SPECTACULARLY, better than the user hoped. Narrate an exceptional success.",
  success:
    "The roll decides the outcome: the attempt SUCCEEDS. Narrate it succeeding.",
  failure:
    "The roll decides the outcome: the attempt FAILS. Narrate the failure and its consequences.",
  critical_failure:
    "The roll decides the outcome: the attempt FAILS DISASTROUSLY, worse than expected, with real consequences. Narrate the debacle.",
  roll:
    "Use this roll result as the factual outcome of the attempt (amount, damage, quantity, distance, etc.) and narrate accordingly.",
};

// The permanent history message. Self-contained directive: the outcome is
// binding fate, never meta-commentary. `attempt` is the user's action text
// (or an optional tray label); empty → the roll stands alone.
export function diceMessage(r, j, dc, attempt = "") {
  const label = String(attempt || "").trim().slice(0, 500);
  const lines = [`[Dice roll: ${summary(r, j, dc)}]`];
  if (label) lines.push(`The user attempted: ${label}`);
  lines.push(
    DIRECTIVE[j.outcome] +
    " This outcome is binding fate: do not overturn, soften or renegotiate it." +
    " Never mention dice, rolls, difficulty classes or game mechanics; show the outcome through the story only."
  );
  return {
    id: "dice-" + Date.now() + "-" + Math.random().toString(36).slice(2, 10),
    role: "user",
    kind: "dice",
    content: lines.join("\n"),
    ts: Date.now(),
    roll: { die: r.die, count: r.count, mod: r.mod, rolls: [...r.rolls], total: r.total, dc: dc ?? null, outcome: j.outcome },
  };
}

// Chip label reconstructed from a stored message's roll metadata.
export function chipLabel(m) {
  const r = m && m.roll;
  if (!r) return (m && m.content || "").split("\n")[0];
  const j = { outcome: r.outcome || "roll", nat: null };
  return summary(r, j, r.dc);
}
