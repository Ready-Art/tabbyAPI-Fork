// Roleplay Chat — template macro engine (pure, Node-testable).
//
// SillyTavern-style {{...}} substitution, case-insensitive, registry-based.
// Macros are split into STATIC (stable per chat — safe inside the append-only
// cached system prefix) and DYNAMIC (change per turn — time/random/roll/input/
// last-message). The caller decides whether dynamic macros expand via
// opts.dynamic: the cached system prefix passes dynamic:false (dynamic macros
// stay literal there so the prompt cache never re-prefills), while non-cached
// positions — the outgoing user message, the first message / lorebook at
// insertion, display — pass dynamic:true and freeze the result into history.
//
// ctx = { persona, characters, chat, now, rng, input, model, lastMessages }.
// now (ms) and rng (n→Uint32Array) are injectable for deterministic tests.

import { roll, parseNotation } from "./dice.js?v=20270102b";

// Static macros are stable for a given chat (identity / character fields /
// formatting). Everything else is dynamic. Comments ({{// …}}) are always
// stripped regardless of the dynamic flag.
const STATIC = new Set([
  "user", "char", "charifnotgroup", "group", "persona",
  "description", "personality", "scenario", "appearance",
  "model", "newline", "trim",
]);

export function macroIsDynamic(name) {
  return !STATIC.has(String(name || "").toLowerCase());
}

const defaultRng = (n) => {
  const a = new Uint32Array(n);
  crypto.getRandomValues(a);
  return a;
};

const pad = (n) => String(n).padStart(2, "0");

// Minimal strftime-ish formatter for {{datetimeformat:…}}.
function formatDate(d, fmt) {
  if (!fmt) return d.toLocaleString();
  const map = {
    YYYY: d.getFullYear(), MM: pad(d.getMonth() + 1), DD: pad(d.getDate()),
    HH: pad(d.getHours()), mm: pad(d.getMinutes()), ss: pad(d.getSeconds()),
    MMMM: d.toLocaleDateString([], { month: "long" }),
    MMM: d.toLocaleDateString([], { month: "short" }),
    dddd: d.toLocaleDateString([], { weekday: "long" }),
    ddd: d.toLocaleDateString([], { weekday: "short" }),
  };
  return fmt.replace(/YYYY|MMMM|MMM|MM|DD|HH|mm|ss|dddd|ddd/g, (t) => String(map[t]));
}

function humanDuration(ms) {
  if (!Number.isFinite(ms) || ms < 0) return "";
  const s = Math.floor(ms / 1000);
  if (s < 60) return `${s} seconds`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} minute${m === 1 ? "" : "s"}`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h} hour${h === 1 ? "" : "s"} ${m % 60} minute${m % 60 === 1 ? "" : "s"}`;
  const d = Math.floor(h / 24);
  return `${d} day${d === 1 ? "" : "s"} ${h % 24} hour${h % 24 === 1 ? "" : "s"}`;
}

function splitList(arg) {
  const parts = arg.includes("::") ? arg.split("::") : arg.split(",");
  return parts.map((s) => s.trim()).filter(Boolean);
}

function pickRandom(items, rng) {
  if (!items.length) return "";
  return items[rng(1)[0] % items.length];
}

function firstChar(ctx) {
  return (ctx.characters && ctx.characters.length) ? ctx.characters[0] : null;
}

function lastContent(msgs, role) {
  const list = msgs || [];
  for (let i = list.length - 1; i >= 0; i--) {
    const m = list[i];
    if (!m || m.kind === "summary" || m.kind === "lore" || m.kind === "dice") continue;
    if (role && m.role !== role) continue;
    if (typeof m.content === "string" && m.content.trim()) return m.content;
  }
  return "";
}

// Handler map keyed by lowercase macro name. Each returns the replacement text.
const HANDLERS = {
  user: (c) => (c.persona && c.persona.name) || "User",
  char: (c) => { const ch = firstChar(c); return ch ? ch.name : "Character"; },
  charifnotgroup: (c) => (c.characters && c.characters.length === 1 ? c.characters[0].name : ""),
  group: (c) => (c.characters || []).map((x) => x.name).filter(Boolean).join(", "),
  persona: (c) => (c.persona && c.persona.description) || "",
  description: (c) => { const ch = firstChar(c); return (ch && ch.description) || ""; },
  personality: (c) => { const ch = firstChar(c); return (ch && ch.personality) || ""; },
  scenario: (c) => { const ch = firstChar(c); return (ch && ch.scenario) || ""; },
  appearance: (c) => { const ch = firstChar(c); return (ch && ch.appearance) || ""; },
  model: (c) => c.model || "",
  newline: () => "\n",
  time: (c, a, { now }) => now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  date: (c, a, { now }) => now.toLocaleDateString(),
  weekday: (c, a, { now }) => now.toLocaleDateString([], { weekday: "long" }),
  isotime: (c, a, { now }) => `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`,
  isodate: (c, a, { now }) => `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`,
  datetimeformat: (c, a, { now }) => formatDate(now, a),
  random: (c, a, { rng }) => pickRandom(splitList(a), rng),
  pick: (c, a, { rng }) => pickRandom(splitList(a), rng),
  roll: (c, a, { rng }) => { const n = parseNotation(a); if (!n) return a; return String(roll(n, rng).total); },
  input: (c) => c.input || "",
  lastmessage: (c) => lastContent(c.lastMessages, null),
  lastusermessage: (c) => lastContent(c.lastMessages, "user"),
  lastcharmessage: (c) => lastContent(c.lastMessages, "assistant"),
  idle_duration: (c, a, { now }) => {
    const list = c.lastMessages || [];
    const last = list[list.length - 1];
    if (!last || !last.ts) return "";
    return humanDuration(now.getTime() - last.ts);
  },
};

// Split the inner text of a {{…}} into {name, arg} (or a comment marker).
// Accepts "name", "name:arg", "name::arg", "name arg".
function parseInner(inner) {
  const s = inner.trim();
  if (s.startsWith("//")) return { comment: true };
  const m = /^([a-z_][a-z0-9_]*)\s*(?:::|:|\s+)?\s*(.*)$/i.exec(s);
  if (!m) return null;
  return { name: m[1], arg: (m[2] || "").trim() };
}

// Expand {{…}} macros in text. opts.dynamic (default false) gates dynamic
// macros; when false they are left literal (cache protection). Unknown macros
// are always left literal. {{trim}} trims the final result; {{// …}} is removed.
export function expandMacros(text, ctx = {}, opts = {}) {
  if (text == null) return "";
  const allowDynamic = opts.dynamic === true;
  const now = ctx.now != null ? new Date(ctx.now) : new Date();
  const rng = ctx.rng || defaultRng;
  let trim = false;
  const out = String(text).replace(/\{\{\s*([^{}]+?)\s*\}\}/g, (match, inner) => {
    const parsed = parseInner(inner);
    if (!parsed) return match;
    if (parsed.comment) return "";
    const name = parsed.name.toLowerCase();
    if (name === "trim") { trim = true; return ""; }
    if (macroIsDynamic(name) && !allowDynamic) return match;
    const h = HANDLERS[name];
    if (!h) return match;
    try {
      const v = h(ctx, parsed.arg, { now, rng });
      return v == null ? "" : String(v);
    } catch {
      return match;
    }
  });
  return trim ? out.trim() : out;
}

// Reference list for the Macros panel: name, kind, description.
export const MACRO_REFERENCE = [
  ["{{user}}", "static", "The persona's name (or \"User\")."],
  ["{{char}}", "static", "The first character's name."],
  ["{{group}}", "static", "All character names, comma-separated."],
  ["{{persona}}", "static", "The persona's description."],
  ["{{description}} / {{personality}} / {{scenario}} / {{appearance}}", "static", "The first character's matching field."],
  ["{{model}}", "static", "The active model id."],
  ["{{newline}}", "static", "A literal newline."],
  ["{{trim}}", "static", "Trim whitespace around the result."],
  ["{{// comment}}", "static", "Removed entirely (a hidden note)."],
  ["{{time}} / {{date}} / {{weekday}}", "dynamic", "Current local time / date / weekday."],
  ["{{isotime}} / {{isodate}}", "dynamic", "HH:MM:SS / YYYY-MM-DD."],
  ["{{datetimeformat:YYYY-MM-DD HH:mm}}", "dynamic", "Custom date/time format."],
  ["{{random:a,b,c}} or {{random::a::b}}", "dynamic", "Pick one option at random."],
  ["{{pick:a,b,c}}", "dynamic", "Alias of random."],
  ["{{roll:1d20+5}}", "dynamic", "Roll dice; expands to the total."],
  ["{{input}}", "dynamic", "The current user input."],
  ["{{lastMessage}} / {{lastUserMessage}} / {{lastCharMessage}}", "dynamic", "The most recent matching message text."],
  ["{{idle_duration}}", "dynamic", "Time since the last message."],
];
