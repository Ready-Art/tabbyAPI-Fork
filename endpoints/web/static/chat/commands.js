// Roleplay Chat — slash-command / quick-macro layer (pure parser + registry).
//
// Intercepted in send()/sendAssistant() when the input starts with "/".
// Built-in commands act on the chat; a user-defined macro (per-user pref
// "macros" = [{id,name,body}]) expands its body through the template engine
// and sends it as the user message. Execution lives in app.js (it needs the
// DOM/store); this module is the pure parsing/resolution + reference data.

// Parse "/name rest…" → {name, arg} (lowercased name), or null if not a command.
export function parseCommand(text) {
  const s = String(text == null ? "" : text).trim();
  if (!s.startsWith("/")) return null;
  const m = /^\/([a-z_][a-z0-9_-]*)\s*([\s\S]*)$/i.exec(s);
  if (!m) return null;
  return { name: m[1].toLowerCase(), arg: (m[2] || "").trim() };
}

export const BUILTIN_COMMANDS = [
  { name: "btw", args: "[question]", desc: "Open a side chat to ask questions about this chat (doesn't touch the main conversation)." },
  { name: "roll", args: "<notation> [dc N]", desc: "Roll dice and post the result, e.g. /roll 1d20+5 dc 15." },
  { name: "sys", args: "<text>", desc: "Set this chat's system override (editable in the System tab)." },
  { name: "continue", args: "", desc: "Continue the last reply." },
  { name: "regen", args: "", desc: "Regenerate the last reply." },
  { name: "help", args: "", desc: "List commands and macros." },
];

// Resolve a command line against built-ins + user macros.
// → {type:"builtin",name,arg} | {type:"macro",macro,arg} | {type:"unknown",name,arg} | null.
export function resolveCommand(text, userMacros) {
  const p = parseCommand(text);
  if (!p) return null;
  if (BUILTIN_COMMANDS.some((c) => c.name === p.name)) return { type: "builtin", name: p.name, arg: p.arg };
  const macro = (userMacros || []).find((m) => m && String(m.name || "").toLowerCase() === p.name);
  if (macro) return { type: "macro", macro, arg: p.arg };
  return { type: "unknown", name: p.name, arg: p.arg };
}

// Parse a /roll argument: "1d20+5 dc 15" → {notation:"1d20+5", dc:15}; "2d6" →
// {notation:"2d6", dc:null}. Pure.
export function parseRollArg(arg) {
  const s = String(arg == null ? "" : arg).trim();
  const m = /^(.*?)\s+dc\s+(\d+)\s*$/i.exec(s);
  if (m) return { notation: m[1].trim(), dc: parseInt(m[2], 10) };
  return { notation: s, dc: null };
}

// Validate a user-macro name: 1..40 chars, letters/digits/_/- , no leading slash.
export function validMacroName(name) {
  return /^[a-z_][a-z0-9_-]{0,39}$/i.test(String(name || "").trim());
}
