// Template macro engine: static/dynamic split, case-insensitivity, group/char
// refs, time/random/roll/context macros, cache-safety gating.
// Run: node tests/test_macros.mjs

import { expandMacros, macroIsDynamic, MACRO_REFERENCE } from "../endpoints/web/static/chat/macros.js";
import { parseNotation, roll } from "../endpoints/web/static/chat/dice.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// Deterministic ctx: rng always 0 (picks first item / rolls 1), fixed local now.
const NOW = new Date(2026, 11, 26, 14, 30, 45).getTime();
const rng = (n) => new Uint32Array(n); // zeros
const persona = { name: "Alice", description: "A brave knight." };
const characters = [{ name: "Bob", description: "A wizard.", personality: "Grumpy", scenario: "A tower.", appearance: "Tall" }, { name: "Carol" }];
const base = { persona, characters, now: NOW, rng, model: "test-model" };
const dyn = { dynamic: true };

// ---- static identity macros ----
ok(expandMacros("Hi {{user}}!", base) === "Hi Alice!", "user → persona name");
ok(expandMacros("{{char}} speaks", base) === "Bob speaks", "char → first character");
ok(expandMacros("{{persona}}", base) === "A brave knight.", "persona → description");
ok(expandMacros("{{group}}", base) === "Bob, Carol", "group → all names");
ok(expandMacros("{{charIfNotGroup}}", base) === "", "charIfNotGroup empty for group");
ok(expandMacros("{{charIfNotGroup}}", { ...base, characters: [characters[0]] }) === "Bob", "charIfNotGroup single");
ok(expandMacros("{{description}}/{{personality}}/{{scenario}}/{{appearance}}", base) === "A wizard./Grumpy/A tower./Tall", "char-field refs");
ok(expandMacros("{{model}}", base) === "test-model", "model");
ok(expandMacros("a{{newline}}b", base) === "a\nb", "newline");
ok(expandMacros("  hi  {{trim}}", base) === "hi", "trim");
ok(expandMacros("keep{{// secret note}} this", base) === "keep this", "comment stripped");

// ---- case-insensitivity ----
ok(expandMacros("{{USER}} {{Char}} {{PERSONA}}", base) === "Alice Bob A brave knight.", "case-insensitive identity");
ok(expandMacros("{{TiMe}}", base, dyn).length > 0, "case-insensitive dynamic");

// ---- defaults / unknown ----
ok(expandMacros("", base) === "", "empty text");
ok(expandMacros(null, base) === "", "null text");
ok(expandMacros("{{unknownmacro}}", base, dyn) === "{{unknownmacro}}", "unknown left literal");
ok(expandMacros("no macros here", base) === "no macros here", "plain text unchanged");
ok(expandMacros("{{user}}", {}) === "User", "default user when no persona");
ok(expandMacros("{{char}}", {}) === "Character", "default char when no characters");

// ---- dynamic gating (cache safety) ----
ok(expandMacros("{{time}}", base) === "{{time}}", "dynamic left literal when dynamic:false");
ok(expandMacros("{{roll:1d20}}", base) === "{{roll:1d20}}", "roll literal when static-only");
ok(expandMacros("{{user}} {{time}}", base) === "Alice {{time}}", "static expands, dynamic stays literal");
ok(expandMacros("{{time}}", base, dyn) !== "{{time}}", "dynamic expands when dynamic:true");
ok(macroIsDynamic("time") === true, "classifier: time dynamic");
ok(macroIsDynamic("user") === false, "classifier: user static");
ok(macroIsDynamic("ROLL") === true, "classifier: case-insensitive");

// ---- time macros (fixed local now) ----
ok(expandMacros("{{isodate}}", base, dyn) === "2026-12-26", "isodate");
ok(expandMacros("{{isotime}}", base, dyn) === "14:30:45", "isotime");
ok(expandMacros("{{datetimeformat:YYYY-MM-DD HH:mm:ss}}", base, dyn) === "2026-12-26 14:30:45", "datetimeformat");
ok(typeof expandMacros("{{time}}", base, dyn) === "string" && expandMacros("{{time}}", base, dyn).length > 0, "time non-empty");
ok(expandMacros("{{weekday}}", base, dyn).length > 0, "weekday non-empty");
ok(expandMacros("{{date}}", base, dyn).length > 0, "date non-empty");

// ---- random / pick (rng 0 → first item) ----
ok(expandMacros("{{random:a,b,c}}", base, dyn) === "a", "random comma list");
ok(expandMacros("{{random::x::y::z}}", base, dyn) === "x", "random :: list");
ok(expandMacros("{{pick:one,two}}", base, dyn) === "one", "pick alias");
ok(expandMacros("{{random:}}", base, dyn) === "", "random empty arg");

// ---- roll (rng 0 → each die rolls 1) ----
ok(expandMacros("{{roll:1d20+5}}", base, dyn) === "6", "roll 1d20+5 → 6");
ok(expandMacros("{{roll:2d6}}", base, dyn) === "2", "roll 2d6 → 2");
ok(expandMacros("{{roll:d20}}", base, dyn) === "1", "roll d20 → 1");
ok(expandMacros("{{roll:1d20-2}}", base, dyn) === "-1", "roll negative mod");
ok(expandMacros("{{roll:notdice}}", base, dyn) === "notdice", "roll invalid → arg passthrough");

// ---- context macros ----
const msgs = [
  { role: "user", content: "first user", ts: NOW - 200000 },
  { role: "assistant", content: "first reply", ts: NOW - 150000 },
  { role: "user", content: "last user", ts: NOW - 120000 },
];
const ctx2 = { ...base, lastMessages: msgs, input: "the input" };
ok(expandMacros("{{input}}", ctx2, dyn) === "the input", "input");
ok(expandMacros("{{lastMessage}}", ctx2, dyn) === "last user", "lastMessage");
ok(expandMacros("{{lastUserMessage}}", ctx2, dyn) === "last user", "lastUserMessage");
ok(expandMacros("{{lastCharMessage}}", ctx2, dyn) === "first reply", "lastCharMessage");
ok(expandMacros("{{idle_duration}}", ctx2, dyn) === "2 minutes", "idle_duration");
ok(expandMacros("{{lastMessage}}", { ...base, lastMessages: [] }, dyn) === "", "lastMessage empty history");
// lore/dice/summary skipped by lastMessage
const ctx3 = { ...base, lastMessages: [...msgs, { role: "user", kind: "lore", content: "lore text", ts: NOW }] };
ok(expandMacros("{{lastMessage}}", ctx3, dyn) === "last user", "lastMessage skips lore");

// ---- dice parseNotation ----
ok(JSON.stringify(parseNotation("2d6+3")) === JSON.stringify({ die: 6, count: 2, mod: 3 }), "parse 2d6+3");
ok(JSON.stringify(parseNotation("d20")) === JSON.stringify({ die: 20, count: 1, mod: 0 }), "parse d20");
ok(JSON.stringify(parseNotation("1d20-2")) === JSON.stringify({ die: 20, count: 1, mod: -2 }), "parse 1d20-2");
ok(parseNotation("4d6") .count === 4, "parse 4d6 count");
ok(parseNotation("hello") === null, "parse invalid → null");
ok(parseNotation("") === null, "parse empty → null");
ok(parseNotation("1d1") === null, "parse die<2 → null");
ok(parseNotation("0d6") === null, "parse count<1 → null");
ok(roll(parseNotation("1d20+5"), rng).total === 6, "roll via parseNotation");

// ---- reference table sanity ----
ok(Array.isArray(MACRO_REFERENCE) && MACRO_REFERENCE.length > 10, "reference table present");
ok(MACRO_REFERENCE.every((r) => r.length === 3 && (r[1] === "static" || r[1] === "dynamic")), "reference rows well-formed");

console.log(`\nMacro engine: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
