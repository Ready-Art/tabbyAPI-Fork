// Top-level system prompt (global pref + per-chat override) — resolution,
// prepend ordering, macro expansion, override interaction, token estimate.
// Pure Node. Run: node tests/test_top_system.mjs

import * as P from "../endpoints/web/static/chat/prompt.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const chat = {
  universe: "A foggy harbour.", narrationMode: false,
  settings: { emotions: false }, messages: [], activated: [], emotions: {},
};
const char = { id: "c1", ns: "ns", name: "Vexmora", description: "A tide watcher." };
const pers = { name: "Rowan", description: "" };

// ---------------------------------------------------------------- resolution

ok(P.effectiveTopSystem({}, "GLOBAL") === "GLOBAL", "empty per-chat inherits global");
ok(P.effectiveTopSystem({ topSystem: "OWN" }, "GLOBAL") === "OWN", "per-chat overrides global");
ok(P.effectiveTopSystem({ topSystem: "  " }, "GLOBAL") === "GLOBAL", "whitespace per-chat inherits global");
ok(P.effectiveTopSystem({ topSystem: "OWN" }, "") === "OWN", "per-chat works without global");
ok(P.effectiveTopSystem({}, "") === "", "both empty -> none");
ok(P.effectiveTopSystem(null, " G ") === "G", "global trimmed");

// ---------------------------------------------------------------- prepend ordering

{
  const base = P.buildSystem(chat, [char], pers, []);
  const withTop = P.buildSystem(chat, [char], pers, [], "", "TOP DIRECTIVE");
  ok(withTop.startsWith("TOP DIRECTIVE\n\n"), "top prompt at the very start");
  ok(withTop.endsWith(base), "rest of the system prompt unchanged");
  ok(base === P.buildSystem(chat, [char], pers, [], "", ""), "empty top = byte-identical legacy");
  ok(base === P.buildSystem(chat, [char], pers, [], "", "   "), "whitespace top = legacy");
  // Above the engine instruction and the universe block.
  ok(withTop.indexOf("TOP DIRECTIVE") < withTop.indexOf("roleplay engine"), "top above engine block");
  ok(withTop.indexOf("TOP DIRECTIVE") < withTop.indexOf("## Universe"), "top above universe");
}

// ---------------------------------------------------------------- systemOverride interaction

{
  const ovr = { ...chat, systemOverride: "FULL OVERRIDE" };
  const sys = P.buildSystem(ovr, [char], pers, [], "", "TOP DIRECTIVE");
  ok(sys === "TOP DIRECTIVE\n\nFULL OVERRIDE", "top prepended even above a full override");
  ok(P.buildSystem(ovr, [char], pers, []) === "FULL OVERRIDE", "override alone unchanged");
}

// ---------------------------------------------------------------- macros

{
  const sys = P.buildSystem(chat, [char], pers, [], "", "Obey {{user}}; never impersonate {{char}}.");
  ok(sys.startsWith("Obey Rowan; never impersonate Vexmora.\n\n"), "{{user}}/{{char}} resolved in top");
}

// ---------------------------------------------------------------- messages + estimate

{
  const msgs = P.buildMessages(chat, [char], pers, [], "", "TOP DIRECTIVE");
  ok(msgs[0].role === "system" && msgs[0].content.startsWith("TOP DIRECTIVE\n\n"),
     "buildMessages system carries the top prompt");
  const plain = P.buildMessages(chat, [char], pers, []);
  ok(msgs.length === plain.length, "history shape unchanged");
  const est0 = P.chatTokenEstimate(chat, [char], pers, []);
  const est1 = P.chatTokenEstimate(chat, [char], pers, [], "", "TOP DIRECTIVE ".repeat(20));
  ok(est1 > est0, "token estimate includes the top prompt");
}

console.log(`\nTop system prompt: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
