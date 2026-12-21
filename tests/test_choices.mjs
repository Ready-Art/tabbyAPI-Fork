// Roleplay next-action choices (opt-in) — pure Node tests for the choice parser
// and the settings default. Run: node tests/test_choices.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as store from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ---------------------------------------------------------------- JSON forms
ok(eq(CG.parseChoices('{"choices":["Go left","Go right","Wait","Run"]}'),
  ["Go left", "Go right", "Wait", "Run"]), "JSON choices object");
ok(eq(CG.parseChoices('```json\n{"choices":["A","B","C","D"]}\n```'),
  ["A", "B", "C", "D"]), "code-fenced JSON");
ok(eq(CG.parseChoices('Here you go:\n{"choices":["A","B","C","D"]}'),
  ["A", "B", "C", "D"]), "preamble before JSON");
ok(eq(CG.parseChoices('["A","B","C","D"]'), ["A", "B", "C", "D"]), "bare JSON array");
ok(eq(CG.parseChoices('{"choices":[{"text":"A"},{"text":"B"}]}'), ["A", "B"]), "object items use .text");
ok(eq(CG.parseChoices('{"choices":["  A  ","B"]}'), ["A", "B"]), "trims item whitespace");
ok(eq(CG.parseChoices('{"choices":["Say \\"hi\\"","Go"]}'), ['Say "hi"', "Go"]), "escaped inner quotes");

// ---------------------------------------------------------------- line forms
ok(eq(CG.parseChoices("1) Go left\n2) Go right\n3) Wait\n4) Run"),
  ["Go left", "Go right", "Wait", "Run"]), "numbered ) lines");
ok(eq(CG.parseChoices("1. Go left\n2. Go right\n3. Wait\n4. Run"),
  ["Go left", "Go right", "Wait", "Run"]), "numbered . lines");
ok(eq(CG.parseChoices("1: Go left\n2: Go right\n3: Wait\n4: Run"),
  ["Go left", "Go right", "Wait", "Run"]), "numbered : lines");
ok(eq(CG.parseChoices("- Go left\n- Go right\n- Wait\n- Run"),
  ["Go left", "Go right", "Wait", "Run"]), "bullet - lines");
ok(eq(CG.parseChoices("* Go left\n* Go right\n* Wait\n* Run"),
  ["Go left", "Go right", "Wait", "Run"]), "bullet * lines");

// ---------------------------------------------------------------- caps / fallbacks
ok(CG.parseChoices("1) a\n2) b\n3) c\n4) d\n5) e").length === 4, "caps at 4 options");
ok(eq(CG.parseChoices(""), []), "empty string → []");
ok(eq(CG.parseChoices("just some prose with no list"), []), "unstructured prose → []");
ok(CG.parseChoices('{"choices":["A","B"]}') .length === 2, "fewer than 4 kept as-is");
// Muse-style unescaped inner quotes are repaired (sanitizeJson) rather than dropped.
{
  const r = CG.parseChoices('{"choices":["Say "hi" now","Go"]}');
  ok(r.length === 2 && /hi/.test(r[0]), "unescaped inner quotes repaired");
}

// ---------------------------------------------------------------- opt-in default
{
  const rp = store.newChatRecord("ns", {});
  ok(rp.settings.choicesEnabled === false, "choicesEnabled default OFF (opt-in)");
  const on = store.newChatRecord("ns", { settings: { choicesEnabled: true } });
  ok(on.settings.choicesEnabled === true, "choicesEnabled merge ON");
  ok(on.settings.compactEnabled === false, "other defaults preserved on merge");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
