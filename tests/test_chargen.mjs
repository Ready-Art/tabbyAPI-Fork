// Generate Character guards (Roleplay Chat /chat) — pure Node, no browser.
// Uniqueness engine: random mandatory seed, avoid-list injection, robust JSON
// parsing. Run: node tests/test_chargen.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- name uniqueness

{
  const names = new Set();
  for (let i = 0; i < 500; i++) names.add(CG.randomName());
  ok(names.size > 450, `500 random names mostly distinct (got ${names.size})`);
  const n = CG.randomName();
  ok(n.length >= 3 && n[0] === n[0].toUpperCase(), "name capitalized, non-trivial");
  ok(!/^(Elara|Kael|Lyra|Thorne|Seraphina)$/.test(n), "not a stock fantasy name");
}

// ---------------------------------------------------------------- seed

{
  const s = CG.drawSeed();
  for (const k of ["name", "archetype", "twist", "object", "habit", "fear", "secret", "voice", "setting", "flaw", "motivation", "appearance"]) {
    ok(typeof s[k] === "string" && s[k].length > 0, `seed has ${k}`);
  }
  const a = CG.drawSeed(), b = CG.drawSeed();
  ok(JSON.stringify(a) !== JSON.stringify(b), "two seeds differ");
  const si = CG.randomSeedInt();
  ok(Number.isInteger(si) && si >= 0 && si < 2147483647, "sampling seed int in range");
}

// ---------------------------------------------------------------- prompt

{
  const seed = CG.drawSeed();
  const msgs = CG.buildGenMessages("a grumpy dwarf", seed, ["Elara — a mysterious healer", "Kael — a brooding warrior"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "system + user messages");
  ok(msgs[1].content.includes(`use exactly "${seed.name}"`), "mandatory name injected");
  ok(msgs[1].content.includes(seed.object) && msgs[1].content.includes(seed.secret), "mandatory details injected");
  ok(msgs[1].content.includes("a grumpy dwarf"), "user idea included");
  ok(msgs[1].content.includes("AVOID") && msgs[1].content.includes("Elara — a mysterious healer"), "avoid-list injected");
  ok(msgs[1].content.includes('"innerPersonality"'), "schema requests innerPersonality");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "system demands JSON only");
  const noIdea = CG.buildGenMessages("", seed, []);
  ok(noIdea[1].content.includes("invent freely"), "empty idea → invent freely");
  ok(!noIdea[1].content.includes("AVOID"), "empty avoid-list → no AVOID block");
}

// ---------------------------------------------------------------- parse

{
  const good = JSON.stringify({
    name: "Vexmora", description: "A tide watcher who keeps a stopped music box.",
    personality: "Clipped and dry.", innerPersonality: "Afraid of being forgotten.",
    appearance: "Weathered hands.", scenario: "A foggy ferry crossing.",
    firstMessage: "*She looks up.* \"You're late.\"", exampleDialogue: "Vexmora: \"Hm.\"",
    tags: "stoic, coastal, watcher",
  });
  const c = CG.parseGenCharacter(good);
  ok(c.name === "Vexmora", "parse name");
  ok(c.innerPersonality === "Afraid of being forgotten.", "parse innerPersonality");
  ok(JSON.stringify(c.tags) === JSON.stringify(["stoic", "coastal", "watcher"]), "parse tags");
  // code fences + preamble
  const fenced = "Here you go:\n```json\n" + good + "\n```\nEnjoy!";
  ok(CG.parseGenCharacter(fenced).name === "Vexmora", "parse through fences + preamble");
  // missing name throws
  let threw = false;
  try { CG.parseGenCharacter(JSON.stringify({ description: "x" })); } catch { threw = true; }
  ok(threw, "missing name throws");
  // invalid JSON throws
  threw = false;
  try { CG.parseGenCharacter("not json at all"); } catch { threw = true; }
  ok(threw, "no JSON throws");
  threw = false;
  try { CG.parseGenCharacter("{broken"); } catch { threw = true; }
  ok(threw, "malformed JSON throws");
  // truncation + tag cap
  const big = CG.parseGenCharacter(JSON.stringify({ name: "X", description: "a".repeat(30000), tags: "a,b,c,d,e,f,g,h,i,j" }));
  ok(big.description.length <= 20000, "description truncated");
  ok(big.tags.length <= 8, "tags capped");
}

// ---------------------------------------------------------------- fingerprint

{
  const fp = CG.fingerprint({ name: "Vexmora", description: "A tide watcher who keeps a stopped music box and counts the fog." });
  ok(fp.startsWith("Vexmora — "), "fingerprint starts with name");
  ok(fp.length < 120, "fingerprint short");
}

console.log(`\nGenerate Character: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
