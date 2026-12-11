// Inner Persona Breakthrough guards (Roleplay Chat /chat) — pure Node, no browser.
// Mirrors the Synthetic Dataset Generator persona breakthrough design:
// outward personality stays in the profile, the inner persona is withheld and
// re-injected at depth0 from the breakthrough turn; the block is byte-identical
// once visible (prefix-cache safe).
//
// Run: node tests/test_persona_breakthrough.mjs

import * as PB from "../endpoints/web/static/chat/persona.js";
import * as P from "../endpoints/web/static/chat/prompt.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

const mkChar = (over = {}) => ({
  name: "Melody", personality: "Stoic and curt", innerPersonality: "A tender idealist under the sarcasm",
  personaBreakthrough: true, ...over,
});
const mkChat = (over = {}) => ({
  messages: [], settings: { personaBreakthroughTurn: 2, ...over }, emotions: {},
});

// ---------------------------------------------------------------- activation

ok(!PB.breakthroughActive(mkChar({ personaBreakthrough: false })), "toggle off → inactive");
ok(!PB.breakthroughActive(mkChar({ innerPersonality: "" })), "no inner persona → inactive");
ok(!PB.breakthroughActive(mkChar({ innerPersonality: "   " })), "whitespace inner → inactive");
ok(PB.breakthroughActive(mkChar()), "toggle on + inner → active");
ok(!PB.breakthroughActive(null), "null char → inactive");

// ---------------------------------------------------------------- turn

eq(PB.breakthroughTurn(mkChat()), 2, "default turn 2");
eq(PB.breakthroughTurn(mkChat({ personaBreakthroughTurn: 1 })), 1, "turn 1 allowed (first reply)");
eq(PB.breakthroughTurn(mkChat({ personaBreakthroughTurn: 0 })), 2, "turn 0 falls back to default");
eq(PB.breakthroughTurn(mkChat({ personaBreakthroughTurn: -3 })), 1, "negative clamps to 1");
eq(PB.breakthroughTurn(mkChat({ personaBreakthroughTurn: 5 })), 5, "custom turn honored");

// ---------------------------------------------------------------- block

{
  const chat = mkChat();
  const chars = [mkChar()];
  eq(PB.breakthroughBlock(chat, chars, 1), "", "no block before the breakthrough turn");
  const b2 = PB.breakthroughBlock(chat, chars, 2);
  ok(b2.includes("--- INNER PERSONA BREAKTHROUGH ---"), "block header on turn");
  ok(b2.includes("--- END INNER PERSONA BREAKTHROUGH ---"), "block footer");
  ok(b2.includes("Melody's inner persona (private self, surfacing now): A tender idealist under the sarcasm"), "persona line");
  ok(b2.includes("outward mask starts to slip"), "mask-slipping framing");
  // cache stability: byte-identical every turn once visible
  eq(PB.breakthroughBlock(chat, chars, 3), b2, "block byte-identical turn 3");
  eq(PB.breakthroughBlock(chat, chars, 10), b2, "block byte-identical turn 10");
}
{
  // turn 1 → visible from the first reply
  const chat = mkChat({ personaBreakthroughTurn: 1 });
  ok(PB.breakthroughBlock(chat, [mkChar()], 1).includes("INNER PERSONA BREAKTHROUGH"), "turn 1 visible on first reply");
}
{
  // only active characters listed; inactive (toggle off / no inner) excluded
  const chat = mkChat();
  const chars = [
    mkChar({ name: "Melody" }),
    mkChar({ name: "Cole", personaBreakthrough: false }),
    mkChar({ name: "Ines", innerPersonality: "" }),
  ];
  const b = PB.breakthroughBlock(chat, chars, 2);
  ok(b.includes("Melody's inner persona"), "active char listed");
  ok(!b.includes("Cole"), "toggle-off char excluded");
  ok(!b.includes("Ines"), "no-inner char excluded");
  eq(PB.breakthroughBlock(chat, [mkChar({ personaBreakthrough: false })], 2), "", "no active chars → empty block");
}
{
  // multi-character block lists each
  const chat = mkChat();
  const chars = [mkChar({ name: "Melody" }), mkChar({ name: "Ines", innerPersonality: "Restless and afraid of being forgotten" })];
  const b = PB.breakthroughBlock(chat, chars, 2);
  ok(b.includes("Melody's inner persona") && b.includes("Ines's inner persona"), "multi-char both listed");
}
{
  // macros resolved through the supplied resolver
  const chat = mkChat();
  const chars = [mkChar({ innerPersonality: "She fears {{user}} will leave" })];
  const b = PB.breakthroughBlock(chat, chars, 2, (t) => t.replaceAll("{{user}}", "Alice"));
  ok(b.includes("She fears Alice will leave"), "macro resolved");
  ok(!b.includes("{{user}}"), "no raw macro left");
}

// ---------------------------------------------------------------- profile withholding (buildSystem)

{
  const chat = mkChat();
  const sys = P.buildSystem(chat, [mkChar()], null, []);
  ok(!sys.includes("A tender idealist under the sarcasm"), "inner persona WITHHELD from system profile");
  ok(!sys.includes("Inner personality (hidden motives"), "no inner-personality profile line when active");
  ok(sys.includes("Personality (outward behavior): Stoic and curt"), "outward personality labelled");
}
{
  // breakthrough OFF → legacy behavior: inner persona stays in the profile
  const chat = mkChat();
  const sys = P.buildSystem(chat, [mkChar({ personaBreakthrough: false })], null, []);
  ok(sys.includes("Inner personality (hidden motives, may contradict outward behavior): A tender idealist under the sarcasm"), "legacy inner persona in profile");
  ok(sys.includes("Personality: Stoic and curt"), "legacy personality label (no outward suffix)");
}
{
  // no inner persona at all → nothing withheld, plain personality
  const chat = mkChat();
  const sys = P.buildSystem(chat, [mkChar({ innerPersonality: "" })], null, []);
  ok(sys.includes("Personality: Stoic and curt"), "plain personality when no inner");
  ok(!sys.includes("outward behavior"), "no outward label when not active");
}
{
  // the depth0 block is NOT in the system prompt (it rides the user message)
  const chat = mkChat();
  const sys = P.buildSystem(chat, [mkChar()], null, []);
  ok(!sys.includes("INNER PERSONA BREAKTHROUGH"), "breakthrough block never in system prompt");
}

console.log(`\nPersona Breakthrough: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
