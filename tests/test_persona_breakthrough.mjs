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
  id: "c1", name: "Melody", personality: "Stoic and curt", innerPersonality: "A tender idealist under the sarcasm",
  personaBreakthrough: true, ...over,
});
const mkChat = (over = {}) => ({
  messages: [], settings: { personaBreakthroughTurn: 2, ...over }, emotions: {}, charJoinReply: {},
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

// ---------------------------------------------------------------- per-character reply tracking

{
  // characterReply: own reply = global slot − join reply
  const chat = mkChat();
  chat.charJoinReply = { init: 0, late: 16 };
  eq(PB.characterReply(chat, { id: "init" }, 17), 17, "initial char own reply = global slot");
  eq(PB.characterReply(chat, { id: "late" }, 17), 1, "late char (joined @16) own reply 1 @slot17");
  eq(PB.characterReply(chat, { id: "late" }, 18), 2, "late char own reply 2 @slot18");
  eq(PB.characterReply(chat, { id: "unknown" }, 5), 5, "missing join info falls back to 0");
  eq(PB.characterReply({}, { id: "x" }, 5), 5, "no charJoinReply map falls back to 0");
}
{
  // The user's scenario: chat 16+ replies in, a character enters — their inner
  // persona stays withheld until THEY reach the breakthrough turn.
  const chat = mkChat(); // turn 2
  const initial = mkChar({ id: "init", name: "Melody" });
  const late = mkChar({ id: "late", name: "Ines", innerPersonality: "Restless beneath the calm" });
  chat.charJoinReply = { init: 0, late: 16 };
  // global slot 17: initial own 17 (surfaced), late own 1 (withheld)
  const b17 = PB.breakthroughBlock(chat, [initial, late], 17);
  ok(b17.includes("Melody's inner persona"), "initial char surfaced @slot17");
  ok(!b17.includes("Ines"), "late char WITHHELD @slot17 (own reply 1 < 2)");
  // global slot 18: late own 2 → surfaces
  const b18 = PB.breakthroughBlock(chat, [initial, late], 18);
  ok(b18.includes("Melody's inner persona") && b18.includes("Ines's inner persona"), "late char surfaces @slot18 (own reply 2)");
}
{
  // late char alone, chat deep: no block until their own turn
  const chat = mkChat();
  const late = mkChar({ id: "late", name: "Ines" });
  chat.charJoinReply = { late: 20 };
  eq(PB.breakthroughBlock(chat, [late], 21), "", "late char own reply 1 → no block");
  ok(PB.breakthroughBlock(chat, [late], 22).includes("Ines's inner persona"), "late char own reply 2 → block");
}
{
  // turn 1: late char surfaces on their FIRST own reply
  const chat = mkChat({ personaBreakthroughTurn: 1 });
  const late = mkChar({ id: "late", name: "Ines" });
  chat.charJoinReply = { late: 16 };
  ok(PB.breakthroughBlock(chat, [late], 17).includes("Ines's inner persona"), "turn 1 late char surfaces on own first reply");
}
{
  // legacy chat (no charJoinReply): global count behavior preserved
  const chat = mkChat();
  delete chat.charJoinReply;
  ok(PB.breakthroughBlock(chat, [mkChar()], 2).includes("INNER PERSONA BREAKTHROUGH"), "legacy chat surfaces @global turn 2");
  eq(PB.breakthroughBlock(chat, [mkChar()], 1), "", "legacy chat no block @global reply 1");
}

console.log(`\nPersona Breakthrough: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
