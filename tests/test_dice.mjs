// DnD dice tool (Roleplay Chat) — pure Node, no browser.
// Covers the dice engine (rolling, DC judgment, criticals), the permanent
// dice message (cache-safe append-only injection) and the lore-scan exclusion.
//
// Run: node tests/test_dice.mjs

import * as D from "../endpoints/web/static/chat/dice.js";
import * as P from "../endpoints/web/static/chat/prompt.js";
import { defaultChatSettings } from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

// Deterministic rng: hands out a fixed queue of uint32 values.
const queueRng = (values) => { let i = 0; return () => Uint32Array.of(values[i++ % values.length]); };
// Value that maps to face f (1-based) on a die with `sides` sides.
const face = (f, sides) => f - 1;

// ---------------------------------------------------------------- catalog + settings

eq(D.DICE, [4, 6, 8, 10, 12, 20, 100], "full DnD dice set");
eq(D.DC_PRESETS.map((p) => p.dc), [10, 15, 20], "DC presets easy/medium/hard");
eq(D.defaultDiceSettings(), { die: 20, count: 1, mod: 0, dc: 15, auto: false }, "defaults: 1d20 vs DC 15, auto OFF");
eq(defaultChatSettings().dice, null, "new chats: dice settings null (= defaults)");
eq(D.diceSettings({ settings: {} }), D.defaultDiceSettings(), "missing dice → defaults");
eq(D.diceSettings({ settings: { dice: { die: 6, count: 2, mod: 3, dc: null } } }),
  { die: 6, count: 2, mod: 3, dc: null, auto: false }, "saved setup respected (legacy records default auto OFF)");
eq(D.diceSettings({ settings: { dice: { die: 7, count: 99, mod: -99, dc: 99 } } }),
  { die: 20, count: 20, mod: -20, dc: 40, auto: false }, "illegal values clamped (die→d20)");
eq(D.diceSettings({ settings: { dice: { dc: "" } } }).dc, null, "empty DC → plain roll");

// ---------------------------------------------------------------- auto mode

eq(D.diceSettings({ settings: { dice: { auto: false } } }).auto, false, "explicit auto:false disables");
eq(D.diceSettings({ settings: { dice: { auto: true } } }).auto, true, "explicit auto:true enables");
eq(D.diceSettings({ settings: { dice: { auto: 0 } } }).auto, false, "only literal true enables (0/''/null → OFF)");
eq(D.diceSettings({ settings: { dice: { auto: null } } }).auto, false, "null auto → OFF");
eq(D.diceSettings(null).auto, false, "no chat → auto OFF");
{
  // autoRoll rolls the SAVED setup and judges against the saved DC.
  const d = D.diceSettings({ settings: { dice: { die: 20, count: 1, mod: 5, dc: 15 } } });
  const a = D.autoRoll(d, queueRng([face(12, 20)]));
  eq(a.roll.rolls, [12], "autoRoll uses saved die/count");
  eq(a.roll.total, 17, "autoRoll applies saved modifier");
  eq(a.dc, 15, "autoRoll carries saved DC");
  eq(a.judge.outcome, "success", "autoRoll judges vs saved DC");
  const m = D.diceMessage(a.roll, a.judge, a.dc, "I pick the lock");
  ok(m.content.startsWith("[Dice roll: 1d20+5 = 17 vs DC 15 — SUCCESS]"), "autoRoll feeds the standard commit message");
  ok(m.content.includes("binding fate"), "auto commit keeps the binding directive");
}
{
  const d = D.diceSettings({ settings: { dice: { die: 20, dc: null } } });
  const a = D.autoRoll(d, queueRng([face(3, 20)]));
  eq(a.judge.outcome, "roll", "autoRoll with no DC → plain roll");
  eq(a.dc, null, "plain autoRoll dc null");
}
{
  const d = D.diceSettings({ settings: { dice: { die: 20, dc: 15 } } });
  eq(D.autoRoll(d, queueRng([face(20, 20)])).judge.outcome, "critical_success", "autoRoll nat 20 → critical success");
  eq(D.autoRoll(d, queueRng([face(1, 20)])).judge.outcome, "critical_failure", "autoRoll nat 1 → critical failure");
}
{
  const d = D.diceSettings({ settings: { dice: { die: 6, count: 2, mod: 3, dc: 10 } } });
  const a = D.autoRoll(d, queueRng([face(3, 6), face(4, 6)]));
  eq(a.roll.rolls, [3, 4], "autoRoll multi-dice from saved setup");
  eq(a.roll.total, 10, "autoRoll sum + mod");
  eq(a.judge.outcome, "success", "autoRoll total >= DC");
  eq(a.judge.nat, null, "no criticals on multi-dice");
}

// ---------------------------------------------------------------- rolling

for (const sides of D.DICE) {
  const r = D.roll({ die: sides, count: 50, mod: 0 }, queueRng([0, 1, 2, 3, sides - 1, 0xffffffff]));
  ok(r.rolls.every((x) => x >= 1 && x <= sides), `d${sides}: all rolls in 1..${sides}`);
  eq(r.total, r.rolls.reduce((a, b) => a + b, 0), `d${sides}: total = sum`);
}
// Rejection sampling: 0xffffffff is above the limit for every die → skipped.
eq(D.randomInt(20, queueRng([0xffffffff, 0xffffffff, 19])), 20, "out-of-range draws rejected");
eq(D.randomInt(20, queueRng([0])), 1, "face 1");
eq(D.randomInt(20, queueRng([19])), 20, "face 20");
eq(D.randomInt(100, queueRng([99])), 100, "d100 face 100");
// Uniformity sanity: every face of a d6 reachable, no bias at the boundary.
{
  const seen = new Set();
  for (let f = 1; f <= 6; f++) seen.add(D.randomInt(6, queueRng([face(f, 6)])));
  eq([...seen].sort(), [1, 2, 3, 4, 5, 6], "d6 all faces reachable");
}
{
  const r = D.roll({ die: 6, count: 2, mod: 3 }, queueRng([face(3, 6), face(4, 6)]));
  eq(r.rolls, [3, 4], "2d6 rolled faces");
  eq(r.sum, 7, "2d6 sum");
  eq(r.total, 10, "2d6+3 total");
}
{
  const r = D.roll({ die: 8, count: 1, mod: -2 }, queueRng([face(5, 8)]));
  eq(r.total, 3, "negative modifier applied");
}

// ---------------------------------------------------------------- judgment

const j20 = (nat, mod, dc) => D.judge({ die: 20, count: 1, mod, rolls: [nat], sum: nat, total: nat + mod }, dc);
eq(j20(12, 5, 15).outcome, "success", "12+5=17 vs 15 → success");
eq(j20(10, 5, 15).outcome, "success", "total == DC → success (>=)");
eq(j20(9, 5, 15).outcome, "failure", "14 vs 15 → failure");
eq(j20(20, -20, 40).outcome, "critical_success", "nat 20 beats any DC/mod");
eq(j20(1, 20, 5).outcome, "critical_failure", "nat 1 fails any DC/mod");
eq(j20(20, 0, null).outcome, "roll", "no DC → plain roll even on nat 20");
eq(j20(12, 0, undefined).outcome, "roll", "undefined DC → plain roll");
eq(j20(12, 0, "").outcome, "roll", "empty DC → plain roll");
{
  const r = { die: 20, count: 2, mod: 0, rolls: [20, 20], sum: 40, total: 40 };
  eq(D.judge(r, 15).outcome, "success", "2d20 double-20 is NOT a critical (single d20 only)");
  eq(D.judge(r, 45).outcome, "failure", "2d20 judged by total");
}
{
  const r = { die: 100, count: 1, mod: 0, rolls: [100], sum: 100, total: 100 };
  eq(D.judge(r, 50).outcome, "success", "d100 has no criticals");
}
eq(j20(12, 5, 15).nat, 12, "natural reported");
eq(D.judge({ die: 6, count: 3, mod: 0, rolls: [6, 6, 6], sum: 18, total: 18 }, 10).nat, null, "non-d20 nat null");

// ---------------------------------------------------------------- formatting

eq(D.notation({ die: 20, count: 1, mod: 0 }), "1d20", "notation plain");
eq(D.notation({ die: 6, count: 2, mod: 3 }), "2d6+3", "notation positive mod");
eq(D.notation({ die: 8, count: 1, mod: -2 }), "1d8-2", "notation negative mod");
{
  const r = { die: 20, count: 1, mod: 5, rolls: [12], sum: 12, total: 17 };
  const j = D.judge(r, 15);
  eq(D.summary(r, j, 15), "1d20+5 = 17 vs DC 15 — SUCCESS", "summary with DC");
  eq(D.summary(r, D.judge(r, null), null), "1d20+5 = 17", "summary without DC");
  ok(D.detail(r, j, 15).includes("rolled 12"), "detail shows rolled face");
  ok(D.detail(r, j, 15).includes("natural 12"), "detail shows natural");
}

// ---------------------------------------------------------------- dice message

{
  const r = D.roll({ die: 20, count: 1, mod: 5 }, queueRng([face(12, 20)]));
  const j = D.judge(r, 15);
  const m = D.diceMessage(r, j, 15, "pick the lock");
  eq(m.role, "user", "dice message is a user turn");
  eq(m.kind, "dice", "dice kind");
  ok(m.id.startsWith("dice-"), "dice id prefix");
  ok(m.content.startsWith("[Dice roll: 1d20+5 = 17 vs DC 15 — SUCCESS]"), "content headline");
  ok(m.content.includes("The user attempted: pick the lock"), "attempt recorded");
  ok(m.content.includes("binding fate"), "binding directive");
  ok(m.content.includes("Never mention dice"), "fourth-wall guard");
  ok(m.content.includes("SUCCEEDS"), "success directive");
  eq(m.roll, { die: 20, count: 1, mod: 5, rolls: [12], total: 17, dc: 15, outcome: "success" }, "roll metadata stored");
  eq(D.chipLabel(m), "1d20+5 = 17 vs DC 15 — SUCCESS", "chip label from metadata");
  // Deterministic content (cache-safe: same inputs → byte-identical text).
  const m2 = D.diceMessage(r, j, 15, "pick the lock");
  eq(m.content, m2.content, "content deterministic for same roll");
  ok(m.id !== m2.id, "ids unique");
}
{
  const r = D.roll({ die: 20, count: 1, mod: 0 }, queueRng([face(1, 20)]));
  const m = D.diceMessage(r, D.judge(r, 10), 10, "");
  ok(!m.content.includes("The user attempted"), "no attempt → no attempt line");
  ok(m.content.includes("FAILS DISASTROUSLY"), "nat 1 → critical failure directive");
  eq(m.roll.outcome, "critical_failure", "crit fail metadata");
}
{
  const r = D.roll({ die: 20, count: 1, mod: 0 }, queueRng([face(20, 20)]));
  const m = D.diceMessage(r, D.judge(r, 30), 30, "x");
  ok(m.content.includes("SUCCEEDS SPECTACULARLY"), "nat 20 → critical success directive");
}
{
  const r = D.roll({ die: 6, count: 2, mod: 3 }, queueRng([face(3, 6), face(4, 6)]));
  const m = D.diceMessage(r, D.judge(r, null), null, "swing the sword");
  ok(m.content.includes("2d6+3 = 10"), "plain roll headline");
  ok(m.content.includes("factual outcome"), "plain-roll directive");
  eq(m.roll.dc, null, "null DC stored");
  eq(D.chipLabel(m), "2d6+3 = 10", "plain chip label");
}
{
  const r = D.roll({ die: 20, count: 1, mod: 0 }, queueRng([face(10, 20)]));
  const long = "a".repeat(900);
  const m = D.diceMessage(r, D.judge(r, 15), 15, "  " + long + "  ");
  ok(m.content.includes("The user attempted: " + "a".repeat(500)), "attempt trimmed + capped at 500");
  ok(!m.content.includes("a".repeat(501)), "cap enforced");
}
eq(D.chipLabel({ content: "[Dice roll: 1d20 = 5]\nrest" }), "[Dice roll: 1d20 = 5]", "chip label fallback without metadata");

// ---------------------------------------------------------------- lore-scan exclusion

{
  const chat = {
    settings: { loreScanDepth: 4 },
    activated: [],
    messages: [
      { role: "user", kind: "normal", content: "I look around the tavern." },
      D.diceMessage(
        D.roll({ die: 20, count: 1, mod: 0 }, queueRng([face(10, 20)])),
        D.judge({ die: 20, count: 1, mod: 0, rolls: [10], sum: 10, total: 10 }, 15),
        15, "silvervault"),
    ],
  };
  const book = { id: "b1", name: "test", entries: [
    { id: "e1", keys: ["silvervault"], content: "The Silver Vault is guarded.", constant: false },
    { id: "e2", keys: ["tavern"], content: "The tavern is warm.", constant: false },
  ] };
  const acts = P.keywordActivations(chat, [book], null, []);
  eq(acts.map((a) => a.entry.id), ["e2"], "dice directive text does NOT trigger lore; normal history does");
}

console.log(`\ndice: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
