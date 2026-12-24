// RPG mode guards (Roleplay Chat /chat) — pure Node, no browser.
// Default sheet, bookkeeping prompt/parse (incl. truncation salvage), the pure
// apply logic (clamps, quest/inventory/NPC upserts, log), and the ephemeral
// depth-0 state note (never in the stable system prefix).
// Run: node tests/test_rpg.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as P from "../endpoints/web/static/chat/prompt.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
let n = 0;
const uid = () => "id" + (++n);

// ---------------------------------------------------------------- default sheet

{
  const r = CG.defaultRpg(uid);
  ok(r.enabled === true, "default: enabled");
  ok(r.stats.length === 4, "default: four stats");
  const hp = r.stats.find((s) => s.name === "Health");
  ok(hp.kind === "pool" && hp.cur === 100 && hp.max === 100, "default: Health pool 100/100");
  const mana = r.stats.find((s) => s.name === "Mana");
  ok(mana.kind === "pool" && mana.max === 50, "default: Mana pool");
  const gold = r.stats.find((s) => s.name === "Gold");
  ok(gold.kind === "counter" && gold.cur === 0, "default: Gold counter");
  ok(r.stats.find((s) => s.name === "XP").kind === "counter", "default: XP counter");
  ok(r.stats.every((s) => s.meaning && s.meaning.length > 20), "default: every stat has level semantics");
  ok(hp.meaning.includes("0: downed and dying"), "default: Health bands incl. 0");
  ok(mana.meaning.includes("0: no casting"), "default: Mana zero rule");
  ok(r.quests.length === 0 && r.inventory.length === 0 && r.npcs.length === 0 && r.log.length === 0, "default: empty lists");
  ok(new Set(r.stats.map((s) => s.id)).size === 4, "default: unique ids");
}

// ---------------------------------------------------------------- bookkeeping prompt

{
  const r = CG.defaultRpg(uid);
  r.quests.push({ id: uid(), title: "Find the ledger", status: "active", notes: [], createdAt: 0 });
  r.inventory.push({ id: uid(), name: "Brass chip", qty: 2, note: "" });
  r.npcs.push({ name: "Vessa", role: "croupier", disposition: "wary", note: "" });
  const msgs = CG.buildRpgUpdateMessages({
    stats: r.stats, quests: r.quests, inventory: r.inventory, npcs: r.npcs,
    universe: "A floating casino.", personaName: "Rin", transcript: "Rin bets a chip. Vessa deals.",
  });
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "prompt: system + user");
  ok(msgs[0].content.includes("ONLY changes justified"), "prompt: justified-changes-only system");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "prompt: JSON only");
  ok(msgs[1].content.includes("Health (pool): 100/100"), "prompt: current stats injected");
  ok(msgs[1].content.includes("Physical condition") && msgs[1].content.includes("0: no casting"), "prompt: stat meanings injected");
  ok(msgs[1].content.includes("[active] Find the ledger"), "prompt: quests injected");
  ok(msgs[1].content.includes("Brass chip ×2"), "prompt: inventory injected");
  ok(msgs[1].content.includes("Vessa (wary)"), "prompt: NPCs injected");
  ok(msgs[1].content.includes("A floating casino."), "prompt: universe injected");
  ok(msgs[1].content.includes("The player character is Rin"), "prompt: persona injected");
  ok(msgs[1].content.includes("Rin bets a chip"), "prompt: transcript injected");
  ok(msgs[1].content.includes("LATEST EXCHANGE (the only source of changes)"), "prompt: transcript is the change source");
  ok(msgs[1].content.includes("empty array"), "prompt: quiet-exchange rule");
  ok(msgs[1].content.includes("EXISTING stat name"), "prompt: no invented stats");
  ok(msgs[1].content.includes('"isNew"'), "prompt: quest isNew field");
  const empty = CG.buildRpgUpdateMessages({ stats: [], quests: [], inventory: [], npcs: [], transcript: "x" });
  ok(empty[1].content.includes("(none)") && empty[1].content.includes("(empty)"), "prompt: empty-state placeholders");
}

// ---------------------------------------------------------------- parse

const UPD = {
  stats: [
    { name: "Health", delta: -12, reason: "took a blade across the ribs" },
    { name: "Gold", delta: 30, reason: "won the hand" },
  ],
  quests: [{ title: "Find the ledger", status: "active", update: "Mol hinted it is below deck", isNew: false }],
  inventory: [{ name: "Brass chip", qty: -1, note: "staked at the green table" }],
  npcs: [{ name: "Vessa", role: "croupier", disposition: "friendly", note: "slipped the user a key" }],
};

{
  const u = CG.parseRpgUpdate(JSON.stringify(UPD));
  ok(u.stats.length === 2 && u.stats[0].delta === -12, "parse: stat deltas");
  ok(u.quests.length === 1 && u.quests[0].status === "active", "parse: quest update");
  ok(u.inventory.length === 1 && u.inventory[0].qty === -1, "parse: inventory delta");
  ok(u.npcs.length === 1 && u.npcs[0].disposition === "friendly", "parse: NPC disposition");
  ok(!u.partial, "parse: complete reply not partial");
  const fenced = "```json\n" + JSON.stringify(UPD) + "\n```";
  ok(CG.parseRpgUpdate(fenced).stats.length === 2, "parse: code fences tolerated");
  const quiet = CG.parseRpgUpdate('{"stats":[],"quests":[],"inventory":[],"npcs":[]}');
  ok(quiet.stats.length === 0 && quiet.quests.length === 0, "parse: quiet exchange → empty arrays, no throw");
  const setOnly = CG.parseRpgUpdate('{"stats":[{"name":"Health","set":100,"reason":"full heal"}]}');
  ok(setOnly.stats.length === 1 && setOnly.stats[0].set === 100 && setOnly.stats[0].delta === null, "parse: set-only stat kept");
  const badStatus = CG.parseRpgUpdate('{"quests":[{"title":"X","status":"exploded","update":"u"}]}');
  ok(badStatus.quests[0].status === "active", "parse: invalid quest status → active");
  const filtered = CG.parseRpgUpdate(JSON.stringify({
    stats: [{ name: "", delta: 5 }, { name: "Health", delta: null, set: null }, { name: "Mana", delta: -3 }],
    inventory: [{ name: "Ghost", qty: 0 }, { name: "", qty: 3 }],
    npcs: [{ name: "" }],
  }));
  ok(filtered.stats.length === 1 && filtered.stats[0].name === "Mana", "parse: unusable stats filtered");
  ok(filtered.inventory.length === 0 && filtered.npcs.length === 0, "parse: zero-qty/empty-name filtered");
  let threw = false;
  try { CG.parseRpgUpdate("no json"); } catch { threw = true; }
  ok(threw, "parse: no JSON → throws");
}

// Truncation salvage: cut inside the quests array so stats are complete.
{
  const full = JSON.stringify(UPD);
  const cut = full.slice(0, full.indexOf('"Find the ledger"') + 5);
  const u = CG.parseRpgUpdate(cut);
  ok(u.partial === true, "parse: truncated reply flagged partial");
  ok(u.stats.length === 2, "parse: salvage recovers complete stats");
  ok(u.quests.length === 0, "parse: incomplete quest dropped");
}

// ---------------------------------------------------------------- apply

{
  const r = CG.defaultRpg(uid);
  r.stats.find((s) => s.name === "Gold").cur = 10;
  r.inventory.push({ id: uid(), name: "Brass chip", qty: 2, note: "" });
  r.quests.push({ id: uid(), title: "Find the ledger", status: "active", notes: ["started"], createdAt: 0 });
  const res = CG.applyRpgUpdate(r, CG.parseRpgUpdate(JSON.stringify(UPD)), uid);
  ok(res.changed === true, "apply: changed flag");
  ok(r.stats.find((s) => s.name === "Health").cur === 88, "apply: health delta");
  ok(r.stats.find((s) => s.name === "Gold").cur === 40, "apply: gold delta");
  ok(r.quests.length === 1 && r.quests[0].notes.length === 2, "apply: existing quest note appended, no duplicate");
  ok(r.inventory.length === 1 && r.inventory[0].qty === 1, "apply: inventory delta");
  ok(r.npcs.length === 1 && r.npcs[0].disposition === "friendly", "apply: NPC upsert");
  ok(r.log.length > 0 && r.log[0].text.includes("Health"), "apply: log entries, newest first");
}

{
  // Pool clamps: damage below 0, healing above max. hpZero flag.
  const r = CG.defaultRpg(uid);
  r.stats.find((s) => s.name === "Health").cur = 5;
  const res = CG.applyRpgUpdate(r, { stats: [{ name: "Health", delta: -50, set: null, reason: "fell" }] }, uid);
  ok(r.stats.find((s) => s.name === "Health").cur === 0, "apply: pool clamps at 0");
  ok(res.hpZero === true, "apply: hpZero flag");
  CG.applyRpgUpdate(r, { stats: [{ name: "Health", delta: 999, set: null, reason: "" }] }, uid);
  ok(r.stats.find((s) => s.name === "Health").cur === 100, "apply: pool clamps at max");
  // set overrides delta; counters may go negative (debt).
  CG.applyRpgUpdate(r, { stats: [{ name: "Mana", delta: -99, set: 25, reason: "" }] }, uid);
  ok(r.stats.find((s) => s.name === "Mana").cur === 25, "apply: set wins over delta");
  CG.applyRpgUpdate(r, { stats: [{ name: "Gold", delta: -100, set: null, reason: "debt" }] }, uid);
  ok(r.stats.find((s) => s.name === "Gold").cur === -100, "apply: counter debt allowed");
  // Unknown stat ignored; no-op delta logs nothing.
  const before = r.log.length;
  const res2 = CG.applyRpgUpdate(r, { stats: [{ name: "Sanity", delta: -5, set: null, reason: "" }, { name: "XP", delta: 0, set: null, reason: "" }] }, uid);
  ok(r.stats.length === 4, "apply: unknown stat not created");
  ok(res2.changed === false && r.log.length === before, "apply: no-op changes nothing");
}

{
  // Quest lifecycle: new quest, completion, failure.
  const r = CG.defaultRpg(uid);
  CG.applyRpgUpdate(r, { quests: [{ title: "The Audit", status: "active", update: "Mol is watching", isNew: true }] }, uid);
  ok(r.quests.length === 1 && r.quests[0].status === "active", "apply: new quest created");
  CG.applyRpgUpdate(r, { quests: [{ title: "the audit", status: "done", update: "ledger burned", isNew: false }] }, uid);
  ok(r.quests.length === 1 && r.quests[0].status === "done", "apply: case-insensitive quest match + completion");
  // Inventory: gain, consume to zero (removed), losing an unheld item is a no-op.
  CG.applyRpgUpdate(r, { inventory: [{ name: "Rope", qty: 1, note: "bought" }] }, uid);
  ok(r.inventory.length === 1 && r.inventory[0].qty === 1, "apply: item gained");
  CG.applyRpgUpdate(r, { inventory: [{ name: "Rope", qty: -1, note: "used" }] }, uid);
  ok(r.inventory.length === 0, "apply: zero-qty item removed");
  const res = CG.applyRpgUpdate(r, { inventory: [{ name: "Ghost", qty: -2, note: "" }] }, uid);
  ok(r.inventory.length === 0 && res.changed === false, "apply: losing unheld item ignored");
  // NPC roster upsert.
  CG.applyRpgUpdate(r, { npcs: [{ name: "Mol", role: "security", disposition: "hostile", note: "" }] }, uid);
  CG.applyRpgUpdate(r, { npcs: [{ name: "mol", role: "security chief", disposition: "wary", note: "talked" }] }, uid);
  ok(r.npcs.length === 1 && r.npcs[0].disposition === "wary" && r.npcs[0].role === "security chief", "apply: NPC case-insensitive upsert");
  // Log cap.
  for (let i = 0; i < 70; i++) CG.applyRpgUpdate(r, { stats: [{ name: "XP", delta: 1, set: null, reason: "tick" }] }, uid);
  ok(r.log.length === 60, "apply: log capped at 60");
}

// ---------------------------------------------------------------- ephemeral state note

{
  const r = CG.defaultRpg(uid);
  r.stats.find((s) => s.name === "Health").cur = 84;
  r.quests.push({ id: uid(), title: "Find the ledger", status: "active", notes: [], createdAt: 0 });
  r.quests.push({ id: uid(), title: "Old debt", status: "done", notes: [], createdAt: 0 });
  r.inventory.push({ id: uid(), name: "Brass chip", qty: 2, note: "" });
  r.npcs.push({ name: "Vessa", role: "", disposition: "wary", note: "" });
  const chat = { universe: "U.", rpg: r, narrationMode: false, settings: { emotions: false }, messages: [], activated: [], emotions: {} };
  const note = P.rpgStateNote(chat);
  ok(note.includes("Health 84/100"), "note: pool current/max");
  ok(note.includes("Health 84/100 — Physical condition"), "note: stat meaning rides with the value");
  ok(note.includes("0: downed and dying"), "note: level bands injected");
  ok(note.includes("Gold 0"), "note: counter value");
  ok(note.includes("Active quests: Find the ledger"), "note: active quests only");
  ok(!note.includes("Old debt"), "note: done quests excluded");
  ok(note.includes("Brass chip ×2"), "note: inventory");
  ok(note.includes("Vessa (wary)"), "note: NPC dispositions");
  ok(note.includes("never print it as a meta menu"), "note: no-meta-menu rule");
  // Cache contract: the note is ephemeral — buildSystem must NOT contain it.
  const sys = P.buildSystem(chat, [], null, []);
  ok(!sys.includes("RPG state") && !sys.includes("Health 84/100"), "note: never in the stable system prefix");
  ok(P.rpgStateNote({ universe: "U." }) === "", "note: no rpg → empty");
  ok(P.rpgStateNote({ rpg: { ...r, enabled: false } }) === "", "note: disabled → empty");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);