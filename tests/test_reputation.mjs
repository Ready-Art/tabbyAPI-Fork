// REPUTATION system guards (Roleplay Chat /chat) — pure Node, no browser.
// Tier ladders, score clamps, track upserts, faction seeding, the conditional
// ledger in the shared bookkeeping pass (backward compatible), the
// stable-block/ephemeral-note cache contract, and record plumbing.
// Run: node tests/test_reputation.mjs

import * as REP from "../endpoints/web/static/chat/reputation.js";
import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as P from "../endpoints/web/static/chat/prompt.js";
import * as store from "../endpoints/web/static/chat/store.js";
import { forkChatRecord } from "../endpoints/web/static/chat/assistant.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
let n = 0;
const uid = () => "id" + (++n);

// ---------------------------------------------------------------- tiers & clamps

{
  ok(REP.clampScore(0) === 0 && REP.clampScore(150) === 100 && REP.clampScore(-150) === -100, "clamp: bounds");
  ok(REP.clampScore("garbage") === 0 && REP.clampScore(33.7) === 34, "clamp: garbage/rounding");
  const cases = [
    [-100, "Hated"], [-60, "Hated"], [-59, "Hostile"], [-30, "Hostile"], [-29, "Wary"],
    [-10, "Wary"], [-9, "Neutral"], [0, "Neutral"], [9, "Neutral"], [10, "Friendly"],
    [29, "Friendly"], [30, "Honored"], [59, "Honored"], [60, "Revered"], [89, "Revered"],
    [90, "Exalted"], [100, "Exalted"],
  ];
  for (const [score, label] of cases) ok(REP.repTier(score) === label, `faction tier: ${score} → ${label}`);
  ok(REP.repTier(0, "fame") === "Unknown" && REP.repTier(10, "fame") === "Known", "fame tiers: Unknown/Known");
  ok(REP.repTier(30, "fame") === "Renowned" && REP.repTier(60, "fame") === "Famous" && REP.repTier(90, "fame") === "Legendary", "fame tiers: upper");
  ok(REP.repTier(0, "infamy") === "Nobody" && REP.repTier(10, "infamy") === "Suspect", "infamy tiers: Nobody/Suspect");
  ok(REP.repTier(30, "infamy") === "Notorious" && REP.repTier(60, "infamy") === "Feared" && REP.repTier(90, "infamy") === "Legendary", "infamy tiers: upper");
  ok(REP.repTier(-50, "fame") === "Unknown", "fame: negative floors at Unknown");
}

// ---------------------------------------------------------------- defaults & seeding

{
  const rep = REP.defaultReputation(uid);
  ok(rep.enabled === true && rep.tracks.length === 2, "default: enabled, two global tracks");
  ok(rep.tracks[0].name === "Fame" && rep.tracks[0].kind === "fame" && rep.tracks[0].score === 0, "default: Fame");
  ok(rep.tracks[1].name === "Infamy" && rep.tracks[1].kind === "infamy" && rep.tracks[1].score === 0, "default: Infamy");
  ok(rep.log.length === 0, "default: empty log");
  const world = { factions: [{ name: "Thieves Guild", goal: "Control the docks" }, { name: "City Guard", goal: "Order" }] };
  ok(REP.seedFromFactions(rep, world, uid) === 2, "seed: two factions added");
  ok(rep.tracks.find((t) => t.name === "Thieves Guild").kind === "faction", "seed: faction kind");
  ok(rep.tracks.find((t) => t.name === "Thieves Guild").note.includes("docks"), "seed: goal becomes the note");
  ok(REP.seedFromFactions(rep, world, uid) === 0, "seed: idempotent");
  ok(REP.seedFromFactions(rep, { factions: [{ name: "thieves guild" }] }, uid) === 0, "seed: case-insensitive dedup");
  ok(REP.seedFromFactions(rep, null, uid) === 0, "seed: no world → 0");
  ok(REP.seedFromFactions(rep, {}, uid) === 0, "seed: no factions → 0");
  const small = REP.defaultReputation(uid);
  small.tracks.length = REP.MAX_TRACKS;
  ok(REP.seedFromFactions(small, world, uid) === 0, "seed: respects MAX_TRACKS");
}

// ---------------------------------------------------------------- track engine

{
  const rep = REP.defaultReputation(uid);
  const r1 = REP.applyReputationUpdate(rep, [{ name: "fame", delta: 12, reason: "saved the merchant" }], uid);
  ok(r1.changed && rep.tracks[0].score === 12, "engine: case-insensitive delta");
  ok(r1.entries[0].text.includes("Fame +12 → 12 (Known)"), "engine: log line with tier");
  REP.applyReputationUpdate(rep, [{ name: "Fame", delta: 500 }], uid);
  ok(rep.tracks[0].score === 100, "engine: clamps at +100");
  REP.applyReputationUpdate(rep, [{ name: "Infamy", delta: -500 }], uid);
  ok(rep.tracks[1].score === -100, "engine: clamps at -100");
  REP.applyReputationUpdate(rep, [{ name: "Fame", set: 30 }], uid);
  ok(rep.tracks[0].score === 30, "engine: set wins");
  const r2 = REP.applyReputationUpdate(rep, [{ name: "Thieves Guild", delta: 10, isNew: true }], uid);
  ok(r2.changed && rep.tracks.length === 3 && rep.tracks[2].name === "Thieves Guild", "engine: new track via isNew");
  REP.applyReputationUpdate(rep, [{ name: "City Guard", delta: -5 }], uid);
  ok(rep.tracks.length === 4, "engine: unknown track with delta is created");
  const r3 = REP.applyReputationUpdate(rep, [{ name: "Fame", delta: 0 }, { name: "", delta: 5 }], uid);
  ok(!r3.changed, "engine: no-op/nameless entries skipped");
  const r4 = REP.applyReputationUpdate(rep, [], uid);
  ok(!r4.changed && r4.entries.length === 0, "engine: empty update");
  REP.applyReputationUpdate(rep, [{ name: "Fame", delta: 1, note: "rumor spread" }], uid);
  ok(rep.tracks[0].note === "rumor spread", "engine: note updated");
  ok(rep.log.length <= 60, "engine: log capped");
  const big = REP.defaultReputation(uid);
  for (let i = 0; i < REP.MAX_TRACKS + 5; i++) REP.applyReputationUpdate(big, [{ name: "Faction " + i, isNew: true }], uid);
  ok(big.tracks.length === REP.MAX_TRACKS, "engine: tracks capped");
}

// ---------------------------------------------------------------- bookkeeping extension

{
  const base = { stats: [], quests: [], inventory: [], npcs: [], transcript: "x" };
  const plain = CG.buildRpgUpdateMessages(base);
  ok(!plain[1].content.includes("REPUTATION") && !plain[1].content.includes('"reputation"'), "rpg prompt: no rep ctx → unchanged (backward compatible)");
  const rep = REP.defaultReputation(uid);
  REP.applyReputationUpdate(rep, [{ name: "Thieves Guild", delta: 15, isNew: true }], uid);
  const withRep = CG.buildRpgUpdateMessages({ ...base, reputation: { tracks: rep.tracks } });
  ok(withRep[1].content.includes("REPUTATION (how the world sees the player"), "rpg prompt: reputation section");
  ok(withRep[1].content.includes("Fame (fame): 0") && withRep[1].content.includes("Thieves Guild (faction): 15"), "rpg prompt: current standings injected");
  ok(withRep[1].content.includes('"reputation"') && withRep[1].content.includes('"delta"'), "rpg prompt: reputation schema");
  ok(withRep[1].content.includes("witnessed or reported"), "rpg prompt: witnessed/reported rule");
  // Both ledgers together (Gamer + reputation) — one pass.
  const both = CG.buildRpgUpdateMessages({ ...base, reputation: { tracks: rep.tracks }, gamer: { skills: [] } });
  ok(both[1].content.includes("SKILLS") && both[1].content.includes("REPUTATION"), "rpg prompt: gamer + reputation ledgers coexist");
  // parse
  const u = CG.parseRpgUpdate(JSON.stringify({ reputation: [{ name: "Fame", delta: 8, reason: "public rescue" }, { name: "New Cult", isNew: true, delta: 0 }] }));
  ok(u.reputation.length === 2 && u.reputation[0].delta === 8, "rpg parse: reputation deltas");
  ok(u.reputation[1].isNew === true, "rpg parse: isNew track");
  const u2 = CG.parseRpgUpdate(JSON.stringify({ stats: [{ name: "HP", delta: -1 }] }));
  ok(Array.isArray(u2.reputation) && u2.reputation.length === 0, "rpg parse: absent → empty array");
  const u3 = CG.parseRpgUpdate(JSON.stringify({ reputation: [{ name: "", delta: 5 }, { name: "X" }] }));
  ok(u3.reputation.length === 0, "rpg parse: nameless/no-op dropped");
  const u4 = CG.parseRpgUpdate(JSON.stringify({ reputation: [{ name: "Fame", set: 50, kind: "fame" }] }));
  ok(u4.reputation[0].set === 50 && u4.reputation[0].kind === "fame", "rpg parse: set + kind carried");
}

// ---------------------------------------------------------------- system block (stable)

{
  const persona = { name: "Rin", description: "red hair" };
  const rep = REP.defaultReputation(uid);
  const chat = { reputation: rep, settings: {}, messages: [], activated: [] };
  const block = REP.reputationSystemBlock(chat, persona);
  ok(block.includes("Rin"), "block: persona name");
  ok(block.includes("Fame") && block.includes("Infamy") && block.includes("faction"), "block: the three standing kinds");
  ok(block.includes("ENGINE maintains the scores"), "block: engine owns scores");
  ok(block.includes("never print scores or tiers as meta"), "block: no-meta rule");
  ok(block.includes("Hated") && block.includes("Exalted") && block.includes("Legendary"), "block: ladder semantics");
  ok(block.includes("witnessed or reported") && block.includes("rumor"), "block: rumor/spread rule");
  ok(block.includes("Personal NPC dispositions"), "block: complements RPG NPC dispositions");
  ok(block.includes("Never act for Rin"), "block: player agency");
  ok(REP.reputationSystemBlock({ reputation: { ...rep, enabled: false } }, persona) === "", "block: disabled → empty");
  ok(REP.reputationSystemBlock({}, persona) === "", "block: no reputation → empty");
  ok(REP.reputationSystemBlock(chat, null).includes("the player"), "block: no persona → generic");
  // CACHE CONTRACT: standings/new tracks must NOT change the stable block.
  REP.applyReputationUpdate(rep, [{ name: "Fame", delta: 40 }, { name: "Thieves Guild", delta: 25, isNew: true }], uid);
  ok(REP.reputationSystemBlock(chat, persona) === block, "block: byte-stable across score changes + new tracks");
  ok(!block.includes("+40") && !block.includes("Thieves Guild"), "block: no mutable standings leak in");
}

// ---------------------------------------------------------------- state note (ephemeral)

{
  const rep = REP.defaultReputation(uid);
  REP.applyReputationUpdate(rep, [{ name: "Fame", delta: 12 }, { name: "Infamy", delta: -5 }, { name: "Thieves Guild", delta: 45, isNew: true }], uid);
  const chat = { reputation: rep };
  const note = REP.reputationStateNote(chat);
  ok(note.startsWith("[Reputation —"), "note: marker");
  ok(note.includes("Fame +12 (Known)"), "note: signed score + tier");
  ok(note.includes("Infamy -5 (Nobody)"), "note: infamy ladder");
  ok(note.includes("Thieves Guild +45 (Honored)"), "note: faction standing");
  ok(note.includes("never print scores as meta"), "note: no-meta reminder");
  ok(REP.reputationStateNote({ reputation: { ...rep, enabled: false } }) === "", "note: disabled → empty");
  ok(REP.reputationStateNote({}) === "", "note: no reputation → empty");
  ok(REP.reputationStateNote({ reputation: { enabled: true, tracks: [] } }) === "", "note: no tracks → empty");
  ok(P.reputationNote(chat) === note, "note: re-exported through prompt.js");
}

// ---------------------------------------------------------------- buildSystem integration

{
  const persona = { name: "Rin", description: "red hair" };
  const rep = REP.defaultReputation(uid);
  const chat = { reputation: rep, universe: "", settings: { emotions: false }, messages: [], activated: [], emotions: {} };
  const sys = P.buildSystem(chat, [], persona, []);
  ok(sys.includes("## Reputation (how the world sees the player)"), "buildSystem: reputation block present");
  ok(!sys.includes("[Reputation —") && !sys.includes("Fame +"), "buildSystem: ephemeral note never in the prefix");
  // Cache contract: score changes + new tracks leave the prefix byte-stable.
  REP.applyReputationUpdate(rep, [{ name: "Fame", delta: 70 }, { name: "City Guard", delta: -30, isNew: true }], uid);
  ok(P.buildSystem(chat, [], persona, []) === sys, "buildSystem: byte-stable across standings changes");
  const off = P.buildSystem({ ...chat, reputation: { ...rep, enabled: false } }, [], persona, []);
  ok(!off.includes("## Reputation"), "buildSystem: disabled → no block");
}

// ---------------------------------------------------------------- record plumbing

{
  const rep = REP.defaultReputation(uid);
  const rec = store.newChatRecord("ns", { title: "Rep run", reputation: rep });
  ok(rec.reputation && rec.reputation.tracks.length === 2, "newChatRecord: reputation carried");
  ok(store.newChatRecord("ns", {}).reputation === null, "newChatRecord: default null");
  const chat = { ...rec, messages: [{ id: "m1", role: "assistant", content: "The guild nods." }] };
  const fork = forkChatRecord(chat, "m1", uid, 123);
  ok(fork.reputation && fork.reputation !== chat.reputation, "fork: reputation deep-cloned");
  fork.reputation.tracks[0].score = 99;
  ok(chat.reputation.tracks[0].score === 0, "fork: source untouched");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
