// GAMER/System mode guards (Roleplay Chat /chat) — pure Node, no browser.
// Level curve, skill proficiency engine, sheet arming/merging, the conditional
// skills extension to the RPG bookkeeping pass (backward compatible), the
// stable-block/ephemeral-note cache contract, and record plumbing.
// Run: node tests/test_gamer.mjs

import * as GM from "../endpoints/web/static/chat/gamer.js";
import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as IK from "../endpoints/web/static/chat/isekai.js";
import * as P from "../endpoints/web/static/chat/prompt.js";
import * as store from "../endpoints/web/static/chat/store.js";
import { forkChatRecord } from "../endpoints/web/static/chat/assistant.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
let n = 0;
const uid = () => "id" + (++n);

// ---------------------------------------------------------------- level curve

{
  ok(GM.SYSTEM_TONES.length === 5, "tones: five");
  ok(GM.SYSTEM_TONES.every((t) => GM.TONE_VOICE[t]), "tones: every tone has a voice");
  ok(GM.POINTS_PER_LEVEL === 3 && GM.XP_PER_LEVEL === 100, "curve: constants");
  ok(GM.xpTotalFor(1) === 0, "curve: level 1 needs 0 total");
  ok(GM.xpTotalFor(2) === 100, "curve: level 2 needs 100 total");
  ok(GM.xpTotalFor(3) === 300, "curve: level 3 needs 300 total");
  ok(GM.xpTotalFor(4) === 600, "curve: level 4 needs 600 total");
  const l1 = GM.levelFromXp(0);
  ok(l1.level === 1 && l1.into === 0 && l1.need === 100, "level: 0 xp → 1 (0/100)");
  const l2 = GM.levelFromXp(100);
  ok(l2.level === 2 && l2.into === 0 && l2.need === 200, "level: 100 xp → 2 (0/200)");
  const l2b = GM.levelFromXp(150);
  ok(l2b.level === 2 && l2b.into === 50 && l2b.need === 200, "level: 150 xp → 2 (50/200)");
  ok(GM.levelFromXp(300).level === 3, "level: 300 xp → 3");
  ok(GM.levelFromXp(600).level === 4, "level: 600 xp → 4");
  ok(GM.levelFromXp(599).level === 3, "level: 599 xp → 3 (boundary)");
  ok(GM.levelFromXp(-50).level === 1, "level: negative xp floors at 1");
  ok(GM.levelFromXp("garbage").level === 1, "level: garbage floors at 1");
  ok(GM.levelFromXp(1e12).level === GM.MAX_LEVEL, "level: capped at MAX_LEVEL");
  ok(GM.skillProfMax(1) === 100 && GM.skillProfMax(3) === 300, "prof: 100 × level");
}

// ---------------------------------------------------------------- defaults & sheet

{
  const g = GM.defaultGamer();
  ok(g.enabled === true && g.systemName === "The System" && g.tone === "neutral", "default: enabled, name, tone");
  ok(g.privateHud === true && g.level === 1 && g.pendingAnnounce === null, "default: private HUD, level 1, no announcement");
  ok(g.skills.length === 0 && g.log.length === 0, "default: empty skills/log");
  const r = GM.defaultGamerRpg(uid);
  ok(r.enabled === true && r.stats.length === 10, "sheet: ten stats");
  const hp = r.stats.find((s) => s.name === "HP");
  const mp = r.stats.find((s) => s.name === "MP");
  ok(hp.kind === "pool" && hp.cur === 100 && hp.max === 100, "sheet: HP pool 100/100");
  ok(mp.kind === "pool" && mp.max === 50, "sheet: MP pool 50");
  for (const s of ["STR", "DEX", "INT", "VIT", "WIS", "LUK"]) {
    const st = r.stats.find((x) => x.name === s);
    ok(st && st.kind === "counter" && st.cur === 10, `sheet: ${s} counter at 10`);
  }
  ok(r.stats.find((s) => s.name === "XP").cur === 0, "sheet: XP 0");
  ok(r.stats.find((s) => s.name === "Stat Points").cur === 0, "sheet: Stat Points 0");
  ok(r.stats.every((s) => s.meaning && s.meaning.length > 10), "sheet: every stat has semantics");
  ok(r.stats.find((s) => s.name === "XP").meaning.includes("never set Level"), "sheet: XP meaning forbids setting Level");
}

// ---------------------------------------------------------------- sheet merging

{
  const r = IK.defaultIsekaiRpg(uid); // Health-only sheet
  const added = GM.mergeGamerStats(r, uid);
  ok(added === 9, "merge: isekai Health sheet gains 9 Gamer stats");
  ok(r.stats.find((s) => s.name === "Health"), "merge: existing Health kept");
  ok(!r.stats.find((s) => s.name === "HP"), "merge: Health satisfies HP (no double health bar)");
  ok(r.stats.find((s) => s.name === "MP"), "merge: MP added (no mana on the isekai sheet)");
  ok(r.stats.find((s) => s.name === "XP"), "merge: XP added");
  ok(GM.mergeGamerStats(r, uid) === 0, "merge: idempotent");
  const full = GM.defaultGamerRpg(uid);
  ok(GM.mergeGamerStats(full, uid) === 0, "merge: full sheet unchanged");
  const custom = { enabled: true, stats: [{ id: uid(), name: "xp", kind: "counter", cur: 500, max: 0 }], quests: [], inventory: [], npcs: [], log: [] };
  GM.mergeGamerStats(custom, uid);
  ok(custom.stats.filter((s) => /^xp$/i.test(s.name)).length === 1, "merge: case-insensitive dedup");
  ok(custom.stats.find((s) => /^xp$/i.test(s.name)).cur === 500, "merge: existing XP value preserved");
}

// ---------------------------------------------------------------- skill engine

{
  const g = GM.defaultGamer();
  const r1 = GM.applySkillUpdates(g, [{ name: "Sword Mastery", prof: 0, isNew: true, note: "learned from the guard" }], uid);
  ok(r1.changed && g.skills.length === 1, "skills: acquisition");
  ok(g.skills[0].level === 1 && g.skills[0].prof === 0 && g.skills[0].profMax === 100, "skills: fresh Lv.1 0/100");
  ok(r1.entries[0].text.includes("Skill acquired"), "skills: acquisition logged");
  const r2 = GM.applySkillUpdates(g, [{ name: "sword mastery", prof: 40 }], uid);
  ok(r2.changed && g.skills[0].prof === 40 && g.skills.length === 1, "skills: case-insensitive upsert");
  const r3 = GM.applySkillUpdates(g, [{ name: "Sword Mastery", prof: 150 }], uid);
  ok(g.skills[0].level === 2 && g.skills[0].prof === 90 && g.skills[0].profMax === 200, "skills: proficiency carries into level-up (190 → Lv2 90/200)");
  ok(r3.levelUps.includes("Sword Mastery"), "skills: level-up reported");
  GM.applySkillUpdates(g, [{ name: "Sword Mastery", prof: 500 }], uid);
  ok(g.skills[0].level === 4 && g.skills[0].prof === 90, "skills: multi-level carry (90+500=590 → Lv4 90/400)");
  GM.applySkillUpdates(g, [{ name: "Sword Mastery", prof: -1000 }], uid);
  ok(g.skills[0].level === 1 && g.skills[0].prof === 0, "skills: degradation floors at Lv.1/0");
  const g2 = GM.defaultGamer();
  GM.applySkillUpdates(g2, [{ name: "Stealth", prof: 10 }], uid);
  ok(g2.skills.length === 1, "skills: unknown skill with prof gain is acquired");
  const r4 = GM.applySkillUpdates(g2, [], uid);
  ok(!r4.changed && r4.entries.length === 0, "skills: empty update → no change");
  const r5 = GM.applySkillUpdates(g2, [{ name: "", prof: 10 }, { name: "X", prof: 0, isNew: false }], uid);
  ok(!r5.changed, "skills: nameless/no-op entries dropped");
  const g3 = GM.defaultGamer();
  for (let i = 0; i < GM.MAX_SKILLS + 5; i++) GM.applySkillUpdates(g3, [{ name: "Skill " + i, isNew: true }], uid);
  ok(g3.skills.length === GM.MAX_SKILLS, "skills: capped at MAX_SKILLS");
}

// ---------------------------------------------------------------- level engine

{
  const g = GM.defaultGamer();
  const r = GM.defaultGamerRpg(uid);
  ok(GM.applyXpLevel(g, r) === null, "level: 0 XP → no announcement");
  r.stats.find((s) => s.name === "XP").cur = 100;
  const ann = GM.applyXpLevel(g, r);
  ok(ann && ann.from === 1 && ann.to === 2 && ann.points === 3, "level: 100 XP → 1→2, +3 points");
  ok(g.level === 2 && g.pendingAnnounce === ann, "level: state + pending announcement");
  ok(r.stats.find((s) => s.name === "Stat Points").cur === 3, "level: stat points granted on the sheet");
  ok(g.log[0].text.includes("LEVEL UP 1 → 2"), "level: logged");
  ok(GM.applyXpLevel(g, r) === null, "level: same level → no re-announcement");
  r.stats.find((s) => s.name === "XP").cur = 600;
  const ann2 = GM.applyXpLevel(g, r);
  ok(ann2.from === 2 && ann2.to === 4 && ann2.points === 6, "level: multi-level 2→4, +6 points");
  ok(r.stats.find((s) => s.name === "Stat Points").cur === 9, "level: points accumulate");
  const g2 = GM.defaultGamer();
  g2.level = 5;
  const r2 = GM.defaultGamerRpg(uid);
  ok(GM.applyXpLevel(g2, r2) === null && g2.level === 1, "level: syncs down to sheet XP (imported records)");
  const g3 = GM.defaultGamer();
  ok(GM.applyXpLevel(g3, { stats: [] }) === null, "level: no XP stat → null");
}

// ---------------------------------------------------------------- bookkeeping extension

{
  const base = { stats: [], quests: [], inventory: [], npcs: [], transcript: "x" };
  const plain = CG.buildRpgUpdateMessages(base);
  ok(!plain[1].content.includes("SKILLS") && !plain[1].content.includes('"skills"'), "rpg prompt: no gamer ctx → unchanged (backward compatible)");
  const g = GM.defaultGamer();
  GM.applySkillUpdates(g, [{ name: "Sword Mastery", isNew: true }], uid);
  const withG = CG.buildRpgUpdateMessages({ ...base, gamer: { skills: g.skills } });
  ok(withG[1].content.includes("SKILLS (Gamer System"), "rpg prompt: skills section with gamer ctx");
  ok(withG[1].content.includes("Sword Mastery Lv.1 (0/100)"), "rpg prompt: current skills injected");
  ok(withG[1].content.includes('"skills"') && withG[1].content.includes('"prof"'), "rpg prompt: skills schema");
  ok(withG[1].content.includes("never set Level"), "rpg prompt: XP-not-Level rule");
  const empty = CG.buildRpgUpdateMessages({ ...base, gamer: { skills: [] } });
  ok(empty[1].content.includes("(none yet)"), "rpg prompt: empty skills placeholder");
  // parse: skills carried, absent → []
  const u = CG.parseRpgUpdate(JSON.stringify({ stats: [], quests: [], inventory: [], npcs: [], skills: [{ name: "Stealth", prof: 15, isNew: false, note: "used" }, { name: "Cooking", prof: 0, isNew: true }] }));
  ok(u.skills.length === 2 && u.skills[0].prof === 15, "rpg parse: skill prof deltas");
  ok(u.skills[1].isNew === true, "rpg parse: isNew acquisition");
  const u2 = CG.parseRpgUpdate(JSON.stringify({ stats: [{ name: "HP", delta: -5 }] }));
  ok(Array.isArray(u2.skills) && u2.skills.length === 0, "rpg parse: no skills → empty array");
  ok(u2.stats[0].delta === -5, "rpg parse: existing fields unchanged");
  const u3 = CG.parseRpgUpdate(JSON.stringify({ skills: [{ name: "", prof: 5 }, { name: "X", prof: 0, isNew: false }] }));
  ok(u3.skills.length === 0, "rpg parse: nameless/no-op skills dropped");
}

// ---------------------------------------------------------------- system block (stable)

{
  const persona = { name: "Rin", description: "red hair" };
  const g = { ...GM.defaultGamer(), systemName: "The Architect", tone: "snarky" };
  const chat = { gamer: g, settings: {}, messages: [], activated: [] };
  const block = GM.gamerSystemBlock(chat, persona);
  ok(block.includes("Rin") && block.includes("The Architect"), "block: persona + system name");
  ok(block.includes("dry wit"), "block: tone voice");
  ok(block.includes("PRIVATE") && block.includes("Never let an NPC respond"), "block: private HUD rule");
  ok(block.includes("[System: ...]") && block.includes("never use square brackets"), "block: notification format + no nested brackets");
  ok(block.includes("ENGINE derives Level from XP") && block.includes("never invent levels"), "block: engine owns levels");
  ok(block.includes("honor allocations exactly"), "block: stat allocation rule");
  ok(block.includes("practice, observation or instruction"), "block: skill acquisition rule");
  ok(block.includes("never acts for Rin"), "block: System never acts for the player");
  ok(GM.gamerSystemBlock({ gamer: { ...g, enabled: false } }, persona) === "", "block: disabled → empty");
  ok(GM.gamerSystemBlock({}, persona) === "", "block: no gamer → empty");
  const open = GM.gamerSystemBlock({ gamer: { ...g, privateHud: false } }, persona);
  ok(!open.includes("PRIVATE"), "block: public System → no private rule");
  const fallback = GM.gamerSystemBlock({ gamer: { ...g, tone: "bogus" } }, persona);
  ok(fallback.includes(GM.TONE_VOICE.neutral), "block: unknown tone → neutral voice");
  ok(GM.gamerSystemBlock(chat, null).includes("the player"), "block: no persona → generic");
  // CACHE CONTRACT: progression must NOT change the stable block.
  const progressed = GM.gamerSystemBlock({ gamer: { ...g, level: 7, skills: [{ name: "X", level: 3, prof: 10, profMax: 300 }], pendingAnnounce: { from: 6, to: 7, points: 3 } } }, persona);
  ok(progressed === block, "block: byte-stable across level/skill/announcement changes");
}

// ---------------------------------------------------------------- state note (ephemeral)

{
  const g = GM.defaultGamer();
  const r = GM.defaultGamerRpg(uid);
  r.stats.find((s) => s.name === "XP").cur = 150;
  r.stats.find((s) => s.name === "Stat Points").cur = 3;
  GM.applySkillUpdates(g, [{ name: "Sword Mastery", isNew: true }, { name: "Sword Mastery", prof: 40 }], uid);
  const chat = { gamer: g, rpg: r };
  const note = GM.gamerStateNote(chat);
  ok(note.startsWith("[Gamer state"), "note: marker");
  ok(note.includes("Level 2 (50/200 XP to next)"), "note: level derived from sheet XP");
  ok(note.includes("unspent stat points: 3"), "note: stat points");
  ok(note.includes("Sword Mastery Lv.1 (40/100)"), "note: skills ledger");
  ok(note.includes("PRIVATE HUD"), "note: private reminder");
  ok(!note.includes("LEVEL UP"), "note: no announcement when none pending");
  g.pendingAnnounce = { from: 1, to: 2, points: 3 };
  const annNote = GM.gamerStateNote(chat);
  ok(annNote.includes("LEVEL UP 1 → 2 (+3 stat points)") && annNote.includes("THIS reply"), "note: pending announcement directive");
  ok(GM.gamerStateNote({ gamer: { ...g, enabled: false }, rpg: r }) === "", "note: disabled → empty");
  ok(GM.gamerStateNote({}) === "", "note: no gamer → empty");
  ok(P.gamerNote(chat) === annNote, "note: re-exported through prompt.js");
}

// ---------------------------------------------------------------- buildSystem integration

{
  const persona = { name: "Rin", description: "red hair" };
  const g = GM.defaultGamer();
  const r = GM.defaultGamerRpg(uid);
  const chat = { gamer: g, rpg: r, universe: "", settings: { emotions: false }, messages: [], activated: [], emotions: {} };
  const sys = P.buildSystem(chat, [], persona, []);
  ok(sys.includes("## Gamer System (the player's private interface)"), "buildSystem: gamer block present");
  ok(!sys.includes("Gamer state") && !sys.includes("Level 1 ("), "buildSystem: ephemeral note never in the prefix");
  // Cache contract: XP/level/skill progression leaves the prefix byte-stable.
  r.stats.find((s) => s.name === "XP").cur = 600;
  GM.applyXpLevel(g, r);
  GM.applySkillUpdates(g, [{ name: "Fireball", isNew: true }], uid);
  const sys2 = P.buildSystem(chat, [], persona, []);
  ok(sys2 === sys, "buildSystem: byte-stable across progression");
  // Stacks with Isekai — both blocks present, independent.
  const ik = IK.defaultIsekai();
  const both = P.buildSystem({ ...chat, isekai: ik }, [], persona, []);
  ok(both.includes("## Isekai mode") && both.includes("## Gamer System"), "buildSystem: isekai + gamer stack");
  const off = P.buildSystem({ ...chat, gamer: { ...g, enabled: false } }, [], persona, []);
  ok(!off.includes("Gamer System"), "buildSystem: disabled → no block");
}

// ---------------------------------------------------------------- record plumbing

{
  const g = GM.defaultGamer();
  const rec = store.newChatRecord("ns", { title: "Gamer run", gamer: g, rpg: GM.defaultGamerRpg(uid) });
  ok(rec.gamer && rec.gamer.systemName === "The System", "newChatRecord: gamer carried");
  ok(rec.rpg && rec.rpg.stats.find((s) => s.name === "XP"), "newChatRecord: gamer sheet carried");
  ok(store.newChatRecord("ns", {}).gamer === null, "newChatRecord: default null");
  const chat = { ...rec, messages: [{ id: "m1", role: "assistant", content: "Ding." }] };
  const fork = forkChatRecord(chat, "m1", uid, 123);
  ok(fork.gamer && fork.gamer !== chat.gamer, "fork: gamer deep-cloned");
  fork.gamer.level = 9;
  ok(chat.gamer.level === 1, "fork: source untouched");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
