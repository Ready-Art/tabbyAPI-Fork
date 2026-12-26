// ISEKAI mode guards (Roleplay Chat /chat) — pure Node, no browser.
// Setup defaults/rolls, the opening prompt/parse (incl. truncation salvage),
// the reveal check, the binding chaos event, and the cache contract: the setup
// block is stable prefix text (reveal state NEVER changes it), the mutable
// state rides the ephemeral depth-0 note. Fork/continuation carry the setup.
// Run: node tests/test_isekai.mjs

import * as IK from "../endpoints/web/static/chat/isekai.js";
import * as P from "../endpoints/web/static/chat/prompt.js";
import * as store from "../endpoints/web/static/chat/store.js";
import { forkChatRecord } from "../endpoints/web/static/chat/assistant.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
let n = 0;
const uid = () => "id" + (++n);
// Deterministic rng: returns the supplied sequence (one Uint32 per call).
const seqRng = (vals) => { let i = 0; return (k) => Uint32Array.from({ length: k }, () => vals[i++ % vals.length]); };

// ---------------------------------------------------------------- constants

{
  ok(IK.WORLDS.length === 12, "worlds: twelve presets");
  const names = IK.WORLDS.map((w) => w.name);
  for (const w of ["Marvel", "Pokemon", "DC Universe", "High School DxD", "Worm", "Fate/Stay Night",
    "Neon Genesis Evangelion", "Trigun", "Bleach", "Star Wars", "One Punch Man", "Random World"]) {
    ok(names.includes(w), `worlds: ${w} present`);
  }
  ok(IK.WORLDS.every((w) => w.note && w.note.length > 20), "worlds: every world has a canon note");
  ok(IK.worldNote("Marvel").includes("Marvel"), "worldNote: lookup");
  ok(IK.worldNote("marvel") === IK.worldNote("Marvel"), "worldNote: case-insensitive");
  ok(IK.worldNote("Nowhere") === "", "worldNote: unknown → empty");
  ok(IK.POWERS.length === 5, "powers: five");
  const pnames = IK.POWERS.map((p) => p.name);
  for (const p of ["Super Strength", "Super Speed", "Invulnerability", "Invisibility", "Flight"]) {
    ok(pnames.includes(p), `powers: ${p} present`);
  }
  ok(IK.POWERS.every((p) => p.note && p.note.length > 10), "powers: every power has a manifestation note");
  ok(IK.powerNote("Flight").includes("gravity"), "powerNote: lookup");
  ok(IK.powerNote("Laser Eyes") === "", "powerNote: unknown → empty");
}

// ---------------------------------------------------------------- defaults & rolls

{
  const ik = IK.defaultIsekai();
  ok(ik.enabled === true, "default: enabled");
  ok(IK.WORLDS.some((w) => w.name === ik.world), "default: world rolled from the presets");
  ok(IK.POWERS.some((p) => p.name === ik.power), "default: power rolled from the five");
  ok(ik.powerRevealed === false && ik.revealMoment === "", "default: power latent");
  ok(ik.amnesia === true, "default: amnesia on");
  ok(ik.chaosChance === 100, "default: chaos 1 in 100");
  ok(ik.identity === "" && ik.goal === "", "default: identity/goal unset until Begin");
  // Injected rng: randomInt(sides) = x % sides + 1 → x=0 picks index 0, x=3 index 3.
  const ik2 = IK.defaultIsekai(seqRng([0, 3]));
  ok(ik2.world === IK.WORLDS[0].name, "roll: world honors injected rng");
  ok(ik2.power === IK.POWERS[3].name, "roll: power honors injected rng");
  ok(IK.rollWorld(seqRng([11])) === "Random World", "roll: last world reachable");
  ok(IK.rollPower(seqRng([4])) === "Flight", "roll: last power reachable");
  ok(IK.clampChance(0) === 0, "clamp: 0 = off");
  ok(IK.clampChance(100) === 100, "clamp: default");
  ok(IK.clampChance(5000) === 1000, "clamp: upper bound");
  ok(IK.clampChance(-5) === 0, "clamp: lower bound");
  ok(IK.clampChance("abc") === 100, "clamp: garbage → default");
  ok(IK.clampChance(33.7) === 34, "clamp: rounds");
}

// ---------------------------------------------------------------- isekai RPG sheet

{
  const r = IK.defaultIsekaiRpg(uid);
  ok(r.enabled === true, "rpg sheet: enabled");
  ok(r.stats.length === 1 && r.stats[0].name === "Health", "rpg sheet: Health only");
  const hp = r.stats[0];
  ok(hp.kind === "pool" && hp.cur === 100 && hp.max === 100, "rpg sheet: Health 100/100");
  ok(hp.meaning.includes("0: downed and dying"), "rpg sheet: visceral stakes semantics");
  ok(r.quests.length === 0 && r.inventory.length === 0 && r.npcs.length === 0 && r.log.length === 0, "rpg sheet: empty lists");
}

// ---------------------------------------------------------------- opening prompt

{
  const msgs = IK.buildIsekaiOpeningMessages({
    world: "Worm", power: "Invulnerability", amnesia: true,
    personaName: "Rin", personaDesc: "red hair, green eyes",
  });
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "opening prompt: system + user");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "opening prompt: JSON only");
  ok(msgs[0].content.includes("extreme peril"), "opening prompt: extreme peril");
  ok(msgs[1].content.includes("Worm") && msgs[1].content.includes("Earth Bet"), "opening prompt: world + canon note");
  ok(msgs[1].content.includes("Rin") && msgs[1].content.includes("red hair, green eyes"), "opening prompt: persona name + description");
  ok(msgs[1].content.includes("never invent a different name"), "opening prompt: persona name is binding");
  ok(!msgs[1].content.includes("Gregory"), "opening prompt: no preset character name");
  ok(msgs[1].content.includes("Invulnerability") && msgs[1].content.includes("Do NOT reveal"), "opening prompt: power latent, not revealed in opening");
  ok(msgs[1].content.includes("remembers their name and nothing"), "opening prompt: amnesia rule");
  ok(msgs[1].content.includes("never sexual"), "opening prompt: peril non-sexual");
  ok(msgs[1].content.includes("Never write Rin's dialogue"), "opening prompt: player agency");
  ok(msgs[1].content.includes('"identity"') && msgs[1].content.includes('"goal"') && msgs[1].content.includes('"opening"'), "opening prompt: schema fields");
  const noAmnesia = IK.buildIsekaiOpeningMessages({ world: "Marvel", power: "Flight", amnesia: false, personaName: "Rin" });
  ok(!noAmnesia[1].content.includes("AMNESIA"), "opening prompt: amnesia off → no amnesia rule");
}

// ---------------------------------------------------------------- opening parse

{
  const good = JSON.stringify({ identity: "A summon dropped mid-battle", goal: "Survive the collapsing bridge", opening: "The bridge cracks. Rin runs." });
  const p = IK.parseIsekaiOpening(good);
  ok(p.identity === "A summon dropped mid-battle" && p.goal === "Survive the collapsing bridge", "opening parse: identity + goal");
  ok(p.opening === "The bridge cracks. Rin runs." && p.partial === false, "opening parse: opening, not partial");
  const fenced = IK.parseIsekaiOpening("```json\n" + good + "\n```");
  ok(fenced.opening === p.opening, "opening parse: code fences stripped");
  const prose = IK.parseIsekaiOpening("Here you go:\n" + good + "\nEnjoy!");
  ok(prose.opening === p.opening, "opening parse: surrounding prose tolerated");
  // Truncated reply: the opening string is cut mid-value (token limit).
  const truncated = '{"identity": "A summon", "goal": "Survive", "opening": "The bridge cracks. Rin runs toward the';
  const t = IK.parseIsekaiOpening(truncated);
  ok(t.partial === true, "opening parse: truncation flagged partial");
  ok(t.opening.startsWith("The bridge cracks.") && t.opening.includes("Rin runs toward the"), "opening parse: truncated opening salvaged");
  ok(t.identity === "A summon" && t.goal === "Survive", "opening parse: complete fields salvaged");
  // Escapes survive the salvage.
  const esc = IK.parseIsekaiOpening('{"identity":"i","goal":"g","opening":"Line one.\\nHe said \\"run\\"."}');
  ok(esc.opening === 'Line one.\nHe said "run".', "opening parse: escapes decoded");
  let threw = false;
  try { IK.parseIsekaiOpening('{"identity":"i","goal":"g"}'); } catch { threw = true; }
  ok(threw, "opening parse: no opening → throws");
  threw = false;
  try { IK.parseIsekaiOpening("no json here"); } catch { threw = true; }
  ok(threw, "opening parse: no object → throws");
  const long = IK.parseIsekaiOpening(JSON.stringify({ identity: "x".repeat(500), goal: "g", opening: "o" }));
  ok(long.identity.length === 300, "opening parse: identity capped");
}

// ---------------------------------------------------------------- reveal check

{
  const msgs = IK.buildIsekaiRevealMessages({ power: "Super Strength", personaName: "Rin", transcript: "Rin lifts the slab." });
  ok(msgs.length === 2 && msgs[0].role === "system", "reveal prompt: system + user");
  ok(msgs[0].content.includes("ONLY whether that power has just awakened"), "reveal prompt: single decision");
  ok(msgs[1].content.includes("Super Strength") && msgs[1].content.includes("shattering force"), "reveal prompt: power + note");
  ok(msgs[1].content.includes("dire need") && msgs[1].content.includes("do NOT count"), "reveal prompt: strict awakening criteria");
  ok(msgs[1].content.includes("Rin lifts the slab."), "reveal prompt: transcript is the evidence");
  ok(msgs[1].content.includes('"revealed"') && msgs[1].content.includes('"moment"'), "reveal prompt: schema");
  const yes = IK.parseIsekaiReveal('{"revealed": true, "moment": "The slab shattered off her shoulders"}');
  ok(yes.revealed === true && yes.moment.includes("slab"), "reveal parse: true + moment");
  const no = IK.parseIsekaiReveal('{"revealed": false, "moment": ""}');
  ok(no.revealed === false && no.moment === "", "reveal parse: false");
  ok(IK.parseIsekaiReveal("```json\n{\"revealed\":true,\"moment\":\"m\"}\n```").revealed === true, "reveal parse: fenced");
  ok(IK.parseIsekaiReveal('garbage "revealed": true "moment": "x" tail').revealed === true, "reveal parse: regex salvage");
  ok(IK.parseIsekaiReveal("").revealed === false, "reveal parse: empty → not revealed");
  ok(IK.parseIsekaiReveal("total garbage").revealed === false, "reveal parse: garbage → not revealed (never throws)");
  ok(IK.parseIsekaiReveal('{"revealed": "yes"}').revealed === false, "reveal parse: strict boolean");
}

// ---------------------------------------------------------------- chaos event

{
  const m = IK.chaosMessage(100, 1, "Rin kicks the door open");
  ok(m.role === "user" && m.kind === "dice", "chaos: dice-kind history event (existing filters apply)");
  ok(m.roll.outcome === "chaos" && m.roll.die === 100 && m.roll.total === 1, "chaos: roll metadata");
  ok(m.content.includes("1d100 = 1") && m.content.includes("CHAOS STRIKES"), "chaos: fate line");
  ok(m.content.includes("Rin kicks the door open"), "chaos: attempt quoted");
  ok(m.content.includes("binding fate") && m.content.includes("do not overturn"), "chaos: binding directive");
  ok(m.content.includes("never sexual"), "chaos: non-sexual");
  ok(m.content.includes("keep the story moving"), "chaos: story keeps moving");
  ok(m.content.includes("Never mention dice"), "chaos: no meta-commentary");
  const long = IK.chaosMessage(100, 1, "x".repeat(900));
  ok(long.content.split("\n")[1].length < 560, "chaos: attempt capped");
  const solo = IK.chaosMessage(20, 1, "");
  ok(!solo.content.includes("The user attempted"), "chaos: empty attempt → no attempt line");
}

// ---------------------------------------------------------------- system block (stable)

{
  const persona = { name: "Rin", description: "red hair, green eyes" };
  const ik = { ...IK.defaultIsekai(seqRng([0, 0])), world: "Bleach", power: "Flight", identity: "A ryoka dropped into Seireitei", goal: "Escape the 11th Division" };
  const chat = { isekai: ik, settings: {}, messages: [], activated: [] };
  const block = IK.isekaiSystemBlock(chat, persona);
  ok(block.includes("Rin") && !block.includes("Gregory"), "block: persona name, no preset character");
  ok(block.includes("Bleach") && block.includes("Soul Society"), "block: world + canon note");
  ok(block.includes("Flight") && block.includes("skybound"), "block: power + manifestation note");
  ok(block.includes("does not know it") && block.includes("dire need"), "block: latent-power rule");
  ok(block.includes("remembers their name and nothing"), "block: amnesia rule");
  ok(block.includes("A ryoka dropped into Seireitei") && block.includes("Escape the 11th Division"), "block: identity + goal");
  ok(block.includes("Never speak, act or decide for Rin"), "block: player agency");
  ok(block.includes("maimed or killed") && block.includes("never sexual"), "block: real stakes, non-sexual");
  ok(block.includes("prolonged fights") && block.includes("puzzles") && block.includes("without advancing the story"), "block: game rules");
  // CACHE CONTRACT: the reveal state must NOT change the stable block.
  const revealedBlock = IK.isekaiSystemBlock({ isekai: { ...ik, powerRevealed: true, revealMoment: "saved from the fall" } }, persona);
  ok(revealedBlock === block, "block: reveal state never changes the stable prefix");
  ok(!block.includes("REVEALED") && !block.includes("saved from the fall"), "block: no reveal state leaks in");
  ok(IK.isekaiSystemBlock({ isekai: { ...ik, enabled: false } }, persona) === "", "block: disabled → empty");
  ok(IK.isekaiSystemBlock({}, persona) === "", "block: no isekai → empty");
  const noPers = IK.isekaiSystemBlock(chat, null);
  ok(noPers.includes("the player"), "block: no persona → generic fallback");
  const noAmnesia = IK.isekaiSystemBlock({ isekai: { ...ik, amnesia: false } }, persona);
  ok(!noAmnesia.includes("Amnesia"), "block: amnesia off → no amnesia rule");
  // Macro expansion hook applies to identity/goal.
  const mac = IK.isekaiSystemBlock({ isekai: { ...ik, identity: "{{user}} the ryoka" } }, persona, (t) => t.replace("{{user}}", "Rin"));
  ok(mac.includes("Rin the ryoka"), "block: macros expanded via hook");
}

// ---------------------------------------------------------------- state note (ephemeral)

{
  const ik = { ...IK.defaultIsekai(seqRng([0, 0])), world: "Bleach", power: "Flight", identity: "A ryoka", goal: "Escape" };
  const chat = { isekai: ik };
  const note = IK.isekaiStateNote(chat);
  ok(note.startsWith("[Isekai state"), "note: marker");
  ok(note.includes("world: Bleach") && note.includes("identity: A ryoka") && note.includes("goal: Escape"), "note: world/identity/goal");
  ok(note.includes("power LATENT") && note.includes("never name or hint it"), "note: latent power rule");
  ok(note.includes("amnesia: they remember only their name"), "note: amnesia");
  const revealed = IK.isekaiStateNote({ isekai: { ...ik, powerRevealed: true, revealMoment: "the fall that wasn't" } });
  ok(revealed.includes("power REVEALED") && revealed.includes("Flight") && revealed.includes("the fall that wasn't"), "note: revealed power + moment");
  ok(revealed.includes("restriction is lifted"), "note: reveal lifts the latent rule");
  ok(!revealed.includes("never name or hint it"), "note: no latent rule once revealed");
  ok(IK.isekaiStateNote({ isekai: { ...ik, enabled: false } }) === "", "note: disabled → empty");
  ok(IK.isekaiStateNote({}) === "", "note: no isekai → empty");
  ok(P.isekaiNote(chat) === note, "note: re-exported through prompt.js");
}

// ---------------------------------------------------------------- buildSystem integration

{
  const persona = { name: "Rin", description: "red hair" };
  const ik = { ...IK.defaultIsekai(seqRng([0, 0])), world: "Star Wars", power: "Super Speed", identity: "A force-sensitive castaway", goal: "Reach the spaceport" };
  const chat = { isekai: ik, universe: "", settings: { emotions: false }, messages: [], activated: [], emotions: {} };
  const sys = P.buildSystem(chat, [], persona, []);
  ok(sys.includes("## Isekai mode (text adventure)"), "buildSystem: isekai block present");
  ok(sys.includes("Star Wars") && sys.includes("Super Speed"), "buildSystem: world + power");
  ok(sys.includes("The user plays Rin"), "buildSystem: persona block intact");
  // Cache contract: reveal flips the note ONLY — the system prefix is byte-stable.
  const sysRevealed = P.buildSystem({ ...chat, isekai: { ...ik, powerRevealed: true, revealMoment: "outran the blaster bolt" } }, [], persona, []);
  ok(sysRevealed === sys, "buildSystem: byte-stable across the power reveal");
  ok(!sys.includes("Isekai state") && !sys.includes("power LATENT"), "buildSystem: ephemeral note never in the prefix");
  const off = P.buildSystem({ ...chat, isekai: { ...ik, enabled: false } }, [], persona, []);
  ok(!off.includes("Isekai mode"), "buildSystem: disabled → no block");
}

// ---------------------------------------------------------------- record plumbing

{
  const ik = IK.defaultIsekai(seqRng([2, 1]));
  const rec = store.newChatRecord("ns", { title: "Isekai run", isekai: ik, rpg: IK.defaultIsekaiRpg(uid) });
  ok(rec.isekai && rec.isekai.world === ik.world, "newChatRecord: isekai carried");
  ok(rec.rpg && rec.rpg.stats[0].name === "Health", "newChatRecord: isekai RPG sheet carried");
  ok(store.newChatRecord("ns", {}).isekai === null, "newChatRecord: default null");
  // Fork deep-clones the whole record — isekai survives with its state.
  const chat = { ...rec, messages: [{ id: "m1", role: "assistant", content: "The drop." }] };
  const fork = forkChatRecord(chat, "m1", uid, 123);
  ok(fork.isekai && fork.isekai.world === ik.world && fork.isekai.power === ik.power, "fork: isekai carried");
  ok(fork.isekai !== chat.isekai, "fork: deep-cloned (source untouched)");
  fork.isekai.powerRevealed = true;
  ok(chat.isekai.powerRevealed === false, "fork: mutating the fork leaves the source intact");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
