// Higher-power patron (ROB) guards (Roleplay Chat /chat) — pure Node, no browser.
// Patron prompt/parse/apply, quest storage (RPG sheet vs patron.quests), the
// stable config block vs the ephemeral depth-0 demand note (cache contract).
// Run: node tests/test_patron.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as P from "../endpoints/web/static/chat/prompt.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
let n = 0;
const uid = () => "id" + (++n);

// ---------------------------------------------------------------- default + prompt

{
  const p = CG.defaultPatron();
  ok(p.enabled === true && p.name === "The ROB" && p.nature === "capricious" && p.every === 3, "default: patron config");
  ok(Array.isArray(p.quests) && p.quests.length === 0, "default: empty quest list");
  ok(CG.PATRON_NATURES.includes("trickster") && CG.PATRON_NATURES.length === 5, "default: five natures");
  const msgs = CG.buildPatronMessages({
    name: "The Weaver", nature: "cryptic", universe: "A floating casino.",
    personaName: "Rin", transcript: "Rin bets a chip. Vessa deals.",
    quests: [{ title: "Burn the ledger", status: "active", notes: ["The House must not keep it."], reward: "A free memory", penalty: "A debt of years" }],
  });
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "prompt: system + user");
  ok(msgs[0].content.includes("You are The Weaver"), "prompt: patron name in system");
  ok(msgs[0].content.includes("riddling and indirect"), "prompt: nature voice");
  ok(msgs[0].content.includes("never write the player's dialogue"), "prompt: player agency protected");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "prompt: JSON only");
  ok(msgs[1].content.includes("A floating casino."), "prompt: universe injected");
  ok(msgs[1].content.includes("The player is Rin"), "prompt: persona injected");
  ok(msgs[1].content.includes("[active] Burn the ledger"), "prompt: active demands injected");
  ok(msgs[1].content.includes("Reward: A free memory") && msgs[1].content.includes("Penalty: A debt of years"), "prompt: stakes injected");
  ok(msgs[1].content.includes("Rin bets a chip"), "prompt: transcript injected");
  ok(msgs[1].content.includes("At most ONE new quest"), "prompt: one-quest cap");
  ok(msgs[1].content.includes("hook into what is actually happening"), "prompt: story-grounded quests");
  const quiet = CG.buildPatronMessages({ name: "", nature: "bogus", transcript: "x", quests: [] });
  ok(quiet[0].content.includes("The ROB") && quiet[0].content.includes("playful and unpredictable"), "prompt: defaults for empty name/bogus nature");
  ok(quiet[1].content.includes("(none — you have not demanded anything yet)"), "prompt: no-demands placeholder");
}

// ---------------------------------------------------------------- parse

const UPD = {
  speak: "Mortal. The ledger you seek burns at midnight — bring me its ashes.",
  quest: { title: "Ashes of the Ledger", description: "Steal the ledger before the audit and burn it.", reward: "The House forgets your debt.", penalty: "The House owns your name.", deadline: "Before the audit closes" },
  updates: [{ title: "Burn the ledger", status: "done", note: "Ashes delivered" }],
};

{
  const u = CG.parsePatronUpdate(JSON.stringify(UPD));
  ok(u.speak.includes("Mortal"), "parse: speak");
  ok(u.quest.title === "Ashes of the Ledger" && u.quest.reward.includes("forgets"), "parse: quest fields");
  ok(u.updates.length === 1 && u.updates[0].status === "done", "parse: updates");
  ok(!u.partial, "parse: complete not partial");
  const quiet = CG.parsePatronUpdate('{"speak":"","quest":null,"updates":[]}');
  ok(quiet.speak === "" && quiet.quest === null && quiet.updates.length === 0, "parse: quiet patron valid");
  const noQuest = CG.parsePatronUpdate('{"speak":"hm","quest":{"title":"","description":"d"},"updates":[]}');
  ok(noQuest.quest === null, "parse: quest without title dropped");
  const badStatus = CG.parsePatronUpdate('{"updates":[{"title":"X","status":"exploded","note":"n"}]}');
  ok(badStatus.updates[0].status === "", "parse: invalid status emptied");
  const fenced = "```json\n" + JSON.stringify(UPD) + "\n```";
  ok(CG.parsePatronUpdate(fenced).quest.title === "Ashes of the Ledger", "parse: fences tolerated");
  let threw = false;
  try { CG.parsePatronUpdate("no json"); } catch { threw = true; }
  ok(threw, "parse: no JSON throws");
  const two = { speak: "x", quest: null, updates: [{ title: "First", status: "done", note: "n" }, { title: "Second", status: "active", note: "m" }] };
  const full = JSON.stringify(two);
  const cut = full.slice(0, full.indexOf('"Second"') + 3);
  const sal = CG.parsePatronUpdate(cut);
  ok(sal.partial === true, "parse: truncation flagged partial");
  ok(sal.updates.length === 1 && sal.updates[0].title === "First", "parse: salvage keeps complete updates only");
}

// ---------------------------------------------------------------- apply + storage

{
  // No RPG: quests live on patron.quests.
  const chat = { patron: CG.defaultPatron() };
  const res = CG.applyPatronUpdate(chat, CG.parsePatronUpdate(JSON.stringify(UPD)), uid);
  ok(res.questAdded === "Ashes of the Ledger", "apply: quest added");
  ok(chat.patron.quests.length === 1 && chat.patron.quests[0].source === "patron", "apply: patron store tagged");
  ok(chat.patron.quests[0].reward.includes("forgets") && chat.patron.quests[0].penalty.includes("owns"), "apply: stakes stored");
  // Duplicate title does not double-add.
  CG.applyPatronUpdate(chat, CG.parsePatronUpdate(JSON.stringify(UPD)), uid);
  ok(chat.patron.quests.length === 1, "apply: duplicate quest ignored");
  // Updates hit only patron quests.
  const r2 = CG.applyPatronUpdate(chat, { quest: null, updates: [{ title: "ashes of the ledger", status: "done", note: "burned" }] }, uid);
  ok(r2.updated === 1 && chat.patron.quests[0].status === "done", "apply: case-insensitive update");
  const r3 = CG.applyPatronUpdate(chat, { quest: null, updates: [{ title: "Not a patron quest", status: "done", note: "" }] }, uid);
  ok(r3.updated === 0, "apply: unknown quest ignored");
}

{
  // RPG on: quests land on the RPG sheet, tagged; plain RPG quests untouched.
  const chat = { patron: CG.defaultPatron(), rpg: CG.defaultRpg(uid) };
  chat.rpg.quests.push({ id: uid(), title: "Find the ledger", status: "active", notes: [], createdAt: 0 });
  CG.applyPatronUpdate(chat, CG.parsePatronUpdate(JSON.stringify(UPD)), uid);
  ok(chat.rpg.quests.length === 2, "apply: RPG sheet receives patron quest");
  ok(chat.rpg.quests[1].source === "patron" && chat.patron.quests.length === 0, "apply: tagged, patron list unused");
  ok(!chat.rpg.quests[0].source, "apply: plain RPG quest untagged");
}

// ---------------------------------------------------------------- prompt injection + cache contract

{
  const chat = {
    universe: "A floating casino.",
    patron: { ...CG.defaultPatron(), name: "The Weaver", nature: "cryptic" },
    narrationMode: false, settings: { emotions: false }, messages: [], activated: [], emotions: {},
  };
  CG.applyPatronUpdate(chat, CG.parsePatronUpdate(JSON.stringify(UPD)), uid);
  const sys = P.buildSystem(chat, [], null, []);
  ok(sys.includes("## Higher power (patron)"), "system: patron config block");
  ok(sys.includes("The Weaver (cryptic)"), "system: name + nature");
  ok(sys.includes("Enforce quest rewards on completion"), "system: stakes enforcement");
  ok(!sys.includes("Ashes of the Ledger"), "system: mutable demands NOT in stable prefix");
  const note = P.patronNote(chat);
  ok(note.includes("Ashes of the Ledger"), "note: active demand listed");
  ok(note.includes("Reward: The House forgets your debt"), "note: reward rides");
  ok(note.includes("Penalty: The House owns your name"), "note: penalty rides");
  ok(note.includes("Deadline: Before the audit closes"), "note: deadline rides");
  // Completed demands drop out of the note.
  CG.applyPatronUpdate(chat, { quest: null, updates: [{ title: "Ashes of the Ledger", status: "done", note: "" }] }, uid);
  ok(!P.patronNote(chat).includes("Ashes of the Ledger:"), "note: done demand excluded");
  ok(P.patronNote(chat).includes("no active demands"), "note: empty-state line");
  ok(P.patronNote({ universe: "U." }) === "", "note: no patron → empty");
  ok(P.patronNote({ patron: { ...chat.patron, enabled: false } }) === "", "note: disabled → empty");
  ok(!P.buildSystem({ ...chat, patron: null }, [], null, []).includes("Higher power"), "system: no patron → no block");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);