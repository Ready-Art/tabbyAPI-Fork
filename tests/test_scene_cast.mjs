// Scene Cast engine guards (Roleplay Chat /chat) — pure Node, no browser.
// Mirrors the Synthetic Dataset Generator's test_scene_cast.py invariant
// list: schedule invariants, forced beats (exits stick), note cache
// stability, transition evidence (v14.1), slot overrides, the continuity
// detector incl. the v14.3 arrival-slot and preposition-object regressions.
//
// Run: node tests/test_scene_cast.mjs

import * as C from "../endpoints/web/static/chat/cast.js";

let pass = 0, fail = 0;
function ok(cond, label) {
  if (cond) { pass++; }
  else { fail++; console.error("FAIL:", label); }
}
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

const NAMES = ["Melody", "Cole", "Ines"];
function mkChat(over = {}, id = "chat-a") {
  return {
    id,
    messages: [],
    settings: { sceneCast: { ...C.defaultSceneCast(), enabled: true, ...over } },
    cast: null,
  };
}
function addReply(chat, content) {
  chat.messages.push({ role: "assistant", kind: "normal", content });
}
// One full reply cycle: issue directives, then advance on the reply text.
function reply(chat, names, text) {
  const slot = C.assistantReplyCount(chat) + 1;
  C.transitionsForSlot(chat, slot);
  addReply(chat, text);
  return C.advanceCast(chat, slot, text, names);
}

// ---------------------------------------------------------------- schedule

{
  const chat = mkChat();
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  const p = chat.cast.plan;
  eq(p.Melody, { enter: 0, exit: null }, "minimal: anchor stays");
  eq(p.Cole, { enter: 0, exit: 4 }, "minimal: exit at halfway+1 of 6 (slot 4)");
  eq(p.Ines, { enter: 5, exit: null }, "minimal: replacement join follows exit");
  ok(chat.cast.feasible, "3 chars minPresent 2 feasible");
}
{
  const chat = mkChat({ minPresent: 2 });
  C.initCast(chat, ["A", "B"], chat.settings.sceneCast);
  ok(!chat.cast.feasible, "2 chars minPresent 2 infeasible");
  ok(/no join or leave/.test(chat.cast.reason), "infeasible reason logged");
  eq(chat.cast.plan.A, { enter: 0, exit: null }, "infeasible → static cast");
}
{
  const chat = mkChat({ minPresent: 1 });
  C.initCast(chat, ["A", "B"], chat.settings.sceneCast);
  ok(chat.cast.feasible, "2 chars minPresent 1 feasible");
}
{
  const chat = mkChat({ minPresent: 3 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  ok(!chat.cast.feasible, "3 chars minPresent 3 infeasible");
}
{
  const chat = mkChat({ shape: "none" });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  ok(!chat.cast.feasible, "shape none never schedules");
  ok(Object.values(chat.cast.plan).every((p) => p.enter === 0 && p.exit === null), "shape none static");
}
{
  // min_present invariant across the whole horizon (churn included)
  for (const shape of ["minimal", "churn"]) {
    const chat = mkChat({ shape, maxChurn: 4, horizon: 12, minPresent: 2 });
    C.initCast(chat, ["A", "B", "C", "D"], chat.settings.sceneCast);
    const states = {};
    for (const n of ["A", "B", "C", "D"]) states[n] = chat.cast.plan[n].enter > 0 ? "out" : "in";
    let minSeen = 99;
    for (let slot = 1; slot <= 14; slot++) {
      for (const [n, p] of Object.entries(chat.cast.plan)) {
        if (p.enter === slot) states[n] = "in";
        if (p.exit === slot) states[n] = "out";
      }
      minSeen = Math.min(minSeen, Object.values(states).filter((s) => s === "in").length);
    }
    ok(minSeen >= 2, `${shape}: present count never below min_present (saw ${minSeen})`);
  }
}
{
  // slot overrides, clamped
  const chat = mkChat({ joinSlot: 2, exitSlot: 3, horizon: 5 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  eq(chat.cast.plan.Cole.exit, 3, "exit_slot override honored");
  eq(chat.cast.plan.Ines.enter, 4, "join clamped after exit (spare 1)");
  const chatTight = mkChat({ exitSlot: 3, horizon: 4 });
  C.initCast(chatTight, NAMES, chatTight.settings.sceneCast);
  eq(chatTight.cast.plan.Cole.exit, 2, "tight horizon: exit pulled back so the join fits");
  eq(chatTight.cast.plan.Ines.enter, 3, "tight horizon: join keeps a reply to be present in");
  const chat2 = mkChat({ exitSlot: 99, horizon: 6 });
  C.initCast(chat2, NAMES, chat2.settings.sceneCast);
  ok(chat2.cast.plan.Cole.exit <= 5, "exit on last reply pulled back for aftermath");
  const chat3 = mkChat({ joinSlot: 1, horizon: 8, minPresent: 1 });
  C.initCast(chat3, NAMES, chat3.settings.sceneCast);
  ok(chat3.cast.plan.Ines.enter >= 2, "arrival never on the opening reply");
}
{
  // mid-chat enable: slots start at the next reply
  const chat = mkChat();
  addReply(chat, "one"); addReply(chat, "two");
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  ok(chat.cast.plan.Cole.exit >= 3, "mid-chat enable schedules in the future");
  ok(chat.cast.states.Ines === "absent", "joiner starts absent");
}

// ---------------------------------------------------------------- asymmetry

{
  const chat = mkChat();
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "The scene continues."); // r1
  reply(chat, NAMES, "Nothing happens."); // r2
  reply(chat, NAMES, "Still nothing."); // r3
  const r4 = reply(chat, NAMES, "Cole is still here, arguing."); // exit slot, no evidence
  eq(r4.events.map((e) => e.event), ["exit_deferred"], "forgotten exit defers");
  eq(chat.cast.states.Cole, "exiting", "deferred exit stays exiting");
  const r5 = reply(chat, NAMES, "Cole keeps talking."); // maxDeferrals 1 exceeded
  eq(r5.events.filter((e) => e.name === "Cole").map((e) => e.event), ["exit_forced"], "forgotten exit FORCED (exits stick)");
  eq(chat.cast.states.Cole, "exited", "forced exit → exited");
  const r6 = reply(chat, NAMES, "Cole speaks freely.");
  ok(r6.violations.some((v) => v.name === "Cole"), "exited character blocked after forced exit");
}
{
  const chat = mkChat({ exitSlot: 2, joinSlot: 3, minPresent: 1 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "Opening."); // r1
  const r2 = reply(chat, NAMES, "Cole said goodbye and left."); // exit lands
  eq(r2.events.map((e) => e.event), ["exited"], "narrated exit lands");
  eq(chat.cast.states.Cole, "exited", "exit → exited");
  const r3 = reply(chat, NAMES, "The door opens."); // arrival slot, no evidence
  eq(r3.events.map((e) => e.event), ["arrival_deferred"], "forgotten arrival defers");
  const r4 = reply(chat, NAMES, "Someone is mentioned in passing.");
  eq(r4.events.map((e) => e.event), ["arrival_forced"], "forgotten arrival FORCED");
  eq(chat.cast.states.Ines, "present", "forced arrival → present");
}
{
  const chat = mkChat({ exitSlot: 2, joinSlot: 3, minPresent: 1 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "Opening.");
  reply(chat, NAMES, "Cole nodded at the door and walked out.");
  const r3 = reply(chat, NAMES, "Ines came in from the street and joined them.");
  eq(r3.events.map((e) => e.event), ["arrived"], "narrated arrival lands");
  eq(chat.cast.states.Ines, "present", "arrival → present");
}
{
  // always mode lands un-narrated beats
  const chat = mkChat({ exitDetection: "always", exitSlot: 2 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "Opening.");
  const r2 = reply(chat, NAMES, "Nothing about anyone.");
  eq(r2.events.map((e) => e.event), ["exited"], "always mode lands on slot");
}
{
  // name mode: bare mention lands (the old v12.0 behavior, kept for A/B)
  const chat = mkChat({ exitDetection: "name", exitSlot: 2 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "Opening.");
  const r2 = reply(chat, NAMES, "Cole is still here, arguing.");
  eq(r2.events.map((e) => e.event), ["exited"], "name mode lands on mention");
}

// ---------------------------------------------------------------- evidence (v14.1)

{
  const ev = (text, name, sole = false) => C.findTransitionEvidence(text, name, "exit", sole, ["Cole", "Ines"]);
  ok(ev("Cole said goodbye and left.", "Cole"), "name + departure verb");
  ok(ev("She grabbed her coat and headed for the door.", "Cole", true), "sole-candidate pronoun");
  ok(!ev("She grabbed her coat and headed for the door.", "Cole", false), "two candidates → pronoun ignored");
  ok(ev('"I have to go," Cole said.', "Cole"), "attributed dialogue departure phrase");
  ok(!ev("Cole is still here, arguing.", "Cole"), "no departure verb");
  ok(!ev("Cole did not leave.", "Cole"), "negated");
  ok(!ev("Cole didn't leave.", "Cole"), "negated contraction");
  ok(!ev("Cole nodded slowly.", "Cole"), "nodded is not a departure");
  ok(!ev("Cole watched Ines leave.", "Cole"), "verb belongs to the object, not Cole");
  ok(ev("Cole watched Ines leave.", "Ines"), "object gets the evidence");
  ok(!ev("Cole almost left.", "Cole"), "non-actualized");
  ok(!ev("Cole talked about leaving.", "Cole"), "thought about / discussed");
  ok(ev("Cole storms out without a word.", "Cole"), "present-tense departure");
  const av = (text, name, sole = false) => C.findTransitionEvidence(text, name, "join", sole, ["Cole", "Ines"]);
  ok(av("Ines arrived late and apologised.", "Ines"), "arrival verb");
  ok(av("She let herself in and waited to be noticed.", "Ines", true), "sole-candidate arrival pronoun");
  ok(!av("Ines did not arrive.", "Ines"), "negated arrival");
}

// ---------------------------------------------------------------- notes

{
  const chat = mkChat();
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  const n1 = C.castNote(chat, NAMES, 1);
  const n2 = C.castNote(chat, NAMES, 2);
  eq(n1, n2, "non-transition notes byte-identical (no slot counter)");
  ok(n1.includes("PRESENT: Melody, Cole."), "present list");
  ok(n1.includes("NOT IN THE SCENE: Ines."), "absent list");
  ok(!/reply \d|slot \d|\d of \d/i.test(n1), "no slot counters in note");
  const n4 = C.castNote(chat, NAMES, 4);
  ok(n4.includes("Cole LEAVES the scene in this reply"), "exit directive on slot");
  ok(n4.includes("do not write Cole again"), "exit directive finality");
  const n5 = C.castNote(chat, NAMES, 5);
  ok(n5.includes("ARRIVING IN THIS REPLY: Ines"), "arriving line");
  ok(!n5.includes("NOT IN THE SCENE: Ines"), "arriving never also NOT IN THE SCENE (v14.2)");
  ok(n5.includes("Ines ARRIVES in this reply"), "arrival directive");
  // exiting character stays PRESENT for the reader
  ok(n4.includes("PRESENT: Melody, Cole."), "exiting still PRESENT");
  // note is pure: peeking does not mutate states
  eq(chat.cast.states.Cole, "present", "castNote does not issue directives");
  eq(chat.cast.states.Ines, "absent", "castNote does not flip arrival state");
}
{
  // guidance: per-chat offset, verbatim, kind variety
  const sc = { exitGuidance: ["beat one", "beat two", "beat three"] };
  const chatA = mkChat(sc, "chat-a");
  const chatB = mkChat(sc, "chat-b");
  C.initCast(chatA, NAMES, chatA.settings.sceneCast);
  C.initCast(chatB, NAMES, chatB.settings.sceneCast);
  const slot = chatA.cast.plan.Cole.exit;
  const na = C.castNote(chatA, NAMES, slot);
  const nb = C.castNote(chatB, NAMES, slot);
  ok(na.includes("This exit: beat"), "guidance woven into directive");
  ok(na !== nb, "different chats pick different beats (per-task offset)");
  const quoted = mkChat({ exitGuidance: ['says "I\'m out" -- verbatim \\ kept'] }, "chat-q");
  C.initCast(quoted, NAMES, quoted.settings.sceneCast);
  const nq = C.castNote(quoted, NAMES, quoted.cast.plan.Cole.exit);
  ok(nq.includes('says "I\'m out" -- verbatim \\ kept'), "guidance saved verbatim");
}

// ---------------------------------------------------------------- continuity detector

{
  const blocked = [{ name: "Melody", state: "exited" }];
  const all = ["Melody", "Cole"];
  const hit = (text) => C.checkContinuity(text, blocked, all);
  ok(hit('Melody said, "I am still here."').length === 1, "attributed speech (verb before quote)");
  ok(hit('"I am still here," Melody said.').length === 1, "attributed speech (verb after quote)");
  ok(hit('Melody: "Still here."').length === 1, "script-style prefix");
  ok(hit('**Melody** [sad]: "Still here."').length === 1, "chat emotion speaker tag");
  ok(hit("**Melody**: \"Still here.\"").length === 1, "chat speaker tag without emotion");
  ok(hit("Melody nodded slowly.").length === 1, "narration action");
  ok(hit("Melody walked away.").length === 1, "walked away action");
  ok(hit("Cole asked, \"Where is Melody?\"").length === 0, "mention inside dialogue ignored");
  ok(hit("Cole nodded at Melody.").length === 0, "preposition object ignored");
  ok(hit("She looks at Melody and smiles.").length === 0, "object of 'at' not the actor (v14.3)");
  ok(hit("Melody's hands trembled.").length === 0, "possessive ignored");
  ok(hit("Melody. Cole nodded.").length === 0, "action in another sentence ignored");
  ok(hit("Cole watched Melody leave.").length === 1, "perception-object IS acting");
  ok(hit("They talked about Melody all night.").length === 0, "discussion ignored");
  ok(hit("Melody was gone; the room felt emptier.").length === 0, "described-as-gone ignored");
  const absent = [{ name: "Ines", state: "absent" }];
  ok(C.checkContinuity('**Ines** [happy]: "Hi!"', absent, all)[0].kind === "absent_speaks", "absent_speaks kind");
  ok(hit("Melody nodded.")[0].kind === "exited_acts", "exited_acts kind");
}
{
  // v14.3 invariant: a character mid-transition is never blocked on the
  // reply that narrates its beat (no name both blocked and expected).
  const chat = mkChat({ exitSlot: 2, joinSlot: 3, minPresent: 1 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "Opening scene.");
  const r2 = reply(chat, NAMES, 'Cole said goodbye and left. "Take care," he added.');
  eq(r2.violations, [], "exiting character not blocked on its exit reply");
  const r3 = reply(chat, NAMES, 'Ines came in. **Ines** [happy]: "Hello everyone!"');
  eq(r3.violations, [], "arriving character not blocked on its arrival reply (v14.3)");
  eq(chat.cast.states.Ines, "present", "arrival landed");
  const r4 = reply(chat, NAMES, 'Cole leaned in the doorway. "Still here, then."');
  ok(r4.violations.some((v) => v.name === "Cole" && v.kind === "exited_speaks"), "exited character speaking caught next reply");
}
{
  // absent character acting before arrival
  const chat = mkChat();
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  const r1 = reply(chat, NAMES, "Ines waved from the doorway.");
  ok(r1.violations.some((v) => v.name === "Ines" && v.kind === "absent_acts"), "absent character acting caught");
}

// ---------------------------------------------------------------- integration: worked example 1

{
  const chat = mkChat();
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  const script = [
    "The three of them talk, but Ines is not here.", // r1 (Ines absent, not mentioned as present)
    "A quiet moment in the room.", // r2
    "More conversation.", // r3
    "Cole checked his phone, stood up and said goodbye. He had a shift starting. Cole walked out.", // r4 exit
    "Ines pushed the door open and came in. **Ines** [amused]: \"Did I miss anything?\"", // r5 arrival
    "Melody and Ines keep talking late into the night.", // r6
  ];
  const allEvents = [];
  for (const text of script) {
    const { events, violations } = reply(chat, NAMES, text);
    allEvents.push(...events.map((e) => e.event));
    eq(violations, [], `no violations on: ${text.slice(0, 40)}`);
  }
  eq(allEvents, ["exited", "arrived"], "worked example: exit then arrival land");
  eq(chat.cast.states, { Melody: "present", Cole: "exited", Ines: "present" }, "final states");
  eq(C.scheduleText(chat), "Melody:enter 0 exit -; Cole:enter 0 exit 4; Ines:enter 5 exit -", "schedule metadata format");
  ok(C.eventsText(chat).includes("Cole exited") && C.eventsText(chat).includes("Ines arrived"), "events metadata format");
}

// ---------------------------------------------------------------- membership sync

{
  const chat = mkChat();
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  reply(chat, NAMES, "Opening.");
  C.syncCast(chat, [...NAMES, "Dani"], chat.settings.sceneCast);
  eq(chat.cast.states.Dani, "present", "added character enters present, no beat");
  eq(chat.cast.plan.Dani, { enter: 0, exit: null }, "added character plan static");
  C.syncCast(chat, ["Melody", "Dani"], chat.settings.sceneCast);
  ok(!("Cole" in chat.cast.states) && !("Ines" in chat.cast.states), "removed characters dropped");
  ok(chat.cast.pending.every((p) => p.name !== "Cole"), "pending cleaned on remove");
}

// ---------------------------------------------------------------- fix note

{
  const note = C.continuityFixNote([{ name: "Cole", kind: "exited_speaks" }, { name: "Cole", kind: "exited_acts" }]);
  ok(note.includes("Cole") && note.indexOf("Cole") === note.lastIndexOf("Cole"), "fix note dedupes names");
  ok(note.includes("cannot speak, act"), "fix note directive");
}

// ---------------------------------------------------------------- pronoun subject resolution
// Regression: a narrated exit/arrival using a pronoun in a name-less sentence
// must land even when SEVERAL beats are pending (soleCandidate false). Before
// the fix the pronoun fallback was gated on soleCandidate, so "Cole stood. He
// walked out." failed to land with two exits pending -> deferred -> cancelled
// (character stuck exiting, then flipped back to present).
{
  const ev = (text, name, sole) => C.findTransitionEvidence(text, name, "exit", sole, NAMES);
  ok(ev("Cole stood. He walked out into the night.", "Cole", false), "multi: cross-sentence pronoun subject lands");
  ok(ev("Ines grabbed her coat. She headed for the door.", "Ines", false), "multi: prior-sentence subject resolves pronoun");
  ok(ev("Ines finished her drink. 'I should go,' she said.", "Ines", false), "multi: dialogue pronoun attributed to prior subject");
  ok(ev("Cole and Ines stood. They walked out.", "Cole", false), "multi: plural they credits a named subject");
  ok(ev("Cole and Ines stood. They walked out.", "Ines", false), "multi: plural they credits both named subjects");
  ok(!ev("Melody and Cole stood. They walked out.", "Ines", false), "multi: they does not credit an unnamed character");
  ok(!ev("Melody stood. She walked out.", "Cole", false), "multi: singular pronoun does not credit a different subject");
  ok(!ev("Ines waited by the door. She did not leave.", "Ines", false), "multi: negated pronoun exit still blocked");
  ok(ev("Cole stood. He walked out.", "Cole", true), "sole: cross-sentence pronoun still lands");
}
{
  // Multi-turn: two contextual exits pending, pronoun narration -> both exit
  // cleanly (no stuck-exiting / forced-exit flip back to present).
  const chat = mkChat({ maxDeferrals: 1 });
  C.initCast(chat, NAMES, chat.settings.sceneCast);
  chat.cast.states = { Melody: "present", Cole: "present", Ines: "present" };
  C.scheduleBeat(chat, "Cole", "exit", 1, "his shift ends");
  C.scheduleBeat(chat, "Ines", "exit", 1, "she has somewhere to be");
  const r1 = reply(chat, NAMES, "Cole stood. He walked out into the night. Ines grabbed her coat. She headed for the door.");
  ok(r1.events.some((e) => e.name === "Cole" && e.event === "exited"), "two pending exits: Cole lands via pronoun");
  ok(r1.events.some((e) => e.name === "Ines" && e.event === "exited"), "two pending exits: Ines lands via pronoun");
  eq(chat.cast.states.Cole, "exited", "Cole exited (not stuck/cancelled)");
  eq(chat.cast.states.Ines, "exited", "Ines exited (not stuck/cancelled)");
  ok(!r1.events.some((e) => e.event === "exit_cancelled" || e.event === "exit_forced"), "no forced/cancelled exit on a narrated exit");
}

console.log(`\nScene Cast: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
