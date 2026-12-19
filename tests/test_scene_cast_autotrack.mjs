// Scene Cast auto-tracking guards (Roleplay Chat /chat) — pure Node, no browser.
// Covers: mechanical introduction detection (speaker tags, script prefixes,
// silent entrances, attribution, negation, discussion-only, stopword/known/
// persona/dismissed filters), the auto enter/exit lifecycle (autoSchedule),
// contextual beat scheduling + guidance, reset preservation, and the
// scene-context profile / scene-director prompt+parse machinery (chargen.js).
//
// Run: node tests/test_scene_cast_autotrack.mjs

import * as C from "../endpoints/web/static/chat/cast.js";
import * as CG from "../endpoints/web/static/chat/chargen.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

const KNOWN = ["Melody", "Cole"];
function mkChat(over = {}, id = "chat-at") {
  return {
    id,
    messages: [],
    settings: { sceneCast: { ...C.defaultSceneCast(), enabled: true, autoTrack: true, ...over } },
    cast: null,
    castDismissed: [],
  };
}
function addReply(chat, content) { chat.messages.push({ role: "assistant", kind: "normal", content }); }
function detect(text, opts = {}) {
  return C.detectNewCharacters(text, KNOWN, opts).map((f) => f.name);
}

// ---------------------------------------------------------------- detection: speaker tags

eq(detect('**Ines** [amused]: "Did I miss anything?"'), ["Ines"], "emotion speaker tag detected");
eq(detect('**Ines**: "Hello."'), ["Ines"], "plain speaker tag detected");
eq(detect('**Cole**: "Hi."'), [], "known character not re-detected");
eq(detect('**Melody** [happy]: "Yes." **Ines**: "No."'), ["Ines"], "only the unknown tag detected");
eq(detect('**Ines** [amused]: "One." **Ines**: "Two."'), ["Ines"], "duplicate tags deduped");
eq(detect('**neutral**: "x"'), [], "emotion word is not a name");
eq(detect('**Narrator**: "x"'), [], "narrator role is not a name");

// ---------------------------------------------------------------- detection: script prefixes

eq(detect('Ines: "Hello there."'), ["Ines"], "script prefix detected");
eq(detect('The barkeep: "What?"'), [], "common-noun script prefix rejected");
eq(detect('Note: "remember this"'), [], "meta script prefix rejected");

// ---------------------------------------------------------------- detection: silent entrances

eq(detect("Ines walked in and sat down."), ["Ines"], "entering verb attributed to unknown name");
eq(detect("Captain Reynolds stepped in."), ["Captain Reynolds"], "multi-word proper name");
eq(detect("Ludwig van der Berg arrived at noon."), ["Ludwig van der Berg"], "nobiliary particles kept");
eq(detect("Ines did not arrive."), [], "negated entrance never counts");
eq(detect("Ines almost walked in."), [], "non-actualized entrance never counts");
eq(detect('Cole said, "Ines arrived yesterday."'), [], "entrance merely discussed in dialogue is not an introduction");
eq(detect("Hope appeared on her face."), [], "abstract subject + appeared is not an introduction");
eq(detect("Suddenly the door opened."), [], "stopwords are not names");
eq(detect("The train arrived late."), [], "no proper name before the verb");
eq(detect("Cole entered after Ines."), [], "entrance credited to the nearest known actor");
eq(detect("Ines entered while Cole watched."), ["Ines"], "unknown actor nearest the verb");
eq(detect("Tuesday arrived."), [], "day name is not a character");

// ---------------------------------------------------------------- detection: filters

eq(detect('**Ines**: "Hi."', { personaName: "Ines" }), [], "persona name excluded");
eq(detect('**Ines**: "Hi."', { dismissed: ["ines"] }), [], "dismissed name excluded (case-insensitive)");
eq(detect('**Ines**: "Hi." **Dani**: "Yo." **Rex**: "Hey." **Zed**: "Ho."'), ["Ines", "Dani", "Rex"], "max 3 per reply");
{
  const f = C.detectNewCharacters('**Ines** [amused]: "Hi." Ines laughed and waved.', KNOWN, {});
  ok(f.length === 1 && f[0].excerpt.includes("Ines laughed"), "excerpt collects the reply's sentences about them");
  ok(f[0].excerpt.length <= 700, "excerpt capped");
}

// ---------------------------------------------------------------- markAuto + scheduleBeat

{
  const chat = mkChat();
  C.initCast(chat, KNOWN, chat.settings.sceneCast);
  C.syncCast(chat, [...KNOWN, "Ines"], chat.settings.sceneCast); // real flow: enters present
  C.markAuto(chat, "Ines");
  ok(chat.cast.plan.Ines.auto === true, "markAuto flags the plan entry");
  eq(chat.cast.states.Ines, "present", "tracked character present before scheduling");
  ok(C.scheduleBeat(chat, "Ines", "exit", 9, "has a shift starting"), "exit beat armed on present");
  eq(chat.cast.plan.Ines.exit, 9, "exit slot set");
  eq(chat.cast.guidance.Ines.exit, "has a shift starting", "contextual exit guidance stored");
  chat.cast.states.Ines = "exiting";
  ok(!C.scheduleBeat(chat, "Ines", "exit", 10), "no exit while exiting");
  chat.cast.states.Ines = "exited";
  ok(C.scheduleBeat(chat, "Ines", "join", 12, "comes back with news"), "join beat armed on exited");
  eq(chat.cast.guidance.Ines.arrival, "comes back with news", "contextual arrival guidance stored");
  chat.cast.states.Ines = "arriving";
  ok(!C.scheduleBeat(chat, "Ines", "join", 13), "no join while arriving");
  ok(!C.scheduleBeat(chat, "Nobody", "exit", 5), "unknown name rejected");
}

// ---------------------------------------------------------------- castNote uses contextual guidance

{
  const chat = mkChat();
  C.initCast(chat, [...KNOWN, "Ines"], chat.settings.sceneCast);
  chat.cast.states.Ines = "present";
  C.scheduleBeat(chat, "Ines", "exit", 1, "the battle is over and her unit withdraws");
  const note = C.castNote(chat, [...KNOWN, "Ines"], 1);
  ok(note.includes("the battle is over and her unit withdraws"), "per-character exit guidance wins over the generic list");
  ok(note.includes("Ines LEAVES"), "exit directive present");
}

// ---------------------------------------------------------------- autoSchedule lifecycle

{
  // present auto character gets an exit; min_present respected
  const chat = mkChat({ horizon: 8, minPresent: 2 });
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast);
  chat.cast.states = { Melody: "present", Cole: "present", Ines: "present" };
  chat.cast.plan.Ines = { enter: 0, exit: null, auto: true };
  C.autoSchedule(chat, chat.settings.sceneCast, 5);
  eq(chat.cast.plan.Ines.exit, 5 + 4 - 1, "exit armed exitDelay replies out (horizon 8 → delay 4)");
}
{
  // min_present guard: 2 present, min 2 → no exit
  const chat = mkChat({ minPresent: 2 });
  C.initCast(chat, ["Melody", "Ines"], chat.settings.sceneCast);
  chat.cast.states = { Melody: "present", Ines: "present" };
  chat.cast.plan.Ines = { enter: 0, exit: null, auto: true };
  C.autoSchedule(chat, chat.settings.sceneCast, 5);
  eq(chat.cast.plan.Ines.exit, null, "no exit below min_present");
}
{
  // exited auto character gets a return beat
  const chat = mkChat();
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast);
  chat.cast.states.Ines = "exited";
  chat.cast.plan.Ines = { enter: 0, exit: 3, auto: true };
  C.autoSchedule(chat, chat.settings.sceneCast, 5);
  ok(chat.cast.plan.Ines.enter >= 5, "return beat armed in the future");
}
{
  // landed/cancelled exit (past slot, still present) is re-armed
  const chat = mkChat();
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast);
  chat.cast.states.Ines = "present";
  chat.cast.plan.Ines = { enter: 0, exit: 2, auto: true };
  C.autoSchedule(chat, chat.settings.sceneCast, 5);
  ok(chat.cast.plan.Ines.exit >= 5, "past exit reset and re-armed");
}
{
  // scene director ON → autoSchedule defers (director drives the dynamics)
  const chat = mkChat({ sceneShift: true });
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast);
  chat.cast.states.Ines = "present";
  chat.cast.plan.Ines = { enter: 0, exit: null, auto: true };
  C.autoSchedule(chat, chat.settings.sceneCast, 5);
  eq(chat.cast.plan.Ines.exit, null, "autoSchedule idle when sceneShift on");
}
{
  // shape none → no beats
  const chat = mkChat({ shape: "none" });
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast);
  chat.cast.states.Ines = "present";
  chat.cast.plan.Ines = { enter: 0, exit: null, auto: true };
  C.autoSchedule(chat, chat.settings.sceneCast, 5);
  eq(chat.cast.plan.Ines.exit, null, "shape none never schedules");
}

// ---------------------------------------------------------------- reset preserves auto lifecycle

{
  const chat = mkChat();
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast);
  C.markAuto(chat, "Ines");
  chat.cast.guidance.Ines = { exit: "unit withdraws" };
  chat.cast.scene = "a colonial hangar after the battle";
  C.initCast(chat, ["Melody", "Cole", "Ines"], chat.settings.sceneCast); // reset
  ok(chat.cast.plan.Ines.auto === true, "auto flag survives reset");
  eq(chat.cast.guidance.Ines.exit, "unit withdraws", "guidance survives reset");
  eq(chat.cast.scene, "a colonial hangar after the battle", "scene summary survives reset");
}

// ---------------------------------------------------------------- syncCast: auto char enters present

{
  const chat = mkChat();
  C.initCast(chat, KNOWN, chat.settings.sceneCast);
  C.syncCast(chat, [...KNOWN, "Ines"], chat.settings.sceneCast);
  eq(chat.cast.states.Ines, "present", "tracked character enters present");
  C.markAuto(chat, "Ines");
  ok(chat.cast.plan.Ines.auto === true, "markAuto after syncCast");
}

// ---------------------------------------------------------------- chargen: scene-context profile

{
  const ctx = {
    universe: "A colonial fleet fleeing the cylons.",
    scene: "The hangar deck after the battle.",
    personaName: "Adama",
    knownNames: ["Melody", "Cole"],
    role: "a deck hand who survived the raid",
    transcript: "Narrator: Ines walked in, scorched flight suit still smoking.",
    excerpt: "Ines walked in, scorched flight suit still smoking.",
  };
  const msgs = CG.buildTrackMessages("Ines", ctx, ["Melody — a pilot", "Cole — a mechanic"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "system + user messages");
  ok(msgs[1].content.includes('"Ines"'), "fixed name injected");
  ok(msgs[1].content.includes("colonial fleet"), "universe context included");
  ok(msgs[1].content.includes("hangar deck"), "scene context included");
  ok(msgs[1].content.includes("deck hand"), "role hint included");
  ok(msgs[1].content.includes("scorched flight suit"), "transcript + excerpt included");
  ok(msgs[1].content.includes("Melody, Cole"), "known names included");
  ok(msgs[1].content.includes("AVOID") && msgs[1].content.includes("Melody — a pilot"), "avoid-list injected");
  ok(msgs[0].content.includes("FROM THE SCENE CONTEXT"), "system demands scene grounding");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "system demands JSON only");
  ok(msgs[0].content.includes("pronounceable"), "track system demands plausible invented names");
  ok(msgs[1].content.includes('"firstMessage": ""'), "schema forces empty firstMessage");
  const noCtx = CG.buildTrackMessages("Ines", {}, []);
  ok(!noCtx[1].content.includes("AVOID"), "empty avoid-list → no AVOID block");
}
{
  const good = JSON.stringify({
    name: "Wrong Name", description: "A deck hand.", personality: "Blunt.",
    innerPersonality: "Haunted.", appearance: "Scorched suit.", scenario: "Hangar.",
    firstMessage: "Hello!", exampleDialogue: "Ines: \"Hm.\"", tags: "deck, cylon, survivor",
  });
  const c = CG.parseTrackedCharacter(good, "Ines");
  ok(c.name === "Ines", "detected name wins over model drift");
  ok(c.firstMessage === "", "firstMessage forced empty (already in scene)");
  ok(c.description === "A deck hand.", "profile fields parsed");
  eq(c.tags, ["deck", "cylon", "survivor"], "tags parsed");
  const fenced = "Sure:\n```json\n" + good + "\n```";
  ok(CG.parseTrackedCharacter(fenced, "Ines").name === "Ines", "parse through fences");
  let threw = false;
  try { CG.parseTrackedCharacter("not json", "Ines"); } catch { threw = true; }
  ok(threw, "invalid JSON throws");
}

// ---------------------------------------------------------------- chargen: scene director

{
  const ctx = {
    universe: "Colonials vs cylons.",
    scene: "A battle in the hangar.",
    personaName: "Adama",
    minPresent: 2,
    cast: [{ name: "Melody", state: "present" }, { name: "Cole", state: "exited" }],
    reply: "The last raider exploded. The hangar fell silent.",
  };
  const msgs = CG.buildDirectorMessages(ctx);
  ok(msgs[0].content.includes("scene director"), "director system role");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "director demands JSON only");
  ok(msgs[0].content.includes("pronounceable"), "director demands plausible names for introductions");
  ok(msgs[1].content.includes("Melody — present") && msgs[1].content.includes("Cole — exited"), "cast states included");
  ok(msgs[1].content.includes("Minimum characters present: 2"), "min_present included");
  ok(msgs[1].content.includes("last raider exploded"), "latest reply included");
  ok(msgs[1].content.includes("Adama"), "persona guarded");
  ok(msgs[1].content.includes('"introductions"') && msgs[1].content.includes('"newPresent"'), "schema fields present");
}
{
  const good = JSON.stringify({
    sceneChanged: true,
    scene: "The hangar, after the battle.",
    newPresent: [{ name: "Ines", role: "a deck hand" }],
    exits: [{ name: "Melody", reason: "her shift ends" }, { name: "Extra1", reason: "x" }, { name: "Extra2", reason: "y" }],
    introductions: [{ name: "Baltar", role: "an officer", entrance: "strides in" }],
    returns: [{ name: "Cole", reason: "the fighting is over" }],
  });
  const d = CG.parseDirectorDecision(good);
  ok(d.sceneChanged === true, "sceneChanged parsed");
  eq(d.scene, "The hangar, after the battle.", "scene summary parsed");
  eq(d.newPresent, [{ name: "Ines", role: "a deck hand", reason: "", entrance: "" }], "newPresent normalized");
  ok(d.exits.length === 2, "exits capped at 2");
  ok(d.introductions[0].entrance === "strides in", "entrance parsed");
  ok(d.returns[0].name === "Cole", "returns parsed");
  const fenced = "```json\n" + good + "\n```";
  ok(CG.parseDirectorDecision(fenced).sceneChanged === true, "parse through fences");
  const strLists = CG.parseDirectorDecision(JSON.stringify({ exits: ["Melody"], returns: ["Cole"], introductions: [], newPresent: [] }));
  eq(strLists.exits, [{ name: "Melody", role: "", reason: "", entrance: "" }], "string entries normalized");
  const empty = CG.parseDirectorDecision(JSON.stringify({ sceneChanged: false, scene: "same" }));
  eq(empty.exits, [], "missing lists default empty");
  let threw = false;
  try { CG.parseDirectorDecision("no json here"); } catch { threw = true; }
  ok(threw, "invalid director JSON throws");
}

console.log(`\nScene Cast auto-track: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
