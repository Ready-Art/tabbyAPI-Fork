// Scenario Builder guards (Roleplay Chat /chat) — pure Node, no browser.
// Scenario prompt/parse (incl. truncation salvage), world-detail pass
// (timeline + factions), grounded lorebook + character prompts, and the
// system-prompt injection of chat.world. Run: node tests/test_scenario.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as P from "../endpoints/web/static/chat/prompt.js";
import * as store from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- scenario prompt

{
  const msgs = CG.buildScenarioMessages("a heist on a floating casino", { charCount: 2, wantBook: true, personaName: "Rin" },
    ["Kael — a stock hero"], ["Eldoria — a stock kingdom"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "system + user messages");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "system demands JSON only");
  ok(msgs[0].content.includes("pronounceable") && msgs[0].content.includes("never random letter strings"), "system demands plausible cast names");
  ok(msgs[1].content.includes("plausible, pronounceable personal name"), "brief schema demands a real-style name");
  ok(msgs[1].content.includes("a heist on a floating casino"), "user idea included");
  ok(msgs[1].content.startsWith("The user's scenario idea (build on it faithfully)"), "scenario: idea leads the prompt");
  ok(!msgs[1].content.includes("REQUIRED ELEMENTS") && !msgs[1].content.includes("keep ALL required elements"), "scenario: no mandatory random seed over the idea");
  ok(msgs[1].content.includes("EXACTLY 2 CHARACTERS"), "charCount guidance");
  ok(msgs[1].content.includes("FIRST character is the primary"), "primary-character guidance");
  ok(msgs[1].content.includes("10-14 world facts"), "wantBook → rich-universe guidance");
  ok(msgs[1].content.includes("The user plays Rin"), "persona injected");
  ok(msgs[1].content.includes("Never write dialogue, thoughts or actions for Rin"), "persona protection");
  ok(msgs[1].content.includes("Kael — a stock hero"), "character avoid-list injected");
  ok(msgs[1].content.includes("Eldoria — a stock kingdom"), "book avoid-list injected");
  for (const f of ["title", "universe", "scene", "opening", "characters"]) {
    ok(msgs[1].content.includes(`"${f}"`), `schema has ${f}`);
  }
  const noIdea = CG.buildScenarioMessages("", { charCount: 0, wantBook: false }, [], []);
  ok(noIdea[1].content.includes("invent an original"), "empty idea → invent freely");
  ok(noIdea[1].content.includes("empty \"characters\" array"), "charCount 0 → empty cast guidance");
  ok(!noIdea[1].content.includes("AVOID"), "empty avoid-lists → no AVOID block");
  ok(!noIdea[1].content.includes("10-14 world facts"), "wantBook false → no lorebook guidance");
  const one = CG.buildScenarioMessages("x", { charCount: 1 }, [], []);
  ok(one[1].content.includes("EXACTLY 1 CHARACTER"), "singular character guidance");
}

// ---------------------------------------------------------------- scenario parse

const SCENARIO = {
  title: "The Drowned Casino",
  genre: "Noir fantasy",
  tone: "Gritty",
  universe: "A floating casino drifts on a storm sea. The house always wins. Chips are backed by memories.",
  scene: "The user steps onto the lower deck as the storm breaks. A croupier watches them.",
  opening: "Rain lashes the brass rails. The casino lights burn green against the black water. A croupier turns. **Vessa**: \"You're late.\" The user stands at the gangway.",
  characters: [
    { name: "Vessa", role: "croupier", concept: "She deals memories and wants out of the house." },
    { name: "Mol", role: "security chief", concept: "He keeps the peace and hides a debt." },
  ],
};

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  ok(s.title === "The Drowned Casino", "title parsed");
  ok(s.genre === "Noir fantasy" && s.tone === "Gritty", "genre/tone parsed");
  ok(s.universe.includes("floating casino"), "universe parsed");
  ok(s.scene.includes("lower deck"), "scene parsed");
  ok(s.opening.includes("Vessa"), "opening parsed");
  ok(s.characters.length === 2, "two briefs parsed");
  ok(s.characters[0].name === "Vessa" && s.characters[1].name === "Mol", "brief names");
  ok(s.characters[0].role === "croupier" && s.characters[0].concept.includes("memories"), "brief role/concept");
  ok(!s.partial, "complete reply not partial");
}

{
  const fenced = "```json\n" + JSON.stringify(SCENARIO) + "\n```";
  ok(CG.parseScenario(fenced, 2).title === "The Drowned Casino", "code fences tolerated");
  const preamble = "Here is your scenario:\n" + JSON.stringify(SCENARIO);
  ok(CG.parseScenario(preamble, 2).universe.length > 0, "preamble tolerated");
}

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 0);
  ok(s.characters.length === 0, "charCount 0 → no briefs even if model returns some");
  const capped = CG.parseScenario(JSON.stringify(SCENARIO), 1);
  ok(capped.characters.length === 1 && capped.characters[0].name === "Vessa", "charCount caps the brief list");
}

{
  const noTitle = CG.parseScenario(JSON.stringify({ ...SCENARIO, title: "" }), 2);
  ok(noTitle.title === "New scenario", "empty title → fallback");
  const long = CG.parseScenario(JSON.stringify({ ...SCENARIO, universe: "x".repeat(30000) }), 2);
  ok(long.universe.length === 20000, "universe capped at 20000");
}

{
  let threw = false;
  try { CG.parseScenario(JSON.stringify({ ...SCENARIO, universe: "" }), 2); } catch { threw = true; }
  ok(threw, "missing universe → throws");
  threw = false;
  try { CG.parseScenario(JSON.stringify({ ...SCENARIO, characters: [] }), 2); } catch { threw = true; }
  ok(threw, "charCount>0 with no briefs → throws");
  threw = false;
  try { CG.parseScenario(JSON.stringify({ ...SCENARIO, opening: "" }), 0); } catch { threw = true; }
  ok(threw, "charCount 0 with no opening → throws");
  threw = false;
  try { CG.parseScenario("no json here", 2); } catch { threw = true; }
  ok(threw, "no JSON object → throws");
}

// Truncation salvage: cut inside the SECOND brief so the first is complete.
{
  const full = JSON.stringify(SCENARIO);
  const cut = full.slice(0, full.indexOf('"Mol"') + 10); // mid second brief
  const s = CG.parseScenario(cut, 2);
  ok(s.partial === true, "truncated reply flagged partial");
  ok(s.universe.includes("floating casino"), "salvage recovers universe");
  ok(s.title === "The Drowned Casino", "salvage recovers title");
  ok(s.characters.length === 1 && s.characters[0].name === "Vessa", "salvage recovers complete briefs only");
}

{
  // Truncated with NO complete brief but a universe → still usable for charCount 0.
  const full = JSON.stringify(SCENARIO);
  const cut = full.slice(0, full.indexOf('"characters"') + 14);
  const s = CG.parseScenario(cut, 0);
  ok(s.partial && s.characters.length === 0 && s.universe.length > 0, "salvage with no briefs (charCount 0)");
  let threw = false;
  try { CG.parseScenario('{"title": "x"', 2); } catch { threw = true; }
  ok(threw, "salvage with no universe → throws");
}

// ---------------------------------------------------------------- grounded lorebook prompt

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const msgs = CG.buildScenarioBookMessages(s, "a heist on a floating casino", ["Eldoria — a stock kingdom"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "book: system + user");
  ok(msgs[0].content.includes("ALREADY-DEFINED scenario"), "book: grounded system");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "book: JSON only");
  ok(msgs[0].content.includes("pronounceable"), "book: system demands plausible NPC/place names");
  ok(msgs[1].content.includes(s.universe), "book: universe injected");
  ok(msgs[1].content.includes(s.scene), "book: scene injected");
  ok(msgs[1].content.includes("The Drowned Casino"), "book: title injected");
  ok(msgs[1].content.includes("Vessa — croupier"), "book: cast injected");
  ok(msgs[1].content.includes("a heist on a floating casino"), "book: original idea injected");
  ok(msgs[0].content.includes("never invent a different setting"), "book: world is authoritative");
  ok(msgs[1].content.indexOf(s.universe) < msgs[1].content.indexOf("a heist on a floating casino"), "book: world precedes the original idea");
  ok(!msgs[1].content.includes("REQUIRED ELEMENTS"), "book: no mandatory random seed");
  ok(msgs[1].content.includes("Eldoria — a stock kingdom"), "book: avoid-list injected");
  ok(msgs[1].content.includes("10-14 entries"), "book: entry count guidance");
  ok(msgs[1].content.includes("Exactly 1-2 entries"), "book: constant-entry guidance");
  ok(msgs[1].content.includes("4-8 sentences"), "book: detailed content guidance");
  // The grounded book reply parses with the shared book parser.
  const bookReply = JSON.stringify({
    name: "The Drowned Casino",
    entries: [
      { comment: "The House", keys: "house, casino, chips", secondaryKeys: "", content: "The house trades in memories. It always wins.", constant: true, order: 10 },
      { comment: "Vessa", keys: "vessa, croupier", secondaryKeys: "", content: "Vessa deals at the green table. She wants out.", constant: false, order: 100 },
    ],
  });
  const book = CG.parseGenBook(bookReply);
  ok(book.entries.length === 2 && book.entries[0].constant, "grounded book parses via parseGenBook");
}

// ---------------------------------------------------------------- grounded character prompt

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const brief = s.characters[0];
  const primary = CG.buildScenarioCharMessages(brief, s, { personaName: "Rin", primary: true, otherNames: ["Mol"] }, ["Kael — a stock hero"]);
  ok(primary.length === 2 && primary[0].role === "system" && primary[1].role === "user", "char: system + user");
  ok(primary[0].content.includes("ONLY a single JSON object"), "char: JSON only");
  ok(primary[0].content.includes("grounded in the GIVEN world"), "char: scenario-grounded system");
  ok(primary[0].content.includes("pronounceable"), "char: system demands plausible invented names");
  ok(!primary[1].content.includes("REQUIRED ELEMENTS"), "char: no mandatory random seed");
  ok(primary[1].content.includes('"Vessa" — use this name exactly'), "char: fixed name");
  ok(primary[1].content.includes("croupier"), "char: role injected");
  ok(primary[1].content.includes("deals memories"), "char: concept injected");
  ok(primary[1].content.includes(s.universe), "char: universe injected");
  ok(primary[1].content.includes(s.scene), "char: scene injected");
  ok(primary[1].content.includes(s.opening), "char: opening context injected");
  ok(primary[1].content.includes("The user plays Rin"), "char: persona injected");
  ok(primary[1].content.includes("Other characters in this scenario: Mol"), "char: other names injected");
  ok(primary[1].content.includes("Kael — a stock hero"), "char: avoid-list injected");
  ok(primary[1].content.includes("150-300 words"), "char: primary firstMessage guidance");
  const secondary = CG.buildScenarioCharMessages(s.characters[1], s, { personaName: "Rin", primary: false, otherNames: ["Vessa"] }, []);
  ok(secondary[1].content.includes("an empty string — they are already in the scene"), "char: non-primary empty firstMessage");
  ok(!secondary[1].content.includes("AVOID"), "char: empty avoid-list → no AVOID block");
  // parseGenCharacter round-trips the grounded reply; caller forces the name.
  const reply = JSON.stringify({
    name: "Vessa Drift", description: "A croupier on the drowned casino.", backstory: "Born to the house.",
    personality: "Cool and precise.", speechStyle: "Clipped. \"Place your bets.\"", innerPersonality: "She wants out.",
    relationships: "Owes Mol a debt.", appearance: "Green eyes, dealer's waistcoat.", scenario: "At the green table.",
    firstMessage: "The cards fall. **Vessa**: \"You're late.\" She gestures to the empty seat.", exampleDialogue: "<START>\n\"Bet.\"",
    tags: "croupier, casino",
  });
  const parsed = CG.parseGenCharacter(reply);
  ok(parsed.name === "Vessa Drift", "parseGenCharacter reads model name");
  parsed.name = brief.name; // caller forces the brief's name
  ok(parsed.name === "Vessa", "caller forces brief name over model drift");
  ok(parsed.tags.includes("croupier"), "tags parsed");
}

// ---------------------------------------------------------------- scenario prompt: genre / tone / world notes

{
  const msgs = CG.buildScenarioMessages("a heist on a floating casino",
    { charCount: 1, genre: "Cyberpunk", tone: "Tense / thriller", worldNotes: "No faster-than-light travel; rain everywhere", wantTimeline: true, wantFactions: true }, [], []);
  ok(msgs[1].content.includes("GENRE: Cyberpunk"), "explicit genre injected");
  ok(msgs[1].content.includes("TONE: Tense / thriller"), "explicit tone injected");
  ok(!msgs[1].content.includes("Choose a genre"), "explicit genre+tone → no choose guidance");
  ok(msgs[1].content.includes("No faster-than-light travel; rain everywhere"), "world notes injected");
  ok(msgs[1].content.includes("honor ALL of them"), "world notes are binding");
  ok(msgs[1].content.includes("a timeline of 5-8 historical events"), "wantTimeline → world-pass guidance");
  ok(msgs[1].content.includes("3-5 factions competing"), "wantFactions → world-pass guidance");
  ok(msgs[1].content.includes('"genre"') && msgs[1].content.includes('"tone"'), "schema reports genre/tone");
  const auto = CG.buildScenarioMessages("x", { charCount: 0 }, [], []);
  ok(auto[1].content.includes("Choose a genre and a tone"), "no genre/tone → model chooses both");
  const half = CG.buildScenarioMessages("x", { charCount: 0, genre: "Horror" }, [], []);
  ok(half[1].content.includes("Choose a tone") && !half[1].content.includes("Choose a genre"), "genre only → model chooses tone");
  const noWorld = CG.buildScenarioMessages("x", { charCount: 0 }, [], []);
  ok(!noWorld[1].content.includes("world-detail pass"), "no timeline/factions → no world-pass guidance");
  const onlyTl = CG.buildScenarioMessages("x", { charCount: 0, wantTimeline: true }, [], []);
  ok(onlyTl[1].content.includes("a timeline of 5-8") && !onlyTl[1].content.includes("3-5 factions"), "timeline-only guidance");
}

{
  const s = CG.parseScenario(JSON.stringify({ ...SCENARIO, genre: "", tone: "" }), 2);
  ok(s.genre === "" && s.tone === "", "missing genre/tone → empty strings");
  const long = CG.parseScenario(JSON.stringify({ ...SCENARIO, genre: "g".repeat(300), tone: "t".repeat(500) }), 2);
  ok(long.genre.length === 100 && long.tone.length === 200, "genre/tone capped");
  // Salvage recovers genre/tone too.
  const full = JSON.stringify(SCENARIO);
  const cut = full.slice(0, full.indexOf('"Mol"') + 10);
  const sal = CG.parseScenario(cut, 2);
  ok(sal.partial && sal.genre === "Noir fantasy" && sal.tone === "Gritty", "salvage recovers genre/tone");
}

// ---------------------------------------------------------------- world-detail prompt

const WORLD = {
  timeline: [
    { when: "~300 years before the opening", event: "The sea rose and drowned the coast.", impact: "The casino floats on the ruins." },
    { when: "Last spring", event: "The House bought the last rival barge.", impact: "It now controls every table on the water." },
    { when: "Three weeks ago", event: "A croupier vanished with a ledger of debts.", impact: "The House is auditing everyone." },
  ],
  factions: [
    { name: "The House", kind: "criminal syndicate", goal: "Keep every table running and every debt collected.", methods: "Debt and quiet violence.", leader: "Mol", relations: "Owns the dock guild; the user can bet or betray.", secret: "The House is bankrupt." },
    { name: "The Tidewardens", kind: "guild", goal: "Chart the drowned streets and salvage the old world.", methods: "Diving and trade.", leader: "Ossa Pell", relations: "Smuggle for the House under protest.", secret: "They found something alive below." },
  ],
};

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const msgs = CG.buildScenarioWorldMessages(s, "a heist on a floating casino", { wantTimeline: true, wantFactions: true }, ["Eldoria — a stock kingdom"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "world: system + user");
  ok(msgs[0].content.includes("ALREADY-DEFINED scenario"), "world: grounded system");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "world: JSON only");
  ok(msgs[0].content.includes("pronounceable"), "world: system demands plausible names");
  ok(msgs[1].content.includes("The Drowned Casino"), "world: title injected");
  ok(msgs[1].content.includes("GENRE: Noir fantasy") && msgs[1].content.includes("TONE: Gritty"), "world: genre/tone injected");
  ok(msgs[1].content.includes(s.universe), "world: universe injected");
  ok(msgs[1].content.includes(s.scene), "world: scene injected");
  ok(msgs[1].content.includes("Vessa — croupier"), "world: cast injected");
  ok(msgs[1].content.includes("a heist on a floating casino"), "world: original idea injected");
  ok(msgs[1].content.includes("Eldoria — a stock kingdom"), "world: avoid-list injected");
  ok(msgs[1].content.includes('"timeline"') && msgs[1].content.includes('"factions"'), "world: schema fields");
  ok(msgs[1].content.includes("5-8 events, ordered OLDEST to MOST RECENT"), "world: timeline ordering guidance");
  ok(msgs[1].content.includes("lead directly into the opening scene"), "world: timeline lands at the opening");
  ok(msgs[1].content.includes("3-5 distinct groups"), "world: faction count guidance");
  ok(msgs[1].content.includes("Tie at least one faction to a cast member"), "world: factions tie to the cast");
  ok(msgs[1].content.includes('"secret"'), "world: faction secret field");
  const tlOnly = CG.buildScenarioWorldMessages(s, "", { wantTimeline: true, wantFactions: false }, []);
  ok(tlOnly[1].content.includes('"factions": []'), "timeline-only → empty factions schema");
  ok(!tlOnly[1].content.includes("AVOID"), "world: empty avoid-list → no AVOID block");
  const fcOnly = CG.buildScenarioWorldMessages(s, "", { wantTimeline: false, wantFactions: true }, []);
  ok(fcOnly[1].content.includes('"timeline": []'), "factions-only → empty timeline schema");
}

// ---------------------------------------------------------------- world-detail parse

{
  const w = CG.parseScenarioWorld(JSON.stringify(WORLD), { wantTimeline: true, wantFactions: true });
  ok(w.timeline.length === 3 && w.factions.length === 2, "world: counts parsed");
  ok(w.timeline[0].when.includes("300 years") && w.timeline[0].impact.includes("ruins"), "world: timeline fields");
  ok(w.factions[0].name === "The House" && w.factions[0].secret.includes("bankrupt"), "world: faction fields");
  ok(!w.partial, "world: complete reply not partial");
  const fenced = "```json\n" + JSON.stringify(WORLD) + "\n```";
  ok(CG.parseScenarioWorld(fenced, { wantTimeline: true, wantFactions: true }).factions.length === 2, "world: code fences tolerated");
  const preamble = "Here is the world:\n" + JSON.stringify(WORLD);
  ok(CG.parseScenarioWorld(preamble, { wantTimeline: true, wantFactions: true }).timeline.length === 3, "world: preamble tolerated");
}

{
  const tlOnly = CG.parseScenarioWorld(JSON.stringify(WORLD), { wantTimeline: true, wantFactions: false });
  ok(tlOnly.timeline.length === 3 && tlOnly.factions.length === 0, "world: unrequested factions dropped");
  const fcOnly = CG.parseScenarioWorld(JSON.stringify(WORLD), { wantTimeline: false, wantFactions: true });
  ok(fcOnly.factions.length === 2 && fcOnly.timeline.length === 0, "world: unrequested timeline dropped");
  const capped = CG.parseScenarioWorld(JSON.stringify({
    timeline: Array.from({ length: 20 }, (_, i) => ({ when: "w" + i, event: "e" + i, impact: "" })),
    factions: Array.from({ length: 12 }, (_, i) => ({ name: "F" + i, kind: "", goal: "", methods: "", leader: "", relations: "", secret: "" })),
  }), { wantTimeline: true, wantFactions: true });
  ok(capped.timeline.length === 12 && capped.factions.length === 8, "world: list caps");
  const filtered = CG.parseScenarioWorld(JSON.stringify({
    timeline: [{ when: "x", event: "", impact: "" }, { when: "y", event: "real", impact: "" }],
    factions: [{ name: "", kind: "guild", goal: "" }, { name: "Real", kind: "", goal: "" }],
  }), { wantTimeline: true, wantFactions: true });
  ok(filtered.timeline.length === 1 && filtered.factions.length === 1, "world: empty event/name filtered");
  let threw = false;
  try { CG.parseScenarioWorld(JSON.stringify({ timeline: [], factions: WORLD.factions }), { wantTimeline: true, wantFactions: true }); } catch { threw = true; }
  ok(threw, "world: requested timeline empty → throws");
  threw = false;
  try { CG.parseScenarioWorld(JSON.stringify({ timeline: WORLD.timeline, factions: [] }), { wantTimeline: true, wantFactions: true }); } catch { threw = true; }
  ok(threw, "world: requested factions empty → throws");
  threw = false;
  try { CG.parseScenarioWorld("no json here", { wantTimeline: true }); } catch { threw = true; }
  ok(threw, "world: no JSON → throws");
}

// Truncation salvage: cut inside the SECOND faction so the first is complete.
{
  const full = JSON.stringify(WORLD);
  const cut = full.slice(0, full.indexOf('"The Tidewardens"') + 10);
  const w = CG.parseScenarioWorld(cut, { wantTimeline: true, wantFactions: true });
  ok(w.partial === true, "world: truncated reply flagged partial");
  ok(w.timeline.length === 3, "world: salvage recovers complete timeline");
  ok(w.factions.length === 1 && w.factions[0].name === "The House", "world: salvage recovers complete factions only");
  const cutEarly = full.slice(0, full.indexOf('"timeline"') + 12);
  let threw = false;
  try { CG.parseScenarioWorld(cutEarly, { wantTimeline: true, wantFactions: true }); } catch { threw = true; }
  ok(threw, "world: salvage with nothing complete → throws");
}

// ---------------------------------------------------------------- world-grounded lorebook + character prompts

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  s.world = { genre: s.genre, tone: s.tone, timeline: WORLD.timeline, factions: WORLD.factions };
  const book = CG.buildScenarioBookMessages(s, "a heist on a floating casino", []);
  ok(book[1].content.includes("WORLD TIMELINE (authoritative history"), "book: timeline injected");
  ok(book[1].content.includes("The sea rose and drowned the coast."), "book: timeline events injected");
  ok(book[1].content.includes("FACTIONS (authoritative powers"), "book: factions injected");
  ok(book[1].content.includes("The House (criminal syndicate)"), "book: faction names+kind injected");
  ok(book[1].content.includes("MUST use the given faction names"), "book: faction-name rule");
  ok(book[1].content.includes("MUST align with the given timeline"), "book: timeline rule");
  const char = CG.buildScenarioCharMessages(s.characters[0], s, { primary: true }, []);
  ok(char[1].content.includes("FACTIONS in this world"), "char: factions injected");
  ok(char[1].content.includes("The Tidewardens (guild)"), "char: faction names injected");
  ok(char[1].content.includes("ground their relationships in the factions"), "char: faction grounding rule");
  ok(char[1].content.includes("WORLD TIMELINE (their backstory must fit"), "char: timeline injected");
  // Without world data the prompts stay byte-identical to the legacy form.
  const bare = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const bareBook = CG.buildScenarioBookMessages(bare, "a heist on a floating casino", []);
  ok(!bareBook[1].content.includes("WORLD TIMELINE") && !bareBook[1].content.includes("FACTIONS (authoritative"), "book: no world → no injection");
  const bareChar = CG.buildScenarioCharMessages(bare.characters[0], bare, { primary: true }, []);
  ok(!bareChar[1].content.includes("FACTIONS in this world"), "char: no world → no injection");
}

// ---------------------------------------------------------------- system-prompt injection (chat.world)

{
  const chat = {
    universe: "A floating casino on a storm sea.",
    world: {
      genre: "Noir fantasy", tone: "Gritty",
      timeline: [{ when: "~300 years ago", event: "The sea rose.", impact: "The casino floats on the ruins." }],
      factions: [{ name: "The House", kind: "syndicate", goal: "Keep the tables running.", methods: "Debt.", leader: "Mol", relations: "Owns the docks.", secret: "It is bankrupt." }],
    },
    narrationMode: false, settings: { emotions: false }, messages: [], activated: [], emotions: {},
  };
  const pers = { name: "Rin", description: "" };
  const sys = P.buildSystem(chat, [], pers, []);
  ok(sys.includes("Genre: Noir fantasy. Tone: Gritty"), "system: genre/tone meta line");
  ok(sys.indexOf("Genre: Noir fantasy") < sys.indexOf("A floating casino"), "system: meta sits above the universe text");
  ok(sys.includes("## World timeline (history that shaped the present)"), "system: timeline block");
  ok(sys.includes("- ~300 years ago: The sea rose. Now: The casino floats on the ruins."), "system: timeline entry formatted");
  ok(sys.includes("## Factions"), "system: factions block");
  ok(sys.includes("- The House (syndicate): Keep the tables running. Methods: Debt. Leader: Mol. Relations: Owns the docks. Secret (hidden — let it surface only through play): It is bankrupt."), "system: faction entry formatted");
  ok(sys.indexOf("## Universe") < sys.indexOf("## World timeline") && sys.indexOf("## World timeline") < sys.indexOf("## Factions"), "system: universe → timeline → factions order");
  // Macros expand inside world text.
  const macroChat = { ...chat, world: { ...chat.world, timeline: [{ when: "Now", event: "{{user}} arrives.", impact: "" }] } };
  ok(P.buildSystem(macroChat, [], pers, []).includes("Rin arrives."), "system: macros expand in timeline");
  // No world → byte-identical legacy prompt.
  const bare = { ...chat, world: null };
  const bareSys = P.buildSystem(bare, [], pers, []);
  ok(!bareSys.includes("## World timeline") && !bareSys.includes("## Factions") && !bareSys.includes("Genre:"), "system: no world → legacy prompt");
  const { world: _w, ...absent } = chat;
  ok(bareSys === P.buildSystem(absent, [], pers, []), "system: absent world === null world");
  // Empty arrays inject nothing.
  const empty = { ...chat, world: { genre: "", tone: "", timeline: [], factions: [] } };
  ok(P.buildSystem(empty, [], pers, []) === bareSys, "system: empty world → legacy prompt");
}

// ---------------------------------------------------------------- point-buy CYOA prompt

const SHEET = {
  premise: "You come into the drowned casino with a debt you did not incur. Conflict is inevitable.",
  origins: [
    { name: "Outsider", description: "Dropped onto the gangway with a hundred bucks and no history.", victory: "Survive ten years and go home." },
    { name: "Reborn", description: "Born on the water; memories return at an age you choose.", victory: "Die an old death and wake home." },
  ],
  difficulties: [
    { name: "World Breaker", points: 12, description: "Powers start twice as strong." },
    { name: "Standard", points: 6, description: "Danger follows your actions." },
    { name: "Skitter", points: 0, description: "No points; take complications to earn any. Powers start halved." },
  ],
  powers: [
    { name: "Memory Deal", cost: 2, description: "Trade memories like chips; what you win you keep." },
    { name: "Tide Sense", cost: 2, description: "Feel the water's movement through the hull." },
    { name: "House Credit", cost: 2, description: "The casino extends you impossible credit." },
  ],
  perks: [
    { name: "Blank", cost: 1, description: "Thinkers cannot read you.", origin: "" },
    { name: "Old Hands", cost: 1, description: "You know the crew's tells.", origin: "Reborn" },
    { name: "Fresh Face", cost: 1, description: "Nobody has a file on you.", origin: "Outsider" },
  ],
  complications: [
    { name: "Marked", points: 1, description: "A faction takes your arrival personally.", origin: "", max: 3 },
    { name: "The Audit", points: 2, description: "Mol audits your table within a week.", origin: "", max: 1 },
    { name: "Alien Flesh", points: 2, description: "Your body is not human; the House wants it.", origin: "Outsider", max: 1 },
  ],
};

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  s.world = { genre: s.genre, tone: s.tone, timeline: WORLD.timeline, factions: WORLD.factions };
  const msgs = CG.buildScenarioCyoaMessages(s, "a heist on a floating casino", { personaName: "Rin" });
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "cyoa: system + user");
  ok(msgs[0].content.includes("POINT-BUY setup sheet"), "cyoa: point-buy system");
  ok(msgs[0].content.includes("ALREADY-DEFINED scenario"), "cyoa: grounded system");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "cyoa: JSON only");
  ok(msgs[0].content.includes("GENERIC point-buy CYOA") && msgs[0].content.includes("do NOT assume"), "cyoa: generic, not Worm-specific");
  ok(msgs[1].content.includes("The Drowned Casino"), "cyoa: title injected");
  ok(msgs[1].content.includes(s.universe), "cyoa: universe injected");
  ok(msgs[1].content.includes("Vessa — croupier"), "cyoa: cast injected");
  ok(msgs[1].content.includes("The House (criminal syndicate)"), "cyoa: factions injected");
  ok(msgs[1].content.includes("The sea rose and drowned the coast."), "cyoa: timeline injected");
  ok(msgs[1].content.includes("The player character is Rin"), "cyoa: persona injected");
  for (const f of ["premise", "origins", "difficulties", "powers", "perks", "complications"]) {
    ok(msgs[1].content.includes(`"${f}"`), `cyoa: schema has ${f}`);
  }
  ok(msgs[1].content.includes("2-4 origins, mutually exclusive"), "cyoa: origin guidance");
  ok(msgs[1].content.includes("DIFFERENT point budgets from 0 to 12"), "cyoa: difficulty budgets");
  ok(msgs[1].content.includes("MUST take complications to earn any points"), "cyoa: zero-point tier rule");
  ok(msgs[1].content.includes("6-10 powers, cost 2 each"), "cyoa: power costs");
  ok(msgs[1].content.includes("8-12 perks, cost 1 each"), "cyoa: perk costs");
  ok(msgs[1].content.includes("At least 2 perks restricted to a specific origin"), "cyoa: origin-gated perks");
  ok(msgs[1].content.includes("6-10 complications granting 1-4 points"), "cyoa: complication grants");
  ok(msgs[1].content.includes("1-2 repeatable"), "cyoa: repeatable complications");
  ok(msgs[1].content.includes("concrete story hook with a stated schedule"), "cyoa: complications are plot hooks");
  ok(msgs[1].content.includes('"victory"'), "cyoa: per-origin victory");
  const bare = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const noWorld = CG.buildScenarioCyoaMessages(bare, "", {});
  ok(!noWorld[1].content.includes("FACTIONS") && !noWorld[1].content.includes("WORLD TIMELINE"), "cyoa: no world → no injection");
  ok(!noWorld[1].content.includes("The player character is"), "cyoa: no persona → no persona block");
}

// ---------------------------------------------------------------- point-buy CYOA parse

{
  const c = CG.parseScenarioCyoa(JSON.stringify(SHEET));
  ok(c.origins.length === 2 && c.difficulties.length === 3, "cyoa: origins/difficulties parsed");
  ok(c.powers.length === 3 && c.perks.length === 3 && c.complications.length === 3, "cyoa: powers/perks/complications parsed");
  ok(c.premise.includes("debt"), "cyoa: premise parsed");
  ok(c.origins[0].victory.includes("ten years"), "cyoa: victory parsed");
  ok(c.perks[1].origin === "Reborn", "cyoa: perk origin gate parsed");
  ok(c.complications[0].max === 3, "cyoa: repeat max parsed");
  ok(!c.partial, "cyoa: complete reply not partial");
  const fenced = "```json\n" + JSON.stringify(SHEET) + "\n```";
  ok(CG.parseScenarioCyoa(fenced).powers.length === 3, "cyoa: code fences tolerated");
  // Clamps: costs 1-4, perk costs 1-3, grants 1-6, max 1-3, budgets 0-20.
  const clamped = CG.parseScenarioCyoa(JSON.stringify({
    ...SHEET,
    difficulties: [{ name: "X", points: 99, description: "d" }, { name: "Y", points: -5, description: "d" }],
    powers: [{ name: "P", cost: 9, description: "d" }],
    perks: [{ name: "K", cost: 9, description: "d", origin: "" }],
    complications: [{ name: "C", points: 99, description: "d", origin: "", max: 9 }],
  }));
  ok(clamped.difficulties[0].points === 20 && clamped.difficulties[1].points === 0, "cyoa: budget clamps");
  ok(clamped.powers[0].cost === 4 && clamped.perks[0].cost === 3, "cyoa: cost clamps");
  ok(clamped.complications[0].points === 6 && clamped.complications[0].max === 3, "cyoa: grant/max clamps");
  let threwF = false;
  try {
    CG.parseScenarioCyoa(JSON.stringify({
      ...SHEET,
      origins: [{ name: "", description: "d", victory: "" }, { name: "NoDesc", description: "", victory: "" }],
      powers: [{ name: "NoDesc", cost: 2, description: "" }],
    }));
  } catch { threwF = true; }
  ok(threwF, "cyoa: unusable origins/powers filtered → throws");
  let threw = false;
  try { CG.parseScenarioCyoa(JSON.stringify({ ...SHEET, origins: [] })); } catch { threw = true; }
  ok(threw, "cyoa: no origins → throws");
  threw = false;
  try { CG.parseScenarioCyoa(JSON.stringify({ ...SHEET, difficulties: [] })); } catch { threw = true; }
  ok(threw, "cyoa: no difficulties → throws");
  threw = false;
  try { CG.parseScenarioCyoa(JSON.stringify({ ...SHEET, powers: [] })); } catch { threw = true; }
  ok(threw, "cyoa: no powers → throws");
  threw = false;
  try { CG.parseScenarioCyoa("no json"); } catch { threw = true; }
  ok(threw, "cyoa: no JSON → throws");
}

// Truncation salvage: cut inside the SECOND origin so the first is complete.
{
  const full = JSON.stringify(SHEET);
  const cut = full.slice(0, full.indexOf('"Reborn"') + 3);
  const c = CG.parseScenarioCyoa(cut);
  ok(c.partial === true, "cyoa: truncated reply flagged partial");
  ok(c.origins.length === 1 && c.origins[0].name === "Outsider", "cyoa: salvage recovers complete origins only");
  ok(c.difficulties.length === 0 && c.powers.length === 0, "cyoa: later arrays lost to truncation");
}

// ---------------------------------------------------------------- point math (cyoaTotals)

{
  const sheet = CG.parseScenarioCyoa(JSON.stringify(SHEET));
  const picks = { origin: "Outsider", difficulty: "Standard", powers: ["Memory Deal", "Tide Sense"], perks: ["Blank"], complications: [{ name: "Marked", times: 2 }, { name: "The Audit", times: 1 }] };
  const t = CG.cyoaTotals(sheet, picks);
  ok(t.budget === 6 + 1 * 2 + 2, "totals: budget = difficulty + grants×times");
  ok(t.spent === 2 + 2 + 1, "totals: spent = power + perk costs");
  ok(t.left === t.budget - t.spent, "totals: left");
  // Case-insensitive matching; unknown names contribute nothing.
  const t2 = CG.cyoaTotals(sheet, { ...picks, difficulty: "standard", powers: ["memory deal", "Nonexistent"], perks: ["BLANK"] });
  ok(t2.budget === t.budget && t2.spent === 3, "totals: case-insensitive, unknown ignored");
  // Times clamp to max; zero-point tier.
  const t3 = CG.cyoaTotals(sheet, { origin: "Outsider", difficulty: "Skitter", powers: [], perks: [], complications: [{ name: "Marked", times: 9 }] });
  ok(t3.budget === 3, "totals: times clamp to max (3)");
  const t4 = CG.cyoaTotals(sheet, { origin: "Outsider", difficulty: "Skitter", powers: ["Memory Deal"], perks: [], complications: [] });
  ok(t4.left === -2, "totals: over-budget goes negative");
  const t5 = CG.cyoaTotals(sheet, {});
  ok(t5.budget === 0 && t5.spent === 0, "totals: empty picks → zero");
}

// ---------------------------------------------------------------- CYOA system-prompt injection

{
  const sheet = CG.parseScenarioCyoa(JSON.stringify(SHEET));
  const picks = { origin: "Outsider", difficulty: "Standard", powers: ["Memory Deal"], perks: ["Blank", "Fresh Face"], complications: [{ name: "Marked", times: 2 }] };
  const chat = {
    universe: "A floating casino.", cyoa: { sheet, picks },
    narrationMode: false, settings: { emotions: false }, messages: [], activated: [], emotions: {},
  };
  const sys = P.buildSystem(chat, [], null, []);
  ok(sys.includes("## CYOA build (the player's chosen setup)"), "system: cyoa build block");
  ok(sys.includes("Conflict is inevitable"), "system: premise injected");
  ok(sys.includes("Origin — Outsider: Dropped onto the gangway"), "system: origin line");
  ok(sys.includes("Difficulty — Standard"), "system: difficulty line");
  ok(sys.includes("- Memory Deal: Trade memories like chips"), "system: purchased power");
  ok(!sys.includes("Tide Sense"), "system: unpurchased power excluded");
  ok(sys.includes("- Blank: Thinkers cannot read you") && sys.includes("- Fresh Face"), "system: purchased perks");
  ok(!sys.includes("Old Hands"), "system: unpurchased perk excluded");
  ok(sys.includes("- Marked ×2: A faction takes your arrival personally"), "system: complication with repeat count");
  ok(sys.includes("Victory condition: Survive ten years and go home"), "system: origin victory");
  ok(sys.includes("Unspent points: 4"), "system: leftover points announced");
  ok(sys.includes("spend them mid-story"), "system: mid-story spend guidance");
  const spent = { ...chat, cyoa: { sheet, picks: { ...picks, powers: ["Memory Deal", "Tide Sense", "House Credit"] } } };
  ok(!P.buildSystem(spent, [], null, []).includes("Unspent points"), "system: fully spent → no unspent line");
  ok(sys.includes("never nerf or ignore them"), "system: powers honored");
  ok(sys.includes("MUST drive the story on their stated schedule"), "system: complications are real threats");
  const bare = { ...chat, cyoa: null };
  ok(!P.buildSystem(bare, [], null, []).includes("CYOA build"), "system: no cyoa → no block");
  const noOrigin = { ...chat, cyoa: { sheet, picks: { ...picks, origin: "" } } };
  ok(!P.buildSystem(noOrigin, [], null, []).includes("CYOA build"), "system: no origin picked → no block");
}

// ---------------------------------------------------------------- bigger cast + per-character options

{
  const six = CG.buildScenarioMessages("x", { charCount: 6 }, [], []);
  ok(six[1].content.includes("EXACTLY 6 CHARACTERS"), "cast: six characters supported");
  const over = CG.parseScenario(JSON.stringify({
    ...SCENARIO,
    characters: Array.from({ length: 9 }, (_, i) => ({ name: "N" + i, role: "r", concept: "c" })),
  }), 9);
  ok(over.characters.length === 6, "cast: parse clamps at 6");
  const opts = {
    charCount: 3,
    charOpts: [
      { toUser: "rival", toWorld: "faction member", hint: "a smuggler with a conscience" },
      { toUser: "", toWorld: "rebel / outcast", hint: "" },
      { toUser: "mentor", toWorld: "", hint: "" },
    ],
  };
  const msgs = CG.buildScenarioMessages("x", opts, [], []);
  ok(msgs[1].content.includes("PER-CHARACTER REQUIREMENTS"), "cast: per-slot block present");
  ok(msgs[1].content.includes("Character 1 (the primary): relationship to the user: rival; place in the world: faction member; the user's hint for them: a smuggler with a conscience."), "cast: slot 1 full requirements");
  ok(msgs[1].content.includes("Character 2: place in the world: rebel / outcast."), "cast: slot 2 partial (no toUser/hint)");
  ok(msgs[1].content.includes("Character 3: relationship to the user: mentor."), "cast: slot 3 toUser only");
  ok(msgs[1].content.includes('"toUser"') && msgs[1].content.includes('"toWorld"'), "cast: brief schema reports relationships");
  const none = CG.buildScenarioMessages("x", { charCount: 2, charOpts: [{}, {}] }, [], []);
  ok(!none[1].content.includes("PER-CHARACTER REQUIREMENTS"), "cast: all-any opts → no block");
  const zero = CG.buildScenarioMessages("x", { charCount: 0, charOpts: [{ toUser: "rival" }] }, [], []);
  ok(!zero[1].content.includes("PER-CHARACTER REQUIREMENTS"), "cast: charCount 0 → no block");
}

{
  const reply = JSON.stringify({
    ...SCENARIO,
    characters: [
      { name: "Vessa", role: "croupier", toUser: "rival", toWorld: "House enforcer", concept: "She deals memories." },
      { name: "Mol", role: "security", toUser: "", toWorld: "", concept: "He keeps the peace." },
    ],
  });
  const s = CG.parseScenario(reply, 2);
  ok(s.characters[0].toUser === "rival" && s.characters[0].toWorld === "House enforcer", "cast: brief relationships parsed");
  ok(s.characters[1].toUser === "" && s.characters[1].toWorld === "", "cast: missing relationships → empty");
  const long = CG.parseScenario(JSON.stringify({
    ...SCENARIO,
    characters: [{ name: "V", role: "r", toUser: "u".repeat(400), toWorld: "w".repeat(600), concept: "c" }],
  }), 1);
  ok(long.characters[0].toUser.length === 200 && long.characters[0].toWorld.length === 300, "cast: relationship caps");
  const primary = CG.buildScenarioCharMessages(s.characters[0], s, { personaName: "Rin", primary: true }, []);
  ok(primary[1].content.includes("Their relationship to the user (Rin): rival"), "cast: char prompt toUser grounded");
  ok(primary[1].content.includes("Their place in the world: House enforcer"), "cast: char prompt toWorld grounded");
  const bare = CG.buildScenarioCharMessages(s.characters[1], s, { primary: false }, []);
  ok(!bare[1].content.includes("Their relationship to the user") && !bare[1].content.includes("Their place in the world"), "cast: empty relationships → no injection");
}

// ---------------------------------------------------------------- chaos gacha

{
  ok(CG.GACHA_TIERS.length === 9, "gacha: nine rarity tiers");
  ok(Math.abs(CG.GACHA_TIERS.reduce((s, t) => s + t.weight, 0) - 100) < 1e-9, "gacha: weights sum to 100");
  ok(new Set(CG.GACHA_TIERS.map((t) => t.name)).size === 9, "gacha: unique tier names");
  ok(CG.GACHA_TIERS.every((t) => /^#[0-9a-f]{6}$/i.test(t.color) && t.level), "gacha: every tier has a color + level guidance");
  ok(CG.GACHA_TIERS[0].name === "Common" && CG.GACHA_TIERS[8].name === "Divine", "gacha: ladder Common → Divine");
  ok(CG.GACHA_SLOTS.map((s) => s.key).join(",") === "setting,power,trait,item,companion,curse", "gacha: six slots in order");
  ok(CG.GACHA_SLOTS.find((s) => s.key === "curse").kind === "curse", "gacha: curse kind");
  ok(CG.GACHA_SLOTS.filter((s) => s.kind === "boon").length === 4, "gacha: four boons");
}

{
  ok(CG.rollGachaTier(() => 0) === 0, "roll: rng 0 → Common");
  ok(CG.rollGachaTier(() => 0.999999) === 8, "roll: rng ~1 → Divine");
  ok(CG.rollGachaTier(() => 0.3) === 1, "roll: Common/Uncommon boundary → Uncommon");
  const seq = [0.0, 0.999999]; let i = 0;
  const rng = () => seq[i++ % 2];
  ok(CG.rollGachaTier(rng, true, "boon") === 8, "advantage: boon keeps the higher");
  i = 0; ok(CG.rollGachaTier(rng, true, "world") === 8, "advantage: world keeps the higher");
  i = 0; ok(CG.rollGachaTier(rng, true, "curse") === 0, "advantage: curse keeps the milder");
  let n = 0; CG.rollGachaTier(() => { n++; return 0.5; }, false);
  ok(n === 1, "roll: no advantage → one draw");
  n = 0; CG.rollGachaTier(() => { n++; return 0.5; }, true);
  ok(n === 2, "roll: advantage → two draws");
  const rolls = CG.rollGachaTiers({ rng: () => 0 });
  ok(rolls.length === 6 && rolls.every((r) => r.tier === 0), "pull: every slot rolled");
  ok(rolls.map((r) => r.slot).join(",") === CG.GACHA_SLOTS.map((s) => s.key).join(","), "pull: slot order preserved");
}

const GACHA_REPLY = {
  setting: { name: "The Salt Meridian", genre: "Weird west", tone: "Sun-bleached dread", description: "A desert rail network where the trains run on owed favors." },
  power: { name: "Debt-sight", description: "See what anyone owes and to whom; call in one small debt a day." },
  trait: { name: "Unshakeable calm", description: "Never panics; hands stay steady under gunfire." },
  item: { name: "The Ledger Pistol", description: "A revolver that fires collected debts; each shot spends a favor owed to the bearer." },
  companion: { name: "Marisol Vane", description: "A former debt-collector bound to the bearer by an unpaid contract; dry, precise, lethal with a rifle." },
  curse: { name: "The Auditor Cometh", description: "Every seventh day an Auditor arrives to collect a debt the bearer cannot pay; failure costs a memory." },
};
const GACHA_ROLLS = [
  { slot: "setting", tier: 2 }, { slot: "power", tier: 5 }, { slot: "trait", tier: 0 },
  { slot: "item", tier: 3 }, { slot: "companion", tier: 1 }, { slot: "curse", tier: 4 },
];

{
  const msgs = CG.buildGachaMessages(GACHA_ROLLS, { idea: "rails and debts", personaName: "Rin" });
  ok(msgs.length === 2 && msgs[0].role === "system", "gacha prompt: system + user");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "gacha prompt: JSON only");
  ok(msgs[0].content.includes("pronounceable"), "gacha prompt: NAME_RULE");
  ok(msgs[0].content.includes("do NOT assume any specific franchise"), "gacha prompt: generic, no franchise");
  ok(msgs[1].content.includes("THE ROLLED CARDS"), "gacha prompt: rolled-card list");
  for (const r of GACHA_ROLLS) {
    const t = CG.GACHA_TIERS[r.tier];
    ok(msgs[1].content.includes(`${t.name}: ${t.level}`), `gacha prompt: ${r.slot} tier guidance`);
  }
  ok(msgs[1].content.includes("SEVERITY Epic"), "gacha prompt: curse labeled severity");
  ok(msgs[1].content.includes("rails and debts"), "gacha prompt: idea woven in");
  ok(msgs[1].content.includes("The player character is Rin"), "gacha prompt: persona");
  for (const sl of CG.GACHA_SLOTS) ok(msgs[1].content.includes(`"${sl.key}"`), `gacha schema has ${sl.key}`);
  ok(msgs[1].content.includes('"genre"') && msgs[1].content.includes('"tone"'), "gacha schema: setting genre/tone");
  const forced = CG.buildGachaMessages(GACHA_ROLLS, { genre: "Noir", tone: "Gritty" });
  ok(forced[1].content.includes("GENRE: Noir") && forced[1].content.includes("TONE: Gritty"), "gacha prompt: explicit genre/tone requirements");
  const bare = CG.buildGachaMessages(GACHA_ROLLS, {});
  ok(!bare[1].content.includes("extra direction") && !bare[1].content.includes("GENRE:"), "gacha prompt: no idea/genre → no blocks");
}

{
  const p = CG.parseGacha(JSON.stringify(GACHA_REPLY), GACHA_ROLLS);
  ok(p.cards.length === 6 && !p.partial, "gacha parse: six cards, complete");
  ok(p.cards.map((c) => c.slot).join(",") === "setting,power,trait,item,companion,curse", "gacha parse: slot order");
  for (let i = 0; i < 6; i++) ok(p.cards[i].tier === GACHA_ROLLS[i].tier, `gacha parse: ${GACHA_ROLLS[i].slot} tier from the client roll`);
  ok(p.cards[0].genre === "Weird west" && p.cards[0].tone === "Sun-bleached dread", "gacha parse: setting genre/tone");
  ok(p.cards[1].name === "Debt-sight", "gacha parse: card name");
  const drifted = CG.parseGacha(JSON.stringify({ ...GACHA_REPLY, power: { ...GACHA_REPLY.power, tier: 0 } }), GACHA_ROLLS);
  ok(drifted.cards[1].tier === 5, "gacha parse: client roll wins over model tier drift");
  const fenced = CG.parseGacha("```json\n" + JSON.stringify(GACHA_REPLY) + "\n```", GACHA_ROLLS);
  ok(fenced.cards.length === 6, "gacha parse: code fences tolerated");
  const pre = CG.parseGacha("Here are your cards:\n" + JSON.stringify(GACHA_REPLY), GACHA_ROLLS);
  ok(pre.cards.length === 6, "gacha parse: preamble tolerated");
  const long = CG.parseGacha(JSON.stringify({
    ...GACHA_REPLY,
    power: { name: "n".repeat(200), description: "d".repeat(5000) },
    setting: { ...GACHA_REPLY.setting, genre: "g".repeat(200), tone: "t".repeat(400) },
  }), GACHA_ROLLS);
  ok(long.cards.find((c) => c.slot === "power").name.length === 100, "gacha parse: name cap 100");
  ok(long.cards.find((c) => c.slot === "power").description.length === 3000, "gacha parse: description cap 3000");
  ok(long.cards[0].genre.length === 100 && long.cards[0].tone.length === 200, "gacha parse: genre/tone caps");
}

{
  const noCurse = CG.parseGacha(JSON.stringify({ ...GACHA_REPLY, curse: undefined }), GACHA_ROLLS);
  ok(noCurse.cards.length === 5 && noCurse.partial, "gacha parse: missing curse → partial, keeps the rest");
  let threw = false;
  try { CG.parseGacha(JSON.stringify({ ...GACHA_REPLY, setting: undefined }), GACHA_ROLLS); } catch { threw = true; }
  ok(threw, "gacha parse: missing setting → throws");
  threw = false;
  try { CG.parseGacha(JSON.stringify({ ...GACHA_REPLY, power: undefined }), GACHA_ROLLS); } catch { threw = true; }
  ok(threw, "gacha parse: missing power → throws");
  threw = false;
  try { CG.parseGacha("no json here", GACHA_ROLLS); } catch { threw = true; }
  ok(threw, "gacha parse: no JSON → throws");
  // Truncated mid-curse: the five complete cards salvage.
  const full = JSON.stringify(GACHA_REPLY);
  const cut = full.slice(0, full.indexOf('"curse"') + 40);
  const salv = CG.parseGacha(cut, GACHA_ROLLS);
  ok(salv.partial && salv.cards.length === 5, "gacha parse: truncation salvages complete cards");
  ok(salv.cards.every((c) => c.slot !== "curse"), "gacha parse: incomplete curse dropped");
  // Unescaped inner quotes (Muse-style) repaired by sanitizeJson.
  const inner = JSON.stringify(GACHA_REPLY).replace("call in one small debt a day.", 'call in one small debt a day — the mark says "please, no" and you answer "too late".');
  const rep = CG.parseGacha(inner, GACHA_ROLLS);
  ok(rep.cards.find((c) => c.slot === "power").description.includes('"please, no"'), "gacha parse: inner-quote repair");
}

{
  const cards = CG.parseGacha(JSON.stringify(GACHA_REPLY), GACHA_ROLLS).cards;
  const rolls = GACHA_ROLLS.map((r) => r.slot === "item" ? { slot: "item", tier: 7 } : r);
  const msgs = CG.buildGachaRerollMessages("item", rolls, cards, {});
  ok(msgs[0].content.includes("ONLY a single JSON object"), "reroll prompt: JSON only");
  ok(msgs[1].content.includes("REROLL ONE CARD: Item (item)"), "reroll prompt: slot named");
  ok(msgs[1].content.includes("rarity Mythical"), "reroll prompt: new tier guidance");
  ok(msgs[1].content.includes("The Salt Meridian") && msgs[1].content.includes("Marisol Vane"), "reroll prompt: other cards as context");
  ok(!msgs[1].content.includes("The Ledger Pistol"), "reroll prompt: old card not in context");
  ok(msgs[1].content.includes("the Setting stays as it is"), "reroll prompt: setting fixed for non-setting rerolls");
  const setMsgs = CG.buildGachaRerollMessages("setting", rolls, cards, {});
  ok(!setMsgs[1].content.includes("the Setting stays as it is"), "reroll prompt: setting reroll has no fixed-setting clause");
  ok(setMsgs[1].content.includes('"genre"'), "reroll schema: setting keeps genre/tone");
  let threw = false;
  try { CG.buildGachaRerollMessages("bogus", rolls, cards, {}); } catch { threw = true; }
  ok(threw, "reroll prompt: unknown slot throws");
  const card = CG.parseGachaCard(JSON.stringify({ name: "The Sun-Coin", description: "A coin that pays any debt once, then burns the payer's name off every ledger." }), "item", 7);
  ok(card.slot === "item" && card.tier === 7 && card.name === "The Sun-Coin", "reroll parse: card + client tier");
  const fenced = CG.parseGachaCard("```json\n" + JSON.stringify({ name: "X", description: "Y" }) + "\n```", "trait", 0);
  ok(fenced.name === "X" && fenced.tier === 0, "reroll parse: fences tolerated");
  const trunc = CG.parseGachaCard('{"name": "Half Card", "description": "A complete description.", "extra": "unterminated', "power", 2);
  ok(trunc.name === "Half Card" && trunc.tier === 2, "reroll parse: truncated reply salvages complete fields");
  threw = false;
  try { CG.parseGachaCard(JSON.stringify({ name: "", description: "d" }), "item", 1); } catch { threw = true; }
  ok(threw, "reroll parse: empty name throws");
  threw = false;
  try { CG.parseGachaCard(JSON.stringify({ name: "n", description: "d" }), "bogus", 1); } catch { threw = true; }
  ok(threw, "reroll parse: unknown slot throws");
}

{
  const cards = CG.parseGacha(JSON.stringify(GACHA_REPLY), GACHA_ROLLS).cards;
  const msgs = CG.buildScenarioMessages("", { charCount: 2, gacha: cards }, [], []);
  ok(msgs[1].content.includes("CHAOS GACHA PULL"), "scenario+gacha: pull block present");
  ok(msgs[1].content.includes("MANDATORY core elements"), "scenario+gacha: cards mandatory");
  ok(msgs[1].content.includes("the CHAOS GACHA PULL below is the seed"), "scenario+gacha: no idea → pull is the seed");
  for (const c of cards) ok(msgs[1].content.includes(c.name), `scenario+gacha: card ${c.slot} injected`);
  ok(msgs[1].content.includes("one cast brief must BE the companion"), "scenario+gacha: companion becomes a cast brief");
  ok(msgs[1].content.includes("MUST drive the plot"), "scenario+gacha: curse drives the plot");
  ok(msgs[1].content.includes("never nerf or ignore them"), "scenario+gacha: boons never nerfed");
  const zero = CG.buildScenarioMessages("", { charCount: 0, gacha: cards }, [], []);
  ok(zero[1].content.includes("introduce it in the opening narration"), "scenario+gacha: charCount 0 → companion in narration");
  const both = CG.buildScenarioMessages("a heist on the salt rails", { charCount: 2, gacha: cards }, [], []);
  ok(both[1].content.includes("The user's scenario idea (build on it faithfully): a heist on the salt rails"), "scenario+gacha: idea kept alongside the pull");
  ok(both[1].content.includes("CHAOS GACHA PULL"), "scenario+gacha: idea + pull coexist");
  const forced = CG.buildScenarioMessages("", { charCount: 2, genre: "Noir", gacha: cards }, [], []);
  ok(forced[1].content.includes("the user's explicit choice wins"), "scenario+gacha: explicit genre wins over the Setting");
  const noGenre = CG.buildScenarioMessages("", { charCount: 2, gacha: cards }, [], []);
  ok(!noGenre[1].content.includes("the user's explicit choice wins"), "scenario+gacha: no explicit genre → no override clause");
  const legacy = CG.buildScenarioMessages("x", { charCount: 2 }, [], []);
  ok(!legacy[1].content.includes("CHAOS GACHA"), "scenario: no gacha → no pull block (legacy unchanged)");
  const lines = CG.gachaCardLines(cards);
  ok(lines.length === 6 && lines[0].includes("Setting (rarity: Rare) [Weird west · Sun-bleached dread]"), "gachaCardLines: setting line with genre/tone");
  ok(lines[5].includes("Curse (severity: Epic)"), "gachaCardLines: curse labeled severity");
}

{
  const cards = CG.parseGacha(JSON.stringify(GACHA_REPLY), GACHA_ROLLS).cards;
  const scenario = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const msgs = CG.buildScenarioCyoaMessages(scenario, "", { gacha: cards });
  ok(msgs[1].content.includes("CHAOS GACHA PULL (the player's rolled setup"), "cyoa+gacha: grounding block");
  ok(msgs[1].content.includes("MUST include the rolled Power"), "cyoa+gacha: rolled power required");
  ok(msgs[1].content.includes("rolled Trait and the rolled Item"), "cyoa+gacha: trait + item as perks");
  ok(msgs[1].content.includes("MUST include the rolled Curse"), "cyoa+gacha: curse as complication");
  ok(msgs[1].content.includes("Debt-sight") && msgs[1].content.includes("The Auditor Cometh"), "cyoa+gacha: card names injected");
  const legacy = CG.buildScenarioCyoaMessages(scenario, "", {});
  ok(!legacy[1].content.includes("CHAOS GACHA"), "cyoa: no gacha → no grounding (legacy unchanged)");
}

{
  const cards = CG.parseGacha(JSON.stringify(GACHA_REPLY), GACHA_ROLLS).cards;
  const chat = store.newChatRecord("ns", { gacha: { cards, advantage: true, pulledAt: 1 } });
  ok(chat.gacha && chat.gacha.cards.length === 6, "store: gacha field persisted");
  ok(store.newChatRecord("ns", {}).gacha === null, "store: gacha defaults null");
  const sys = P.buildSystem(chat, [], null, []);
  ok(sys.includes("## Chaos Gacha pull (the rolled setup)"), "prompt: gacha block emitted");
  ok(sys.includes("Debt-sight") && sys.includes("The Auditor Cometh"), "prompt: cards in the block");
  ok(sys.includes("never nerf or ignore them"), "prompt: never-nerf rule");
  ok(sys.includes("The Curse is an active threat"), "prompt: curse rule");
  const plain = P.buildSystem(store.newChatRecord("ns", {}), [], null, []);
  ok(!plain.includes("Chaos Gacha"), "prompt: no gacha → no block");
  const empty = P.buildSystem(store.newChatRecord("ns", { gacha: { cards: [] } }), [], null, []);
  ok(!empty.includes("Chaos Gacha"), "prompt: empty cards → no block");
  const macroChat = store.newChatRecord("ns", {
    gacha: { cards: [{ slot: "power", name: "Echo", tier: 1, description: "Copies one voice {{user}} heard today." }] },
  });
  const macroSys = P.buildSystem(macroChat, [], { name: "Rin", description: "" }, []);
  ok(macroSys.includes("Copies one voice Rin heard today."), "prompt: gacha descriptions macro-substituted");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
