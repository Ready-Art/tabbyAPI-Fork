// Scenario Builder guards (Roleplay Chat /chat) — pure Node, no browser.
// Scenario prompt/parse (incl. truncation salvage), world-detail pass
// (timeline + factions), grounded lorebook + character prompts, and the
// system-prompt injection of chat.world. Run: node tests/test_scenario.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";
import * as P from "../endpoints/web/static/chat/prompt.js";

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

// ---------------------------------------------------------------- CYOA prompt

const CYOA = {
  premise: "Steal the debt ledger before the audit reaches the user's table.",
  acts: [
    { title: "The Green Table", situation: "Vessa deals the user in while Mol watches from the rail.", choices: [
      { label: "Bet a memory to buy Vessa's trust", outcome: "Vessa slips the user a key; the House logs the debt." },
      { label: "Accuse Mol of cheating", outcome: "Mol laughs it off but marks the user; security tightens." },
    ] },
    { title: "Below Deck", situation: "The ledger room floods at high tide; the Tidewardens dive it for salvage.", choices: [
      { label: "Dive with the Tidewardens", outcome: "They share the ledger's location — for a cut." },
      { label: "Bribe the dock guild", outcome: "The guild drains the room, but the House notices the favor." },
    ] },
  ],
  endings: [
    { name: "Clean Hands", condition: "Trusted Vessa and paid the guild", description: "The ledger burns; the user walks free with a new name." },
    { name: "House Property", condition: "Betrayed either faction", description: "The audit finds the user; the debt is collected in memories." },
  ],
};

{
  const s = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  s.world = { genre: s.genre, tone: s.tone, timeline: WORLD.timeline, factions: WORLD.factions };
  const msgs = CG.buildScenarioCyoaMessages(s, "a heist on a floating casino", { personaName: "Rin" });
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "cyoa: system + user");
  ok(msgs[0].content.includes("ALREADY-DEFINED scenario"), "cyoa: grounded system");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "cyoa: JSON only");
  ok(msgs[1].content.includes("The Drowned Casino"), "cyoa: title injected");
  ok(msgs[1].content.includes(s.universe), "cyoa: universe injected");
  ok(msgs[1].content.includes("Vessa — croupier"), "cyoa: cast injected");
  ok(msgs[1].content.includes("The House (criminal syndicate)"), "cyoa: factions injected");
  ok(msgs[1].content.includes("The sea rose and drowned the coast."), "cyoa: timeline injected");
  ok(msgs[1].content.includes("The user plays Rin"), "cyoa: persona injected");
  ok(msgs[1].content.includes("never decisions already made"), "cyoa: choices are options, not outcomes");
  ok(msgs[1].content.includes('"premise"') && msgs[1].content.includes('"acts"') && msgs[1].content.includes('"endings"'), "cyoa: schema fields");
  ok(msgs[1].content.includes("3-5 acts, in story order"), "cyoa: act count guidance");
  ok(msgs[1].content.includes("No fake choices"), "cyoa: real-consequence rule");
  ok(msgs[1].content.includes("Diamond structure"), "cyoa: reconvergence rule");
  ok(msgs[1].content.includes("2-4 endings"), "cyoa: ending guidance");
  ok(msgs[1].content.includes("first act must follow naturally"), "cyoa: entry point rule");
  const bare = CG.parseScenario(JSON.stringify(SCENARIO), 2);
  const noWorld = CG.buildScenarioCyoaMessages(bare, "", {});
  ok(!noWorld[1].content.includes("FACTIONS") && !noWorld[1].content.includes("WORLD TIMELINE"), "cyoa: no world → no injection");
  ok(!noWorld[1].content.includes("The user plays"), "cyoa: no persona → no persona block");
}

// ---------------------------------------------------------------- CYOA parse

{
  const c = CG.parseScenarioCyoa(JSON.stringify(CYOA));
  ok(c.acts.length === 2 && c.endings.length === 2, "cyoa: counts parsed");
  ok(c.premise.includes("debt ledger"), "cyoa: premise parsed");
  ok(c.acts[0].choices.length === 2 && c.acts[0].choices[0].outcome.includes("key"), "cyoa: choices parsed");
  ok(c.endings[0].condition.includes("Vessa"), "cyoa: ending condition parsed");
  ok(!c.partial, "cyoa: complete reply not partial");
  const fenced = "```json\n" + JSON.stringify(CYOA) + "\n```";
  ok(CG.parseScenarioCyoa(fenced).acts.length === 2, "cyoa: code fences tolerated");
  const capped = CG.parseScenarioCyoa(JSON.stringify({
    premise: "x",
    acts: Array.from({ length: 12 }, (_, i) => ({ title: "A" + i, situation: "s", choices: Array.from({ length: 6 }, (_, j) => ({ label: "c" + j, outcome: "o" })) })),
    endings: Array.from({ length: 9 }, (_, i) => ({ name: "E" + i, condition: "c", description: "d" })),
  }));
  ok(capped.acts.length === 8 && capped.acts[0].choices.length === 4 && capped.endings.length === 6, "cyoa: caps");
  const filtered = CG.parseScenarioCyoa(JSON.stringify({
    premise: "", acts: [
      { title: "No choices", situation: "s", choices: [] },
      { title: "No situation", situation: "", choices: [{ label: "x", outcome: "" }] },
      { title: "Good", situation: "s", choices: [{ label: "", outcome: "" }, { label: "real", outcome: "" }] },
    ], endings: [{ name: "", condition: "", description: "" }],
  }));
  ok(filtered.acts.length === 1 && filtered.acts[0].title === "Good" && filtered.endings.length === 0, "cyoa: unusable acts/endings filtered");
  let threw = false;
  try { CG.parseScenarioCyoa(JSON.stringify({ premise: "x", acts: [], endings: [] })); } catch { threw = true; }
  ok(threw, "cyoa: no acts → throws");
  threw = false;
  try { CG.parseScenarioCyoa("no json"); } catch { threw = true; }
  ok(threw, "cyoa: no JSON → throws");
}

// Truncation salvage: cut inside the SECOND act so the first is complete.
{
  const full = JSON.stringify(CYOA);
  const cut = full.slice(0, full.indexOf('"Below Deck"') + 5);
  const c = CG.parseScenarioCyoa(cut);
  ok(c.partial === true, "cyoa: truncated reply flagged partial");
  ok(c.acts.length === 1 && c.acts[0].title === "The Green Table", "cyoa: salvage recovers complete acts only");
  ok(c.acts[0].choices.length === 2, "cyoa: salvaged act keeps its nested choices");
}

// ---------------------------------------------------------------- CYOA system-prompt injection

{
  const chat = {
    universe: "A floating casino.", cyoa: CYOA,
    narrationMode: false, settings: { emotions: false }, messages: [], activated: [], emotions: {},
  };
  const sys = P.buildSystem(chat, [], null, []);
  ok(sys.includes("## Adventure structure (choose your own adventure)"), "system: adventure block");
  ok(sys.includes("Premise: Steal the debt ledger"), "system: premise line");
  ok(sys.includes("1. The Green Table — Vessa deals"), "system: numbered acts");
  ok(sys.includes("   - Bet a memory to buy Vessa's trust → Vessa slips the user a key"), "system: choice → outcome lines");
  ok(sys.includes("Endings:") && sys.includes("- Clean Hands (Trusted Vessa and paid the guild)"), "system: endings");
  ok(sys.includes("never as a numbered meta menu"), "system: natural-presentation rule");
  ok(sys.includes("map improvised actions to the closest branch"), "system: improv rule");
  ok(sys.includes("Never choose for the user"), "system: user-agency rule");
  const bare = { ...chat, cyoa: null };
  ok(!P.buildSystem(bare, [], null, []).includes("Adventure structure"), "system: no cyoa → no block");
  const empty = { ...chat, cyoa: { premise: "", acts: [], endings: [] } };
  ok(!P.buildSystem(empty, [], null, []).includes("Adventure structure"), "system: empty cyoa → no block");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
