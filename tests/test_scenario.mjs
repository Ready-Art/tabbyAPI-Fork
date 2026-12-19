// Scenario Builder guards (Roleplay Chat /chat) — pure Node, no browser.
// Scenario prompt/parse (incl. truncation salvage), grounded lorebook + character
// prompts. Run: node tests/test_scenario.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";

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

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
