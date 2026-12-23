// Generate Character guards (Roleplay Chat /chat) — pure Node, no browser.
// Uniqueness engine: random mandatory seed, avoid-list injection, robust JSON
// parsing. Run: node tests/test_chargen.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- name uniqueness

{
  const names = new Set();
  for (let i = 0; i < 500; i++) names.add(CG.randomName());
  ok(names.size > 450, `500 random names mostly distinct (got ${names.size})`);
  const n = CG.randomName();
  ok(n.length >= 3 && n[0] === n[0].toUpperCase(), "name capitalized, non-trivial");
  ok(!/^(Elara|Kael|Lyra|Thorne|Seraphina)$/.test(n), "not a stock fantasy name");
  // Names must be plausible people: curated first + surname, never syllable mashups.
  let allPlausible = true, allHaveVowels = true;
  for (let i = 0; i < 500; i++) {
    const nm = CG.randomName();
    if (!/^[A-Z][a-z]* [A-Z][a-z]*$/.test(nm)) allPlausible = false;
    if (!/[aeiou]/.test(nm.split(" ")[0]) || !/[aeiou]/.test(nm.split(" ")[1])) allHaveVowels = false;
  }
  ok(allPlausible, "every name is a capitalized first + surname pair (no gibberish syllables)");
  ok(allHaveVowels, "every name part contains vowels (pronounceable)");
}

// ---------------------------------------------------------------- seed

{
  const s = CG.drawSeed();
  for (const k of ["name", "archetype", "twist", "object", "habit", "fear", "secret", "voice", "setting", "flaw", "motivation", "appearance"]) {
    ok(typeof s[k] === "string" && s[k].length > 0, `seed has ${k}`);
  }
  const a = CG.drawSeed(), b = CG.drawSeed();
  ok(JSON.stringify(a) !== JSON.stringify(b), "two seeds differ");
  const si = CG.randomSeedInt();
  ok(Number.isInteger(si) && si >= 0 && si < 2147483647, "sampling seed int in range");
}

// ---------------------------------------------------------------- requested names

{
  ok(CG.extractRequestedName("generate a character named Mara Voss who is a genius") === "Mara Voss", "named X Y extracted");
  ok(CG.extractRequestedName("his name is Tomas") === "Tomas", "name is X extracted");
  ok(CG.extractRequestedName("called Joon") === "Joon", "called X extracted");
  ok(CG.extractRequestedName("Mara Voss, a genius with a reason") === "Mara Voss", "leading name extracted");
  ok(CG.extractRequestedName("a grumpy dwarf") === null, "no name in idea → null (random seed)");
  ok(CG.extractRequestedName("a genius with a reason") === null, "no capitalised name → null");
  const forced = CG.parseGenCharacter(JSON.stringify({ name: "Drifted", description: "x" }), "Mara Voss");
  ok(forced.name === "Mara Voss", "parseGenCharacter forces the requested/seed name");
  ok(CG.parseGenPersona(JSON.stringify({ name: "Drifted", description: "x" }), "Mara Voss").name === "Mara Voss", "parseGenPersona forces the requested/seed name");
  // The model's invented name is rewritten through the content fields too,
  // not just the name field — otherwise the card says one name and the
  // prose says another.
  const drifted = CG.parseGenCharacter(JSON.stringify({
    name: "Zed Karr", description: "Zed Karr is a genius. Zed's workshop is famous.",
    firstMessage: "**Zed Karr**: \"Welcome, Zed Karr here.\"", exampleDialogue: "Zed: hi.",
  }), "Mara Voss");
  ok(drifted.description === "Mara Voss is a genius. Mara Voss's workshop is famous.", "drifted name rewritten in description");
  ok(drifted.firstMessage === "**Mara Voss**: \"Welcome, Mara Voss here.\"", "drifted name rewritten in firstMessage");
  ok(drifted.exampleDialogue === "Mara Voss: hi.", "drifted name rewritten in exampleDialogue");
  const pDrifted = CG.parseGenPersona(JSON.stringify({ name: "Zed Karr", description: "Zed Karr works the docks." }), "Mara Voss");
  ok(pDrifted.description === "Mara Voss works the docks.", "drifted name rewritten in persona description");
  // Idea path drops identity-level random draws (archetype/twist) so a
  // letter/mission twist cannot hijack the requested concept.
  const seed2 = CG.drawSeed();
  const ideaMsgs = CG.buildGenMessages("a genius with a reason", seed2, []);
  ok(!ideaMsgs[1].content.includes(seed2.twist), "idea path drops random twist");
  ok(!ideaMsgs[1].content.includes(seed2.archetype), "idea path drops random archetype");
  ok(ideaMsgs[1].content.includes("Do not invent a mission"), "idea path forbids inventing missions/letters");
  const noIdeaMsgs = CG.buildGenMessages("", seed2, []);
  ok(noIdeaMsgs[1].content.includes(seed2.twist), "no-idea path keeps the twist");
}

// ---------------------------------------------------------------- prompt

{
  const seed = CG.drawSeed();
  const msgs = CG.buildGenMessages("a grumpy dwarf", seed, ["Elara — a mysterious healer", "Kael — a brooding warrior"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "system + user messages");
  ok(msgs[1].content.includes(`use exactly "${seed.name}"`), "mandatory name injected");
  ok(msgs[1].content.includes(seed.object) && msgs[1].content.includes(seed.secret), "mandatory details injected");
  ok(msgs[1].content.includes("a grumpy dwarf"), "user idea included");
  ok(msgs[1].content.includes("AVOID") && msgs[1].content.includes("Elara — a mysterious healer"), "avoid-list injected");
  ok(msgs[1].content.includes('"innerPersonality"'), "schema requests innerPersonality");
  ok(msgs[1].content.includes('"backstory"'), "schema requests backstory");
  ok(msgs[1].content.includes('"speechStyle"'), "schema requests speechStyle");
  ok(msgs[1].content.includes('"relationships"'), "schema requests relationships");
  ok(msgs[1].content.includes("150-300 words"), "firstMessage length guidance");
  ok(msgs[1].content.includes("4-6 short <START> exchanges"), "exampleDialogue range guidance");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "system demands JSON only");
  ok(msgs[0].content.includes("pronounceable") && msgs[0].content.includes("never random letter strings"), "system demands plausible invented names");
  ok(msgs[1].content.startsWith("CORE CONCEPT (mandatory"), "idea-first: core concept leads the prompt");
  ok(msgs[1].content.indexOf("a grumpy dwarf") < msgs[1].content.indexOf(seed.object), "idea precedes the random flavor details");
  ok(msgs[1].content.includes("FLAVOR DETAILS") && msgs[1].content.includes("adapt or drop"), "flavor details may yield to the idea");
  ok(msgs[0].content.includes("CORE CONCEPT is mandatory"), "system makes the idea mandatory");
  ok(!msgs[1].content.includes("REQUIRED ELEMENTS"), "idea path drops the mandatory-seed framing");
  ok(msgs[1].content.includes("grounded FIRST in the core concept"), "description schema grounded in the idea");
  const noIdea = CG.buildGenMessages("", seed, []);
  ok(noIdea[1].content.includes("invent freely"), "empty idea → invent freely");
  ok(!noIdea[1].content.includes("AVOID"), "empty avoid-list → no AVOID block");
  ok(noIdea[1].content.includes("REQUIRED ELEMENTS (incorporate ALL of them, naturally)"), "no-idea path keeps the mandatory-seed engine");
  ok(noIdea[0].content.includes("always incorporate the REQUIRED elements exactly"), "no-idea system unchanged");
  ok(noIdea[0].content.includes("pronounceable"), "no-idea system demands plausible invented names");
  ok(!noIdea[1].content.includes("CORE CONCEPT"), "no-idea path has no core-concept block");
}

// ---------------------------------------------------------------- parse

{
  const good = JSON.stringify({
    name: "Vexmora", description: "A tide watcher who keeps a stopped music box.",
    personality: "Clipped and dry.", innerPersonality: "Afraid of being forgotten.",
    appearance: "Weathered hands.", scenario: "A foggy ferry crossing.",
    firstMessage: "*She looks up.* \"You're late.\"", exampleDialogue: "Vexmora: \"Hm.\"",
    tags: "stoic, coastal, watcher",
  });
  const c = CG.parseGenCharacter(good);
  ok(c.name === "Vexmora", "parse name");
  ok(c.innerPersonality === "Afraid of being forgotten.", "parse innerPersonality");
  ok(JSON.stringify(c.tags) === JSON.stringify(["stoic", "coastal", "watcher"]), "parse tags");
  ok(c.backstory === "" && c.speechStyle === "" && c.relationships === "", "absent new fields → empty strings");
  const rich = CG.parseGenCharacter(JSON.stringify({
    name: "Vexmora", backstory: "Born on the ferry.", speechStyle: "Clipped. Says 'Hm.' a lot.",
    relationships: "Owes the harbourmaster a debt.",
  }));
  ok(rich.backstory === "Born on the ferry.", "parse backstory");
  ok(rich.speechStyle === "Clipped. Says 'Hm.' a lot.", "parse speechStyle");
  ok(rich.relationships === "Owes the harbourmaster a debt.", "parse relationships");
  // code fences + preamble
  const fenced = "Here you go:\n```json\n" + good + "\n```\nEnjoy!";
  ok(CG.parseGenCharacter(fenced).name === "Vexmora", "parse through fences + preamble");
  // missing name throws
  let threw = false;
  try { CG.parseGenCharacter(JSON.stringify({ description: "x" })); } catch { threw = true; }
  ok(threw, "missing name throws");
  // invalid JSON throws
  threw = false;
  try { CG.parseGenCharacter("not json at all"); } catch { threw = true; }
  ok(threw, "no JSON throws");
  threw = false;
  try { CG.parseGenCharacter("{broken"); } catch { threw = true; }
  ok(threw, "malformed JSON throws");
  // truncation + tag cap
  const big = CG.parseGenCharacter(JSON.stringify({ name: "X", description: "a".repeat(30000), tags: "a,b,c,d,e,f,g,h,i,j" }));
  ok(big.description.length <= 20000, "description truncated");
  ok(big.tags.length <= 8, "tags capped");
}

// ---------------------------------------------------------------- tracked profiles

{
  const msgs = CG.buildTrackMessages("Maren", {
    universe: "A fog-bound coast.", scene: "The ferry landing.",
    transcript: "Narrator: Maren stepped off the boat.", knownNames: ["Vexmora"],
  }, []);
  ok(msgs[0].content.includes("pronounceable"), "track system demands plausible invented names");
  ok(msgs[1].content.includes('"backstory"') && msgs[1].content.includes('"speechStyle"') &&
     msgs[1].content.includes('"relationships"'), "track schema requests the new detail fields");
  ok(msgs[1].content.includes("grounded in the transcript"), "track schema stays scene-grounded");
  const t = CG.parseTrackedCharacter(JSON.stringify({
    name: "Drifted", backstory: "b", speechStyle: "s", relationships: "r",
  }), "Maren");
  ok(t.name === "Maren" && t.firstMessage === "", "tracked name fixed, firstMessage empty");
  ok(t.backstory === "b" && t.speechStyle === "s" && t.relationships === "r", "tracked new fields parsed");
}

// ---------------------------------------------------------------- fingerprint

{
  const fp = CG.fingerprint({ name: "Vexmora", description: "A tide watcher who keeps a stopped music box and counts the fog." });
  ok(fp.startsWith("Vexmora — "), "fingerprint starts with name");
  ok(fp.length < 120, "fingerprint short");
}

// ---------------------------------------------------------------- persona generation

{
  const s = CG.drawPersonaSeed();
  for (const k of ["name", "origin", "trait", "skill", "habit", "fear", "secret", "voice", "flaw", "motivation", "appearance", "hook"]) {
    ok(typeof s[k] === "string" && s[k].length > 0, `persona seed has ${k}`);
  }
  ok(JSON.stringify(CG.drawPersonaSeed()) !== JSON.stringify(CG.drawPersonaSeed()), "two persona seeds differ");
}

{
  const seed = CG.drawPersonaSeed();
  const msgs = CG.buildPersonaGenMessages("a retired ship's cook", seed, ["Elara — a mysterious healer"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "persona system + user messages");
  ok(msgs[0].content.includes("the character the USER plays"), "system frames the user's persona");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "persona system demands JSON only");
  ok(msgs[0].content.includes("pronounceable"), "persona system demands plausible invented names");
  ok(msgs[1].content.includes(`use exactly "${seed.name}"`), "persona mandatory name injected");
  ok(!msgs[1].content.includes(seed.origin) && !msgs[1].content.includes(seed.hook), "persona idea path drops identity-level origin/hook");
  ok(msgs[1].content.includes("Do not invent a mission"), "persona idea path forbids inventing missions/letters");
  ok(msgs[1].content.includes("a retired ship's cook"), "persona user idea included");
  ok(msgs[1].content.includes("AVOID") && msgs[1].content.includes("Elara — a mysterious healer"), "persona avoid-list injected");
  ok(msgs[1].content.includes('"description"'), "persona schema requests description");
  ok(!msgs[1].content.includes('"firstMessage"'), "persona schema has no character-only fields");
  ok(msgs[1].content.includes("5-8 sentences"), "persona description length guidance");
  ok(msgs[1].content.startsWith("CORE CONCEPT (mandatory"), "persona idea-first: core concept leads");
  ok(msgs[1].content.indexOf("a retired ship's cook") < msgs[1].content.indexOf(seed.trait), "persona idea precedes flavor details");
  ok(msgs[1].content.includes("FLAVOR DETAILS") && msgs[1].content.includes("adapt or drop"), "persona flavor details may yield");
  ok(msgs[0].content.includes("CORE CONCEPT is mandatory"), "persona system makes the idea mandatory");
  ok(msgs[1].content.includes("grounded FIRST in the core concept"), "persona description grounded in the idea");
  ok(!msgs[1].content.includes("REQUIRED ELEMENTS"), "persona idea path drops mandatory-seed framing");
  const noIdea = CG.buildPersonaGenMessages("", seed, []);
  ok(noIdea[1].content.includes("invent freely"), "persona empty idea → invent freely");
  ok(!noIdea[1].content.includes("AVOID"), "persona empty avoid-list → no AVOID block");
  ok(noIdea[1].content.includes("REQUIRED ELEMENTS (incorporate ALL of them, naturally)"), "persona no-idea keeps mandatory-seed engine");
  ok(noIdea[1].content.includes(seed.origin) && noIdea[1].content.includes(seed.hook), "persona no-idea keeps origin/hook");
  ok(noIdea[0].content.includes("pronounceable"), "persona no-idea system demands plausible invented names");
  ok(!noIdea[1].content.includes("CORE CONCEPT"), "persona no-idea has no core-concept block");
}

{
  const good = JSON.stringify({ name: "Brannoc", description: "A ferry hand saving for a boat of her own." });
  const p = CG.parseGenPersona(good);
  ok(p.name === "Brannoc" && p.description === "A ferry hand saving for a boat of her own.", "persona parse");
  ok(Object.keys(p).length === 2, "persona result has only name + description");
  const fenced = "Sure:\n```json\n" + good + "\n```";
  ok(CG.parseGenPersona(fenced).name === "Brannoc", "persona parse through fences + preamble");
  let threw = false;
  try { CG.parseGenPersona(JSON.stringify({ description: "x" })); } catch { threw = true; }
  ok(threw, "persona missing name throws");
  threw = false;
  try { CG.parseGenPersona("not json"); } catch { threw = true; }
  ok(threw, "persona no JSON throws");
  threw = false;
  try { CG.parseGenPersona("{broken"); } catch { threw = true; }
  ok(threw, "persona malformed JSON throws");
  const big = CG.parseGenPersona(JSON.stringify({ name: "X", description: "a".repeat(30000) }));
  ok(big.description.length <= 20000, "persona description truncated");
  ok(CG.parseGenPersona(JSON.stringify({ name: "X" })).description === "", "persona absent description → empty");
}

{
  const fp = CG.personaFingerprint({ name: "Brannoc", description: "A ferry hand saving for a boat of her own and counting the tides." });
  ok(fp.startsWith("Brannoc — "), "persona fingerprint starts with name");
  ok(fp.length < 120, "persona fingerprint short");
}

console.log(`\nGenerate Character: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
