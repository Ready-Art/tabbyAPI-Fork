// Generate Lorebook guards (Roleplay Chat /chat) — pure Node, no browser.
// World-seed uniqueness, prompt/avoid-list injection, robust entry parsing.
// Run: node tests/test_bookgen.mjs

import * as CG from "../endpoints/web/static/chat/chargen.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- world seed

{
  const s = CG.drawBookSeed();
  for (const k of ["genre", "era", "tone", "conflict", "faction", "location", "custom", "secret", "wonder"]) {
    ok(typeof s[k] === "string" && s[k].length > 0, `book seed has ${k}`);
  }
  const seeds = new Set();
  for (let i = 0; i < 200; i++) seeds.add(JSON.stringify(CG.drawBookSeed()));
  ok(seeds.size > 190, `200 book seeds mostly distinct (got ${seeds.size})`);
}

// ---------------------------------------------------------------- prompt

{
  const seed = CG.drawBookSeed();
  const msgs = CG.buildBookGenMessages("a desert trade empire", seed, ["Eldoria — a stock fantasy kingdom"]);
  ok(msgs.length === 2 && msgs[0].role === "system" && msgs[1].role === "user", "system + user messages");
  ok(msgs[1].content.includes(seed.genre) && msgs[1].content.includes(seed.conflict), "mandatory world elements injected");
  ok(msgs[1].content.includes(seed.secret) && msgs[1].content.includes(seed.wonder), "secret + wonder injected");
  ok(msgs[1].content.includes("a desert trade empire"), "user idea included");
  ok(msgs[1].content.includes("AVOID") && msgs[1].content.includes("Eldoria — a stock fantasy kingdom"), "avoid-list injected");
  ok(msgs[1].content.includes("10-14 entries"), "entry count guidance");
  ok(msgs[1].content.includes("Exactly 1-2 entries"), "constant-entry guidance");
  ok(msgs[1].content.includes("4-8 sentences"), "detailed content guidance");
  ok(msgs[0].content.includes("ONLY a single JSON object"), "system demands JSON only");
  ok(msgs[0].content.includes("pronounceable") && msgs[0].content.includes("never random letter strings"), "system demands plausible NPC/place names");
  ok(msgs[1].content.startsWith("CORE CONCEPT (mandatory"), "idea-first: core concept leads the prompt");
  ok(msgs[1].content.indexOf("a desert trade empire") < msgs[1].content.indexOf(seed.genre), "idea precedes the random flavor details");
  ok(msgs[1].content.includes("FLAVOR DETAILS") && msgs[1].content.includes("adapt or drop"), "flavor details may yield to the idea");
  ok(msgs[0].content.includes("CORE CONCEPT is mandatory"), "system makes the idea mandatory");
  ok(!msgs[1].content.includes("REQUIRED ELEMENTS"), "idea path drops the mandatory-seed framing");
  ok(msgs[1].content.includes("grounded in the core concept"), "entry coverage grounded in the idea");
  const noIdea = CG.buildBookGenMessages("", seed, []);
  ok(noIdea[1].content.includes("invent freely"), "empty idea → invent freely");
  ok(!noIdea[1].content.includes("AVOID"), "empty avoid-list → no AVOID block");
  ok(noIdea[1].content.includes("REQUIRED ELEMENTS (incorporate ALL of them, naturally)"), "no-idea path keeps the mandatory-seed engine");
  ok(noIdea[0].content.includes("always incorporate the REQUIRED elements exactly"), "no-idea system unchanged");
  ok(noIdea[0].content.includes("pronounceable"), "no-idea system demands plausible NPC/place names");
  ok(!noIdea[1].content.includes("CORE CONCEPT"), "no-idea path has no core-concept block");
}

// ---------------------------------------------------------------- parse

const goodEntry = (over = {}) => ({
  comment: "The Salt Ferry", keys: "ferry, salt, crossing", secondaryKeys: "",
  content: "The ferry runs at dawn. It carries salt from the flats. The fare is one copper or a story.",
  constant: false, order: 100, ...over,
});

{
  const good = JSON.stringify({ name: "The Salt Coast", entries: [goodEntry({ constant: true, order: 10 }), goodEntry()] });
  const b = CG.parseGenBook(good);
  ok(b.name === "The Salt Coast", "parse name");
  ok(b.entries.length === 2, "parse entries");
  ok(JSON.stringify(b.entries[0].keys) === JSON.stringify(["ferry", "salt", "crossing"]), "keys split + trimmed");
  ok(b.entries[0].constant === true && b.entries[1].constant === false, "constant flags preserved");
  ok(b.entries[0].order === 10 && b.entries[1].order === 100, "order preserved");
  ok(b.entries[0].enabled === true && b.entries[0].probability === 1, "entries enabled, probability 1");
  ok(b.entries[0].selective === false, "no secondary keys → not selective");
  // code fences + preamble
  const fenced = "Here is the book:\n```json\n" + good + "\n```\nEnjoy!";
  ok(CG.parseGenBook(fenced).name === "The Salt Coast", "parse through fences + preamble");
  // secondary keys → selective
  const sel = CG.parseGenBook(JSON.stringify({
    name: "X", entries: [goodEntry({ secondaryKeys: "night, fog" })],
  }));
  ok(sel.entries[0].selective === true, "secondary keys → selective");
  ok(JSON.stringify(sel.entries[0].secondaryKeys) === JSON.stringify(["night", "fog"]), "secondary keys split");
  // missing name throws
  let threw = false;
  try { CG.parseGenBook(JSON.stringify({ entries: [goodEntry()] })); } catch { threw = true; }
  ok(threw, "missing name throws");
  // no entries throws
  threw = false;
  try { CG.parseGenBook(JSON.stringify({ name: "X", entries: [] })); } catch { threw = true; }
  ok(threw, "empty entries throws");
  // entries without content or keys are dropped; all dropped → throws
  threw = false;
  try { CG.parseGenBook(JSON.stringify({ name: "X", entries: [{ comment: "no content", keys: "a" }] })); } catch { threw = true; }
  ok(threw, "unusable entries throw");
  const partial = CG.parseGenBook(JSON.stringify({
    name: "X", entries: [goodEntry(), { comment: "keyless", content: "text" }],
  }));
  ok(partial.entries.length === 1, "entry without keys dropped");
  // invalid JSON throws
  threw = false;
  try { CG.parseGenBook("not json at all"); } catch { threw = true; }
  ok(threw, "no JSON throws");
  threw = false;
  try { CG.parseGenBook("{broken"); } catch { threw = true; }
  ok(threw, "malformed JSON throws");
  // caps: entries, content, keys
  const many = CG.parseGenBook(JSON.stringify({
    name: "X",
    entries: Array.from({ length: 30 }, () => goodEntry({ content: "a".repeat(20000), keys: Array.from({ length: 20 }, (_, i) => "k" + i).join(",") })),
  }));
  ok(many.entries.length <= 20, "entries capped at 20");
  ok(many.entries[0].content.length <= 10000, "content truncated");
  ok(many.entries[0].keys.length <= 12, "keys capped");
  // bad order falls back to 100
  const badOrder = CG.parseGenBook(JSON.stringify({ name: "X", entries: [goodEntry({ order: "soon" })] }));
  ok(badOrder.entries[0].order === 100, "non-numeric order → 100");
}

// ---------------------------------------------------------------- truncation salvage

{
  const e1 = goodEntry({ comment: "One", constant: true, order: 10 });
  const e2 = goodEntry({ comment: "Two" });
  const full = JSON.stringify({ name: "The Salt Coast", entries: [e1, e2] });
  // Cut mid-third-entry: name + 2 complete entries survive.
  const cut = full.slice(0, full.length - 2) + ', {"comment": "Three", "keys": "x", "content": "half a sen';
  const b = CG.parseGenBook(cut);
  ok(b.name === "The Salt Coast" && b.entries.length === 2, "salvage keeps name + complete entries");
  ok(b.partial === true, "salvaged book flagged partial");
  ok(b.entries[0].comment === "One" && b.entries[1].comment === "Two", "salvaged entries intact");
  // Cut inside the FIRST entry: nothing complete → throws.
  let threw = false;
  try { CG.parseGenBook('{"name": "X", "entries": [{"comment": "a", "content": "half'); } catch { threw = true; }
  ok(threw, "no complete entries → throws");
  // Braces and escaped quotes inside content must not confuse the scanner.
  const tricky = goodEntry({ content: 'He said \\"stop {now}\\" and left.' });
  const full2 = JSON.stringify({ name: "Tricky", entries: [tricky] });
  const cut2 = full2.slice(0, full2.length - 2) + ', {"comment": "next", "content": "cut';
  const b2 = CG.parseGenBook(cut2);
  ok(b2.entries.length === 1 && b2.entries[0].content.includes('{now}'), "string-aware brace scan");
  // Complete JSON is NOT flagged partial.
  ok(CG.parseGenBook(full).partial === false, "complete book not partial");
  // Salvage still normalizes keys/caps.
  const b3 = CG.parseGenBook(cut);
  ok(Array.isArray(b3.entries[0].keys) && b3.entries[0].enabled === true, "salvaged entries normalized");
}

// ---------------------------------------------------------------- fingerprint

{
  const fp = CG.bookFingerprint({ name: "The Salt Coast", entries: [goodEntry()] });
  ok(fp.startsWith("The Salt Coast — "), "fingerprint starts with name");
  ok(fp.length < 120, "fingerprint short");
  const empty = CG.bookFingerprint({ name: "Empty", entries: [] });
  ok(empty.startsWith("Empty — "), "fingerprint tolerates empty entries");
}

console.log(`\nGenerate Lorebook: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);