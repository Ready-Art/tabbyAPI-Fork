// Auto-tag extraction (tags.js) + generator JSON repair (chargen.js).
// Pure Node. Run: node tests/test_tags.mjs

import * as TG from "../endpoints/web/static/chat/tags.js";
import { sanitizeJson, extractJsonObj, parseGenCharacter } from "../endpoints/web/static/chat/chargen.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- normalize

ok(TG.normalizeTag("  Fantasy!! ") === "fantasy", "normalize lowercases/strips");
ok(TG.normalizeTag("Sci-Fi") === "sci-fi", "normalize keeps hyphen");
ok(TG.normalizeTag("") === "", "normalize empty");

// ---------------------------------------------------------------- extraction

{
  const text = "The kingdom of Vexmora fell to the dragon Sorath. A wizard named Aldric " +
    "raised his sword against the enchanted fog. The kingdom's last quest began at dawn. " +
    "Aldric spoke the spell again, and the dragon answered with fire.";
  const tags = TG.extractTags(text);
  ok(tags.includes("fantasy"), "genre cue -> fantasy");
  ok(tags.some((t) => t === "vexmora" || t === "aldric" || t === "sorath"), "proper noun captured");
  ok(!tags.includes("the") && !tags.includes("and"), "stopwords excluded");
  ok(tags.length <= 6, "default cap 6");
  ok(JSON.stringify(tags) === JSON.stringify(TG.extractTags(text)), "deterministic");
  ok(TG.extractTags("").length === 0, "empty text -> no tags");
  ok(TG.extractTags(text, { max: 3 }).length <= 3, "max respected");
  ok(TG.extractTags(text, { exclude: ["Aldric"] }).includes("aldric") === false, "exclude honored");
}

{
  const tags = TG.extractTags("The detective studied the clue. Another murder in the noir city. " +
    "The inspector found evidence; the suspect had no alibi. The investigation continued.");
  ok(tags.includes("mystery"), "mystery genre");
}

{
  const tags = TG.extractTags("A quiet cafe in the neighborhood. She ordered coffee every weekend " +
    "before her shift at the bookstore. The apartment above the bakery smelled of bread.");
  ok(tags.includes("slice-of-life"), "slice-of-life genre");
}

// ---------------------------------------------------------------- entity adapters

{
  const c = { name: "Vexmora", description: "A tide watcher in the harbour kingdom.",
    personality: "Clipped and dry.", scenario: "A foggy crossing at dawn.", backstory: "" };
  const tags = TG.tagsForCharacter(c);
  ok(!tags.includes("vexmora"), "own name excluded");
  ok(tags.length > 0, "character gets tags");
}

{
  const chat = { title: "The Ashen Court", universe: "A kingdom of ash and dragons, ruled by a cruel throne.",
    messages: [{ role: "assistant", kind: "normal", content: "The dragon circled the castle." }] };
  const chars = [{ name: "Aldric", description: "A wizard of the court.", scenario: "" }];
  const tags = TG.tagsForChat(chat, chars);
  ok(tags.includes("fantasy"), "chat universe drives genre");
  ok(tags.length <= 6, "chat tag cap");
}

{
  const b = { name: "Harbour Facts", entries: [
    { comment: "The ferry", keys: ["ferry"], content: "The ferry crosses the shoal at dawn." },
    { comment: "The bell", keys: ["bell"], content: "The bell buoys warn of fog." },
  ] };
  ok(TG.tagsForBook(b).length > 0, "book gets tags from entries");
}

{
  const p = { name: "Rowan", description: "A smuggler with a taste for danger and old maps." };
  const tags = TG.tagsForPersona(p);
  ok(!tags.includes("rowan"), "persona own name excluded");
}

// ---------------------------------------------------------------- JSON repair

{
  const broken = '{\n "name": "Vex",\n "description": "line one\nline two\ttabbed",\n "tags": "a,b",\n}';
  const fixed = sanitizeJson(broken);
  const obj = JSON.parse(fixed);
  ok(obj.description === "line one\nline two\ttabbed", "literal newline/tab escaped inside string");
  ok(obj.tags === "a,b", "trailing comma dropped");
}

{
  // Commas inside strings must survive.
  const s = '{"a": "x, } y", "b": [1, 2,]}';
  const obj = JSON.parse(sanitizeJson(s));
  ok(obj.a === "x, } y", "comma+brace inside string untouched");
  ok(obj.b.length === 2, "array trailing comma dropped");
}

{
  // Dialogue-heavy replies: unescaped inner double quotes.
  const broken = '{"name": "Vex", "firstMessage": "He said "hello" to me", "tags": "a"}';
  const obj = JSON.parse(sanitizeJson(broken));
  ok(obj.firstMessage === 'He said "hello" to me', "unescaped inner quotes repaired");
  ok(obj.tags === "a", "structure after repaired string intact");
  const s2 = '{"a": "She said "go"", "b": 2}';
  const obj2 = JSON.parse(sanitizeJson(s2));
  ok(obj2.a === 'She said "go"', "quoted word at value end closes correctly");
  ok(obj2.b === 2, "next field survives");
}

{
  const reply = 'Here is the character:\n```json\n{"name": "Vex", "description": "ok"}\n```';
  const c = parseGenCharacter(reply);
  ok(c.name === "Vex", "fenced reply still parses");
}

{
  const reply = '{"name": "Vex", "description": "broken\nnewline"}';
  const c = parseGenCharacter(reply);
  ok(c.description === "broken\nnewline", "parseGenCharacter repairs literal newlines");
}

{
  let threw = false;
  try { extractJsonObj("no object here"); } catch { threw = true; }
  ok(threw, "no JSON object -> throws");
  threw = false;
  try { extractJsonObj('{"name": "x", bad}'); } catch (e) { threw = /not valid JSON/.test(e.message); }
  ok(threw, "unrepairable -> diagnostic error");
}

console.log(`\nTags + JSON repair: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);