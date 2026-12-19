// Character detail fields (backstory / speechStyle / relationships) —
// card export/import round-trip + system-prompt injection. Pure Node.
// Run: node tests/test_card_detail_fields.mjs

import * as M from "../endpoints/web/static/chat/media.js";
import * as P from "../endpoints/web/static/chat/prompt.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const c = {
  id: "c1", ns: "ns", name: "Vexmora",
  description: "A tide watcher.",
  backstory: "Born on the ferry; lost her brother to the fog.",
  personality: "Clipped and dry.",
  speechStyle: "Short sentences. Says 'Hm.' when thinking.",
  innerPersonality: "Afraid of being forgotten.",
  relationships: "Owes the harbourmaster a debt; feuds with the bell-ringer.",
  appearance: "Weathered hands.", scenario: "A foggy crossing.",
  firstMessage: "*She looks up.* \"You're late.\"", exampleDialogue: "Vexmora: \"Hm.\"",
  tags: ["stoic"], avatar: null, lorebookId: null, createdAt: 0,
};

// ---------------------------------------------------------------- card round-trip

{
  const card = M.characterToCardV2(c);
  const ext = card.data.extensions.rpchat;
  ok(ext.backstory === c.backstory, "card export carries backstory");
  ok(ext.speechStyle === c.speechStyle, "card export carries speechStyle");
  ok(ext.relationships === c.relationships, "card export carries relationships");
  const back = M.cardToCharacter(JSON.parse(JSON.stringify(card)), "ns");
  ok(back.backstory === c.backstory, "card import restores backstory");
  ok(back.speechStyle === c.speechStyle, "card import restores speechStyle");
  ok(back.relationships === c.relationships, "card import restores relationships");
  ok(back.description === c.description && back.innerPersonality === c.innerPersonality, "existing fields unaffected");
  // Legacy cards without the new fields import as empty strings.
  const legacy = M.cardToCharacter({ spec: "chara_card_v2", data: { name: "Old", description: "d" } }, "ns");
  ok(legacy.backstory === "" && legacy.speechStyle === "" && legacy.relationships === "", "legacy card → empty new fields");
  // Caps on import.
  const big = M.cardToCharacter({ data: { name: "X", extensions: { rpchat: { backstory: "a".repeat(20000) } } } }, "ns");
  ok(big.backstory.length <= 10000, "backstory capped on import");
}

// ---------------------------------------------------------------- prompt injection

{
  const chat = { universe: "", narrationMode: false, settings: { emotions: false }, messages: [], activated: [], emotions: {} };
  const sys = P.buildSystem(chat, [c], null, []);
  ok(sys.includes("Backstory: Born on the ferry"), "backstory injected");
  ok(sys.includes("Speech style: Short sentences"), "speechStyle injected");
  ok(sys.includes("Relationships: Owes the harbourmaster"), "relationships injected");
  ok(sys.indexOf("Backstory:") < sys.indexOf("Personality:"), "backstory before personality");
  ok(sys.indexOf("Speech style:") < sys.indexOf("Inner personality"), "speechStyle before inner personality");
  // Empty fields add nothing (legacy characters keep their old prompt shape).
  const bare = { ...c, backstory: "", speechStyle: "", relationships: "" };
  const sys2 = P.buildSystem(chat, [bare], null, []);
  ok(!sys2.includes("Backstory:") && !sys2.includes("Speech style:") && !sys2.includes("Relationships:"), "empty fields omitted");
  // Macros resolve in the new fields.
  const macro = { ...c, backstory: "{{user}} met them at the dock.", relationships: "Rival of {{char}}." };
  const sys3 = P.buildSystem(chat, [macro], { name: "Rowan", description: "" }, []);
  ok(sys3.includes("Rowan met them at the dock."), "{{user}} macro in backstory");
  ok(sys3.includes("Rival of Vexmora."), "{{char}} macro in relationships");
}

console.log(`\nCard detail fields: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);