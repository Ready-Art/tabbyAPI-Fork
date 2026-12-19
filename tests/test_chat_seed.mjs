// New-chat seed guards (Roleplay Chat /chat) — pure Node, no browser.
// A new roleplay chat starts with the seed provided at creation, else a fresh
// random draw; assistant chats stay unseeded. Run: node tests/test_chat_seed.mjs

import * as store from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const isSeedInt = (v) => Number.isInteger(v) && v >= 0 && v < 2147483647;

// ---------------------------------------------------------------- defaults

ok(store.defaultChatSettings().seed === null, "defaultChatSettings seed starts null (none provided)");

// ---------------------------------------------------------------- random draw when none provided

{
  const c = store.newChatRecord("ns", { title: "No seed" });
  ok(isSeedInt(c.settings.seed), "no seed provided → random integer seed at creation");
  const c2 = store.newChatRecord("ns", {});
  ok(isSeedInt(c2.settings.seed), "empty fields → random seed");
  ok(c.settings.seed !== c2.settings.seed, "two unseeded creations draw distinct seeds");
}

{
  for (const empty of [null, undefined, ""]) {
    const c = store.newChatRecord("ns", { settings: { seed: empty } });
    ok(isSeedInt(c.settings.seed), `seed ${JSON.stringify(empty)} → random draw`);
  }
}

// Deterministic draw: stub Math.random so the exact draw is asserted.
{
  const orig = Math.random;
  try {
    Math.random = () => 0.5;
    const c = store.newChatRecord("ns", {});
    ok(c.settings.seed === 1073741823, "random draw = floor(Math.random() * 2147483647)");
  } finally { Math.random = orig; }
}

// ---------------------------------------------------------------- provided seed wins

{
  const c = store.newChatRecord("ns", { settings: { seed: 12345 } });
  ok(c.settings.seed === 12345, "explicit seed kept verbatim");
  const zero = store.newChatRecord("ns", { settings: { seed: 0 } });
  ok(zero.settings.seed === 0, "seed 0 is a real seed, not 'none provided'");
  const neg = store.newChatRecord("ns", { settings: { seed: -7 } });
  ok(neg.settings.seed === -7, "negative integer seed kept");
  const big = store.newChatRecord("ns", { settings: { seed: 2147483646 } });
  ok(big.settings.seed === 2147483646, "large seed kept");
}

{
  // Scenario-builder style creation: settings carry only maxTokens → random seed.
  const c = store.newChatRecord("ns", { title: "Scenario", settings: { maxTokens: 4096 } });
  ok(isSeedInt(c.settings.seed), "scenario-style creation (no seed field) → random seed");
  ok(c.settings.maxTokens === 4096, "other provided settings survive the merge");
  ok(c.settings.samplers.temperature === 0.8, "default samplers survive the merge");
}

// ---------------------------------------------------------------- assistant chats stay unseeded

{
  const a = store.newAssistantChatRecord("ns", { title: "Assistant" });
  ok(!("seed" in a.settings), "assistant chat record has no seed (scope: normal chats only)");
  const a2 = store.newAssistantChatRecord("ns", { settings: { seed: 99 } });
  ok(a2.settings.seed === 99, "assistant record passes explicit settings through untouched");
}

// ---------------------------------------------------------------- record shape regression

{
  const c = store.newChatRecord("ns", { title: "Shape", characterIds: ["c1"], universe: "U" });
  ok(c.mode === "roleplay" && c.title === "Shape", "record basics intact");
  ok(c.characterIds.length === 1 && c.charJoinReply.c1 === 0, "cast join map intact");
  ok(Array.isArray(c.messages) && c.messages.length === 0, "messages start empty");
}

console.log(`test_chat_seed: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
