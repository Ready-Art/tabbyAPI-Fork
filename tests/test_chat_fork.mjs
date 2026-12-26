// Chat fork: forkChatRecord builds a fresh chat carrying history up to and
// including the forked reply, preserving config + tool-call links.
// Run: node tests/test_chat_fork.mjs

import { forkChatRecord } from "../endpoints/web/static/chat/assistant.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

let n = 0;
const uid = () => "new-" + (++n);
const NOW = 1700000000000;

function srcChat(mode = "roleplay") {
  return {
    id: "src-1", ns: "ns", mode, title: "My chat", parentId: "parent-9",
    createdAt: 1, updatedAt: 2,
    characterIds: ["c1", "c2"], personaId: "p1", bookIds: ["b1"], knowledgeIds: ["k1"],
    universe: "A universe", world: { genre: "fantasy", timeline: [{ when: "1", event: "e" }] },
    cyoa: { sheet: { premise: "x" } }, gacha: { cards: [{ name: "g" }] },
    rpg: { enabled: true, stats: { str: 10 } }, patron: { enabled: true, name: "P" },
    narrationMode: true, narrationPrompt: "n", systemOverride: "so", topSystem: "ts",
    charJoinReply: { c1: 0, c2: 3 }, cast: { plan: ["x"] }, castDismissed: ["z"],
    emotions: { c1: "happy" }, activated: ["a1"], backgroundAsset: "bg1", calib: 1.5,
    settings: { seed: 42, temperature: 0.7, displayRules: [] },
    lastCompactTs: 99, lastCompactTokens: 99, turnsSinceCompact: 9, autoContinueDisabled: true,
    tags: ["t1"],
    messages: [
      { id: "m0", role: "user", content: "hello", ts: 10 },
      { id: "m1", role: "assistant", content: "hi there", ts: 11, usage: { completion_tokens: 5 } },
      { id: "m2", role: "user", content: "do a thing", ts: 12 },
      { id: "m3", role: "assistant", content: "calling", ts: 13, toolCalls: [{ id: "tc1", name: "run_command", arguments: "{}" }] },
      { id: "m4", role: "tool", toolCallId: "tc1", name: "run_command", content: "ok", ts: 14 },
      { id: "m5", role: "assistant", content: "done", ts: 15 },
    ],
  };
}

// Fork at the last reply (m5): keeps the whole history.
{
  const src = srcChat();
  const f = forkChatRecord(src, "m5", uid, NOW);
  ok(f && f.messages.length === 6, "fork at last reply keeps all 6 messages");
  ok(f.id !== src.id && f.id.startsWith("new-"), "fork gets a new chat id");
  ok(f.title === "My chat — fork", "title gets fork suffix");
  ok(f.parentId === null, "fork is top-level (parentId cleared)");
  ok(f.mode === "roleplay", "mode preserved");
  ok(f.createdAt === NOW && f.updatedAt === NOW, "timestamps set to now");
  ok(f.messages.every((m) => m.id.startsWith("new-")), "all message ids regenerated");
  ok(f.messages[1].content === "hi there" && f.messages[5].content === "done", "message content preserved");
  ok(f.lastCompactTs === 0 && f.lastCompactTokens === 0 && f.turnsSinceCompact === 0, "compaction counters reset");
  ok(f.autoContinueDisabled === false, "auto-continue re-enabled");
  ok(JSON.stringify(f.characterIds) === JSON.stringify(["c1", "c2"]) && f.personaId === "p1", "characters/persona preserved");
  ok(f.settings.seed === 42 && f.settings.temperature === 0.7, "settings preserved");
  ok(f.world.genre === "fantasy" && f.cyoa.sheet.premise === "x" && f.gacha.cards[0].name === "g", "world/cyoa/gacha preserved");
  ok(f.rpg.enabled === true && f.patron.name === "P" && f.universe === "A universe", "rpg/patron/universe preserved");
  ok(f.calib === 1.5 && f.backgroundAsset === "bg1" && f.systemOverride === "so", "calib/background/systemOverride preserved");
}

// Fork at an earlier reply (m1): inclusive truncation.
{
  const src = srcChat();
  const f = forkChatRecord(src, "m1", uid, NOW);
  ok(f.messages.length === 2, "fork at m1 keeps messages 0..1 (inclusive)");
  ok(f.messages[0].content === "hello" && f.messages[1].content === "hi there", "correct slice");
  ok(!f.messages.some((m) => m.content === "done"), "later replies excluded");
}

// Fork at the first message.
{
  const f = forkChatRecord(srcChat(), "m0", uid, NOW);
  ok(f.messages.length === 1 && f.messages[0].content === "hello", "fork at first message keeps just it");
}

// Tool-call links preserved when forking after a tool result.
{
  const src = srcChat();
  const f = forkChatRecord(src, "m4", uid, NOW); // fork at the tool result
  const asst = f.messages.find((m) => m.toolCalls && m.toolCalls.length);
  const tool = f.messages.find((m) => m.role === "tool");
  ok(asst.toolCalls[0].id === "tc1", "assistant toolCall id preserved");
  ok(tool.toolCallId === "tc1", "tool result toolCallId preserved (links intact)");
  ok(asst.id !== tool.id, "message ids still distinct/regenerated");
}

// Source is never mutated; fork is a deep copy.
{
  const src = srcChat();
  const before = JSON.stringify(src);
  const f = forkChatRecord(src, "m3", uid, NOW);
  ok(JSON.stringify(src) === before, "source chat untouched");
  f.messages[0].content = "MUTATED";
  f.world.genre = "scifi";
  f.characterIds.push("c3");
  ok(src.messages[0].content === "hello", "fork message mutation does not leak to source");
  ok(src.world.genre === "fantasy", "fork world mutation does not leak to source");
  ok(src.characterIds.length === 2, "fork characterIds mutation does not leak to source");
}

// Works for assistant / agentic records (mode + mode-specific fields survive).
{
  const a = srcChat("assistant");
  a.settings.useTools = true;
  const fa = forkChatRecord(a, "m1", uid, NOW);
  ok(fa.mode === "assistant" && fa.settings.useTools === true, "assistant fork preserves mode + settings");
  const g = srcChat("agentic");
  g.settings.useSubagents = true;
  const fg = forkChatRecord(g, "m1", uid, NOW);
  ok(fg.mode === "agentic" && fg.settings.useSubagents === true, "agentic fork preserves mode + settings");
}

// Not found / invalid inputs.
{
  ok(forkChatRecord(srcChat(), "nope", uid, NOW) === null, "unknown message id → null");
  ok(forkChatRecord(null, "m0", uid, NOW) === null, "null chat → null");
  ok(forkChatRecord({ messages: null }, "m0", uid, NOW) === null, "non-array messages → null");
  ok(forkChatRecord({ title: "", messages: [{ id: "x", role: "user", content: "hi" }] }, "x", uid, NOW).title === "Chat — fork", "empty title falls back to 'Chat'");
}

console.log(`\nChat fork: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
