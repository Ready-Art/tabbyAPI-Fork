// Assistant mode (Roleplay Chat /chat) — pure Node tests for the agentic
// prompt assembly, MCP tool definitions and tool-result handling.
// Run: node tests/test_assistant.mjs

import * as A from "../endpoints/web/static/chat/assistant.js";
import * as store from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- records

{
  const rec = store.newAssistantChatRecord("ns-test", { title: "Test" });
  ok(rec.mode === "assistant", "assistant record has mode=assistant");
  ok(rec.ns === "ns-test" && rec.title === "Test", "record fields");
  ok(Array.isArray(rec.messages) && rec.messages.length === 0, "empty messages");
  ok(rec.settings.useTools === true, "tools ON by default");
  ok(rec.settings.toolRounds === 8, "default tool rounds 8");
  ok(rec.settings.toolImagesToModel === false, "tool-image vision OFF by default");
  ok(rec.settings.maxTokens === 0, "maxTokens 0 = server default");
  ok(rec.settings.reasoningEffort === "medium", "thinking medium default");
  ok(rec.systemPrompt === "", "empty system prompt = built-in");
  const rp = store.newChatRecord("ns-test", {});
  ok(rp.mode === "roleplay", "roleplay record explicitly mode=roleplay");
  const merged = store.newAssistantChatRecord("ns", { settings: { toolRounds: 3 } });
  ok(merged.settings.toolRounds === 3 && merged.settings.useTools === true, "settings merge keeps defaults");
}

// ---------------------------------------------------------------- system

{
  ok(A.assistantSystem({}) === A.DEFAULT_ASSISTANT_SYSTEM, "empty chat → built-in system");
  ok(A.assistantSystem({ systemPrompt: "  " }) === A.DEFAULT_ASSISTANT_SYSTEM, "whitespace → built-in");
  ok(A.assistantSystem({ systemPrompt: "Be terse." }) === "Be terse.", "custom system respected");
  ok(typeof A.CODING_ASSISTANT_SYSTEM === "string" && A.CODING_ASSISTANT_SYSTEM.includes("run_command"), "coding preset exported");
  ok(A.assistantSystem({ systemPrompt: A.CODING_ASSISTANT_SYSTEM }) === A.CODING_ASSISTANT_SYSTEM, "coding preset usable as system prompt");
}

// ---------------------------------------------------------------- messages

{
  const chat = {
    systemPrompt: "",
    messages: [
      { role: "user", kind: "normal", content: "Hello" },
      { role: "assistant", kind: "normal", content: "Hi there" },
      { role: "user", kind: "normal", content: "Run ls" },
      {
        role: "assistant", kind: "normal", content: "",
        toolCalls: [{ id: "c1", name: "term__run_command", arguments: { command: "ls" } }],
      },
      { role: "tool", kind: "tool_result", toolCallId: "c1", name: "term__run_command", content: "file.txt" },
      { role: "assistant", kind: "normal", content: "There is file.txt." },
    ],
  };
  const msgs = A.buildAssistantMessages(chat);
  ok(msgs[0].role === "system" && msgs[0].content === A.DEFAULT_ASSISTANT_SYSTEM, "system first");
  ok(msgs.length === 7, "all records replayed");
  const tcMsg = msgs[4];
  ok(tcMsg.role === "assistant" && Array.isArray(tcMsg.tool_calls), "assistant tool_calls emitted");
  ok(tcMsg.tool_calls[0].id === "c1" && tcMsg.tool_calls[0].type === "function", "tool call id/type");
  ok(tcMsg.tool_calls[0].function.name === "term__run_command", "tool call name");
  ok(JSON.parse(tcMsg.tool_calls[0].function.arguments).command === "ls", "arguments serialized as JSON string");
  ok(msgs[5].role === "tool" && msgs[5].tool_call_id === "c1" && msgs[5].content === "file.txt", "tool result replayed");
}

{
  // Dangling call (stopped loop) → synthetic cancelled result.
  const chat = {
    messages: [
      { role: "user", content: "go" },
      { role: "assistant", content: "", toolCalls: [{ id: "a", name: "t", arguments: {} }, { id: "b", name: "t", arguments: {} }] },
      { role: "tool", toolCallId: "a", content: "ok" },
      { role: "user", content: "next question" },
    ],
  };
  const msgs = A.buildAssistantMessages(chat);
  const tools = msgs.filter((m) => m.role === "tool");
  ok(tools.length === 2, "missing result synthesized");
  ok(tools[0].tool_call_id === "a" && tools[0].content === "ok", "real result kept");
  ok(tools[1].tool_call_id === "b" && /cancelled/.test(tools[1].content), "synthetic cancelled result");
  ok(msgs[msgs.length - 1].role === "user", "next user message after repaired results");
  const idxA = msgs.findIndex((m) => m.role === "tool");
  const idxUser = msgs.findIndex((m, i) => i > 1 && m.role === "user");
  ok(idxA < idxUser, "results precede the next user turn");
}

{
  // Orphan tool result (call deleted) is dropped; trailing dangling flushed.
  const chat = {
    messages: [
      { role: "tool", toolCallId: "ghost", content: "orphan" },
      { role: "user", content: "hi" },
      { role: "assistant", content: "", toolCalls: [{ id: "z", name: "t", arguments: {} }] },
    ],
  };
  const msgs = A.buildAssistantMessages(chat);
  ok(!msgs.some((m) => m.tool_call_id === "ghost"), "orphan result dropped");
  ok(msgs[msgs.length - 1].role === "tool" && msgs[msgs.length - 1].tool_call_id === "z", "trailing dangling call flushed");
}

{
  // Images + summary records.
  const chat = {
    messages: [
      { role: "user", kind: "summary", content: "[Conversation summary so far]\nX" },
      { role: "user", kind: "normal", content: "look", images: ["data:image/png;base64,AAA"] },
    ],
  };
  const msgs = A.buildAssistantMessages(chat);
  ok(msgs[1].role === "user" && msgs[1].content.includes("summary"), "summary replayed as user");
  ok(Array.isArray(msgs[2].content) && msgs[2].content[1].type === "image_url", "image parts preserved");
}

{
  // Tool-result images: opt-in vision (settings.toolImagesToModel).
  const base = {
    messages: [
      { role: "user", content: "screenshot" },
      { role: "assistant", content: "", toolCalls: [{ id: "s1", name: "term__manage_desktop", arguments: {} }] },
      { role: "tool", toolCallId: "s1", content: "[image: image/png]", images: ["data:image/png;base64,AAA"] },
    ],
  };
  const off = A.buildAssistantMessages({ ...base, settings: {} });
  ok(off[3].role === "tool" && off[3].content === "[image: image/png]", "vision OFF → text placeholder only");
  const on = A.buildAssistantMessages({ ...base, settings: { toolImagesToModel: true } });
  ok(Array.isArray(on[3].content), "vision ON → content parts");
  ok(on[3].content[0].type === "text" && on[3].content[0].text === "[image: image/png]", "text part kept first");
  ok(on[3].content[1].type === "image_url" && on[3].content[1].image_url.url === "data:image/png;base64,AAA", "image part appended");
  ok(on[3].tool_call_id === "s1", "tool_call_id preserved with parts");
  const noImgs = A.buildAssistantMessages({
    settings: { toolImagesToModel: true },
    messages: [
      { role: "assistant", content: "", toolCalls: [{ id: "t", name: "t", arguments: {} }] },
      { role: "tool", toolCallId: "t", content: "plain output" },
    ],
  });
  ok(noImgs[2].content === "plain output", "vision ON but no images → plain string");
  // Repair still answers every call when parts are used.
  const repaired = A.buildAssistantMessages({
    settings: { toolImagesToModel: true },
    messages: [
      { role: "assistant", content: "", toolCalls: [{ id: "d", name: "t", arguments: {} }] },
      { role: "user", content: "next" },
    ],
  });
  ok(repaired.some((m) => m.role === "tool" && m.tool_call_id === "d" && /cancelled/.test(m.content)), "dangling repair unaffected by vision setting");
}

{
  const chat = { systemPrompt: "sys", messages: [{ role: "user", content: "x".repeat(380) }] };
  const est = A.assistantTokenEstimate(chat);
  ok(est >= 100 && est < 300, "token estimate sane (~100 for 380 chars + system)");
}

// ---------------------------------------------------------------- MCP tools

{
  const servers = [
    { id: "s1", name: "Open Terminal", url: "http://x/mcp", enabled: true },
    { id: "s2", name: "Open Terminal", url: "http://y/mcp", enabled: true },
    { id: "s3", name: "Disabled", url: "http://z/mcp", enabled: false },
    { id: "s4", name: "NoCache", url: "http://w/mcp", enabled: true },
  ];
  const cache = {
    s1: { tools: [{ name: "run_command", description: "Run a shell command", inputSchema: { type: "object", properties: { command: { type: "string" } } } }] },
    s2: { tools: [{ name: "run_command", description: "Other" }] },
    s3: { tools: [{ name: "secret" }] },
  };
  const { tools, map } = A.mcpToolDefs(servers, cache);
  ok(tools.length === 2, "enabled servers with cached tools only");
  ok(tools[0].type === "function" && tools[0].function.name === "open-terminal__run_command", "qualified name");
  ok(tools[1].function.name === "open-terminal-2__run_command", "slug collision deduped");
  ok(tools[0].function.parameters.properties.command.type === "string", "inputSchema passed through");
  ok(tools[1].function.parameters.type === "object", "missing schema → object fallback");
  ok(map["open-terminal__run_command"].serverId === "s1" && map["open-terminal__run_command"].tool === "run_command", "map resolves server+tool");
  ok(map["open-terminal-2__run_command"].serverId === "s2", "second server mapped");
  ok(!Object.values(map).some((v) => v.serverId === "s3" || v.serverId === "s4"), "disabled/uncached excluded");
  ok(A.mcpToolDefs([], {}).tools.length === 0, "no servers → no tools");
  ok(A.mcpToolDefs(servers, {}).tools.length === 0, "no cache → no tools");
}

{
  const used = new Set();
  ok(A.serverSlug("My Cool Server!", used) === "my-cool-server", "slug sanitized");
  ok(A.serverSlug("My Cool Server!", used) === "my-cool-server-2", "slug deduped");
  ok(A.serverSlug("", used) === "server", "empty name → server");
  ok(A.serverSlug("!!!", new Set()) === "server", "punctuation-only → server");
  ok(A.serverSlug("a".repeat(60), new Set()).length <= 24, "slug capped");
}

{
  // Overlong qualified names are skipped (OAI 64-char limit).
  const servers = [{ id: "s", name: "x".repeat(24), enabled: true }];
  const cache = { s: { tools: [{ name: "y".repeat(60) }, { name: "ok" }] } };
  const { tools } = A.mcpToolDefs(servers, cache);
  ok(tools.length === 1 && tools[0].function.name.endsWith("__ok"), "overlong name skipped");
}

// ---------------------------------------------------------------- results

{
  ok(A.toolResultText("plain") === "plain", "string content");
  ok(A.toolResultText([{ type: "text", text: "a" }, { type: "text", text: "b" }]) === "a\nb", "text blocks joined");
  ok(A.toolResultText([{ type: "image", mimeType: "image/png", data: "AAA" }]) === "[image: image/png]", "image placeholder");
  ok(A.toolResultText([{ type: "resource", resource: { uri: "file://x", text: "body" } }]).includes("body"), "resource serialized");
  const big = A.toolResultText("z".repeat(A.TOOL_RESULT_CAP + 500));
  ok(big.length < A.TOOL_RESULT_CAP + 100 && big.includes("[truncated"), "cap + truncation note");
  ok(A.toolResultText(null) === "", "null safe");
  const disp = A.toolResultDisplay([{ type: "text", text: "hi" }, { type: "image", mimeType: "image/png", data: "AAA" }]);
  ok(disp[0].type === "text" && disp[1].url === "data:image/png;base64,AAA", "display parts");
}

{
  // toolResultImages — inline image extraction (Open-Terminal screenshots).
  const imgs = A.toolResultImages([
    { type: "text", text: "took a screenshot" },
    { type: "image", mimeType: "image/png", data: "AAA" },
    { type: "image", data: "BBB" }, // missing mime → png default
    { type: "resource", resource: { uri: "http://x/f.png", mimeType: "image/jpeg", blob: "CCC" } },
    { type: "resource", resource: { uri: "http://x/f.bin", mimeType: "application/octet-stream", blob: "DDD" } },
    { type: "resource", resource: { uri: "file://x", text: "not an image" } },
  ]);
  ok(imgs.length === 3, "image blocks + image resource blobs extracted");
  ok(imgs[0] === "data:image/png;base64,AAA", "image data URL");
  ok(imgs[1] === "data:image/png;base64,BBB", "missing mime defaults to png");
  ok(imgs[2] === "data:image/jpeg;base64,CCC", "resource blob image");
  ok(A.toolResultImages("plain text").length === 0, "string content → no images");
  ok(A.toolResultImages(null).length === 0, "null safe");
  ok(A.toolResultImages([{ type: "image" }]).length === 0, "image block without data skipped");
}

// ---------------------------------------------------------------- headers

{
  const h = A.parseHeaders("Authorization: Bearer abc\nX-Custom: yes\n\nbadline\n: noname");
  ok(h.Authorization === "Bearer abc" && h["X-Custom"] === "yes", "headers parsed");
  ok(Object.keys(h).length === 2, "invalid lines skipped");
  ok(A.headersToText(h).split("\n").length === 2, "headers roundtrip");
  ok(A.parseHeaders("").Authorization === undefined, "empty text → empty");
  const rec = A.newServerRecord({ name: "T", url: "http://x", headers: h });
  ok(rec.id && rec.enabled === true && rec.addedAt > 0, "server record defaults");
}

console.log(`\nAssistant mode: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);