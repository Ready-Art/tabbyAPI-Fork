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

// ---------------------------------------------------------------- file viewer

{
  const sup = A.fileToolSupport([{ name: "list_files" }, { name: "read_file" }, { name: "display_file" }, { name: "run_command" }]);
  ok(sup.list && sup.read && sup.display, "file tool support detected");
  const none = A.fileToolSupport([{ name: "run_command" }]);
  ok(!none.list && !none.read && !none.display, "non-file server unsupported");
  ok(!A.fileToolSupport(null).list, "null tools safe");
}

{
  // mcpJson — fastmcp wraps REST JSON in a text block (or text resource).
  const obj = { dir: "/home/user", entries: [] };
  ok(A.mcpJson([{ type: "text", text: JSON.stringify(obj) }]).dir === "/home/user", "JSON text block parsed");
  ok(A.mcpJson([{ type: "resource", resource: { text: JSON.stringify(obj) } }]).dir === "/home/user", "JSON resource text parsed");
  ok(A.mcpJson(JSON.stringify(obj)).dir === "/home/user", "string content parsed");
  ok(A.mcpJson([{ type: "text", text: "not json" }]) === null, "non-JSON → null");
  ok(A.mcpJson([{ type: "text", text: "[1,2]" }]) === null, "arrays rejected");
  ok(A.mcpJson([{ type: "text", text: "{broken" }]) === null, "broken JSON → null");
  ok(A.mcpJson(null) === null, "null safe");
}

{
  // parseFileList — Open-Terminal list_files shape; directories first.
  const listing = {
    dir: "/home/user/proj", writable: true,
    entries: [
      { name: "z.txt", type: "file", size: 120, modified: 1700000000 },
      { name: "src", type: "directory", size: 4096, modified: 1700000001 },
      { name: "a.txt", type: "file", size: 0, modified: 0 },
      { name: "docs", type: "directory", size: 4096, modified: 0 },
      null,
      { type: "file" }, // no name → dropped
    ],
  };
  const p = A.parseFileList([{ type: "text", text: JSON.stringify(listing) }]);
  ok(p && p.dir === "/home/user/proj", "list dir parsed");
  ok(p.entries.length === 4, "invalid entries dropped");
  ok(p.entries[0].name === "docs" && p.entries[1].name === "src", "directories first, name-sorted");
  ok(p.entries[2].name === "a.txt" && p.entries[3].name === "z.txt", "files name-sorted");
  ok(p.entries[3].size === 120 && p.entries[3].modified === 1700000000, "size/modified kept");
  ok(A.parseFileList([{ type: "text", text: "Directory not found" }]) === null, "error text → null");
  ok(A.parseFileList([{ type: "text", text: '{"dir":"/x"}' }]) === null, "missing entries → null");
}

{
  // parseFileRead — text JSON, plain text, images.
  const textRes = { path: "/home/user/a.py", content: "print('hi')\n", total_lines: 1 };
  const r = A.parseFileRead([{ type: "text", text: JSON.stringify(textRes) }]);
  ok(r.path === "/home/user/a.py" && r.text === "print('hi')\n" && r.totalLines === 1, "text JSON parsed");
  const r2 = A.parseFileRead([{ type: "text", text: "line1\nline2\nline3" }]);
  ok(r2.text === "line1\nline2\nline3" && r2.totalLines === 3, "plain text fallback + line count");
  const big = "x".repeat(A.TOOL_RESULT_CAP + 5000);
  ok(A.parseFileRead([{ type: "text", text: big }]).text.length === big.length, "viewer text NOT capped at 16k");
  const r3 = A.parseFileRead([{ type: "image", mimeType: "image/png", data: "AAA" }]);
  ok(r3.images.length === 1 && r3.images[0] === "data:image/png;base64,AAA" && r3.text === "", "image result");
  const r4 = A.parseFileRead([{ type: "resource", resource: { uri: "file://x.png", mimeType: "image/png", blob: "BBB" } }]);
  ok(r4.images.length === 1, "image resource blob");
  const r5 = A.parseFileRead([{ type: "text", text: JSON.stringify({ path: "/x", content: "" }) }]);
  ok(r5.text === "" && r5.totalLines === 1, "empty file content");
}

{
  const d = A.parseFileDisplay([{ type: "text", text: JSON.stringify({ path: "/home/user/out.png", exists: true }) }]);
  ok(d && d.path === "/home/user/out.png" && d.exists === true, "display_file parsed");
  ok(A.parseFileDisplay([{ type: "text", text: JSON.stringify({ path: "/x", exists: false }) }]).exists === false, "exists=false kept");
  ok(A.parseFileDisplay([{ type: "text", text: "nope" }]) === null, "non-JSON → null");
  ok(A.parseFileDisplay([{ type: "text", text: '{"exists":true}' }]) === null, "missing path → null");
}

{
  ok(A.langForPath("/a/b/main.py") === "python", "py → python");
  ok(A.langForPath("x/app.tsx") === "typescript", "tsx → typescript");
  ok(A.langForPath("README.md") === "markdown", "md → markdown");
  ok(A.langForPath("a/b/script.sh") === "bash", "sh → bash");
  ok(A.langForPath("Dockerfile") === "bash", "Dockerfile → bash");
  ok(A.langForPath("proj/Makefile") === "bash", "Makefile → bash");
  ok(A.langForPath("data.unknownext") === "plain", "unknown ext → plain");
  ok(A.langForPath("noext") === "plain", "no extension → plain");
  ok(A.langForPath("/a/b/photo.PNG") === "plain", "case-insensitive ext lookup");
  ok(A.isImagePath("/a/b/photo.PNG") && A.isImagePath("x.svg") && !A.isImagePath("x.py"), "image path detection");
}

{
  ok(A.joinPath("/home/user", "proj") === "/home/user/proj", "absolute join");
  ok(A.joinPath("/home/user/", "proj") === "/home/user/proj", "trailing slash collapsed");
  ok(A.joinPath(".", "proj") === "proj", "relative home join");
  ok(A.joinPath("/", "etc") === "/etc", "root join");
  ok(A.parentPath("/home/user/proj") === "/home/user", "parent absolute");
  ok(A.parentPath("/home") === "/", "parent of top level → root");
  ok(A.parentPath("/") === "/", "root stays root");
  ok(A.parentPath("proj") === ".", "relative single → home");
  ok(A.parentPath(".") === ".", "home stays home");
  ok(A.fmtSize(0) === "0 B", "bytes");
  ok(A.fmtSize(2048) === "2.0 KB", "KB");
  ok(A.fmtSize(5 * 1024 * 1024) === "5.0 MB", "MB");
  ok(A.fmtSize(1536) === "1.5 KB", "fractional");
}

// ---------------------------------------------------------------- tool readability

{
  ok(A.toolLabel("open-terminal__run_command").label === "Run command", "run_command label");
  ok(A.toolLabel("term__read_file").label === "Read file", "read_file label");
  ok(A.toolLabel("x__write_file").label === "Write file" && A.toolLabel("x__create_file").label === "Write file", "write/create label");
  ok(A.toolLabel("x__str_replace").label === "Edit file" && A.toolLabel("x__replace_file_content").label === "Edit file", "edit variants label");
  ok(A.toolLabel("x__grep_search").label === "Search content", "grep label");
  ok(A.toolLabel("x__list_files").label === "List directory", "list label");
  ok(A.toolLabel("x__display_file").label === "Show file", "display label");
  const unk = A.toolLabel("srv__do_thing_now");
  ok(unk.label === "Do Thing Now" && unk.icon === "🔧", "unknown tool prettified");
  ok(A.toolLabel("run_command").base === "run_command", "base strips server prefix");
  ok(A.toolLabel("").label === "Tool", "empty name safe");
}

{
  ok(A.toolKeyArg("t__run_command", { command: "ls -la" }) === "ls -la", "command key arg");
  ok(A.toolKeyArg("t__run_command", { cmd: "pwd" }) === "pwd", "cmd fallback");
  ok(A.toolKeyArg("t__read_file", { path: "/a/b.py" }) === "/a/b.py", "file path key arg");
  ok(A.toolKeyArg("t__edit_file", { file_path: "/x" }) === "/x", "file_path fallback");
  ok(A.toolKeyArg("t__grep_search", { pattern: "foo.*bar" }) === "foo.*bar", "grep pattern");
  ok(A.toolKeyArg("t__glob_search", { query: "**/*.js" }) === "**/*.js", "glob query");
  ok(A.toolKeyArg("t__list_files", { directory: "/home" }) === "/home", "list directory");
  ok(A.toolKeyArg("t__unknown", { z: "first", a: "second" }) === "first", "unknown → first string arg");
  ok(A.toolKeyArg("t__run_command", null) === "", "null args safe");
  ok(A.toolKeyArg("t__read_file", { path: 5 }) === "", "non-string arg ignored");
}

{
  ok(A.fileTouchPath("t__read_file", { path: "/a" }) === "/a", "read touches file");
  ok(A.fileTouchPath("t__write_file", { path: "/b" }) === "/b", "write touches file");
  ok(A.fileTouchPath("t__display_file", { path: "/c" }) === "/c", "display touches file");
  ok(A.fileTouchPath("t__str_replace", { file: "/d" }) === "/d", "edit touches file");
  ok(A.fileTouchPath("t__run_command", { command: "ls" }) === null, "command not a file touch");
  ok(A.fileTouchPath("t__list_files", { directory: "/x" }) === null, "list not a file touch");
  ok(A.fileTouchPath("t__grep_search", { pattern: "x" }) === null, "grep not a file touch");
  ok(A.fileTouchPath("t__read_file", {}) === null, "no path → null");
}

{
  // parseCommandResult — Open-Terminal structured JSON + fallbacks.
  const structured = [{ type: "text", text: JSON.stringify({ stdout: "hi\n", stderr: "", exit_code: 0 }) }];
  const r = A.parseCommandResult(structured);
  ok(r.structured && r.stdout === "hi\n" && r.stderr === "" && r.exitCode === 0 && r.ok === true, "structured exit 0");
  const r2 = A.parseCommandResult([{ type: "text", text: JSON.stringify({ stdout: "", stderr: "boom", exit_code: 2 }) }]);
  ok(r2.exitCode === 2 && r2.ok === false && r2.stderr === "boom", "structured non-zero exit");
  const r3 = A.parseCommandResult([{ type: "text", text: JSON.stringify({ output: "out", returncode: 0 }) }]);
  ok(r3.stdout === "out" && r3.exitCode === 0, "output/returncode field aliases");
  const r4 = A.parseCommandResult([{ type: "text", text: JSON.stringify({ stdout: "x", stderr: "warn" }) }]);
  ok(r4.exitCode === null && r4.ok === false, "no exit code + stderr → not ok");
  const r5 = A.parseCommandResult([{ type: "text", text: "plain output line" }]);
  ok(r5.structured === false && r5.stdout === "plain output line" && r5.exitCode === null && r5.ok === true, "unstructured text fallback");
  const r6 = A.parseCommandResult([{ type: "resource", resource: { text: JSON.stringify({ stdout: "res", exit_code: 0 }) } }]);
  ok(r6.structured && r6.stdout === "res", "JSON resource text parsed");
  ok(A.parseCommandResult(null).stdout === "", "null safe");
}

{
  // toolPrepInfo — incremental read of streamed raw tool-phase text.
  const head = '<atem:function_calls>\n<atem:invoke name="write_file">\n';
  const pathP = '<atem:parameter name="path">index.html</atem:parameter>\n';
  const openP = '<atem:parameter name="content"><!DOCTYPE html><html>';
  const full = head + pathP + openP + '<body>hi</body></html></atem:parameter>\n</atem:invoke>\n</atem:function_calls>';

  const e = A.toolPrepInfo("");
  ok(e.name === null && e.chars === 0 && e.openText === "", "empty text safe");
  ok(A.toolPrepInfo(null).chars === 0, "null safe");

  const h = A.toolPrepInfo(head);
  ok(h.name === "write_file", "invoke name extracted early");
  ok(h.openKey === null && h.openText === "", "no parameter yet");

  const p = A.toolPrepInfo(head + pathP);
  ok(p.params.path === "index.html", "completed parameter parsed");
  ok(A.toolKeyArg(p.name, p.params) === "index.html", "path usable as key arg");
  ok(p.openKey === null, "closed parameter not open");

  const o = A.toolPrepInfo(head + pathP + openP);
  ok(o.openKey === "content", "open parameter detected");
  ok(o.openText === "<!DOCTYPE html><html>", "open text = growing content");
  ok(o.params.path === "index.html", "completed params kept alongside open one");

  const f = A.toolPrepInfo(full);
  ok(f.openKey === null && f.openText === "", "all closed → nothing open");
  ok(f.params.content === "<!DOCTYPE html><html><body>hi</body></html>", "content parameter complete");
  ok(f.chars === full.length, "chars = total tool text length");

  // Chunk-split robustness: every prefix of the full text parses without throwing,
  // and the name/path appear as soon as their markers complete.
  let sawName = false, sawPath = false, sawOpen = false, charsOk = true;
  for (let i = 0; i <= full.length; i++) {
    const pre = full.slice(0, i);
    const info = A.toolPrepInfo(pre);
    charsOk = charsOk && info.chars === pre.length;
    if (pre.includes('name="write_file"')) sawName = sawName || info.name === "write_file";
    if (pre.includes("</atem:parameter>")) sawPath = sawPath || info.params.path === "index.html";
    if (pre.includes('name="content">')) sawOpen = sawOpen || info.openKey === "content";
  }
  ok(charsOk, "every prefix reports its length");
  ok(sawName && sawPath && sawOpen, "name/path/open appear as markers complete");

  // Truncated mid-content (the max_tokens case): open tail keeps growing.
  const t = A.toolPrepInfo(head + pathP + openP + "<body>partial file");
  ok(t.openKey === "content" && t.openText === "<!DOCTYPE html><html><body>partial file", "truncated content tail");

  // Tag-format fallbacks.
  const m = A.toolPrepInfo('[TOOL_CALLS]run_command[ARGS]{"command": "ls"}');
  ok(m.name === "run_command", "mistral name fallback");
  const q = A.toolPrepInfo('<tool_call><function=write_file><parameter=path>x\n</parameter>\n</function>\n</tool_call>');
  ok(q.name === "write_file", "qwen function= fallback");
  ok(q.openText.length === q.chars, "fallback tail = raw text");
  const u = A.toolPrepInfo('some plain tool text');
  ok(u.name === null && u.openText === 'some plain tool text', "unknown format: raw tail, no name");
}

console.log(`\nAssistant mode: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
