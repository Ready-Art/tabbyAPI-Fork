// Transcript export (Roleplay Chat /chat) — pure Node tests for the
// Markdown / plain-text / print-HTML builders, both chat modes.
// Run: node tests/test_transcript.mjs

import * as T from "../endpoints/web/static/chat/transcript.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const assistantChat = {
  mode: "assistant",
  title: "Fix the parser",
  messages: [
    { role: "user", kind: "normal", content: "Why does it crash?", ts: 1766140000000 },
    {
      role: "assistant", kind: "normal", content: "Let me look.\n\n```python\nprint('hi')\n```",
      reasoning: "Need the traceback first.", ts: 1766140010000,
      toolCalls: [{ id: "c1", name: "ot__run_command", arguments: { command: "cat err.log" } }],
    },
    { role: "tool", kind: "tool_result", toolCallId: "c1", name: "ot__run_command", content: "Traceback: boom", isError: false, status: "ok", ts: 1766140020000 },
    {
      role: "tool", kind: "tool_result", toolCallId: "c2", name: "ot__manage_desktop",
      content: "[image: image/png]", isError: false, status: "ok",
      images: ["data:image/png;base64,AAA"], ts: 1766140030000,
    },
    { role: "assistant", kind: "normal", content: "Fixed it.", ts: 1766140040000 },
  ],
};

const roleplayChat = {
  mode: "roleplay",
  title: "The Ashen Court",
  messages: [
    { role: "user", kind: "normal", content: "I bow.", ts: 1766140000000, images: ["data:image/png;base64,USR"] },
    { role: "assistant", kind: "normal", name: "Queen Mab", content: "*She smiles.* Welcome.", reasoning: "Play it cool.", ts: 1766140010000 },
    { role: "user", kind: "lore", title: "Court etiquette", content: "Bowing is mandatory." },
    { role: "user", kind: "dice", content: "🎲 d20 = 17 (success)" },
    { role: "user", kind: "summary", content: "[Story summary so far]\nArrived at court." },
    { role: "assistant", kind: "normal", name: "Queen Mab", content: "Rise.", sceneImage: "asset-1" },
  ],
};

// ---------------------------------------------------------------- markdown

{
  const md = T.chatToMarkdown(assistantChat);
  ok(md.startsWith("# Fix the parser"), "md title");
  ok(md.includes("assistant mode"), "md meta mode");
  ok(md.includes("## You"), "md user speaker");
  ok(md.includes("## Assistant"), "md assistant speaker");
  ok(md.includes("> 💭 **Thinking**") && md.includes("> Need the traceback first."), "md thinking blockquote");
  ok(md.includes("🔧 **Tool call: ot__run_command**"), "md tool call label");
  ok(md.includes("```json") && md.includes('"command": "cat err.log"'), "md tool args json fence");
  ok(md.includes("## Tool result: ot__run_command"), "md tool result speaker");
  ok(md.includes("Status: ✓ ok") && md.includes("Traceback: boom"), "md tool result status + body");
  ok(md.includes("![tool image](data:image/png;base64,AAA)"), "md tool image embedded");
  ok(md.includes("```python"), "md assistant code fence preserved");
  const txt = T.chatToText(assistantChat);
  ok(txt.startsWith("FIX THE PARSER"), "txt upper title");
  ok(txt.includes("[You]") && txt.includes("[Assistant]"), "txt speakers");
  ok(txt.includes("(Thinking)"), "txt thinking label");
  ok(txt.includes("-> Tool call: ot__run_command"), "txt tool call");
  ok(txt.includes("[Tool result: ot__manage_desktop]"), "txt tool result speaker");
  ok(txt.includes("[image]") && !txt.includes("base64"), "txt image placeholder, no base64");
  ok(!txt.includes("```json"), "txt tool args not wrapped in fences");
}

{
  const md = T.chatToMarkdown(roleplayChat, { userName: "Serah" });
  ok(md.includes("## Serah"), "md persona user name");
  ok(md.includes("## Queen Mab"), "md character speaker");
  ok(md.includes("## Lorebook: Court etiquette"), "md lore chip");
  ok(md.includes("## Dice"), "md dice chip");
  ok(md.includes("## Summary"), "md summary chip");
  ok(md.includes("![attachment](data:image/png;base64,USR)"), "md user attachment");
  ok(md.includes("*[scene image]*"), "md scene image placeholder");
  ok(md.includes("roleplay mode"), "md meta roleplay mode");
  const txt = T.chatToText(roleplayChat, { userName: "Serah" });
  ok(txt.includes("[Queen Mab]") && txt.includes("[Serah]"), "txt roleplay speakers");
  ok(txt.includes("[scene image]"), "txt scene placeholder");
}

// ---------------------------------------------------------------- print HTML

{
  const html = T.chatToPrintHtml(assistantChat);
  ok(html.startsWith("<!doctype html>"), "print doctype");
  ok(html.includes("<title>Fix the parser</title>"), "print title");
  ok(html.includes("💭 Thinking") && html.includes("Need the traceback first."), "print thinking visible (not collapsed)");
  ok(html.includes('<code class="lang-python">'), "print assistant markdown rendered");
  ok(!html.includes("code-copy"), "print copy buttons stripped");
  ok(html.includes("🔧 Tool call: ot__run_command"), "print tool call block");
  ok(html.includes("tool ok") && html.includes("Traceback: boom"), "print tool result ok");
  ok(html.includes('<img src="data:image/png;base64,AAA"'), "print tool image embedded");
  ok(html.includes("who user") && html.includes("who assistant"), "print speaker classes");
  const rp = T.chatToPrintHtml(roleplayChat, { userName: "Serah" });
  ok(rp.includes("Queen Mab") && rp.includes("Serah"), "print roleplay speakers");
  ok(rp.includes("*She smiles.* Welcome.") && !rp.includes("<em>"), "print roleplay prose pre-wrap (not md-rendered)");
  ok(rp.includes("[scene image]"), "print scene placeholder");
}

// ---------------------------------------------------------------- escaping

{
  const evil = {
    mode: "assistant",
    title: '<script>alert("t")</script>',
    messages: [
      { role: "user", content: '<img src=x onerror=alert("u")>' },
      { role: "assistant", content: "", toolCalls: [{ id: "x", name: '<b>t</b>', arguments: { a: "<script>" } }] },
      { role: "tool", toolCallId: "x", name: "<b>t</b>", content: '<script>alert("r")</script>', isError: true },
    ],
  };
  const html = T.chatToPrintHtml(evil);
  ok(!html.includes("<script>"), "print: no raw script tag anywhere");
  ok(html.includes("&lt;script&gt;"), "print: script text escaped");
  ok(!html.includes('onerror=alert("u")') || html.includes("&lt;img"), "print: user img injection escaped");
  ok(html.includes("tool err"), "print: error tool result class");
  const md = T.chatToMarkdown(evil);
  ok(md.includes('<script>alert("t")</script>'), "md keeps raw text (markdown is data, not executed)");
  const txt = T.chatToText(evil);
  ok(txt.includes('<script>alert("r")</script>'), "txt keeps raw text");
}

// ---------------------------------------------------------------- edge cases

{
  const empty = { mode: "assistant", title: "", messages: [] };
  ok(T.chatToMarkdown(empty).includes("# Untitled chat"), "md empty chat title fallback");
  ok(T.chatToText(empty).includes("UNTITLED CHAT"), "txt empty chat title fallback");
  ok(T.chatToPrintHtml(empty).includes("(no messages)"), "print empty chat note");
  const noTs = T.chatToMarkdown({ title: "x", messages: [{ role: "user", content: "hi" }] });
  ok(noTs.includes("## You\n"), "md message without ts has no dash suffix");
  const emptyResult = T.chatToPrintHtml({
    mode: "assistant", title: "x",
    messages: [{ role: "tool", toolCallId: "z", name: "t", content: "", isError: false }],
  });
  ok(emptyResult.includes("(empty result)"), "print empty tool result fallback");
}

console.log(`\nTranscript export: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);