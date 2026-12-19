// Manual "Generate title" guards (Roleplay Chat /chat) — pure Node, no browser.
// buildTitleMessages: transcript selection (prose + summaries only), head+tail
// char budget, mode-specific system prompt. cleanGenTitle: quote/markdown/
// punctuation cleanup, word-boundary cap. Run: node tests/test_chat_title.mjs

import { buildTitleMessages, cleanGenTitle } from "../endpoints/web/static/chat/chargen.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const msg = (role, content, extra = {}) => ({ role, content, kind: "normal", ...extra });
const rpChat = (messages) => ({ mode: "roleplay", title: "New chat", messages });
const asChat = (messages) => ({ mode: "assistant", title: "New assistant chat", messages });

// ---------------------------------------------------------------- message selection

{
  const chat = rpChat([
    msg("assistant", "The gate creaks open.", { name: "Narrator" }),
    msg("user", "I step inside."),
    msg("user", "[Lore: The Ashen Court]", { kind: "lore" }),
    msg("user", "🎲 Stealth check: 17", { kind: "dice" }),
    msg("assistant", "A shadow watches."),
    msg("user", "[Story summary so far]\nEarlier events.", { kind: "summary" }),
    { role: "tool", content: "tool output", kind: "normal" },
    msg("assistant", "   ", { name: "Narrator" }),
    msg("assistant", null),
  ]);
  const [sys, user] = buildTitleMessages(chat);
  ok(sys.role === "system" && user.role === "user", "system + user message pair");
  ok(user.content.includes("Narrator: The gate creaks open."), "assistant prose kept with speaker name");
  ok(user.content.includes("User: I step inside."), "user prose kept");
  ok(user.content.includes("Summary: [Story summary so far]"), "story summary kept (continuation sub-chats)");
  ok(!user.content.includes("[Lore:"), "lore injections excluded");
  ok(!user.content.includes("🎲"), "dice chips excluded");
  ok(!user.content.includes("tool output"), "tool results excluded");
  ok(!/Assistant:\s*$/m.test(user.content), "blank/null content excluded");
  ok(sys.content.includes("roleplay"), "roleplay system prompt");
  ok(/at most 6 words/i.test(sys.content), "length constraint in system prompt");
  ok(/ONLY the title/i.test(sys.content), "title-only constraint in system prompt");
}

{
  const [sys, user] = buildTitleMessages(asChat([msg("user", "How do I fix the parser?"), msg("assistant", "Try this…")]));
  ok(sys.content.includes("topic or task"), "assistant system prompt names the topic/task");
  ok(!sys.content.includes("roleplay"), "assistant prompt is not the roleplay one");
  ok(user.content.includes("Assistant: Try this…"), "unnamed assistant speaker falls back to Assistant");
}

{
  const legacy = { title: "Legacy", messages: [{ role: "user", content: "no kind field" }] };
  const [, user] = buildTitleMessages(legacy);
  ok(user.content.includes("no kind field"), "legacy messages without kind/mode still usable");
}

{
  const [, user] = buildTitleMessages(rpChat([]));
  ok(user.content.includes("(empty chat)"), "empty chat → explicit placeholder, not a crash");
  const [, u2] = buildTitleMessages({});
  ok(u2.content.includes("(empty chat)"), "missing messages array tolerated");
}

// ---------------------------------------------------------------- budget: head + tail

{
  const messages = [];
  for (let i = 0; i < 60; i++) messages.push(msg(i % 2 ? "assistant" : "user", `Message number ${i} `.padEnd(200, "x")));
  const [, user] = buildTitleMessages(rpChat(messages));
  ok(user.content.includes("Message number 0"), "opening message kept (story premise)");
  ok(user.content.includes("Message number 1"), "second message kept");
  ok(user.content.includes("Message number 59"), "most recent message kept");
  ok(!user.content.includes("Message number 30 "), "middle dropped when over budget");
  const transcript = user.content.split("Transcript:\n")[1].split("\n\nWrite the title now.")[0];
  ok(transcript.length <= 6000 + 400, "transcript within char budget (+ line labels)");
  const lines = transcript.split("\n");
  ok(lines[0].startsWith("User: Message number 0"), "head first, in order");
  ok(lines[lines.length - 1].includes("Message number 59"), "tail last, in order");
  const idx = lines.map((l) => parseInt((l.match(/Message number (\d+)/) || [])[1], 10));
  ok(idx.every((v, i) => i === 0 || v > idx[i - 1]), "kept messages stay in chronological order");
}

{
  const messages = [msg("user", "short one"), msg("assistant", "short two"), msg("user", "short three")];
  const [, user] = buildTitleMessages(rpChat(messages));
  ok(user.content.includes("short one") && user.content.includes("short two") && user.content.includes("short three"),
    "short chats keep every message");
}

{
  const long = "word ".repeat(500);
  const [, user] = buildTitleMessages(rpChat([msg("user", long)]), { perMsg: 100 });
  ok(user.content.includes("…"), "over-long message truncated with ellipsis");
  const line = user.content.split("\n").find((l) => l.startsWith("User:"));
  ok(line.length <= 100 + "User: ".length + 2, "per-message cap honored");
}

{
  const [, user] = buildTitleMessages(rpChat([msg("user", "a\n\nb   c")]), {});
  ok(user.content.includes("a b c"), "internal whitespace collapsed to single spaces");
}

// ---------------------------------------------------------------- cleanGenTitle

ok(cleanGenTitle("The Ashen Court") === "The Ashen Court", "plain title passes through");
ok(cleanGenTitle('"The Ashen Court"') === "The Ashen Court", "double quotes stripped");
ok(cleanGenTitle("“The Ashen Court”") === "The Ashen Court", "curly quotes stripped");
ok(cleanGenTitle("'The Ashen Court'") === "The Ashen Court", "single quotes stripped");
ok(cleanGenTitle("**The Ashen Court**") === "The Ashen Court", "bold markdown stripped");
ok(cleanGenTitle('"**The Ashen Court**"') === "The Ashen Court", "quotes + bold together stripped");
ok(cleanGenTitle("`The Ashen Court`") === "The Ashen Court", "backticks stripped");
ok(cleanGenTitle("## The Ashen Court") === "The Ashen Court", "markdown header stripped");
ok(cleanGenTitle("Title: The Ashen Court") === "The Ashen Court", "Title: prefix stripped");
ok(cleanGenTitle("title - The Ashen Court") === "The Ashen Court", "title - prefix stripped");
ok(cleanGenTitle("The Ashen Court.") === "The Ashen Court", "trailing period stripped");
ok(cleanGenTitle("The Ashen Court!") === "The Ashen Court", "trailing bang stripped");
ok(cleanGenTitle("The Ashen Court;") === "The Ashen Court", "trailing semicolon stripped");
ok(cleanGenTitle("\n\n  The Ashen Court \n") === "The Ashen Court", "surrounding whitespace/newlines trimmed");
ok(cleanGenTitle("Here you go:\nThe Ashen Court") === "Here you go", "first non-empty line wins (trailing colon stripped)");
ok(cleanGenTitle("The   Ashen\nCourt") === "The Ashen", "first line only, whitespace collapsed");
ok(cleanGenTitle("The Ashen Court\nA tale of fire") === "The Ashen Court", "second line dropped");
ok(cleanGenTitle("") === "", "empty string → empty");
ok(cleanGenTitle(null) === "", "null → empty");
ok(cleanGenTitle(undefined) === "", "undefined → empty");
ok(cleanGenTitle('""') === "", "only quotes → empty");
ok(cleanGenTitle("...") === "", "only punctuation → empty");
ok(cleanGenTitle("**") === "", "only markdown → empty");
ok(cleanGenTitle("Don't Stop Believin'") === "Don't Stop Believin", "apostrophes inside kept, trailing one stripped");
ok(cleanGenTitle("snake_case parser fix") === "snake_case parser fix", "internal underscores kept (assistant topics)");
ok(cleanGenTitle("Spider-Man: No Way Home") === "Spider-Man: No Way Home", "internal colon/hyphen kept");

{
  const long = "The Very Long Title Of The Ashen Court And Its Many Dark Secrets Revealed Tonight At Midnight";
  const t = cleanGenTitle(long);
  ok(t.length <= 80, "long title capped at 80");
  ok(long.startsWith(t), "cap keeps a prefix");
  ok(!t.endsWith(" ") && long[t.length] === " ", "cap lands on a word boundary");
  ok(cleanGenTitle("x".repeat(200)).length === 80, "single long word hard-capped");
  ok(cleanGenTitle("Short", 5) === "Short", "custom maxLen respected when under");
  ok(cleanGenTitle("One Two Three", 7) === "One Two", "custom maxLen cuts on word boundary");
}

console.log(`test_chat_title: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);