// Open-Terminal Terminal + Browser panel pure logic: manage_terminal /
// manage_browser result parsing, ANSI rendering, keystroke map.
// Run: node tests/test_terminal_browser.mjs

import * as TERM from "../endpoints/web/static/chat/terminal.js";
import * as BRW from "../endpoints/web/static/chat/browser.js";
import * as A from "../endpoints/web/static/chat/assistant.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
const txt = (obj) => [{ type: "text", text: JSON.stringify(obj) }];

// ---------------------------------------------------------------- terminal parsing

{
  const v = TERM.parseTerminalView(txt({ terminals: [{ session_id: "s1", command: "bash" }, { session_id: "s2", command: null }], session_id: "s1", output: "hello\r\n" }));
  ok(v && v.terminals.length === 2, "view: terminals parsed");
  ok(v.session_id === "s1" && v.output === "hello\r\n", "view: session_id + output");
  ok(v.terminals[0].command === "bash" && v.terminals[1].command === null, "view: commands");
  const empty = TERM.parseTerminalView(txt({ terminals: [] }));
  ok(empty && empty.terminals.length === 0 && empty.output === "", "view: empty terminals");
  ok(TERM.parseTerminalView([{ type: "text", text: "not json" }]) === null, "view: non-JSON → null");
  const c = TERM.parseTerminalCreate(txt({ session_id: "abc" }));
  ok(c && c.session_id === "abc", "create: session_id");
  ok(TERM.parseTerminalCreate(txt({})) === null, "create: missing session_id → null");
  ok(TERM.TERM_KEYS.ctrlc === "\x03" && TERM.TERM_KEYS.enter === "\r" && TERM.TERM_KEYS.up === "\x1b[A", "keystroke map");
}

// ---------------------------------------------------------------- ANSI rendering

{
  ok(TERM.stripAnsi("\x1b[31mred\x1b[0m") === "red", "stripAnsi SGR");
  ok(TERM.stripAnsi("\x1b]0;title\x07text") === "text", "stripAnsi OSC");
  ok(TERM.stripAnsi("a\r\nb") === "a\nb", "stripAnsi CR");
  ok(TERM.ansiToHtml("plain") === "plain", "ansi: plain text");
  ok(TERM.ansiToHtml("a<b>&c") === "a&lt;b&gt;&amp;c", "ansi: HTML escaped");
  const red = TERM.ansiToHtml("\x1b[31mred\x1b[0m");
  ok(red.includes("<span") && red.includes("red") && red.includes("color:"), "ansi: SGR color span");
  ok(TERM.ansiToHtml("line1\nline2") === "line1\nline2", "ansi: newlines");
  ok(TERM.ansiToHtml("abc\rX") === "Xbc", "ansi: carriage return overwrites");
  ok(TERM.ansiToHtml("a\tb").includes("a") && TERM.ansiToHtml("a\tb").includes("b"), "ansi: tab expands");
  const cleared = TERM.ansiToHtml("old\x1b[2Jnew");
  ok(cleared === "new", "ansi: clear screen resets");
  ok(!TERM.ansiToHtml("\x1b[2J").includes("old"), "ansi: no stale content after clear");
  ok(typeof TERM.ansiToHtml("\x1b[1;32mbold green\x1b[0m") === "string", "ansi: compound SGR");
}

// ---------------------------------------------------------------- browser parsing

{
  const v = BRW.parseBrowserView(txt({ tabs: [{ session_id: "t1", url: "https://a.test", title: "A", active: true }, { session_id: "t2", url: "https://b.test", title: "B", active: false }], url: "https://a.test", title: "A" }));
  ok(v && v.tabs.length === 2, "browser view: tabs parsed");
  ok(v.tabs[0].active === true && v.tabs[1].active === false, "browser view: active flag");
  ok(v.url === "https://a.test" && v.title === "A", "browser view: url + title");
  ok(BRW.parseBrowserView(txt({ tabs: [] })).tabs.length === 0, "browser view: empty tabs");
  const c = BRW.parseBrowserCreate(txt({ session_id: "t9", url: "https://x.test", title: "X" }));
  ok(c && c.session_id === "t9" && c.title === "X", "browser create: snapshot");
  ok(BRW.parseBrowserCreate(txt({ url: "https://x.test" })).session_id === null, "browser create: no session_id → null");
  const shot = BRW.browserScreenshot([{ type: "image", data: "QUJD", mimeType: "image/png" }]);
  ok(shot === "data:image/png;base64,QUJD", "browser screenshot: data URL");
  ok(BRW.browserScreenshot([{ type: "text", text: "no image" }]) === null, "browser screenshot: no image → null");
}

// ---------------------------------------------------------------- file browser mutations

{
  const sup = A.fileToolSupport([{ name: "list_files" }, { name: "read_file" }, { name: "run_command" }, { name: "write_file" }]);
  ok(sup.list && sup.read && sup.run && sup.write, "fileToolSupport detects run/write");
  ok(!A.fileToolSupport([{ name: "list_files" }]).run, "fileToolSupport: no run_command → run false");
  ok(A.shellQuote("plain") === "'plain'", "shellQuote plain");
  ok(A.shellQuote("a b") === "'a b'", "shellQuote spaces");
  ok(A.shellQuote("it's") === "'it'\\''s'", "shellQuote embedded single quote");
  ok(A.fileDeleteCommand("/x/y.txt", false) === "rm -- '/x/y.txt'", "delete file command");
  ok(A.fileDeleteCommand("/x/dir", true) === "rm -r -- '/x/dir'", "delete dir command recursive");
  ok(A.fileRenameCommand("/x/a.txt", "/x/b.txt") === "mv -- '/x/a.txt' '/x/b.txt'", "rename command");
  ok(A.makeDirCommand("/x/new") === "mkdir -- '/x/new'", "mkdir command");
  ok(A.fileDeleteCommand("a'b", false).includes("'\\''"), "delete quotes dangerous name");
}

console.log(`\nTerminal + Browser: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
