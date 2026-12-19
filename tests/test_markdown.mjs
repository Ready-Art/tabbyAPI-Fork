// Assistant markdown renderer + syntax highlighter — pure Node tests.
// Escape-first safety: no raw HTML path may exist for model output.
// Run: node tests/test_markdown.mjs

import { mdAssistant, mdInline } from "../endpoints/web/static/chat/markdown.js";
import { highlight, resolveLang } from "../endpoints/web/static/chat/highlight.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- safety

{
  const xss = mdAssistant('<img src=x onerror=alert(1)> <script>alert("x")</script>');
  ok(!xss.includes("<img") && !xss.includes("<script"), "raw HTML escaped");
  ok(xss.includes("&lt;script&gt;"), "script shown as text");
  const codeXss = mdAssistant("```html\n<script>alert(1)</script>\n```");
  ok(!codeXss.includes("<script>alert"), "code block content escaped");
  ok(codeXss.includes("&lt;script") && !/<script/.test(codeXss), "code shown escaped (token spans may split entities)");
  const linkXss = mdAssistant("[click](javascript:alert(1))");
  ok(!linkXss.includes("javascript:"), "javascript: URL rejected");
  const linkXss2 = mdAssistant("[click](JaVaScRiPt:alert(1))");
  ok(!linkXss2.toLowerCase().includes("javascript:"), "case-insensitive scheme reject");
  const dataLink = mdAssistant("[x](data:text/html,<script>)");
  ok(!dataLink.includes("data:text/html"), "data: URL rejected");
  const inlineXss = mdInline("`<b>` and **<i>**");
  ok(!inlineXss.includes("<b>") && !inlineXss.includes("<i>"), "inline HTML escaped");
}

// ---------------------------------------------------------------- inline

{
  ok(mdInline("**bold**") === "<strong>bold</strong>", "bold");
  ok(mdInline("__bold__") === "<strong>bold</strong>", "bold underscore");
  ok(mdInline("*it*").includes("<em>it</em>"), "italic");
  ok(mdInline("~~gone~~") === "<del>gone</del>", "strikethrough");
  ok(mdInline("`code`") === "<code>code</code>", "inline code");
  ok(mdInline("``a`b``") === "<code>a`b</code>", "double-backtick span");
  ok(mdInline("snake_case_word").includes("snake_case_word"), "underscores in identifiers untouched");
  const link = mdInline("[docs](https://example.com)");
  ok(link.includes('href="https://example.com"') && link.includes('rel="noopener noreferrer nofollow"'), "safe link attrs");
  ok(link.includes(">docs</a>"), "link label");
  const mail = mdInline("[mail](mailto:a@b.c)");
  ok(mail.includes("mailto:a@b.c"), "mailto allowed");
  const bare = mdInline("see https://example.com/x now");
  ok(bare.includes('href="https://example.com/x"'), "bare URL autolinked");
  const img = mdInline("![alt](https://x/y.png)");
  ok(img.includes("🖼") && img.includes('href="https://x/y.png"'), "image rendered as link");
  ok(mdInline("a\nb").includes("<br>"), "newline → br");
  ok(mdInline("**bold `code`**").includes("<strong>bold <code>code</code></strong>"), "code inside bold");
}

// ---------------------------------------------------------------- blocks

{
  ok(mdAssistant("# Title").startsWith("<h1>"), "h1");
  ok(mdAssistant("###### Small").startsWith("<h6>"), "h6");
  ok(mdAssistant("---") === "<hr>", "hr");
  ok(mdAssistant("para one\n\npara two").split("<p>").length === 3, "two paragraphs");
  ok(mdAssistant("> quoted").includes("<blockquote>"), "blockquote");
  const ul = mdAssistant("- a\n- b\n- c");
  ok(ul.includes("<ul>") && ul.split("<li>").length === 4, "unordered list");
  const ol = mdAssistant("1. a\n2. b");
  ok(ol.includes("<ol>") && ol.split("<li>").length === 3, "ordered list");
  const nested = mdAssistant("- a\n  - a1\n  - a2\n- b");
  ok(nested.includes("<ul>") && nested.indexOf("<ul>", nested.indexOf("<ul>") + 1) > 0, "nested list");
  ok(nested.split("<li>").length === 5, "nested item count");
  const loose = mdAssistant("- a\n\n- b");
  ok(loose.split("<li>").length === 3, "loose list stays one list");
  const table = mdAssistant("| a | b |\n|---|---:|\n| 1 | 2 |");
  ok(table.includes("<table>") && table.includes("<th>") && table.includes('text-align:right'), "table + alignment");
  ok(table.includes("<td>1</td>") || table.includes(">1</td>"), "table cells");
  ok(mdAssistant("| a |\n|---|\n| <b> |").includes("&lt;b&gt;"), "table cells escaped");
}

// ---------------------------------------------------------------- code fences

{
  const py = mdAssistant("```python\ndef f(x):\n    return x + 1  # note\n```");
  ok(py.includes('class="code-block"'), "code block wrapper");
  ok(py.includes('class="code-lang">python<'), "language label");
  ok(py.includes('class="code-copy"'), "copy button");
  ok(py.includes('tok-kw">def<'), "keyword highlighted");
  ok(py.includes('tok-com">'), "comment highlighted");
  ok(py.includes("return"), "code text present");
  const js = mdAssistant("```js\nconst s = `tpl ${x}`;\n```");
  ok(js.includes('tok-str">'), "template literal highlighted");
  ok(js.includes("code-lang\">js<"), "alias label kept as written");
  const unknown = mdAssistant("```brainfuck\n++[>++<-]\n```");
  ok(unknown.includes("++[&gt;++&lt;-]"), "unknown language → escaped plain");
  const streaming = mdAssistant("```python\ndef f():");
  ok(streaming.includes("code-block") && streaming.includes("def"), "unclosed fence renders while streaming");
  const inlineFence = mdAssistant("text before\n```sh\necho hi\n```\nafter");
  ok(inlineFence.includes("<p>text before</p>") && inlineFence.includes("code-block") && inlineFence.includes("<p>after</p>"), "fence between paragraphs");
  const empty = mdAssistant("");
  ok(empty === "", "empty input");
}

// ---------------------------------------------------------------- highlighter

{
  ok(resolveLang("Python") === "python", "case-insensitive lang");
  ok(resolveLang("c++") === "cpp", "c++ alias");
  ok(resolveLang("shell") === "bash", "shell alias");
  ok(resolveLang("nonsense") === "plain", "unknown → plain");
  const h = highlight('x = "str" # com\n123', "python");
  ok(h.includes('tok-str">"str"<') || h.includes('tok-str">'), "python string");
  ok(h.includes('tok-num">123<'), "python number");
  ok(h.includes('tok-com"># com<'), "python comment");
  const notKw = highlight("foobar = 1", "python");
  ok(!notKw.includes('tok-kw">foobar<'), "non-keyword identifier not keyword");
  ok(notKw.includes("foobar"), "identifier still emitted");
  const kwAfterIdent = highlight("foobar def", "python");
  ok(kwAfterIdent.includes('tok-kw">def<'), "keyword after non-keyword still highlighted");
  const sql = highlight("SELECT * FROM t", "sql");
  ok(sql.includes('tok-kw">SELECT<'), "SQL case-insensitive keywords");
  const esc = highlight("<b>&", "plain");
  ok(esc === "&lt;b&gt;&amp;", "plain escape");
  const bash = highlight("echo $HOME ${VAR}", "bash");
  ok(bash.includes('tok-type">$HOME<'), "bash variable");
  // Long code performance sanity (streaming re-renders): 20k chars fast.
  const big = Array.from({ length: 400 }, (_, i) => `def f${i}(x):  # comment ${i}\n    return "s${i}" + str(${i})`).join("\n");
  const t0 = Date.now();
  const bigHtml = highlight(big, "python");
  const dt = Date.now() - t0;
  ok(bigHtml.includes('tok-kw">def<') && dt < 1500, `20k-char highlight sane (${dt}ms)`);
}

console.log(`\nAssistant markdown: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);