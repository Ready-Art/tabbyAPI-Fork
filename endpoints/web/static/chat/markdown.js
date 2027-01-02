// Assistant Chat — safe markdown renderer for general/agentic replies.
// Escape-first: every text leaf is HTML-escaped; the only tags emitted are
// the fixed set below. Fenced code blocks get language labels, syntax
// highlighting (highlight.js) and a copy button (bound by app.js via event
// delegation on .code-copy). No raw HTML path exists.

import { highlight, resolveLang, esc } from "./highlight.js?v=20270102b";

const CODE_MARK = "\u0000";
const INLINE_MARK = "\u0001";

function safeUrl(url) {
  const u = String(url || "").trim();
  if (/^(https?:\/\/|mailto:)/i.test(u) && !/[\u0000-\u001f]/.test(u)) return u;
  return "";
}

// ---------------------------------------------------------------- inline

export function mdInline(raw) {
  // Keep CODE_MARK (\u0000) intact — block placeholders may sit inside a
  // paragraph line (streaming fence) and are restored by mdAssistant.
  let text = String(raw || "").replace(/\u0001/g, "");
  const stash = [];
  const keep = (html) => INLINE_MARK + (stash.push(html) - 1) + INLINE_MARK;

  text = text.replace(/(`+)([\s\S]*?)\1/g, (_, _t, code) =>
    keep("<code>" + esc(code.replace(/^ | $/g, "")) + "</code>"));
  text = text.replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (_, alt, url) => {
    const u = safeUrl(url);
    if (!u) return esc(alt || url);
    return keep(`<a href="${esc(u)}" target="_blank" rel="noopener noreferrer nofollow">🖼 ${esc(alt || u)}</a>`);
  });
  text = text.replace(/\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (_, label, url) => {
    const u = safeUrl(url);
    if (!u) return esc(label);
    return keep(`<a href="${esc(u)}" target="_blank" rel="noopener noreferrer nofollow">${esc(label)}</a>`);
  });

  text = esc(text);
  // Bare URLs (code/link placeholders are already protected).
  text = text.replace(/(^|[\s(])(https?:\/\/[^\s<>()"']+)/g, (_, pre, url) =>
    pre + keep(`<a href="${esc(url)}" target="_blank" rel="noopener noreferrer nofollow">${esc(url)}</a>`));
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
  text = text.replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
  text = text.replace(/~~([^~]+)~~/g, "<del>$1</del>");
  text = text.replace(/\n/g, "<br>");

  return text.replace(new RegExp(INLINE_MARK + "(\\d+)" + INLINE_MARK, "g"), (_, i) => stash[Number(i)]);
}

// ---------------------------------------------------------------- blocks

function indentOf(line) {
  const m = line.match(/^[ \t]*/);
  return m[0].replace(/\t/g, "  ").length;
}

const ITEM_RE = /^([ \t]*)([-*+]|\d+[.)])[ \t]+(.*)$/;
const HR_RE = /^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$/;
const HEAD_RE = /^(#{1,6})[ \t]+(.*)$/;
const QUOTE_RE = /^[ \t]*>[ \t]?(.*)$/;
const TABLE_SEP_RE = /^[ \t]*\|?[ \t]*:?-{2,}[ \t:|-]*$/;

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  return s.split("|").map((c) => c.trim());
}

function renderList(lines, start) {
  const first = lines[start].match(ITEM_RE);
  const baseIndent = indentOf(lines[start]);
  const ordered = /^\d/.test(first[2]);
  const items = [];
  let i = start;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      // Loose list: a blank line continues only if the next non-blank line
      // is another item at the same level.
      let j = i + 1;
      while (j < lines.length && !lines[j].trim()) j++;
      const m = j < lines.length && lines[j].match(ITEM_RE);
      if (m && indentOf(lines[j]) === baseIndent && /^\d/.test(m[2]) === ordered) {
        i = j;
        continue;
      }
      break;
    }
    const m = line.match(ITEM_RE);
    if (!m) break;
    const ind = indentOf(line);
    if (ind < baseIndent) break;
    if (ind > baseIndent) {
      const sub = renderList(lines, i);
      if (items.length) items[items.length - 1].sub += sub.html;
      else items.push({ text: "", sub: sub.html });
      i = sub.next;
      continue;
    }
    if (/^\d/.test(m[2]) !== ordered) break;
    let text = m[3];
    i++;
    while (
      i < lines.length && lines[i].trim() && !ITEM_RE.test(lines[i]) &&
      indentOf(lines[i]) > baseIndent && !HEAD_RE.test(lines[i])
    ) {
      text += "\n" + lines[i].trim();
      i++;
    }
    items.push({ text, sub: "" });
  }
  const tag = ordered ? "ol" : "ul";
  const html = `<${tag}>` + items.map((it) => `<li>${mdInline(it.text)}${it.sub}</li>`).join("") + `</${tag}>`;
  return { html, next: i };
}

function renderBlocks(text) {
  const lines = text.split("\n");
  const out = [];
  let i = 0;
  let para = [];
  const flushPara = () => {
    if (para.length) {
      out.push("<p>" + mdInline(para.join("\n")) + "</p>");
      para = [];
    }
  };
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { flushPara(); i++; continue; }
    if (line.includes(CODE_MARK)) { flushPara(); out.push(line); i++; continue; }
    const head = line.match(HEAD_RE);
    if (head) {
      flushPara();
      const lvl = head[1].length;
      out.push(`<h${lvl}>${mdInline(head[2])}</h${lvl}>`);
      i++;
      continue;
    }
    if (HR_RE.test(line)) { flushPara(); out.push("<hr>"); i++; continue; }
    if (QUOTE_RE.test(line)) {
      flushPara();
      const quoted = [];
      while (i < lines.length && (QUOTE_RE.test(lines[i]) || (lines[i].trim() && quoted.length && !ITEM_RE.test(lines[i]) && !HEAD_RE.test(lines[i])))) {
        const qm = lines[i].match(QUOTE_RE);
        quoted.push(qm ? qm[1] : lines[i]);
        i++;
      }
      out.push("<blockquote>" + renderBlocks(quoted.join("\n")) + "</blockquote>");
      continue;
    }
    if (ITEM_RE.test(line)) {
      flushPara();
      const list = renderList(lines, i);
      out.push(list.html);
      i = list.next;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      flushPara();
      const header = splitRow(line);
      const aligns = splitRow(lines[i + 1]).map((c) => {
        const l = c.startsWith(":"), r = c.endsWith(":");
        return l && r ? "center" : r ? "right" : l ? "left" : "";
      });
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(splitRow(lines[i]));
        i++;
      }
      const cell = (tag, content, idx) => {
        const a = aligns[idx];
        return `<${tag}${a ? ` style="text-align:${a}"` : ""}>${mdInline(content)}</${tag}>`;
      };
      out.push(
        `<div class="md-table-wrap"><table><thead><tr>` +
        header.map((c, idx) => cell("th", c, idx)).join("") +
        `</tr></thead><tbody>` +
        rows.map((r) => "<tr>" + header.map((_, idx) => cell("td", r[idx] || "", idx)).join("") + "</tr>").join("") +
        `</tbody></table></div>`
      );
      continue;
    }
    para.push(line);
    i++;
  }
  flushPara();
  return out.join("\n");
}

// ---------------------------------------------------------------- entry

export function mdAssistant(text) {
  let src = String(text || "").replace(/\r\n?/g, "\n").replace(/\u0000/g, "");
  const blocks = [];
  // Fenced code (closed or still streaming open).
  src = src.replace(/```([^\n`]*)\n?([\s\S]*?)(?:```|$)/g, (_, info, code) => {
    const lang = resolveLang(info);
    const label = String(info || "").trim().split(/\s+/)[0] || "code";
    const html =
      `<div class="code-block"><div class="code-head"><span class="code-lang">${esc(label)}</span>` +
      `<button class="code-copy" type="button" title="Copy code">⧉ Copy</button></div>` +
      `<pre><code class="lang-${esc(lang)}">${highlight(code.replace(/\n$/, ""), info)}</code></pre></div>`;
    return CODE_MARK + (blocks.push(html) - 1) + CODE_MARK;
  });
  let html = renderBlocks(src);
  html = html.replace(new RegExp(CODE_MARK + "(\\d+)" + CODE_MARK, "g"), (_, i) => blocks[Number(i)]);
  return html;
}