// Chat transcript export — Markdown, plain text and a print-ready HTML
// document (the browser's print dialog saves it as PDF). Pure logic, no DOM;
// shared by roleplay and assistant modes. Escape-first everywhere: the only
// markdown-rendered path is mdAssistant (itself escape-first); everything
// else goes through esc().

import { mdAssistant } from "./markdown.js?v=20270102b";
import { esc } from "./highlight.js?v=20270102b";

const tsFmt = (ts) => (ts ? new Date(ts).toISOString().slice(0, 16).replace("T", " ") + " UTC" : "");

function speakerOf(m, opts) {
  if (m.kind === "summary") return "Summary";
  if (m.kind === "lore") return "Lorebook: " + (m.title || m.name || "entry");
  if (m.kind === "dice") return "Dice";
  if (m.role === "tool") return "Tool result: " + (m.name || "tool");
  if (m.role === "user") return opts.userName || "You";
  return m.name || "Assistant";
}

// Assistant tool calls live on the assistant record; render them right after
// that record's body so the transcript reads in execution order.
function toolCallsOf(m) {
  return Array.isArray(m.toolCalls) ? m.toolCalls : [];
}

const isAssistantMode = (chat) => (chat.mode || "roleplay") === "assistant";

function metaLine(chat) {
  const n = (chat.messages || []).length;
  return `ReadyArt Chat export · ${isAssistantMode(chat) ? "assistant" : "roleplay"} mode · ${tsFmt(Date.now())} · ${n} message${n === 1 ? "" : "s"}`;
}

// ---------------------------------------------------------------- markdown

export function chatToMarkdown(chat, opts = {}) {
  const out = [`# ${chat.title || "Untitled chat"}`, "", `> ${metaLine(chat)}`, ""];
  for (const m of chat.messages || []) {
    const who = speakerOf(m, opts);
    out.push(`## ${who}${m.ts ? " — " + tsFmt(m.ts) : ""}`, "");
    if (m.kind === "summary") {
      out.push(m.content || "", "");
      continue;
    }
    if (m.reasoning) {
      out.push("> 💭 **Thinking**", ...String(m.reasoning).split("\n").map((l) => "> " + l), "");
    }
    if (m.role === "tool") {
      out.push(`Status: ${m.isError ? "✗ error" : "✓ ok"}`, "", "```", m.content || "(empty result)", "```", "");
    } else if (m.content) {
      out.push(m.content, "");
    }
    for (const tc of toolCallsOf(m)) {
      out.push(`🔧 **Tool call: ${tc.name}**`, "", "```json", JSON.stringify(tc.arguments || {}, null, 2), "```", "");
    }
    for (const u of m.images || []) out.push(`![${m.role === "tool" ? "tool image" : "attachment"}](${u})`, "");
    if (m.sceneImage) out.push("*[scene image]*", "");
    if (!m.content && !m.reasoning && !toolCallsOf(m).length && !(m.images || []).length && !m.sceneImage && m.role !== "tool") {
      out.push("*(empty)*", "");
    }
  }
  return out.join("\n");
}

// ---------------------------------------------------------------- plain text

export function chatToText(chat, opts = {}) {
  const out = [(chat.title || "Untitled chat").toUpperCase(), metaLine(chat), "=".repeat(60), ""];
  for (const m of chat.messages || []) {
    out.push(`[${speakerOf(m, opts)}]${m.ts ? " " + tsFmt(m.ts) : ""}`);
    if (m.reasoning) out.push("(Thinking)", m.reasoning, "");
    if (m.role === "tool") out.push(`Status: ${m.isError ? "error" : "ok"}`);
    if (m.content) out.push(m.content);
    for (const tc of toolCallsOf(m)) {
      out.push(`-> Tool call: ${tc.name}`, JSON.stringify(tc.arguments || {}, null, 2));
    }
    for (const _ of m.images || []) out.push("[image]");
    if (m.sceneImage) out.push("[scene image]");
    out.push("-".repeat(60), "");
  }
  return out.join("\n");
}

// ---------------------------------------------------------------- print HTML (PDF)

const PRINT_CSS = `
  :root { color-scheme: light; }
  body { font: 13px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #1a1d21; margin: 28px auto; max-width: 800px; padding: 0 16px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .meta { color: #666; font-size: 11.5px; margin: 0 0 18px; border-bottom: 1px solid #ddd; padding-bottom: 10px; }
  section { margin: 0 0 16px; page-break-inside: avoid; }
  .who { font-weight: 700; font-size: 12.5px; color: #333; margin-bottom: 3px; }
  .who .ts { font-weight: 400; color: #888; font-size: 11px; margin-left: 6px; }
  .who.user { color: #1c5fb8; } .who.assistant { color: #2e7d32; }
  .body { white-space: pre-wrap; overflow-wrap: anywhere; }
  .body.md { white-space: normal; }
  .body.md p { margin: 6px 0; } .body.md h1, .body.md h2, .body.md h3 { margin: 10px 0 4px; font-size: 15px; }
  .body.md pre { background: #f4f5f7; border: 1px solid #ddd; border-radius: 6px; padding: 8px 10px; font-size: 11.5px; overflow-x: auto; white-space: pre-wrap; }
  .body.md code { font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-size: 12px; }
  .body.md blockquote { border-left: 3px solid #ccc; margin: 6px 0; padding: 2px 12px; color: #555; }
  .body.md table { border-collapse: collapse; } .body.md th, .body.md td { border: 1px solid #ccc; padding: 3px 8px; }
  .thinking { border-left: 3px solid #b9a4d8; background: #f6f2fb; padding: 6px 10px; margin: 4px 0; color: #555; white-space: pre-wrap; font-size: 12px; }
  .thinking .lbl, .tool .lbl { font-weight: 700; font-size: 11.5px; display: block; margin-bottom: 3px; }
  .tool { border: 1px solid #ddd; border-left: 3px solid #8a8f98; border-radius: 6px; background: #f8f9fa; padding: 6px 10px; margin: 6px 0; font-size: 12px; }
  .tool.ok { border-left-color: #2e7d32; } .tool.err { border-left-color: #c62828; }
  .tool pre { margin: 4px 0 0; background: #fff; border: 1px solid #e0e0e0; border-radius: 4px; padding: 6px 8px; font-size: 11px; white-space: pre-wrap; overflow-wrap: anywhere; }
  .imgs { margin-top: 6px; } .imgs img { max-width: 100%; max-height: 420px; border: 1px solid #ccc; border-radius: 6px; margin: 4px 6px 4px 0; }
  .chip { color: #777; font-style: italic; font-size: 12px; }
  .tok-com { color: #8a8f98; } .tok-str { color: #a31515; } .tok-kw { color: #0000ff; }
  .tok-num { color: #098658; } .tok-fn { color: #795e26; } .tok-type { color: #267f99; }
  @media print { body { margin: 0 auto; } section { page-break-inside: auto; } .tool, .thinking { page-break-inside: avoid; } }
`;

// mdAssistant emits a Copy button per code block — inert on paper, remove it.
const stripCopyButtons = (html) => html.replace(/<button class="code-copy"[^>]*>[\s\S]*?<\/button>/g, "");

function bodyHtml(m, chat) {
  if (m.role === "tool") {
    const cls = m.isError ? "err" : "ok";
    return `<div class="tool ${cls}"><span class="lbl">🔧 ${esc(m.name || "tool")} — ${m.isError ? "✗ error" : "✓ ok"}</span><pre>${esc(m.content || "(empty result)")}</pre></div>`;
  }
  if (m.kind === "summary" || m.kind === "lore" || m.kind === "dice" || !isAssistantMode(chat)) {
    return `<div class="body">${esc(m.content || "")}</div>`;
  }
  return `<div class="body md">${stripCopyButtons(mdAssistant(m.content || ""))}</div>`;
}

export function chatToPrintHtml(chat, opts = {}) {
  const parts = [
    "<!doctype html><html><head><meta charset=\"utf-8\">",
    `<title>${esc(chat.title || "Untitled chat")}</title>`,
    `<style>${PRINT_CSS}</style></head><body>`,
    `<h1>${esc(chat.title || "Untitled chat")}</h1>`,
    `<p class="meta">${esc(metaLine(chat))}</p>`,
  ];
  for (const m of chat.messages || []) {
    const who = speakerOf(m, opts);
    const cls = m.role === "user" ? "user" : m.role === "assistant" ? "assistant" : "";
    parts.push(`<section><div class="who ${cls}">${esc(who)}${m.ts ? `<span class="ts">${esc(tsFmt(m.ts))}</span>` : ""}</div>`);
    if (m.reasoning) parts.push(`<div class="thinking"><span class="lbl">💭 Thinking</span>${esc(m.reasoning)}</div>`);
    parts.push(bodyHtml(m, chat));
    for (const tc of toolCallsOf(m)) {
      parts.push(`<div class="tool"><span class="lbl">🔧 Tool call: ${esc(tc.name)}</span><pre>${esc(JSON.stringify(tc.arguments || {}, null, 2))}</pre></div>`);
    }
    const imgs = (m.images || []).map((u) => `<img src="${esc(u)}" alt="${m.role === "tool" ? "tool image" : "attachment"}">`).join("");
    if (imgs) parts.push(`<div class="imgs">${imgs}</div>`);
    if (m.sceneImage) parts.push(`<div class="chip">[scene image]</div>`);
    parts.push("</section>");
  }
  if (!(chat.messages || []).length) parts.push(`<p class="chip">(no messages)</p>`);
  parts.push("</body></html>");
  return parts.join("\n");
}