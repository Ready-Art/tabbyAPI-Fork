// Assistant Chat — pure logic for the general/agentic mode: prompt assembly
// (OAI tool protocol), MCP tool definitions, tool-result handling. No DOM.
//
// Message records in an assistant chat:
//   user      {role:"user", kind:"normal", content, images?}
//   assistant {role:"assistant", kind:"normal", content, reasoning?,
//              toolCalls?: [{id, name, arguments(object)}], usage?}
//   tool      {role:"tool", kind:"tool_result", toolCallId, name, content,
//              isError?, images?: [dataUrl]}  (images = screenshots etc.)
//   summary   {role:"user", kind:"summary", content}  (compaction)
//
// buildAssistantMessages replays them as OpenAI chat messages: assistant
// tool_calls followed by role:"tool" results. Dangling calls (a stopped
// agent loop) get synthetic "(cancelled)" results so the prompt stays valid.

import { uid } from "./store.js";

export { defaultAssistantSettings } from "./store.js";

export const DEFAULT_ASSISTANT_SYSTEM =
  "You are a helpful, precise assistant. Answer general questions clearly and directly. " +
  "Use GitHub-flavored markdown: fenced code blocks with a language tag for code, tables where " +
  "they help, and short headings for structure. When tools are available, use them to act on " +
  "the user's request (run commands, read or edit files, query services) instead of guessing; " +
  "verify results before reporting success, and say plainly when something failed. " +
  "Never fabricate tool output.";

// Coding preset for assistant chats backed by an Open-Terminal MCP server.
// Tool names match Open-Terminal's operation ids; the chat qualifies them
// with the server slug (e.g. open-terminal__run_command).
export const CODING_ASSISTANT_SYSTEM =
  "You are a precise coding assistant working inside the user's Open-Terminal sandbox through MCP tools. " +
  "Typical tools: run_command, read_file, write_file, replace_file_content, grep_search, glob_search, " +
  "list_files, manage_terminal, manage_browser, manage_desktop (names may carry the MCP server's prefix).\n\n" +
  "Workflow:\n" +
  "1. Inspect before changing: list and read the relevant files, check the project layout, language, " +
  "git status and test setup with small commands before editing anything.\n" +
  "2. Make minimal, targeted edits. Prefer replace_file_content for small changes; re-read a file " +
  "before editing when unsure of its current content.\n" +
  "3. Verify every change: run the project's tests, linter or the code itself with run_command and " +
  "read the actual output. Never claim success without seeing it pass.\n" +
  "4. For UI work, use manage_browser / manage_desktop screenshots to check results visually when " +
  "image results are available to you.\n" +
  "5. On failure, diagnose from the real error output, fix forward and re-verify. Report plainly " +
  "what worked and what did not.\n\n" +
  "Style: state the plan briefly before acting; show important code as fenced blocks with a language " +
  "tag; keep answers concise and technical. Never fabricate file contents or command output — read " +
  "them from the sandbox. Destructive operations (rm -rf, force pushes, dropping data) require the " +
  "user's explicit confirmation first.";

export const TOOL_RESULT_CAP = 16000;
export const DEFAULT_TOOL_ROUNDS = 8;
export const MAX_TOOL_ROUNDS = 24;

// ---------------------------------------------------------------- prompt

export function assistantSystem(chat) {
  const s = chat && typeof chat.systemPrompt === "string" ? chat.systemPrompt.trim() : "";
  return s || DEFAULT_ASSISTANT_SYSTEM;
}

export function buildAssistantMessages(chat) {
  const msgs = [{ role: "system", content: assistantSystem(chat) }];
  for (const m of chat.messages || []) {
    if (m.kind === "summary") {
      msgs.push({ role: "user", content: m.content || "" });
    } else if (m.role === "user") {
      if (m.images && m.images.length) {
        const parts = [];
        if (m.content) parts.push({ type: "text", text: m.content });
        for (const url of m.images) parts.push({ type: "image_url", image_url: { url } });
        msgs.push({ role: "user", content: parts });
      } else {
        msgs.push({ role: "user", content: m.content || "" });
      }
    } else if (m.role === "assistant") {
      const out = { role: "assistant", content: m.content || "" };
      if (m.toolCalls && m.toolCalls.length) {
        out.tool_calls = m.toolCalls.map((tc) => ({
          id: tc.id, type: "function",
          function: { name: tc.name, arguments: JSON.stringify(tc.arguments || {}) },
        }));
      }
      msgs.push(out);
    } else if (m.role === "tool") {
      // Opt-in vision: tool-result images ride along as content parts. Tabby
      // flattens them to text + vision aliases for ANY role, and the Gemma-4
      // template quotes tool strings without escaping, so the aliases survive.
      if ((chat.settings || {}).toolImagesToModel && m.images && m.images.length) {
        const parts = [{ type: "text", text: m.content || "" }];
        for (const url of m.images) parts.push({ type: "image_url", image_url: { url } });
        msgs.push({ role: "tool", tool_call_id: m.toolCallId, content: parts });
      } else {
        msgs.push({ role: "tool", tool_call_id: m.toolCallId, content: m.content || "" });
      }
    }
  }
  return repairToolSequence(msgs);
}

// Every assistant tool_call must be answered by a role:"tool" message before
// anything else; orphan tool messages are dropped. Keeps the chat template's
// tool-response scan valid after stops, edits and deletes.
export function repairToolSequence(msgs) {
  const out = [];
  let pending = []; // ids awaiting results
  const flushPending = () => {
    for (const id of pending) {
      out.push({ role: "tool", tool_call_id: id, content: "(cancelled — no result)" });
    }
    pending = [];
  };
  for (const m of msgs) {
    if (m.role === "tool") {
      const idx = pending.indexOf(m.tool_call_id);
      if (idx < 0) continue; // orphan result
      pending.splice(idx, 1);
      out.push(m);
      continue;
    }
    flushPending();
    out.push(m);
    if (m.role === "assistant" && m.tool_calls) {
      pending = m.tool_calls.map((tc) => tc.id);
    }
  }
  flushPending();
  return out;
}

export function assistantTokenEstimate(chat) {
  let chars = assistantSystem(chat).length;
  for (const m of chat.messages || []) {
    chars += (m.content || "").length + 24;
    if (m.toolCalls) {
      for (const tc of m.toolCalls) chars += JSON.stringify(tc.arguments || {}).length + (tc.name || "").length + 40;
    }
  }
  return Math.ceil(chars * (chat.calib > 0 ? chat.calib : 1 / 3.8));
}

// ---------------------------------------------------------------- MCP tools

export function serverSlug(name, used) {
  let slug = String(name || "server").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 24) || "server";
  let base = slug, n = 2;
  while (used.has(slug)) slug = base + "-" + n++;
  used.add(slug);
  return slug;
}

// MCP tools → OpenAI tool specs. Names are qualified <server-slug>__<tool>
// so multiple servers never collide; map resolves them back for execution.
export function mcpToolDefs(servers, toolsByServer) {
  const tools = [];
  const map = {};
  const used = new Set();
  for (const srv of servers || []) {
    if (srv.enabled === false) continue;
    const entry = toolsByServer && toolsByServer[srv.id];
    if (!entry || !Array.isArray(entry.tools)) continue;
    const slug = serverSlug(srv.name || "server", used);
    for (const t of entry.tools) {
      if (!t || typeof t.name !== "string" || !t.name) continue;
      const qname = slug + "__" + t.name;
      if (qname.length > 64 || map[qname]) continue;
      const params = t.inputSchema && typeof t.inputSchema === "object"
        ? t.inputSchema : { type: "object", properties: {} };
      tools.push({
        type: "function",
        function: {
          name: qname,
          description: String(t.description || "").slice(0, 1024),
          parameters: params,
        },
      });
      map[qname] = { serverId: srv.id, tool: t.name };
    }
  }
  return { tools, map };
}

// MCP result content blocks → plain text for the model (capped).
export function toolResultText(content) {
  let text;
  if (typeof content === "string") text = content;
  else if (Array.isArray(content)) {
    text = content.map((b) => {
      if (!b || typeof b !== "object") return String(b ?? "");
      if (b.type === "text") return b.text || "";
      if (b.type === "image") return `[image: ${b.mimeType || "unknown type"}]`;
      if (b.type === "resource") return JSON.stringify(b.resource ?? b);
      return JSON.stringify(b);
    }).join("\n");
  } else text = content == null ? "" : JSON.stringify(content);
  if (text.length > TOOL_RESULT_CAP) {
    text = text.slice(0, TOOL_RESULT_CAP) + `\n…[truncated — ${text.length - TOOL_RESULT_CAP} more chars]`;
  }
  return text;
}

// MCP result content → display parts (text + inline images).
export function toolResultDisplay(content) {
  const parts = [];
  if (typeof content === "string") return [{ type: "text", text: content }];
  for (const b of Array.isArray(content) ? content : []) {
    if (!b || typeof b !== "object") continue;
    if (b.type === "text") parts.push({ type: "text", text: b.text || "" });
    else if (b.type === "image" && b.data) {
      parts.push({ type: "image", url: `data:${b.mimeType || "image/png"};base64,${b.data}` });
    } else if (b.type === "resource") {
      const r = b.resource || {};
      if (r.text) parts.push({ type: "text", text: r.text });
      else if (r.blob) parts.push({ type: "image", url: `data:${r.mimeType || "application/octet-stream"};base64,${r.blob}` });
      else parts.push({ type: "text", text: JSON.stringify(r) });
    } else parts.push({ type: "text", text: JSON.stringify(b) });
  }
  return parts;
}

// MCP result content → inline image data URLs (screenshots, generated images).
// Covers native image blocks and embedded resource blobs with an image mime
// type (fastmcp wraps binary Open-Terminal responses as image blocks).
export function toolResultImages(content) {
  const urls = [];
  for (const b of Array.isArray(content) ? content : []) {
    if (!b || typeof b !== "object") continue;
    if (b.type === "image" && b.data) {
      urls.push(`data:${b.mimeType || "image/png"};base64,${b.data}`);
    } else if (b.type === "resource") {
      const r = b.resource || {};
      if (r.blob && /^image\//.test(r.mimeType || "")) {
        urls.push(`data:${r.mimeType};base64,${r.blob}`);
      }
    }
  }
  return urls;
}

// ---------------------------------------------------------------- server config

// "Header-Name: value" lines → object (browser-side server config).
export function parseHeaders(text) {
  const out = {};
  for (const line of String(text || "").split("\n")) {
    const t = line.trim();
    if (!t) continue;
    const i = t.indexOf(":");
    if (i <= 0) continue;
    const k = t.slice(0, i).trim();
    const v = t.slice(i + 1).trim();
    if (k && v) out[k] = v;
  }
  return out;
}

export function headersToText(headers) {
  return Object.entries(headers || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
}

export function newServerRecord(fields) {
  return {
    id: uid(),
    name: fields.name || "MCP server",
    url: fields.url || "",
    headers: fields.headers || {},
    enabled: fields.enabled !== false,
    addedAt: Date.now(),
  };
}