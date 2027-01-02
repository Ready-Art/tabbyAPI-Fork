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

import { uid } from "./store.js?v=20270102b";
import { expandMacros } from "./macros.js?v=20270102b";

export { defaultAssistantSettings } from "./store.js?v=20270102b";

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
  "list_files, display_file, manage_terminal, manage_browser, manage_desktop (names may carry the MCP server's prefix).\n\n" +
  "Workflow:\n" +
  "1. Inspect before changing: list and read the relevant files, check the project layout, language, " +
  "git status and test setup with small commands before editing anything.\n" +
  "2. Make minimal, targeted edits. Prefer replace_file_content for small changes; re-read a file " +
  "before editing when unsure of its current content.\n" +
  "3. Verify every change: run the project's tests, linter or the code itself with run_command and " +
  "read the actual output. Never claim success without seeing it pass.\n" +
  "4. For UI work, use manage_browser / manage_desktop screenshots to check results visually when " +
  "image results are available to you.\n" +
  "5. When delivering a file the user should SEE (report, image, generated artifact), call display_file " +
  "with its path — it opens in the user's Files viewer.\n" +
  "6. On failure, diagnose from the real error output, fix forward and re-verify. Report plainly " +
  "what worked and what did not.\n\n" +
  "Style: state the plan briefly before acting; show important code as fenced blocks with a language " +
  "tag; keep answers concise and technical. Never fabricate file contents or command output — read " +
  "them from the sandbox. Destructive operations (rm -rf, force pushes, dropping data) require the " +
  "user's explicit confirmation first.";

export const TOOL_RESULT_CAP = 16000;
export const DEFAULT_TOOL_ROUNDS = 8;
export const MAX_TOOL_ROUNDS = 200;

// ---------------------------------------------------------------- prompt

export function assistantSystem(chat, kbSystem = "") {
  const s = chat && typeof chat.systemPrompt === "string" ? chat.systemPrompt.trim() : "";
  const base = s || DEFAULT_ASSISTANT_SYSTEM;
  // Full-context knowledge-base documents ride the stable system block.
  return kbSystem ? base + "\n\n" + kbSystem : base;
}

export function buildAssistantMessages(chat, kbSystem = "") {
  let sys = assistantSystem(chat, kbSystem);
  // Opt-in (settings.macrosEnabled, default off): expand STATIC template macros
  // in the system prompt. Dynamic macros stay literal here to protect the cache.
  if ((chat.settings || {}).macrosEnabled) sys = expandMacros(sys, { chat }, {});
  const msgs = [{ role: "system", content: sys }];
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

export function assistantTokenEstimate(chat, kbSystem = "") {
  let chars = assistantSystem(chat, kbSystem).length;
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

// ---------------------------------------------------------------- file viewer
// Open-Terminal-style MCP file tools (list_files / read_file / display_file)
// behind the assistant Files panel. Pure parsing + path helpers; no DOM.

export const FILE_PAGE_LINES = 2000;

export function fileToolSupport(tools) {
  const names = new Set((Array.isArray(tools) ? tools : []).map((t) => t && t.name).filter(Boolean));
  return {
    list: names.has("list_files"), read: names.has("read_file"), display: names.has("display_file"),
    write: names.has("write_file"), run: names.has("run_command"),
  };
}

// POSIX single-quote shell escaping (safe for arbitrary paths in run_command).
export function shellQuote(s) {
  return "'" + String(s == null ? "" : s).replace(/'/g, "'\\''") + "'";
}

// run_command strings for file-browser mutations (Open-Terminal has no dedicated
// delete/rename tools). `--` guards against leading-dash names.
export function fileDeleteCommand(path, isDir) {
  return (isDir ? "rm -r -- " : "rm -- ") + shellQuote(path);
}
export function fileRenameCommand(oldPath, newPath) {
  return "mv -- " + shellQuote(oldPath) + " " + shellQuote(newPath);
}
export function makeDirCommand(path) {
  return "mkdir -- " + shellQuote(path);
}

// ---------------------------------------------------------------- tool readability
// Human-friendly action labels + the salient argument for a tool call, so the
// user sees WHAT ran (command / path / pattern) without expanding Arguments.
// Pure logic; the renderer truncates long values and keeps the full in a title.

const TOOL_LABELS = {
  run_command: ["Run command", "▶"],
  read_file: ["Read file", "📄"],
  write_file: ["Write file", "📝"],
  create_file: ["Write file", "📝"],
  edit_file: ["Edit file", "✏️"],
  str_replace: ["Edit file", "✏️"],
  replace_in_file: ["Edit file", "✏️"],
  replace_file_content: ["Edit file", "✏️"],
  apply_patch: ["Patch file", "🩹"],
  patch_file: ["Patch file", "🩹"],
  grep_search: ["Search content", "🔍"],
  glob_search: ["Find files", "🗂"],
  list_files: ["List directory", "📁"],
  display_file: ["Show file", "🖼"],
  manage_terminal: ["Terminal", "⌨"],
  manage_browser: ["Browser", "🌐"],
  manage_desktop: ["Desktop", "🖥"],
};

export function toolLabel(name) {
  const base = String(name || "").split("__").pop();
  const hit = TOOL_LABELS[base];
  if (hit) return { label: hit[0], icon: hit[1], base };
  const pretty = base.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).trim();
  return { label: pretty || "Tool", icon: "🔧", base };
}

// The one argument worth showing inline for a tool (command, path, pattern…).
export function toolKeyArg(name, args) {
  const base = String(name || "").split("__").pop();
  const a = args && typeof args === "object" ? args : {};
  const pick = (...keys) => {
    for (const k of keys) if (typeof a[k] === "string" && a[k]) return a[k];
    return "";
  };
  if (base === "run_command") return pick("command", "cmd", "script");
  if (base === "grep_search") return pick("pattern", "query", "regex", "search");
  if (base === "glob_search") return pick("pattern", "query", "glob", "path");
  if (base === "list_files") return pick("directory", "dir", "path");
  if (base === "manage_terminal" || base === "manage_browser" || base === "manage_desktop")
    return pick("action", "command", "url", "text");
  const fileish = ["read_file", "write_file", "create_file", "edit_file", "str_replace",
    "replace_in_file", "replace_file_content", "apply_patch", "patch_file", "display_file"];
  if (fileish.includes(base)) return pick("path", "file", "file_path", "filename");
  // Unknown tool: first string argument, else empty.
  for (const v of Object.values(a)) if (typeof v === "string" && v) return v;
  return "";
}

// Path touched by a file tool (read/write/edit/display/patch), else null. Used
// to build the "Recent files" quick list. Directory/search/command tools → null.
export function fileTouchPath(name, args) {
  const base = String(name || "").split("__").pop();
  const fileish = ["read_file", "write_file", "create_file", "edit_file", "str_replace",
    "replace_in_file", "replace_file_content", "apply_patch", "patch_file", "display_file"];
  if (!fileish.includes(base) || !args || typeof args !== "object") return null;
  for (const k of ["path", "file", "file_path", "filename"])
    if (typeof args[k] === "string" && args[k]) return args[k];
  return null;
}

// ---------------------------------------------------------------- live tool prep
// Incremental read of the RAW tool-phase text the fork streams while a call
// generates (delta.tool_text). Muse atem XML is first-class: the invoke name
// and completed <atem:parameter>s appear early, and the big open parameter
// (write_file content) grows token by token. Other formats get a best-effort
// name + the raw text as the tail. Pure logic; the renderer throttles paints.
export function toolPrepInfo(text) {
  const t = String(text || "");
  const info = { name: null, params: {}, openKey: null, openText: "", chars: t.length };
  if (!t) return info;
  const inv = /<atem:invoke\s+name="([^"]+)"\s*>/.exec(t);
  if (inv) {
    info.name = inv[1];
    const doneRe = /<atem:parameter\s+name="([^"]+)"\s*>([\s\S]*?)<\/atem:parameter>/g;
    let m;
    while ((m = doneRe.exec(t))) info.params[m[1]] = m[2];
    // Open parameter = the LAST opener with no closer after it (the growing one).
    const openRe = /<atem:parameter\s+name="([^"]+)"\s*>/g;
    let last = null;
    while ((m = openRe.exec(t))) last = m;
    if (last) {
      const after = t.slice(last.index + last[0].length);
      if (after.indexOf("</atem:parameter>") < 0) {
        info.openKey = last[1];
        info.openText = after;
      }
    }
    return info;
  }
  // Tag-format fallbacks: mistral [TOOL_CALLS]name[ARGS]{…}, qwen function=name.
  const mist = /\[TOOL_CALLS\]\s*([A-Za-z0-9_.-]+)/.exec(t);
  const qw = mist ? null : /function=([A-Za-z0-9_.-]+)/.exec(t);
  info.name = mist ? mist[1] : qw ? qw[1] : null;
  info.openText = t;
  return info;
}

// Open-Terminal run_command result → {stdout, stderr, exitCode, ok, structured}.
// fastmcp wraps the REST JSON in a text block; handle the common field names and
// fall back to raw text (exitCode null) when the result isn't structured JSON.
export function parseCommandResult(content) {
  const v = mcpJson(content);
  if (v && typeof v === "object") {
    const stdout = v.stdout ?? v.output ?? v.result ?? v.text ?? "";
    const stderr = v.stderr ?? v.error ?? "";
    let exitCode = v.exit_code ?? v.exitCode ?? v.returncode ?? v.code ?? null;
    if (exitCode != null) exitCode = Number(exitCode);
    const ok = exitCode != null ? exitCode === 0 : !(typeof stderr === "string" && stderr.trim());
    return {
      stdout: typeof stdout === "string" ? stdout : JSON.stringify(stdout),
      stderr: typeof stderr === "string" ? stderr : JSON.stringify(stderr),
      exitCode: Number.isFinite(exitCode) ? exitCode : null,
      ok, structured: true,
    };
  }
  // Unstructured: join text blocks (NO 16k model cap — the card shows output).
  const blocks = typeof content === "string" ? [{ type: "text", text: content }]
    : Array.isArray(content) ? content : [];
  const text = blocks.map((b) => {
    if (!b || typeof b !== "object") return String(b ?? "");
    if (b.type === "text") return b.text || "";
    if (b.type === "resource" && b.resource && typeof b.resource.text === "string") return b.resource.text;
    return "";
  }).join("\n");
  return { stdout: text, stderr: "", exitCode: null, ok: true, structured: false };
}

// First JSON object in an MCP result — fastmcp serializes REST JSON responses
// into a text block (or an embedded text resource). Null when nothing parses.
export function mcpJson(content) {
  const blocks = typeof content === "string" ? [{ type: "text", text: content }]
    : Array.isArray(content) ? content : [];
  for (const b of blocks) {
    let text = null;
    if (b && typeof b === "object") {
      if (b.type === "text" && typeof b.text === "string") text = b.text;
      else if (b.type === "resource" && b.resource && typeof b.resource.text === "string") text = b.resource.text;
    }
    if (!text) continue;
    const t = text.trim();
    if (!t.startsWith("{")) continue;
    try {
      const v = JSON.parse(t);
      if (v && typeof v === "object" && !Array.isArray(v)) return v;
    } catch { /* not JSON */ }
  }
  return null;
}

// Full text of an MCP result (NO 16k model cap — the viewer shows everything).
function mcpRawText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return content == null ? "" : JSON.stringify(content);
  return content.map((b) => {
    if (!b || typeof b !== "object") return String(b ?? "");
    if (b.type === "text") return b.text || "";
    if (b.type === "resource" && b.resource && typeof b.resource.text === "string") return b.resource.text;
    return "";
  }).join("\n");
}

// list_files result → {dir, entries} (directories first, then names).
export function parseFileList(content) {
  const v = mcpJson(content);
  if (!v || typeof v.dir !== "string" || !Array.isArray(v.entries)) return null;
  const entries = v.entries
    .filter((e) => e && typeof e.name === "string")
    .map((e) => ({
      name: e.name,
      type: e.type === "directory" ? "directory" : "file",
      size: Number(e.size) || 0,
      modified: Number(e.modified) || 0,
    }));
  entries.sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === "directory" ? -1 : 1));
  return { dir: v.dir, entries };
}

// read_file result → {path, text, totalLines, images}. Text files arrive as
// JSON {path, content, total_lines}; images as image blocks / resource blobs.
export function parseFileRead(content) {
  const images = toolResultImages(content);
  const v = mcpJson(content);
  if (v && typeof v.content === "string") {
    return {
      path: typeof v.path === "string" ? v.path : "",
      text: v.content,
      totalLines: Number(v.total_lines) > 0 ? Number(v.total_lines) : v.content.split("\n").length,
      images,
    };
  }
  if (images.length) return { path: "", text: "", totalLines: 0, images };
  const text = mcpRawText(content);
  return { path: "", text, totalLines: text ? text.split("\n").length : 0, images };
}

// display_file result → {path, exists} (the client opens its own viewer).
export function parseFileDisplay(content) {
  const v = mcpJson(content);
  if (!v || typeof v.path !== "string" || !v.path) return null;
  return { path: v.path, exists: !!v.exists };
}

const EXT_LANG = {
  py: "python", js: "javascript", mjs: "javascript", cjs: "javascript", jsx: "javascript",
  ts: "typescript", tsx: "typescript", c: "c", h: "c", cpp: "cpp", cc: "cpp", cxx: "cpp", hpp: "cpp",
  cs: "csharp", rs: "rust", go: "go", java: "java", kt: "kotlin", kts: "kotlin", swift: "swift",
  rb: "ruby", php: "php", sql: "sql", sh: "bash", bash: "bash", zsh: "bash",
  yml: "yaml", yaml: "yaml", json: "json", md: "markdown", markdown: "markdown",
  html: "markup", htm: "markup", xml: "markup", svg: "markup", vue: "markup",
  css: "css", scss: "css", less: "css", txt: "plain", text: "plain", log: "plain",
  toml: "yaml", ini: "yaml", cfg: "yaml", conf: "yaml", properties: "yaml",
};

export function langForPath(path) {
  const name = String(path || "").split("/").pop().toLowerCase();
  if (name === "dockerfile" || name.endsWith(".dockerfile")) return "bash";
  if (name === "makefile" || name === "gnumakefile") return "bash";
  const dot = name.lastIndexOf(".");
  return EXT_LANG[dot >= 0 ? name.slice(dot + 1) : ""] || "plain";
}

export function isImagePath(path) {
  return /\.(png|jpe?g|gif|webp|svg|bmp|ico|avif)$/i.test(String(path || ""));
}

// POSIX join for sandbox paths (the server resolves relative paths against
// its home). Never produces a trailing slash except for root.
export function joinPath(dir, name) {
  const d = String(dir || ".");
  const n = String(name || "");
  if (!d || d === ".") return n;
  return d.replace(/\/+$/, "") + "/" + n;
}

export function parentPath(path) {
  const p = String(path || "");
  if (!p || p === ".") return ".";
  if (p === "/") return "/";
  const i = p.lastIndexOf("/");
  if (i < 0) return ".";
  return i === 0 ? "/" : p.slice(0, i);
}

export function fmtSize(n) {
  const b = Number(n) || 0;
  if (b < 1024) return b + " B";
  const units = ["KB", "MB", "GB", "TB"];
  let v = b / 1024, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return (v >= 100 ? Math.round(v) : v.toFixed(1)) + " " + units[i];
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
    // "mcp" = generic MCP server via the tabby bridge; "rest" = Open-Terminal
    // reached browser-direct over REST + WebSocket (one server, no MCP process).
    kind: fields.kind === "rest" ? "rest" : "mcp",
    url: fields.url || "",
    headers: fields.headers || {},
    enabled: fields.enabled !== false,
    addedAt: Date.now(),
  };
}

// Whether a server is an Open-Terminal REST connection (browser-direct).
export function isRestServer(srv) {
  return !!srv && srv.kind === "rest";
}

// ---------------------------------------------------------------- chat fork
// Build a forked chat record: a fresh top-level chat carrying the source's full
// config (characters/books/persona/settings/world/… — whatever the record holds,
// so it works in every mode) and the history up to AND INCLUDING the reply
// `atMessageId`. The source is never mutated. Message ids are regenerated via
// the injected uid(); internal tool-call ids are preserved so tool chips and
// results still link. Compaction/auto-continuation counters reset (they described
// the source's full history). Pure — uid/now injected for Node testing.
// Returns the new record, or null when the message isn't found.
export function forkChatRecord(chat, atMessageId, uid, now) {
  if (!chat || !Array.isArray(chat.messages)) return null;
  const idx = chat.messages.findIndex((m) => m && m.id === atMessageId);
  if (idx < 0) return null;
  const kept = chat.messages.slice(0, idx + 1).map((m) => ({ ...JSON.parse(JSON.stringify(m)), id: uid() }));
  const fork = JSON.parse(JSON.stringify(chat));
  fork.id = uid();
  fork.title = (chat.title || "Chat") + " — fork";
  fork.parentId = null; // a fresh top-level chat, not a story-continuation sub-chat
  fork.createdAt = now;
  fork.updatedAt = now;
  fork.messages = kept;
  fork.lastCompactTs = 0;
  fork.lastCompactTokens = 0;
  fork.turnsSinceCompact = 0;
  fork.autoContinueDisabled = false;
  return fork;
}

// ---------------------------------------------------------------- code-edit diffs
// The agent's file edits (write_file / edit_file / str_replace / apply_patch)
// show in the tool card as a unified diff of JUST the change, not the whole
// file. Pure logic; the caller captures the pre-edit content for writes.

const EDIT_TOOLS = new Set([
  "write_file", "create_file", "edit_file", "str_replace",
  "replace_in_file", "apply_patch", "patch_file",
]);
const PATH_KEYS = ["path", "file", "file_path", "filename"];
const OLD_KEYS = ["old_string", "old_text", "old_str", "search", "old"];
const NEW_KEYS = ["new_string", "new_text", "new_str", "replace", "new"];

// Classify a tool call as a file edit; returns {kind, path, ...} or null.
export function fileEditInfo(toolName, args) {
  const base = String(toolName || "").split("__").pop();
  if (!EDIT_TOOLS.has(base) || !args || typeof args !== "object") return null;
  const path = PATH_KEYS.map((k) => args[k]).find((v) => typeof v === "string" && v);
  if (!path) return null;
  if (base === "apply_patch" || base === "patch_file") {
    const patch = args.patch || args.diff || args.content;
    return typeof patch === "string" ? { kind: "patch", path, patch } : null;
  }
  if (base === "write_file" || base === "create_file") {
    return typeof args.content === "string" ? { kind: "write", path, content: args.content } : null;
  }
  const oldText = OLD_KEYS.map((k) => args[k]).find((v) => typeof v === "string");
  const newText = NEW_KEYS.map((k) => args[k]).find((v) => typeof v === "string");
  if (oldText != null && newText != null) return { kind: "edit", path, oldText, newText };
  return null;
}

const DIFF_MAX_LINES = 600;  // total stored/rendered diff lines (history cap)
const DIFF_LCS_MAX = 400;    // per-side changed-middle size for exact LCS

// Line-level unified diff with 3 lines of context. Common prefix/suffix are
// trimmed first; the changed middle uses exact LCS when small, else a single
// replace block (keeps huge rewrites cheap).
export function unifiedDiff(oldText, newText, path) {
  const a = String(oldText || "").split("\n");
  const b = String(newText || "").split("\n");
  let pre = 0;
  while (pre < a.length && pre < b.length && a[pre] === b[pre]) pre++;
  let suf = 0;
  while (suf < a.length - pre && suf < b.length - pre
         && a[a.length - 1 - suf] === b[b.length - 1 - suf]) suf++;
  const am = a.slice(pre, a.length - suf);
  const bm = b.slice(pre, b.length - suf);
  const ops = [];
  for (let i = 0; i < pre; i++) ops.push({ t: " ", s: a[i] });
  if (am.length && bm.length && am.length <= DIFF_LCS_MAX && bm.length <= DIFF_LCS_MAX) {
    const n = am.length, m = bm.length;
    const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i--)
      for (let j = m - 1; j >= 0; j--)
        dp[i][j] = am[i] === bm[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    let i = 0, j = 0;
    while (i < n && j < m) {
      if (am[i] === bm[j]) { ops.push({ t: " ", s: am[i] }); i++; j++; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) { ops.push({ t: "-", s: am[i] }); i++; }
      else { ops.push({ t: "+", s: bm[j] }); j++; }
    }
    while (i < n) { ops.push({ t: "-", s: am[i++] }); }
    while (j < m) { ops.push({ t: "+", s: bm[j++] }); }
  } else {
    for (const s of am) ops.push({ t: "-", s });
    for (const s of bm) ops.push({ t: "+", s });
  }
  for (let k = 0; k < suf; k++) ops.push({ t: " ", s: a[a.length - suf + k] });

  // Keep only lines within 3 of a change; group into hunks.
  const keep = new Array(ops.length).fill(false);
  for (let i = 0; i < ops.length; i++) {
    if (ops[i].t === " ") continue;
    for (let j = Math.max(0, i - 3); j <= Math.min(ops.length - 1, i + 3); j++) keep[j] = true;
  }
  const hunks = [];
  let cur = null, budget = DIFF_MAX_LINES, truncated = false;
  let added = 0, removed = 0;
  for (let i = 0; i < ops.length; i++) {
    if (ops[i].t === "+") added++;
    if (ops[i].t === "-") removed++;
    if (!keep[i]) { cur = null; continue; }
    if (!cur) { cur = { lines: [] }; hunks.push(cur); }
    if (budget > 0) { cur.lines.push(ops[i]); budget--; }
    else truncated = true;
  }
  return { path, added, removed, hunks, truncated };
}

function diffEsc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// Render a stored diff (unifiedDiff result or {path, patch}) as HTML.
export function diffHtml(diff) {
  if (!diff) return "";
  const head = `<summary>✏️ Changes — <span class="mono">${diffEsc(diff.path || "")}</span>` +
    (diff.added != null ? ` <span class="diff-stat">+${diff.added} −${diff.removed}</span>` : "") +
    `</summary>`;
  let rows = "";
  if (typeof diff.patch === "string") {
    for (const ln of diff.patch.split("\n").slice(0, DIFF_MAX_LINES)) {
      const cls = ln.startsWith("+") ? "diff-add" : ln.startsWith("-") ? "diff-del"
        : ln.startsWith("@@") ? "diff-hunk" : "diff-ctx";
      rows += `<div class="diff-line ${cls}"><span class="diff-text">${diffEsc(ln)}</span></div>`;
    }
  } else if (Array.isArray(diff.hunks)) {
    for (const hk of diff.hunks) {
      for (const ln of hk.lines || []) {
        const cls = ln.t === "+" ? "diff-add" : ln.t === "-" ? "diff-del" : "diff-ctx";
        const sign = ln.t === " " ? " " : ln.t;
        rows += `<div class="diff-line ${cls}"><span class="diff-sign">${sign}</span><span class="diff-text">${diffEsc(ln.s)}</span></div>`;
      }
    }
  } else return "";
  const trunc = diff.truncated ? `<div class="diff-hunk">… diff truncated (history cap)</div>` : "";
  return `<details class="tool-diff" open>${head}<div class="code-diff">${rows}${trunc}</div></details>`;
}