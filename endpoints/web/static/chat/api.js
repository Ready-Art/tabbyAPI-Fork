// Roleplay Chat — same-origin API client. No external services, ever.

import { openApiToTools, buildRequest, normalizeRestBase } from "./openterminal.js?v=20270102b";

let KEY = null;

export function setKey(key) {
  KEY = key;
}

function headers(json = true) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  if (KEY) h["Authorization"] = "Bearer " + KEY;
  return h;
}

export class ApiError extends Error {
  constructor(status, message, retryAfter) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter || 0;
  }
}

async function parseError(resp) {
  let detail = resp.statusText || "request failed";
  try {
    const body = await resp.json();
    if (body && body.error && body.error.message) detail = body.error.message;
    else if (body && body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch { /* non-JSON error body */ }
  const ra = parseFloat(resp.headers.get("Retry-After") || "0");
  return new ApiError(resp.status, detail, isFinite(ra) ? ra : 0);
}

async function request(path, opts = {}) {
  const resp = await fetch(path, { ...opts, headers: { ...headers(opts.body !== undefined), ...(opts.headers || {}) } });
  if (!resp.ok) throw await parseError(resp);
  return resp;
}

export async function getInfo() {
  const resp = await fetch("/v1/web/info");
  if (!resp.ok) throw await parseError(resp);
  return resp.json();
}

export async function validateKey() {
  // /v1/models requires the key when auth is enabled; with disable_auth any
  // key passes. Returns the model list.
  const resp = await request("/v1/models");
  return resp.json();
}

export async function getLimits() {
  // Effective abuse limits for this key (0 = unlimited). 404 on older
  // servers without the endpoint — callers fall back to public info.
  const resp = await request("/v1/web/limits");
  return resp.json();
}

// E2EE sync client factory (sync.js). base = "" for same-origin (built-in
// /chat) or a server origin "https://host" for cross-origin (standalone site
// syncing to a remote tabby). key = the API key (Bearer). The browser encrypts
// everything; these calls carry only opaque ciphertext + the public salt.
export function syncApi(base, key) {
  const root = (base || "").replace(/\/+$/, "");
  const hdrs = (json) => {
    const h = {};
    if (json) h["Content-Type"] = "application/json";
    if (key) h["Authorization"] = "Bearer " + key;
    return h;
  };
  async function req(path, opts = {}) {
    const resp = await fetch(root + path, {
      ...opts,
      headers: { ...hdrs(opts.body !== undefined), ...(opts.headers || {}) },
    });
    if (!resp.ok) throw await parseError(resp);
    return resp;
  }
  return {
    async getSalt() { return (await req("/v1/web/sync/salt")).json(); },
    async putSalt(salt) { return (await req("/v1/web/sync/salt", { method: "PUT", body: JSON.stringify({ salt }) })).json(); },
    async getKeyring() { return (await req("/v1/web/sync/keyring")).json(); },
    async putKeyring(keyring) { return (await req("/v1/web/sync/keyring", { method: "PUT", body: JSON.stringify({ keyring }) })).json(); },
    async getManifest() { return (await req("/v1/web/sync/manifest")).json(); },
    async putManifest(data, version) { return (await req("/v1/web/sync/manifest", { method: "PUT", body: JSON.stringify({ data, version }) })).json(); },
    async getRec(token) { return (await req("/v1/web/sync/rec/" + token)).arrayBuffer(); },
    async putRec(token, bytes) {
      return (await req("/v1/web/sync/rec/" + token, { method: "PUT", body: bytes, headers: { "Content-Type": "application/octet-stream" } })).json();
    },
    async deleteRec(token) { return (await req("/v1/web/sync/rec/" + token, { method: "DELETE" })).json(); },
    async status() { return (await req("/v1/web/sync/status")).json(); },
  };
}

// Community model-switch votes. State is public; the key (when set) only
// adds the caller's cooldown/eligibility — polling never records usage.
export async function getVote() {
  const resp = await request("/v1/web/vote");
  return resp.json();
}

export async function proposeVote(model) {
  const resp = await request("/v1/web/vote/propose", { method: "POST", body: JSON.stringify({ model }) });
  return resp.json();
}

export async function castVote(vote) {
  const resp = await request("/v1/web/vote/cast", { method: "POST", body: JSON.stringify({ vote }) });
  return resp.json();
}

// ---------------------------------------------------------------- chat SSE

// Shared SSE reader for OpenAI-style chat streams (fork + BeaverNet).
// Tolerates usage-only chunks (empty choices), SSE comment lines (BeaverNet
// queue/processing info), mid-stream error events, and both reasoning_content
// and reasoning delta fields.
async function readChatSse(resp, cb, onComment) {
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let usage = null;
  let finishReason = null;
  let model = null;
  // OAI tool-call deltas accumulated per index. The fork parses complete
  // calls into the final chunk; other servers may stream argument fragments.
  const toolAcc = [];
  // Fork-specific live tool progress: raw tool-phase text (delta.tool_text)
  // streamed while a tool call generates, so the UI can show a preparing
  // card on long writes instead of looking stalled.
  let toolText = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (line.startsWith(":")) {
        if (onComment) {
          try {
            const info = JSON.parse(line.slice(1).trim());
            if (info && info.type) onComment(info);
          } catch { /* not a JSON info line */ }
        }
        continue;
      }
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") continue;
      let chunk;
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue;
      }
      if (chunk.error) {
        throw new ApiError(chunk.error.code || 502, chunk.error.message || "Stream error", chunk.error.retry_after || 0);
      }
      if (chunk.model) model = chunk.model;
      if (chunk.usage) usage = chunk.usage;
      const choice = chunk.choices && chunk.choices[0];
      if (!choice) continue;
      if (choice.finish_reason) finishReason = choice.finish_reason;
      const d = choice.delta || {};
      const reasoning = d.reasoning_content || d.reasoning;
      if (reasoning) cb.onReasoning && cb.onReasoning(reasoning);
      if (d.content) cb.onContent && cb.onContent(d.content);
      if (Array.isArray(d.tool_calls)) {
        for (const tc of d.tool_calls) {
          const i = typeof tc.index === "number" ? tc.index : toolAcc.length;
          if (!toolAcc[i]) toolAcc[i] = { id: "", name: "", arguments: "" };
          if (tc.id) toolAcc[i].id = tc.id;
          if (tc.function && tc.function.name) toolAcc[i].name = tc.function.name;
          if (tc.function && typeof tc.function.arguments === "string") {
            toolAcc[i].arguments += tc.function.arguments;
          }
        }
      }
      if (typeof d.tool_text === "string" && d.tool_text) {
        toolText += d.tool_text;
        cb.onToolText && cb.onToolText(d.tool_text, toolText);
      }
      if (choice.logprobs && choice.logprobs.content && cb.onLogprobs) {
        cb.onLogprobs(choice.logprobs.content);
      }
    }
  }
  const toolCalls = toolAcc.filter((t) => t && t.name);
  cb.onDone && cb.onDone({ usage, finishReason, toolCalls });
  return { usage, finishReason, model, toolCalls, toolText };
}

export async function chatStream(body, cb, signal) {
  const resp = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: headers(),
    body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }),
    signal,
  });
  if (!resp.ok) throw await parseError(resp);
  return readChatSse(resp, cb);
}

export async function chatOnce(body, signal) {
  // Local one-shot generations are best-effort auxiliary passes (bookkeeping,
  // choices, title, summary, …), never the interactive streaming chat. Mark them
  // so the server exempts them from the reprocess-abuse strike/hold: they re-render
  // a bounded transcript window each turn by design (a short stable-prefix
  // re-render that would otherwise be misread as cache-dodging and, after a few
  // turns, hold + deprioritize the whole chat).
  const resp = await request("/v1/chat/completions", {
    method: "POST",
    body: JSON.stringify({ ...body, stream: false, aux_pass: true }),
    signal,
  });
  return resp.json();
}

// ---------------------------------------------------------------- external endpoints
// Optional browser-direct chat endpoints (TEXT ONLY): BeaverNet (a fixed
// community base) and a user-supplied Custom API (any OpenAI-compatible URL).
// The user's key lives in the browser and is sent ONLY to the chosen endpoint —
// never to this server. All other features (embeddings, rerank, TTS, images)
// always use this server. The same text-only contract applies to both: fork-
// specific sampling fields are stripped before the request leaves the browser.

export const BNET_BASE = "https://net.beaverai.org/v1";

// Fork-specific fields that must not leak to an external endpoint.
const BNET_DROP = new Set([
  "ban_regex", "ban_slop", "response_prefix", "reasoning_budget_tokens",
  "min_tokens", "logprobs", "top_logprobs", "aux_pass",
]);

// Build the external request body: pick the model, drop fork-only fields.
// keepFork: the endpoint was detected as the TabbyAPI fork — send its native
// sampling fields (ban_regex, response_prefix, reasoning budget, …) too.
export function bnetBody(body, model, keepFork = false) {
  const out = { model };
  for (const [k, v] of Object.entries(body)) {
    if (keepFork || !BNET_DROP.has(k)) out[k] = v;
  }
  return out;
}

// Normalize a user-supplied OpenAI-compatible base URL: trim, drop trailing
// slashes, and append /v1 when only a bare origin was given. The result is the
// root that /chat/completions and /models hang off of.
export function normalizeBase(url) {
  let s = String(url || "").trim().replace(/\/+$/, "");
  if (!s) return "";
  try {
    const u = new URL(s);
    if (u.pathname === "" || u.pathname === "/") s = s + "/v1";
  } catch { /* not a valid URL yet — use as typed; the fetch will surface it */ }
  return s;
}

function extHeaders(key, extra = {}) {
  const h = { "Content-Type": "application/json", ...extra };
  if (key) h["Authorization"] = "Bearer " + key;
  return h;
}

// Generic external calls (base URL parameterized). BeaverNet wrappers below
// pass BNET_BASE + the BeaverNet queue headers; Custom API passes the user's URL.
export async function extMe(base, key) {
  const resp = await fetch(base + "/users/me", { headers: extHeaders(key) });
  if (!resp.ok) throw await parseError(resp);
  return resp.json();
}

export async function extModels(base, key) {
  // Public; sending the key (when present) also lists private/pool models.
  const resp = await fetch(base + "/models", { headers: key ? extHeaders(key) : {} });
  if (!resp.ok) throw await parseError(resp);
  const data = await resp.json();
  return data.data || [];
}

// Public TabbyAPI web info, used to detect that a custom endpoint is the fork
// (fork-only sampling fields are then kept). 404 on generic OAI servers.
export async function extWebInfo(base) {
  const resp = await fetch(base + "/web/info");
  if (!resp.ok) throw await parseError(resp);
  return resp.json();
}

// Shape marker for the fork's static_info(): page + model + api blocks are
// always present. Generic servers 404 (caught by the caller) or lack them.
export function isForkInfo(info) {
  return !!(info && typeof info === "object" && info.page && info.model && info.api);
}

export async function extChatStream(base, body, key, cb, signal, prefer, beaver = false) {
  const extra = beaver ? { "X-BeaverNet-Stream-Info": "on" } : {};
  if (beaver && prefer) extra["X-BeaverNet-Prefer"] = prefer;
  const resp = await fetch(base + "/chat/completions", {
    method: "POST",
    headers: extHeaders(key, extra),
    body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }),
    signal,
  });
  if (!resp.ok) throw await parseError(resp);
  return readChatSse(resp, cb, beaver ? cb.onQueue : undefined);
}

export async function extChatOnce(base, body, key, signal) {
  const resp = await fetch(base + "/chat/completions", {
    method: "POST",
    headers: extHeaders(key),
    body: JSON.stringify({ ...body, stream: false }),
    signal,
  });
  if (!resp.ok) throw await parseError(resp);
  return resp.json();
}

// BeaverNet wrappers (fixed base + queue-info headers).
export async function bnetMe(key) { return extMe(BNET_BASE, key); }
export async function bnetModels(key) { return extModels(BNET_BASE, key); }
export async function bnetChatStream(body, key, cb, signal, prefer) {
  return extChatStream(BNET_BASE, body, key, cb, signal, prefer, true);
}
export async function bnetChatOnce(body, key, signal) {
  return extChatOnce(BNET_BASE, body, key, signal);
}

// ---------------------------------------------------------------- MCP bridge
// User-provided MCP servers are proxied by tabbyAPI (browsers can't call
// arbitrary MCP servers directly — CORS). Server URL + headers ride each
// request; the server stores nothing persistent. Requires allow_mcp.

export async function mcpStatus() {
  const resp = await request("/v1/web/mcp/status");
  return resp.json(); // {ok, timeout, max_servers_per_key}
}

export async function mcpTest(url, headers) {
  const resp = await request("/v1/web/mcp/test", {
    method: "POST",
    body: JSON.stringify({ url, headers }),
  });
  return resp.json(); // {ok, serverInfo, protocolVersion, transport, tools}
}

export async function mcpTools(url, headers) {
  const resp = await request("/v1/web/mcp/tools", {
    method: "POST",
    body: JSON.stringify({ url, headers }),
  });
  return resp.json(); // {tools}
}

export async function mcpCall(url, headers, name, args, signal) {
  const resp = await request("/v1/web/mcp/call", {
    method: "POST",
    body: JSON.stringify({ url, headers, name, arguments: args || {} }),
    signal,
  });
  return resp.json(); // {content, isError}
}

// ---------------------------------------------------------------- Open-Terminal REST
// Browser-direct calls to an Open-Terminal REST server (one server, default
// :8000). Results mirror the MCP bridge shape ({content, isError}) so the agent
// loop, Files panel and Browser panel parse them identically. REST tool errors
// (HTTP 4xx/5xx) come back as isError; transport/CORS failures throw. The
// operator must allow this origin via OPEN_TERMINAL_CORS_ALLOWED_ORIGINS for
// REST calls (the terminal WebSocket needs no CORS). HTTPS pages require an
// HTTPS Open-Terminal (mixed content).

function otHeaders(key, json) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  if (key) h["Authorization"] = "Bearer " + key;
  return h;
}

function otBytesToB64(bytes) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  return btoa(bin);
}

export async function otRequest(base, key, method, path, { query, body, signal } = {}) {
  const b = normalizeRestBase(base);
  if (!b) throw new ApiError(0, "Invalid Open-Terminal REST URL.");
  const u = new URL(b + (String(path).startsWith("/") ? path : "/" + path));
  for (const [k, v] of Object.entries(query || {})) {
    if (v !== undefined && v !== null) u.searchParams.set(k, String(v));
  }
  const hasBody = body !== undefined && body !== null;
  let resp;
  try {
    resp = await fetch(u.toString(), {
      method,
      headers: otHeaders(key, hasBody),
      body: hasBody ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (e) {
    if (e && e.name === "AbortError") throw e;
    throw new ApiError(0, "Cannot reach Open-Terminal (" + (e && e.message ? e.message : "network error") +
      "). Check the REST URL; for REST calls the server must allow this origin (OPEN_TERMINAL_CORS_ALLOWED_ORIGINS), and an HTTPS page needs an HTTPS server.");
  }
  if (!resp.ok) {
    let detail = resp.statusText || "HTTP " + resp.status;
    try {
      const j = await resp.json();
      if (j && j.detail != null) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
      else if (j && j.error != null) detail = typeof j.error === "string" ? j.error : JSON.stringify(j.error);
    } catch { /* non-JSON error body */ }
    return { content: [{ type: "text", text: detail }], isError: true };
  }
  const ct = (resp.headers.get("Content-Type") || "").toLowerCase();
  if (ct.startsWith("image/")) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    return { content: [{ type: "image", mimeType: ct.split(";")[0].trim(), data: otBytesToB64(buf) }], isError: false };
  }
  // JSON and plain text both ride a text block (fastmcp serialized REST JSON
  // the same way); mcpJson/parseFileRead/parseCommandResult parse it unchanged.
  const text = await resp.text();
  return { content: [{ type: "text", text }], isError: false };
}

// Discover tools from the OpenAPI spec. Returns {tools, ops}; throws on error.
export async function otTools(base, key) {
  const res = await otRequest(base, key, "GET", "/openapi.json");
  const text = (res.content && res.content[0] && res.content[0].text) || "";
  if (res.isError) throw new ApiError(0, text.slice(0, 300) || "Open-Terminal tool discovery failed.");
  let spec;
  try { spec = JSON.parse(text); } catch { throw new ApiError(0, "Open-Terminal did not return an OpenAPI spec at /openapi.json."); }
  const { tools, ops } = openApiToTools(spec);
  if (!tools.length) throw new ApiError(0, "Open-Terminal exposed no tools (empty OpenAPI spec).");
  return { tools, ops };
}

// Execute one OpenAPI operation by tool name. ops comes from otTools.
export async function otCall(base, key, ops, name, args, signal) {
  const op = ops && ops[name];
  if (!op) return { content: [{ type: "text", text: "Unknown Open-Terminal tool: " + name }], isError: true };
  const req = buildRequest(op, args);
  return otRequest(base, key, req.method, req.path, { query: req.query, body: req.body, signal });
}

// ---------------------------------------------------------------- aux models

// Aux-model backend routing (mirrors the image-gen backend selector). Each of
// embeddings/rerank can run on "none" (disabled), "tabbyapi" (this server's
// /v1 endpoints) or "api" (a browser-direct OpenAI-compatible external endpoint
// whose URL/key/model live only in this browser's localStorage). app.js pushes
// the selection here via setAuxBackends(); the default keeps every existing
// caller on the local server, so this module stays Node-testable.
let AUX = {
  embed: { backend: "tabbyapi", cfg: null },
  rerank: { backend: "tabbyapi", cfg: null },
  tts: { backend: "tabbyapi", cfg: null },
};
export function setAuxBackends(embed, rerank, tts) {
  AUX.embed = embed || { backend: "tabbyapi", cfg: null };
  AUX.rerank = rerank || { backend: "tabbyapi", cfg: null };
  AUX.tts = tts || { backend: "tabbyapi", cfg: null };
}

export async function extEmbeddings(base, key, texts, model) {
  const body = { input: texts };
  if (model) body.model = model;
  const resp = await fetch(base + "/embeddings", {
    method: "POST", headers: extHeaders(key), body: JSON.stringify(body),
  });
  if (!resp.ok) throw await parseError(resp);
  const data = await resp.json();
  return data.data.sort((a, b) => a.index - b.index).map((d) => d.embedding);
}

export async function extRerank(base, key, query, documents, topN, model) {
  // Cohere/Jina-style contract (matches this server's /v1/rerank shape).
  const body = { query, documents, top_n: topN };
  if (model) body.model = model;
  const resp = await fetch(base + "/rerank", {
    method: "POST", headers: extHeaders(key), body: JSON.stringify(body),
  });
  if (!resp.ok) throw await parseError(resp);
  const data = await resp.json();
  return data.results; // [{index, relevance_score}]
}

export async function embeddings(texts) {
  if (AUX.embed.backend === "none") throw new Error("embeddings disabled");
  if (AUX.embed.backend === "api") {
    const c = AUX.embed.cfg || {};
    return extEmbeddings(normalizeBase(c.url), c.key, texts, c.model);
  }
  const resp = await request("/v1/embeddings", {
    method: "POST",
    body: JSON.stringify({ input: texts }),
  });
  const data = await resp.json();
  return data.data.sort((a, b) => a.index - b.index).map((d) => d.embedding);
}

export async function rerank(query, documents, topN) {
  if (AUX.rerank.backend === "none") throw new Error("rerank disabled");
  if (AUX.rerank.backend === "api") {
    const c = AUX.rerank.cfg || {};
    return extRerank(normalizeBase(c.url), c.key, query, documents, topN, c.model);
  }
  const resp = await request("/v1/rerank", {
    method: "POST",
    body: JSON.stringify({ query, documents, top_n: topN }),
  });
  const data = await resp.json();
  return data.results; // [{index, relevance_score}]
}

export async function extSpeech(base, key, text, voice, speed, format, instruct, model) {
  // OpenAI-compatible /audio/speech (browser-direct).
  const body = { input: text, response_format: format || "wav" };
  if (voice) body.voice = voice;
  if (model) body.model = model;
  if (speed && speed !== 1) body.speed = speed;
  if (instruct) body.instruct = instruct;
  const resp = await fetch(base + "/audio/speech", {
    method: "POST", headers: extHeaders(key), body: JSON.stringify(body),
  });
  if (!resp.ok) throw await parseError(resp);
  return resp.blob();
}

export async function voices() {
  if (AUX.tts.backend === "none") return { default_voice: "", voices: [] };
  if (AUX.tts.backend === "api") {
    // External endpoints rarely expose a voice list; surface the configured
    // voice so the picker has a sensible default (editable in the panel).
    const c = AUX.tts.cfg || {};
    const v = c.voice ? [{ id: c.voice, description: "custom API voice" }] : [];
    return { default_voice: c.voice || "", voices: v };
  }
  const resp = await request("/v1/audio/voices");
  return resp.json(); // {default_voice, default_model, voices:[{id,description,language}]}
}

export async function speech(text, voice, speed, format = "wav", instruct) {
  if (AUX.tts.backend === "none") throw new Error("TTS disabled");
  if (AUX.tts.backend === "api") {
    const c = AUX.tts.cfg || {};
    return extSpeech(normalizeBase(c.url), c.key, text, voice || c.voice, speed, format, instruct, c.model);
  }
  const body = { input: text, response_format: format };
  if (voice) body.voice = voice;
  if (speed && speed !== 1) body.speed = speed;
  if (instruct) body.instruct = instruct;
  const resp = await request("/v1/audio/speech", { method: "POST", body: JSON.stringify(body) });
  return resp.blob();
}

// ---------------------------------------------------------------- comfyui

export async function comfySubmit(workflow, clientId) {
  const resp = await request("/v1/comfyui/prompt", {
    method: "POST",
    body: JSON.stringify({ prompt: workflow, client_id: clientId }),
  });
  return resp.json(); // {prompt_id, ...}
}

export async function comfyHistory(promptId) {
  const resp = await request("/v1/comfyui/history/" + encodeURIComponent(promptId));
  return resp.json();
}

export async function comfyView(filename, subfolder, type) {
  const q = new URLSearchParams({ filename, subfolder: subfolder || "", type: type || "output" });
  const resp = await request("/v1/comfyui/view?" + q.toString());
  return resp.blob();
}

export async function comfyModels(folder) {
  const resp = await request("/v1/comfyui/models/" + encodeURIComponent(folder));
  return resp.json();
}

// Lightweight authenticated GET used to probe per-key ComfyUI access
// (401/403 = this key lacks allow_comfyui).
export async function comfyStats() {
  const resp = await request("/v1/comfyui/system_stats");
  return resp.json();
}

export function featureNotice(err) {
  if (err instanceof ApiError) {
    if (err.status === 401) return "Invalid API key.";
    if (err.status === 403) return err.message || "Your key does not have permission for this feature. Ask an admin to enable it.";
    if (err.status === 429) return "Rate limited — retry in " + Math.ceil(err.retryAfter || 1) + "s.";
    return err.message;
  }
  return String(err && err.message ? err.message : err);
}
