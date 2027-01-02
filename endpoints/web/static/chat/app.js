// Roleplay Chat — UI application. Vanilla ES modules, same-origin API only.
// All state lives in the browser (IndexedDB, per-key namespace).

import * as store from "./store.js?v=20270102b";
import * as api from "./api.js?v=20270102b";
import * as P from "./prompt.js?v=20270102b";
import * as M from "./media.js?v=20270102b";
import * as C from "./cast.js?v=20270102b";
import * as PB from "./persona.js?v=20270102b";
import * as CG from "./chargen.js?v=20270102b";
import * as PR from "./presets.js?v=20270102b";
import * as D from "./dice.js?v=20270102b";
import * as IK from "./isekai.js?v=20270102b";
import * as GM from "./gamer.js?v=20270102b";
import * as REP from "./reputation.js?v=20270102b";
import * as A from "./assistant.js?v=20270102b";
import * as SUB from "./subagents.js?v=20270102b";
import * as TERM from "./terminal.js?v=20270102b";
import * as OT from "./openterminal.js?v=20270102b";
import * as MC from "./macros.js?v=20270102b";
import * as CMD from "./commands.js?v=20270102b";
import * as BRW from "./browser.js?v=20270102b";
import * as K from "./knowledge.js?v=20270102b";
import * as T from "./transcript.js?v=20270102b";
import * as TG from "./tags.js?v=20270102b";
import { mdAssistant } from "./markdown.js?v=20270102b";
import { highlight } from "./highlight.js?v=20270102b";
import * as SYNC from "./sync.js?v=20270102b";
import * as CRYPTO from "./crypto.js?v=20270102b";

const $ = (id) => document.getElementById(id);
const h = P.esc;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const S = {
  info: null,
  limits: null,
  ns: null, key: null, keyLabel: "",
  bnetOnly: false, // public BeaverNet-only mode: LLM chat only, no TabbyAPI login
  customOnly: false, // Custom-API-only mode: browser-direct server login (URL + key)
  syncActive: false, // optional E2EE server sync (sync.js); passphrase never stored
  syncQuota: null, // {records, bytes, quota_mb} from /v1/web/sync/status (panel display)
  chats: [], characters: [], books: [], personas: [], knowledge: [],
  chat: null,
  mode: "roleplay", // "roleplay" | "assistant" | "agentic" (topbar switch; per-user pref)
  mcpServers: [], // user-provided MCP servers (browser-only kv pref)
  mcpTools: {}, // serverId -> {tools, ts, error} runtime cache (not persisted)
  subagents: [], // Agentic mode: delegatable specialists (browser-only kv pref)
  userMacros: [], // user-defined quick macros [{id,name,body}] (browser-only kv pref)
  // /btw side chat — a separate Q&A conversation ABOUT the current chat. Ephemeral
  // runtime state; never writes into the main chat's history (cache stays intact).
  sideChat: { open: false, chatId: null, title: "", messages: [], busy: false, error: "" },
  // Files panel (assistant file viewer over MCP list_files/read_file).
  // Runtime-only state; seq guards against out-of-order responses.
  files: { serverId: null, path: ".", dir: null, file: null, loading: false, error: "", shown: A.FILE_PAGE_LINES, mdPreview: true, editing: false, seq: 0 },
  recentFiles: [], // assistant: files the agent touched this session [{serverId,path,ts}], most-recent first
  // Open-Terminal interactive terminal — a real PTY over WebSocket (REST server),
  // rendered by xterm.js. Runtime-only; term/fit/sock survive panel re-renders.
  terminal: { serverId: null, sessions: [], sessionId: null, loading: false, error: "", seq: 0,
    status: "idle", closeInfo: "", sock: null, term: null, fit: null, ro: null },
  // Open-Terminal Browser viewer (screenshots over REST or the MCP bridge). Runtime-only.
  browser: { serverId: null, tabs: [], sessionId: null, url: "", title: "", shot: null, loading: false, error: "", seq: 0 },
  // Knowledge browser current directory: null = library root; else {docId, dir}
  // where dir is a folder path RELATIVE to that document's root ("" = doc root).
  // Fed to the LLM (awareness) and used to scope semantic retrieval.
  kbCwd: null,
  sideTab: "chats",
  tagFilter: null, // active sidebar tag filter (null = all)
  tagQuery: "", // sidebar tag search text (filters chips AND items by substring)
  uniCollapsed: new Set(), // collapsed universe-group keys (session state)
  panelTab: "scene",
  streaming: false, abort: null,
  attachments: [],
  voices: [], ttsDefaultVoice: "",
  samplerPresets: {},
  bnet: { enabled: false, key: "", model: "beaverlite", custom: "" },
  bnetModels: [], bnetLoaded: false, bnetLoading: false, bnetStatus: "", bnetPrefer: "",
  custom: { enabled: false, url: "", key: "", model: "", custom: "", isFork: false }, // user-supplied OpenAI-compatible endpoint
  customModels: [], customLoaded: false, customLoading: false, customStatus: "",
  imgQueue: Promise.resolve(),
  autoAvatar: true, // global per-user pref: auto-generate avatars for new characters
  topSystem: "", // global per-user pref: top-level roleplay system prompt (all chats)
  speakingMsg: null,
  pendingRoll: null, // { chatId, roll, judge, dc, attempt } — committed on Send
  diceTrayOpen: false,
};

// Surface uncaught errors / promise rejections with a full stack. Firefox
// otherwise logs a bare "Object { message }" with no stack, which is impossible
// to diagnose; this prints the actual error object + stack to the console.
window.addEventListener("error", (e) => {
  console.error("[chat] uncaught error:", e.error || e.message, (e.error && e.error.stack) || "");
});
window.addEventListener("unhandledrejection", (e) => {
  const r = e.reason;
  console.error("[chat] unhandled rejection:", r, (r && r.stack) || "");
});
// Theme switch (theme.js): re-render so speaker colors, the chat-background
// scrim and the panel picker follow the new palette immediately.
document.addEventListener("themechange", () => renderAll());
// Tell the Open-Terminal shell when the tab is hidden/visible (activity frame).
document.addEventListener("visibilitychange", () => syncTerminalActivity());
console.info("[chat] build v=20261221m");

const SAMPLER_GROUPS = [
  ["Generation", [["max_tokens", "Max tokens", "int"], ["min_tokens", "Min tokens", "int"]]],
  ["Temperature", [["temperature", "Temperature", "float"], ["temperature_last", "Temperature last", "bool"], ["min_temp", "Min temp", "float"], ["max_temp", "Max temp", "float"], ["temp_exponent", "Temp exponent", "float"], ["smoothing_factor", "Smoothing factor", "float"]]],
  ["Top sampling", [["top_k", "Top K", "int"], ["top_p", "Top P", "float"], ["top_a", "Top A", "float"], ["min_p", "Min P", "float"]]],
  ["Typical / TFS / Skew", [["typical", "Typical", "float"], ["tfs", "TFS", "float"], ["skew", "Skew", "float"]]],
  ["XTC", [["xtc_probability", "XTC probability", "float"], ["xtc_threshold", "XTC threshold", "float"]]],
  ["Penalties", [["repetition_penalty", "Repetition penalty", "float"], ["penalty_range", "Penalty range", "int"], ["repetition_decay", "Repetition decay", "int"], ["frequency_penalty", "Frequency penalty", "float"], ["presence_penalty", "Presence penalty", "float"]]],
  ["DRY", [["dry_multiplier", "DRY multiplier", "float"], ["dry_base", "DRY base", "float"], ["dry_allowed_length", "DRY allowed length", "int"], ["dry_range", "DRY range", "int"], ["dry_sequence_breakers", "DRY breakers (JSON list)", "json"]]],
  ["Mirostat", [["mirostat_mode", "Mirostat mode (0/1/2)", "int"], ["mirostat_tau", "Mirostat tau", "float"], ["mirostat_eta", "Mirostat eta", "float"]]],
  ["Adaptive", [["adaptive_target", "Adaptive target", "float"], ["adaptive_decay", "Adaptive decay", "float"]]],
  ["CFG", [["cfg_scale", "CFG scale", "float"], ["negative_prompt", "Negative prompt", "text"]]],
  ["Toggles", [["token_healing", "Token healing", "bool"], ["ban_eos_token", "Ban EOS token", "bool"], ["speculative_ngram", "N-gram speculation", "bool"], ["loop_detect_window", "Loop detect window", "int"]]],
  ["Logit bias / token bans", [["logit_bias", "Logit bias (JSON {id: bias})", "json"], ["banned_tokens", "Banned token IDs (JSON list)", "json"], ["allowed_tokens", "Allowed token IDs (JSON list)", "json"]]],
];

// ---------------------------------------------------------------- utilities

function toast(msg, kind = "info", ms = 4200) {
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.textContent = msg;
  $("toasts").appendChild(t);
  setTimeout(() => t.remove(), ms);
}

function modal(html, { wide = false } = {}) {
  const root = document.createElement("div");
  root.className = "overlay";
  root.innerHTML = `<div class="modal${wide ? " wide" : ""}" role="dialog">${html}</div>`;
  $("modal-root").appendChild(root);
  const close = () => root.remove();
  root.addEventListener("click", (e) => {
    if (e.target === root) close();
  });
  root.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", close));
  return { root, close };
}

function confirmDlg(title, body, okLabel = "Confirm") {
  return new Promise((resolve) => {
    const { root, close } = modal(
      `<h3>${h(title)}</h3><div class="modal-body">${body}</div>
       <div class="modal-actions"><button class="secondary" data-close>Cancel</button>
       <button class="primary" id="cf-ok">${h(okLabel)}</button></div>`
    );
    root.querySelector("#cf-ok").addEventListener("click", () => { close(); resolve(true); });
    const cancel = root.querySelector("[data-close]");
    if (cancel) cancel.addEventListener("click", () => resolve(false));
    root.addEventListener("click", (e) => { if (e.target === root) resolve(false); });
  });
}

function download(filename, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

function pickFile(accept) {
  return new Promise((resolve) => {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.accept = accept;
    inp.addEventListener("change", () => resolve(inp.files[0] || null));
    inp.click();
  });
}

// PDF export without external libs: write the print-ready transcript into a
// same-origin blank window and open the browser print dialog (Save as PDF).
// about:blank inherits this origin + CSP; inline styles are allowed there.
function printChatPdf(html) {
  const w = window.open("", "_blank");
  if (!w) { toast("Pop-up blocked — allow pop-ups for this site to export PDF.", "bad", 7000); return; }
  w.document.open();
  w.document.write(html);
  w.document.close();
  w.focus();
  setTimeout(() => { try { w.print(); } catch { /* print dialog unavailable */ } }, 300);
}

const fmtTime = (ts) => new Date(ts).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const validColor = (c) => (typeof c === "string" && /^#[0-9a-fA-F]{3,8}$/.test(c) ? c : "");

function cast() {
  if (!S.chat) return [];
  return (S.chat.characterIds || []).map((id) => S.characters.find((c) => c.id === id)).filter(Boolean);
}

// ---------------------------------------------------------------- mode

const isAssistant = () => S.mode === "assistant";
const isAgentic = () => S.mode === "agentic";
// Agent chats (assistant + agentic) share the tool-loop machinery, message
// rendering and non-roleplay UI; isAgentMode()/isAgentic() select the variant.
const isAgentMode = () => S.mode === "assistant" || S.mode === "agentic";
const chatMode = (c) => c.mode || "roleplay";
const modeChats = () => S.chats.filter((c) => chatMode(c) === S.mode);
// Per-mode active-chat pref key + default right-panel tab.
const activeChatPref = (mode = S.mode) =>
  mode === "assistant" ? "activeChatAssistant" : mode === "agentic" ? "activeChatAgentic" : "activeChat";
const defaultPanelTab = (mode = S.mode) =>
  mode === "agentic" ? "agent" : mode === "assistant" ? "system" : "scene";

async function setMode(mode) {
  if (mode !== "roleplay" && mode !== "assistant" && mode !== "agentic") return;
  if (S.mode === mode) return;
  S.mode = mode;
  await store.setPref(S.ns, "chatMode", mode);
  S.sideTab = "chats";
  S.kbCwd = null; // the knowledge browser cwd belongs to the previous mode's library
  S.panelTab = defaultPanelTab(mode);
  const list = modeChats();
  const activeId = await store.getPref(S.ns, activeChatPref(mode), null);
  S.chat = list.find((c) => c.id === activeId) || list[0] || null;
  renderAll();
}

function renderModeSwitch() {
  document.querySelectorAll("#mode-switch button").forEach((b) =>
    b.classList.toggle("active", b.dataset.mode === S.mode)
  );
}

// MCP servers are a per-user browser-only config (like BeaverNet). The
// bridge itself needs a TabbyAPI login + allow_mcp grant.
async function saveMcpServers() {
  await store.setPref(S.ns, "mcpServers", S.mcpServers);
}

function mcpAvailable() {
  return !!(S.feat && S.feat.mcp && S.feat.mcpGranted) && !remoteOnly();
}

// ---------------------------------------------------------------- server routing
// Two connection kinds live in the same Tools panel:
//   • "mcp"  — any MCP server, proxied by the tabby bridge (needs allow_mcp +
//              local login; gated by mcpAvailable()).
//   • "rest" — Open-Terminal reached browser-direct over REST + WebSocket (one
//              server, no MCP process). Works in any mode incl. standalone;
//              the operator allowlists this origin for REST (CORS).
// Every Open-Terminal tool (run_command, files, manage_browser, …) routes over
// REST for a rest server; the result shape matches the bridge so parsers reuse.

function serverKey(srv) {
  return OT.bearerFromHeaders(srv && srv.headers);
}

// Servers usable right now: REST always (browser-direct); MCP only when the
// local bridge is available and the active chat endpoint is local.
function mcpEligible() {
  return !remoteActive() && mcpAvailable();
}
function eligibleServers() {
  return S.mcpServers.filter((s) => s.enabled !== false && (A.isRestServer(s) || mcpEligible()));
}

// Warning shown when MCP servers are configured but the bridge is unavailable
// (REST servers need no bridge, so this only concerns MCP-only setups).
function mcpGateNote(feature) {
  if (mcpEligible()) return "";
  return remoteOnly()
    ? `<p class="cast-warning">${feature} over MCP needs the built-in TabbyAPI server (${S.customOnly ? "Custom API" : "BeaverNet-only"} mode is text chat). Open-Terminal REST works in any mode.</p>`
    : S.feat && !S.feat.mcp
      ? `<p class="cast-warning">The MCP bridge is disabled on this server (mcp.enable). Open-Terminal REST is unaffected.</p>`
      : `<p class="cast-warning">Your key lacks MCP access — an admin can grant it on the console's Keys tab. Open-Terminal REST needs no grant.</p>`;
}

// Refresh a server's tool list (and, for REST, its OpenAPI operation map).
async function refreshServerTools(srv) {
  if (A.isRestServer(srv)) {
    const res = await api.otTools(srv.url, serverKey(srv));
    S.mcpTools[srv.id] = { tools: res.tools || [], ops: res.ops || {}, ts: Date.now() };
  } else {
    const res = await api.mcpTools(srv.url, srv.headers);
    S.mcpTools[srv.id] = { tools: res.tools || [], ts: Date.now() };
  }
  return S.mcpTools[srv.id].tools;
}

// Lazily fetch missing tool lists; per-server failures degrade to "no tools".
async function ensureServerTools(servers) {
  for (const srv of servers) {
    const cached = S.mcpTools[srv.id];
    if (cached && Array.isArray(cached.tools) && !cached.error) continue;
    try {
      await refreshServerTools(srv);
    } catch (e) {
      S.mcpTools[srv.id] = { tools: [], ts: Date.now(), error: api.featureNotice(e) };
      toast(`"${srv.name}": ${api.featureNotice(e)}`, "warn", 6000);
    }
  }
}

// Cached tool list for a server (fetches on first use). Used by the Files,
// Browser and Terminal panels to check which Open-Terminal tools exist.
async function serverToolList(srv) {
  const cached = S.mcpTools[srv.id];
  if (cached && Array.isArray(cached.tools) && !cached.error) return cached.tools;
  return refreshServerTools(srv);
}

// Execute a tool on a server over the right transport. REST needs the cached
// OpenAPI ops map (fetched on demand); MCP goes through the bridge.
async function serverCall(srv, name, args, signal) {
  if (A.isRestServer(srv)) {
    let entry = S.mcpTools[srv.id];
    if (!entry || !entry.ops || !entry.ops[name]) {
      await refreshServerTools(srv);
      entry = S.mcpTools[srv.id];
    }
    return api.otCall(srv.url, serverKey(srv), entry && entry.ops, name, args, signal);
  }
  return api.mcpCall(srv.url, srv.headers, name, args, signal);
}

// Tool definitions for the agent loop. Open-Terminal REST tools are browser-
// direct (any mode); MCP tools run only on the local fork bridge. Missing tool
// lists are fetched lazily; per-server failures degrade to "no tools from that
// server". Subagent delegate tools (Agentic mode) are browser-orchestrated, so
// they inject even when the main endpoint is remote or MCP is unavailable.
async function assistantToolDefs(chat) {
  const s = chat.settings;
  if (s.useTools === false) return { tools: [], map: {} };
  const servers = eligibleServers();
  await ensureServerTools(servers);
  const mcp = A.mcpToolDefs(servers, S.mcpTools);
  let tools = mcp.tools, map = mcp.map;
  if (isAgentic() && s.useSubagents !== false) {
    const sub = SUB.subagentToolDefs(S.subagents);
    tools = tools.concat(sub.tools);
    Object.assign(map, sub.map);
  }
  return { tools, map };
}
// 12800 default budget, degraded to the key's cap / model window when smaller;
// 0 = omit max_tokens and let the server apply its own default (auto-filled
// lengths are clamped to the key's cap, explicit ones above it are rejected).
// Per-key limits win; on older servers without /v1/web/limits, fall back to
// the public config defaults. Legacy owner keys are exempt (limits all 0 =
// unlimited).
function maxTokensDefault() {
  const seq = S.info && S.info.model && S.info.model.max_seq_len;
  if (seq && seq < 4096) return 0;
  let cap = S.limits && typeof S.limits.max_tokens === "number" ? S.limits.max_tokens : null;
  if (cap === null) {
    const kd = S.info && S.info.policies && S.info.policies.key_limits_defaults;
    cap = kd && typeof kd.max_tokens === "number" ? kd.max_tokens : null;
  }
  // Default budget 12800 (user order 2026-12-24, raised from 8192 after
  // out-of-context reports); degrade to the key's cap or the model window
  // when either is smaller instead of overshooting it.
  let want = 12800;
  if (cap !== null && cap > 0 && cap < want) want = cap;
  if (seq && seq < want) want = seq;
  return want;
}
// One-shot JSON generators' reasoning effort, by the model in use. Gemma-4
// turns its thought channel off with "none" (system-first prompts force-enable
// it otherwise); every other model uses the chat default "medium" — "none"
// aliases to Muse's 8-token low tier, which truncates mid-thought and
// corrupts the JSON start. Remote endpoints (BeaverNet/Custom) keep "medium".
function genReasoningEffort() {
  if (!remoteActive() && S.info && S.info.model && S.info.model.family === "gemma4") return "none";
  return "medium";
}
// Clamp a one-shot generation request (character/lorebook/profile) to the
// key's max_tokens cap: explicit values above the cap are REJECTED server-side,
// so ask for the cap instead when it is lower than the wanted length.
function genMaxTokens(want) {
  let cap = S.limits && typeof S.limits.max_tokens === "number" ? S.limits.max_tokens : null;
  if (cap === null) {
    const kd = S.info && S.info.policies && S.info.policies.key_limits_defaults;
    cap = kd && typeof kd.max_tokens === "number" ? kd.max_tokens : null;
  }
  return cap !== null && cap > 0 && cap < want ? cap : want;
}
// BeaverNet: optional external TEXT-ONLY chat endpoint. Config is per-user,
// browser-only (kv pref); the bn- key never touches this server.
function bnetActive() { return !!(S.bnet && S.bnet.enabled); }
function bnetModel() { return ((S.bnet && (S.bnet.custom || S.bnet.model)) || "beaverlite").trim() || "beaverlite"; }
async function saveBnet() { await store.setPref(S.ns, "bnet", S.bnet); }
// Custom API: a user-supplied OpenAI-compatible endpoint (URL + key + model),
// browser-direct like BeaverNet. Mutually exclusive with BeaverNet — enabling
// one disables the other (setRemote).
function customActive() { return !!(S.custom && S.custom.enabled); }
function customModel() { return ((S.custom && (S.custom.custom || S.custom.model)) || "").trim(); }
function customBase() { return api.normalizeBase(S.custom && S.custom.url); }
async function saveCustom() { await store.setPref(S.ns, "custom", S.custom); }
// Remote-only mode: no same-origin TabbyAPI login (BeaverNet-only or Custom
// API-only). Server-side aux features are unavailable in both.
function remoteOnly() { return S.bnetOnly || S.customOnly; }
// The active external (browser-direct) endpoint, if any. "local" = the fork.
function remoteActive() { return bnetActive() || customActive(); }
function remoteKind() { return customActive() ? "custom" : bnetActive() ? "bnet" : "local"; }
function remoteLabel() { return customActive() ? "Custom API" : bnetActive() ? "BeaverNet" : ""; }
function remoteModel() { return customActive() ? customModel() : bnetModel(); }
function remoteBase() { return customActive() ? customBase() : api.BNET_BASE; }
function remoteKey() { return customActive() ? ((S.custom && S.custom.key) || "") : ((S.bnet && S.bnet.key) || ""); }
// Select the chat endpoint: "local" | "bnet" | "custom" (persists both configs).
async function setRemote(kind) {
  S.bnet.enabled = kind === "bnet";
  S.custom.enabled = kind === "custom";
  S.bnetPrefer = "";
  await saveBnet();
  await saveCustom();
  renderAll();
}
// One-shot generation against the active endpoint (local fork or external).
async function chatOnceAuto(req, signal) {
  if (remoteActive()) return api.extChatOnce(remoteBase(), api.bnetBody(req, remoteModel(), customActive() && !!S.custom.isFork), remoteKey(), signal);
  return api.chatOnce(req, signal);
}
// Builder-only endpoint override (Build scenario dialog): "active" keeps the
// chat endpoint, "local"/"bnet"/"custom" route the builder's generations
// elsewhere WITHOUT touching the chat's endpoint. Chat replies never use this.
function sbIsLocal(target) {
  const kind = target ? target.kind : "active";
  return kind === "local" || (kind === "active" && !remoteActive());
}
function sbLabel(target) {
  const kind = target ? target.kind : "active";
  return kind === "bnet" ? "BeaverNet (builder)" : kind === "custom" ? "Custom API (builder)" : kind === "local" ? "Local server" : remoteLabel();
}
async function sbChatOnce(req, target, signal) {
  const kind = target ? target.kind : "active";
  if (kind === "bnet") {
    return api.extChatOnce(api.BNET_BASE, api.bnetBody(req, (target.model || "beaverlite").trim() || "beaverlite", false), target.key || "", signal);
  }
  if (kind === "custom") {
    return api.extChatOnce(api.normalizeBase(target.url), api.bnetBody(req, (target.model || "").trim(), !!target.isFork), target.key || "", signal);
  }
  if (kind === "local") return api.chatOnce(req, signal);
  return chatOnceAuto(req, signal);
}
// Streaming generation against the active endpoint. Annotates the assistant
// message with the answering model; BeaverNet pools also update the prefer hint.
async function chatStreamAuto(body, cb, signal, asst) {
  if (customActive()) {
    const res = await api.extChatStream(customBase(), api.bnetBody(body, customModel(), !!S.custom.isFork), remoteKey(), cb, signal, null, false);
    if (res && res.model) asst.bnetModel = res.model;
    return res;
  }
  if (bnetActive()) {
    const res = await api.bnetChatStream(api.bnetBody(body, bnetModel()), S.bnet.key, cb, signal, S.bnetPrefer);
    if (res && res.model) {
      asst.bnetModel = res.model;
      const asked = bnetModel();
      if (asked === "beaverlite" || asked.startsWith("@")) S.bnetPrefer = res.model;
    }
    return res;
  }
  return api.chatStream(body, cb, signal);
}
// Effective max context for the ACTIVE endpoint: the selected model's
// advertised context_length when known (BeaverNet pools use the last answering
// model); otherwise the local server's max_seq_len as an estimate.
function activeBnetContext() {
  const name = bnetModel();
  const list = S.bnetModels || [];
  let m = list.find((x) => x && x.id === name);
  if (!m && S.bnetPrefer && (name === "beaverlite" || name.startsWith("@"))) {
    m = list.find((x) => x && x.id === S.bnetPrefer);
  }
  const cl = m && m.limits && m.limits.context_length;
  return cl ? { len: cl, src: m.id } : null;
}
function activeCustomContext() {
  const name = customModel();
  const m = (S.customModels || []).find((x) => x && x.id === name);
  const cl = m && ((m.limits && m.limits.context_length) || m.context_length || (m.max_model_len));
  return cl ? { len: cl, src: m.id } : null;
}
function activeContextLen() {
  if (customActive()) {
    const cc = activeCustomContext();
    if (cc) return cc.len;
  } else if (bnetActive()) {
    const bc = activeBnetContext();
    if (bc) return bc.len;
  }
  return (S.info && S.info.model && S.info.model.max_seq_len) || 32768;
}
function persona() {
  return S.chat && S.chat.personaId ? S.personas.find((p) => p.id === S.chat.personaId) || null : null;
}
function chatBooks() {
  return S.chat ? P.collectBooks(S.chat, S.books, cast()) : [];
}
// Knowledge base: the current mode's library (roleplay and coding are separate
// record.mode populations) and the documents attached to a chat.
function knowledgeLibrary() {
  return S.knowledge.filter((d) => (d.mode || "roleplay") === S.mode);
}
function chatKnowledge(chat) {
  if (!chat) return [];
  const ids = new Set(chat.knowledgeIds || []);
  return S.knowledge.filter((d) => ids.has(d.id) && (d.mode || "roleplay") === (chat.mode || "roleplay"));
}
function kbSystemFor(chat) {
  return K.buildKBSystemBlock(chatKnowledge(chat));
}
function embedModelId() {
  if (embedBackend() === "api") return embedApiCfg().model || "external";
  const e = S.info && S.info.aux_models && S.info.aux_models.embeddings;
  return (e && (e.model || e.id)) || "";
}
// Ephemeral KB block for this turn: semantic excerpts (scoped to the active
// knowledge folder) plus an awareness line telling the model where the user is
// browsing. Empty when nothing retrieved and no folder is active.
async function kbContextForWithHits(chat) {
  const hits = await K.retrieveKB(chat, chatKnowledge(chat), K.latestUserText(chat), embedModelId(), null, kbScope());
  let block = K.buildKBContextBlock(hits);
  const label = kbCwdLabel();
  if (label) block = `[Knowledge base — user is currently browsing: ${label}]` + (block ? "\n" + block : "\n(no matching excerpts in this folder)");
  return { block, hits };
}
async function kbContextFor(chat) {
  return (await kbContextForWithHits(chat)).block;
}

// ---------------------------------------------------------------- assistant UX
// Live activity banner above the transcript (assistant agent loop only).
function setActivity(text) {
  const el = $("agent-activity");
  if (!el) return;
  el.textContent = text;
  el.hidden = false;
}
function clearActivity() {
  const el = $("agent-activity");
  if (el) { el.hidden = true; el.textContent = ""; }
}

// Agentic quick-control strip: endpoint, tools toggle, round limit, subagent
// count and a stop button — visible only in Agentic mode with a chat open.
function renderAgenticBar() {
  const bar = $("agentic-bar");
  if (!bar) return;
  const show = isAgentic() && !!S.chat;
  bar.hidden = !show;
  if (!show) return;
  const s = S.chat.settings;
  $("ab-endpoint").textContent = "🧠 " + (remoteActive() ? remoteLabel() : "Local server");
  $("ab-tools").checked = s.useTools !== false;
  $("ab-rounds").value = s.toolRounds ?? A.DEFAULT_TOOL_ROUNDS;
  const subs = S.subagents.filter((x) => x.enabled !== false).length;
  $("ab-subs").textContent = `🤖 ${subs} subagent${subs === 1 ? "" : "s"}`;
  $("ab-stop").hidden = !S.streaming;
}

// Session "Recent files" quick list (files the agent read/wrote/edited/showed).
function trackRecentFile(serverId, path) {
  if (!serverId || !path) return;
  const list = S.recentFiles;
  const i = list.findIndex((x) => x.serverId === serverId && x.path === path);
  if (i >= 0) list.splice(i, 1);
  list.unshift({ serverId, path, ts: Date.now() });
  if (list.length > 20) list.length = 20;
  if (isAgentMode() && S.panelTab === "files") renderPanel();
}

// Clickable sandbox-cwd chip: opens the Files panel at the browsed directory.
function updateSandboxChip() {
  const el = $("sandbox-chip");
  if (!el) return;
  const dir = isAgentMode() ? sandboxCwd() : "";
  if (!dir || !mcpAvailable()) { el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  el.innerHTML = `<button class="sandbox-crumb mono" id="sandbox-open" title="Open this directory in the Files panel">📁 ${h(dir)}</button>`;
  const b = el.querySelector("#sandbox-open");
  if (b) b.addEventListener("click", () => openSandboxDir(dir));
}
function openSandboxDir(dir) {
  const srv = fileServer() || S.mcpServers.find((s) => s.enabled !== false);
  if (!srv) { toast("Connect an MCP server in ⚙ → Tools first.", "warn"); return; }
  S.files.serverId = srv.id;
  S.panelTab = "files";
  $("panel").classList.add("open");
  renderPanel();
  void loadFileDir(dir || ".");
}
function castByName(name) {
  const n = (name || "").toLowerCase();
  return cast().find((c) => c.name.toLowerCase() === n) || null;
}
function sceneCastSettings(chat) {
  return { ...C.defaultSceneCast(), ...((chat && chat.settings.sceneCast) || {}) };
}
function castActive(chat) {
  return sceneCastSettings(chat).enabled && cast().length >= 2;
}

async function saveChat() {
  if (!S.chat) return;
  if (!Array.isArray(S.chat.tags) || !S.chat.tags.length) {
    S.chat.tags = tagsForRecord("chats", S.chat);
  }
  S.chat.updatedAt = Date.now();
  await store.put("chats", S.chat);
}

let saveTimer = null;
function saveChatSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveChat, 600);
}

// ---------------------------------------------------------------- boot / login

async function boot() {
  try {
    S.info = await api.getInfo();
  } catch {
    S.info = null;
  }
  if (S.info && S.info.page && S.info.page.accent_color) {
    const accent = validColor(S.info.page.accent_color) || S.info.page.accent_color;
    document.documentElement.style.setProperty("--accent", accent);
    // Branding overrides the theme accent — derive a readable button-text color.
    const m = /^#([0-9a-f]{6})$/i.exec(accent);
    if (m) {
      const n = parseInt(m[1], 16);
      const lin = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
      const L = 0.2126 * lin(n >> 16) + 0.7152 * lin((n >> 8) & 255) + 0.0722 * lin(n & 255);
      document.documentElement.style.setProperty("--accent-fg", L > 0.197 ? "#14161a" : "#ffffff");
    }
  }
  const sess = store.sessionKey();
  const remembered = store.rememberedKeys();
  if (sess && sess.syncActive) return showLogin(remembered, null, sess);
  if (sess && sess.bnetOnly) return enterBnetOnly(sess.bnKey);
  if (sess && sess.customOnly) return enterCustomOnly(sess.cuUrl, sess.cuKey, sess.cuModel, { restore: true });
  if (sess && sess.key) return enter(sess.key, sess.label, false);
  if (remembered.length === 1) return enter(remembered[0].key, remembered[0].label, false);
  showLogin(remembered);
}

// Public BeaverNet-only mode: no TabbyAPI key. LLM chat routes through
// net.beaverai.org (anonymous or a bn- key); every server-side aux feature
// (embeddings/rerank/vision/TTS/ComfyUI) is disabled until the user logs into
// the TabbyAPI server. Storage is namespaced by the bn- key (or an anon marker).
async function enterBnetOnly(bnKey) {
  bnKey = (bnKey || "").trim();
  api.setKey(null);
  S.key = null;
  S.bnetOnly = true;
  S.customOnly = false;
  S.keyLabel = bnKey ? "BeaverNet key" : "BeaverNet (anonymous)";
  S.ns = (await store.sha256hex("bnet-only:" + (bnKey || "anonymous"))).slice(0, 32);
  store.setSessionBnet(bnKey, S.ns);
  S.limits = null;
  S.feat = { embeddings: false, rerank: false, vision: false, tts: false, comfyui: false, mcp: false, mcpGranted: false };
  S.voices = [];
  S.ttsDefaultVoice = "";
  $("login-overlay").classList.add("hidden");
  $("app").classList.remove("hidden");
  await loadData();
  S.bnet.enabled = true;
  S.bnet.key = bnKey;
  await saveBnet();
  S.bnetLoaded = false;
  renderAll();
  refreshBnetModels();
}

// Custom-API-only mode: browser-direct login to a user-supplied OpenAI-
// compatible server (URL + key), e.g. a TabbyAPI fork on another host. Like
// BeaverNet-only there is no same-origin TabbyAPI login, so every server-side
// aux feature (embeddings/rerank/vision/TTS/ComfyUI/MCP) stays disabled.
// Storage is namespaced by server URL + key. When the endpoint is detected as
// the TabbyAPI fork (public /web/info), fork-only sampling fields are kept.
async function enterCustomOnly(url, key, model, opts = {}) {
  const base = api.normalizeBase(url);
  if (!base) { showLogin(store.rememberedKeys(), "Enter a server URL."); return; }
  key = (key || "").trim();
  model = (model || "").trim();
  if (!opts.restore) {
    let models = [];
    try {
      models = await api.extModels(base, key);
    } catch (e) {
      showLogin(store.rememberedKeys(), api.featureNotice(e));
      return;
    }
    if (!model) model = (models[0] && models[0].id) || "";
  }
  api.setKey(null);
  S.key = null;
  S.bnetOnly = false;
  S.customOnly = true;
  S.keyLabel = "Custom API";
  S.ns = (await store.sha256hex("custom:" + base + ":" + key)).slice(0, 32);
  store.setSessionCustom(base, key, model, S.ns);
  if (opts.remember) store.rememberCustom(opts.label || base, base, key, model, S.ns);
  S.limits = null;
  S.feat = { embeddings: false, rerank: false, vision: false, tts: false, comfyui: false, mcp: false, mcpGranted: false };
  S.voices = [];
  S.ttsDefaultVoice = "";
  $("login-overlay").classList.add("hidden");
  $("app").classList.remove("hidden");
  await loadData();
  S.custom = { enabled: true, url: base, key, model, custom: "", isFork: false };
  S.bnet.enabled = false;
  await saveCustom();
  await saveBnet();
  S.customModels = []; S.customLoaded = false; S.customStatus = "";
  renderAll();
  refreshCustomModels();
}

// Encrypted-sync login: API key + a MANDATORY passphrase. Argon2id derives a
// passphrase KEK in-browser; a random DEK (hybrid-wrapped under the passphrase
// and ML-KEM-1024) encrypts all data — everything but the public salt hits the
// server as ciphertext (sync.unlock). No passphrase-less mode. Reuses the local
// (same-origin) or custom (remote URL) login path for the chat session, then
// starts auto-sync. The passphrase is NEVER stored — a new session asks again.
async function enterSync(url, key, passphrase) {
  url = (url || "").trim();
  key = (key || "").trim();
  passphrase = passphrase || "";
  if (!key) return showLogin(store.rememberedKeys(), "Enter your API key.");
  if (!passphrase.trim()) return showLogin(store.rememberedKeys(), "A passphrase is required — encrypted sync cannot run without one.");
  if (!CRYPTO.cryptoAvailable()) return showLogin(store.rememberedKeys(), "Encrypted sync needs a secure context (HTTPS or localhost).");
  const cross = !!url;
  const normBase = cross ? api.normalizeBase(url) : "";
  const syncBase = cross ? normBase.replace(/\/v1$/, "") : "";
  const client = api.syncApi(syncBase, key);
  try {
    if (cross) await api.extModels(normBase, key);
    else { api.setKey(key); await api.validateKey(); }
  } catch (e) {
    api.setKey(null);
    return showLogin(store.rememberedKeys(), api.featureNotice(e));
  }
  // Derive the key + verify the passphrase against any existing cloud data.
  // A wrong passphrase throws here WITHOUT touching local data or logging in.
  try {
    await SYNC.unlock(passphrase, client);
  } catch (e) {
    return showLogin(store.rememberedKeys(), e.message || String(e));
  }
  if (cross) await enterCustomOnly(url, key, "", {});
  else await enter(key, "Encrypted sync", false);
  const ok = cross ? S.customOnly : !!S.key;
  if (!ok) return; // the login path already surfaced the error
  S.syncActive = true;
  store.setSessionSync(url, key, S.ns, "Encrypted sync", cross ? (S.custom.model || "") : "");
  await SYNC.start(client, S.ns);
  SYNC.attachFlushHooks();
  SYNC.onStatus(renderSyncStatus);
  refreshSyncQuota();
  toast("Encrypted sync active — your library auto-syncs to the server, end-to-end encrypted.", "ok", 7000);
}

// Leave sync mode but keep the chat session (local/custom). Drops the sync
// session flag so a reload no longer prompts for the passphrase.
function stopSync() {
  SYNC.stop();
  S.syncActive = false;
  S.syncQuota = null;
  if (S.customOnly) store.setSessionCustom(S.custom.url, S.custom.key, S.custom.model, S.ns);
  else if (S.key) store.setSessionKey(S.keyLabel, S.key, S.ns);
  renderPanel();
  toast("Encrypted sync stopped. Your data stays in this browser.", "ok", 5000);
}

async function refreshSyncQuota() {
  if (!S.syncActive) return;
  try {
    const client = api.syncApi(S.customOnly ? (S.custom.url || "").replace(/\/v1$/, "") : "", S.customOnly ? S.custom.key : S.key);
    S.syncQuota = await client.status();
  } catch { S.syncQuota = null; }
  renderSyncStatus();
}

function syncStatusHtml() {
  const st = SYNC.status();
  const q = S.syncQuota;
  const fmtBytes = (b) => b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.round(b / 1024) + " KB";
  const quota = q && q.quota_mb > 0 ? `${fmtBytes(q.bytes || 0)} / ${q.quota_mb} MB` : (q ? `${fmtBytes(q.bytes || 0)} / unlimited` : "…");
  const last = st.lastSync ? new Date(st.lastSync).toLocaleTimeString() : "never";
  return `<div class="kv">
    <div><span>Status</span><span>${st.paused ? "paused" : st.busy ? "syncing…" : "active"}</span></div>
    <div><span>Records synced</span><span>${st.records}</span></div>
    <div><span>Server storage</span><span>${quota}</span></div>
    <div><span>Last sync</span><span>${last}</span></div>
  </div>${st.lastError ? `<p class="msg bad small">${h(st.lastError)}</p>` : ""}`;
}

// Called by the sync engine on each cycle; refresh the panel status in place.
function renderSyncStatus() {
  const el = $("sync-status");
  if (el) el.innerHTML = syncStatusHtml();
}

function showLogin(remembered, error, syncResume = null) {
  $("app").classList.add("hidden");
  const ov = $("login-overlay");
  ov.classList.remove("hidden");
  const list = remembered
    .map(
      (k, i) =>
        `<div class="key-row"><button class="secondary key-pick" data-i="${i}">${h(k.label)}</button>
         <button class="icon-btn key-forget" data-i="${i}" title="Forget">✕</button></div>`
    )
    .join("");
  const customs = store.rememberedCustoms();
  const customList = customs
    .map(
      (c, i) =>
        `<div class="key-row"><button class="secondary custom-pick" data-i="${i}">${h(c.label)}</button>
         <button class="icon-btn custom-forget" data-i="${i}" title="Forget">✕</button></div>`
    )
    .join("");
  ov.innerHTML = `
    <div class="login-card">
      <div class="login-head">
        <h1 class="brand">ReadyArt Chat</h1>
        <p class="login-tag">Roleplay &amp; assistant chat — private by default.</p>
      </div>
      <p class="login-note">🔒 Your chats stay in this browser. Turn on <strong>Encrypted sync</strong> for a post-quantum-encrypted copy on the server that follows you across devices.</p>
      ${error ? `<div class="msg bad">${h(error)}</div>` : ""}
      <div class="login-modes" role="tablist">
        <button type="button" class="login-mode" data-mode="server">🔑<span>Server</span></button>
        <button type="button" class="login-mode" data-mode="sync">🔐<span>Encrypted sync</span></button>
        <button type="button" class="login-mode" data-mode="bnet">🌐<span>BeaverNet</span></button>
        <button type="button" class="login-mode" data-mode="custom">🔌<span>Custom API</span></button>
      </div>

      <section class="login-pane" data-pane="server">
        <p class="login-desc">Sign in to your TabbyAPI server with an API key. Chats, characters and lorebooks are stored privately in this browser.</p>
        ${list ? `<div class="key-list">${list}</div>` : ""}
        <form id="login-form" autocomplete="off">
          <label for="login-key">API key</label>
          <input id="login-key" type="password" required placeholder="paste your API key">
          <label for="login-label">Label (optional)</label>
          <input id="login-label" maxlength="40" placeholder="e.g. my key">
          <label class="check"><input type="checkbox" id="login-remember"> Remember on this device</label>
          <button class="primary login-go" type="submit">Enter chat →</button>
        </form>
      </section>

      <section class="login-pane" data-pane="sync" hidden>
        <p class="login-desc">Save &amp; auto-sync your full library to the server, <strong>end-to-end encrypted</strong> (Argon2id + ML-KEM-1024 + AES-256-GCM). Needs HTTPS.</p>
        <p class="login-desc"><strong>You create the passphrase yourself</strong> — it is <strong>not generated or stored</strong> anywhere. The first time, choose a long, high-entropy phrase you will remember; you re-enter it on every device and each session, and the server never sees it. <strong>If you forget it, the cloud data is unrecoverable</strong> (an admin can reset it, which wipes the cloud copy).</p>
        ${syncResume ? `<p class="login-resume">Resume encrypted sync — enter your passphrase.</p>` : ""}
        <input id="login-sync-url" placeholder="Server URL — blank = this server" spellcheck="false" autocomplete="off" value="${syncResume ? h(syncResume.syncUrl || "") : ""}">
        <input id="login-sync-key" type="password" placeholder="API key" autocomplete="off" value="${syncResume ? h(syncResume.key || "") : ""}">
        <label for="login-sync-pass">Your passphrase — you choose it; remember it</label>
        <input id="login-sync-pass" type="password" placeholder="Create a passphrase (first time) or enter yours" autocomplete="off" required>
        <div id="login-sync-strength" class="dim small"></div>
        <button class="primary login-go" id="login-sync" type="button">🔐 Enter encrypted sync</button>
      </section>

      <section class="login-pane" data-pane="bnet" hidden>
        <p class="login-desc">Chat publicly via <strong>BeaverNet</strong> — no server account needed (LLM chat only).</p>
        <input id="login-bnkey" type="password" placeholder="BeaverNet key (bn-…) — empty = anonymous">
        <button class="primary login-go" id="login-bnet" type="button">Continue with BeaverNet →</button>
      </section>

      <section class="login-pane" data-pane="custom" hidden>
        <p class="login-desc">Connect to your own <strong>TabbyAPI / OpenAI-compatible server</strong> — chat goes straight from this browser to that URL.</p>
        ${customList ? `<div class="key-list">${customList}</div>` : ""}
        <input id="login-cu-url" placeholder="Server URL — https://your-host/v1" spellcheck="false" autocomplete="off">
        <input id="login-cu-key" type="password" placeholder="API key" autocomplete="off">
        <input id="login-cu-model" placeholder="Model (optional — first listed if blank)" spellcheck="false" autocomplete="off">
        <label class="check"><input type="checkbox" id="login-cu-remember"> Remember on this device</label>
        <button class="primary login-go" id="login-custom" type="button">Connect to server →</button>
      </section>

      <div class="login-foot">
        <button class="secondary small" id="login-load-config" type="button">📂 Load config file</button>
        ${S.info ? `<span class="dim small">No key? <a href="/">Get one</a>.${S.info.auth_enabled === false ? " Auth disabled — any key works." : ""}</span>` : ""}
      </div>
      <div class="login-source dim small" style="text-align:center;margin-top:12px;">
        <a href="https://github.com/Ready-Art/Chat-Frontend" target="_blank" rel="noopener noreferrer">Source code on GitHub</a>
      </div>
    </div>`;
  const modeBtns = ov.querySelectorAll(".login-mode");
  const panes = ov.querySelectorAll(".login-pane");
  const setLoginMode = (m) => {
    modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
    panes.forEach((p) => { p.hidden = p.dataset.pane !== m; });
  };
  modeBtns.forEach((b) => b.addEventListener("click", () => setLoginMode(b.dataset.mode)));
  setLoginMode(syncResume ? "sync" : "server");
  ov.querySelector("#login-bnet").addEventListener("click", () => {
    enterBnetOnly(ov.querySelector("#login-bnkey").value);
  });
  ov.querySelector("#login-load-config").addEventListener("click", async () => {
    const f = await pickFile(".json,application/json");
    if (!f) return;
    let cfg;
    try { cfg = JSON.parse(await f.text()); }
    catch { toast("Load config failed: the file is not valid JSON.", "bad", 6000); return; }
    await loadChatConfigAndEnter(cfg, ov);
  });
  ov.querySelector("#login-custom").addEventListener("click", () => {
    enterCustomOnly(
      ov.querySelector("#login-cu-url").value,
      ov.querySelector("#login-cu-key").value,
      ov.querySelector("#login-cu-model").value,
      { remember: ov.querySelector("#login-cu-remember").checked }
    );
  });
  ov.querySelector("#login-sync").addEventListener("click", () => {
    enterSync(
      ov.querySelector("#login-sync-url").value,
      ov.querySelector("#login-sync-key").value,
      ov.querySelector("#login-sync-pass").value
    );
  });
  const syncPass = ov.querySelector("#login-sync-pass");
  const syncStrength = ov.querySelector("#login-sync-strength");
  const updStrength = () => {
    const s = CRYPTO.passphraseStrength(syncPass.value);
    if (!syncPass.value) { syncStrength.textContent = ""; return; }
    syncStrength.textContent = `Passphrase strength: ${s.label} (~${s.bits} bits)` +
      (s.ok ? "" : " — use a longer, high-entropy passphrase (post-quantum offline guessing favors length).");
    syncStrength.style.color = s.label === "strong" ? "var(--ok, #6c6)" : s.label === "good" ? "" : "var(--bad, #e66)";
  };
  syncPass.addEventListener("input", updStrength);
  updStrength();
  if (syncResume) syncPass.focus();
  ov.querySelectorAll(".custom-pick").forEach((b) =>
    b.addEventListener("click", () => {
      const c = customs[parseInt(b.dataset.i, 10)];
      enterCustomOnly(c.url, c.key, c.model, {});
    })
  );
  ov.querySelectorAll(".custom-forget").forEach((b) =>
    b.addEventListener("click", () => {
      store.forgetCustom(customs[parseInt(b.dataset.i, 10)].ns);
      showLogin(store.rememberedKeys());
    })
  );
  ov.querySelector("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const key = ov.querySelector("#login-key").value.trim();
    const label = ov.querySelector("#login-label").value.trim() || "key";
    const remember = ov.querySelector("#login-remember").checked;
    if (!key) return;
    await enter(key, label, remember);
  });
  ov.querySelectorAll(".key-pick").forEach((b) =>
    b.addEventListener("click", () => {
      const k = remembered[parseInt(b.dataset.i, 10)];
      enter(k.key, k.label, false);
    })
  );
  ov.querySelectorAll(".key-forget").forEach((b) =>
    b.addEventListener("click", () => {
      const k = remembered[parseInt(b.dataset.i, 10)];
      store.forgetKey(k.ns);
      showLogin(store.rememberedKeys());
    })
  );
}

async function enter(key, label, remember) {
  api.setKey(key);
  try {
    await api.validateKey();
  } catch (e) {
    api.setKey(null);
    showLogin(store.rememberedKeys(), api.featureNotice(e));
    return;
  }
  S.key = key;
  S.bnetOnly = false;
  S.customOnly = false;
  S.keyLabel = label || "key";
  S.ns = (await store.sha256hex(key)).slice(0, 32);
  store.setSessionKey(S.keyLabel, key, S.ns);
  if (remember) store.rememberKey(S.keyLabel, key, S.ns);
  $("login-overlay").classList.add("hidden");
  $("app").classList.remove("hidden");
  await loadData();
  await probeFeatures();
  try {
    const l = await api.getLimits();
    S.limits = l && l.limits ? l.limits : null;
  } catch {
    S.limits = null; // older server without /v1/web/limits
  }
  renderAll();
}

async function loadData() {
  [S.chats, S.characters, S.books, S.personas, S.knowledge] = await Promise.all([
    store.allByNs("chats", S.ns),
    store.allByNs("characters", S.ns),
    store.allByNs("books", S.ns),
    store.allByNs("personas", S.ns),
    store.allByNs("knowledge", S.ns),
  ]);
  S.chats.sort((a, b) => b.updatedAt - a.updatedAt);
  await backfillTags();
  S.samplerPresets = (await store.getPref(S.ns, "samplerPresets", {})) || {};
  S.bnet = { enabled: false, key: "", model: "beaverlite", custom: "", ...((await store.getPref(S.ns, "bnet", {})) || {}) };
  S.custom = { enabled: false, url: "", key: "", model: "", custom: "", isFork: false, ...((await store.getPref(S.ns, "custom", {})) || {}) };
  // The two external endpoints are mutually exclusive; Custom wins if both set.
  if (S.custom.enabled) S.bnet.enabled = false;
  S.customModels = []; S.customLoaded = false; S.customStatus = "";
  S.autoAvatar = (await store.getPref(S.ns, "autoAvatar", true)) !== false;
  S.topSystem = (await store.getPref(S.ns, "topSystem", "")) || "";
  S.mcpServers = (await store.getPref(S.ns, "mcpServers", [])) || [];
  S.mcpTools = {};
  S.subagents = (await store.getPref(S.ns, "subagents", [])) || [];
  S.userMacros = (await store.getPref(S.ns, "macros", [])) || [];
  const savedMode = await store.getPref(S.ns, "chatMode", "roleplay");
  S.mode = savedMode === "assistant" || savedMode === "agentic" ? savedMode : "roleplay";
  S.panelTab = defaultPanelTab();
  const activeId = await store.getPref(S.ns, activeChatPref(), null);
  const list = modeChats();
  S.chat = list.find((c) => c.id === activeId) || list[0] || null;
}

// ---------------------------------------------------------------- auto tags
// Local genre/proper-noun/keyword extraction (tags.js) — instant, no server.
// Empty tag lists backfill once on load; editors regenerate on demand (Auto)
// and on save when still empty.
function tagsForRecord(kind, rec) {
  if (kind === "chats") {
    const chars = (rec.characterIds || [])
      .map((id) => S.characters.find((c) => c.id === id)).filter(Boolean);
    return TG.tagsForChat(rec, chars);
  }
  if (kind === "characters") return TG.tagsForCharacter(rec);
  if (kind === "books") return TG.tagsForBook(rec);
  if (kind === "personas") return TG.tagsForPersona(rec);
  return [];
}

const parseTagsInput = (v) => [...new Set(String(v || "").split(",")
  .map((t) => TG.normalizeTag(t)).filter(Boolean))].slice(0, 12);

async function backfillTags() {
  const jobs = [];
  for (const [kind, list] of [["chats", S.chats], ["characters", S.characters],
                              ["books", S.books], ["personas", S.personas]]) {
    for (const rec of list) {
      if (Array.isArray(rec.tags) && rec.tags.length) continue;
      const t = tagsForRecord(kind, rec);
      if (t.length) {
        rec.tags = t;
        jobs.push(store.put(kind, rec));
      }
    }
  }
  if (jobs.length) await Promise.all(jobs);
}

async function probeFeatures() {
  const aux = (S.info && S.info.aux_models) || {};
  S.feat = {
    embeddings: !!(aux.embeddings && aux.embeddings.loaded),
    rerank: !!(aux.rerank && aux.rerank.loaded),
    vision: !!(aux.vision && aux.vision.loaded),
    tts: !!(aux.tts && aux.tts.loaded),
    comfyui: !!(aux.comfyui && aux.comfyui.loaded),
  };
  syncAuxBackends();
  if (ttsBackend() === "tabbyapi") {
    if (S.feat.tts) {
      try {
        const v = await api.voices();
        S.voices = v.voices || [];
        S.ttsDefaultVoice = v.default_voice || "";
      } catch {
        S.feat.tts = false; // key lacks TTS permission
      }
    }
  } else {
    await refreshVoices();
  }
  if (S.feat.comfyui) {
    try {
      await api.comfyStats();
    } catch (e) {
      // Permission denial only — a transient upstream error (502) keeps the
      // feature visible so manual generation can surface the real error.
      if (e.status === 401 || e.status === 403) S.feat.comfyui = false;
    }
  }
  // MCP bridge: server flag from public info, per-key grant via a probe.
  S.feat.mcp = !!(S.info && S.info.api && S.info.api.mcp);
  S.feat.mcpGranted = false;
  if (S.feat.mcp) {
    try {
      await api.mcpStatus();
      S.feat.mcpGranted = true;
    } catch (e) {
      if (e.status === 404) S.feat.mcp = false;
      else if (e.status === 401 || e.status === 403) S.feat.mcpGranted = false;
      else S.feat.mcpGranted = true; // transient — surface real errors at use
    }
  }
}

// ---------------------------------------------------------------- image backend
// Image generation backends: "none" (disabled), "comfyui" (local TabbyAPI
// proxy — only when the server enabled it AND this key has allow_comfyui),
// "runpod" (browser-direct RunPod Serverless; the API key lives in THIS
// browser's localStorage and is never sent to the TabbyAPI server, so it
// also works while BeaverNet / a Custom API is the text endpoint).
// Selecting RunPod is an explicit opt-in: its prompts leave this device.
const LS_IMG_BACKEND = "rpchat-img-backend";
const LS_RUNPOD = "rpchat-runpod";

function imageBackend() {
  try {
    const v = localStorage.getItem(LS_IMG_BACKEND);
    if (["none", "comfyui", "runpod"].includes(v)) return v;
  } catch { /* storage unavailable */ }
  return S.feat && S.feat.comfyui ? "comfyui" : "none";
}
function setImageBackend(v) {
  try { localStorage.setItem(LS_IMG_BACKEND, v); } catch { /* ignore */ }
  renderEndpointBadge();
  renderPanel();
}
function runpodCfg() {
  try {
    const c = JSON.parse(localStorage.getItem(LS_RUNPOD) || "{}");
    return { apiKey: c.apiKey || "", endpointId: c.endpointId || "wan-2-6-t2i", safety: c.safety !== false };
  } catch { return { apiKey: "", endpointId: "wan-2-6-t2i", safety: true }; }
}
function saveRunpodCfg(c) {
  try { localStorage.setItem(LS_RUNPOD, JSON.stringify(c)); } catch { /* ignore */ }
  renderEndpointBadge();
}
function imageBackendAvailable(b = imageBackend()) {
  if (b === "comfyui") return !!(S.feat && S.feat.comfyui);
  if (b === "runpod") return !!runpodCfg().apiKey;
  return false;
}
function imageGenAvailable() { return imageBackendAvailable(); }
function imageGenArgs() { return [imageBackend(), runpodCfg()]; }

// ---------------------------------------------------------------- embeddings / rerank backend
// Same shape as the image backend selector: "none" (disabled), "tabbyapi"
// (this server's aux models) or "api" (a browser-direct OpenAI-compatible
// endpoint; URL/key/model live only in this browser). Selection is pushed to
// api.js so EVERY consumer (knowledge retrieval, lore semantic activation)
// routes consistently.
const LS_EMBED_BACKEND = "rpchat-embed-backend";
const LS_RERANK_BACKEND = "rpchat-rerank-backend";
const LS_EMBED_API = "rpchat-embed-api";
const LS_RERANK_API = "rpchat-rerank-api";

function embedBackend() {
  try {
    const v = localStorage.getItem(LS_EMBED_BACKEND);
    if (["none", "tabbyapi", "api"].includes(v)) return v;
  } catch { /* storage unavailable */ }
  return "tabbyapi";
}
function rerankBackend() {
  try {
    const v = localStorage.getItem(LS_RERANK_BACKEND);
    if (["none", "tabbyapi", "api"].includes(v)) return v;
  } catch { /* storage unavailable */ }
  return "tabbyapi";
}
function setEmbedBackend(v) {
  try { localStorage.setItem(LS_EMBED_BACKEND, v); } catch { /* ignore */ }
  syncAuxBackends(); renderPanel();
}
function setRerankBackend(v) {
  try { localStorage.setItem(LS_RERANK_BACKEND, v); } catch { /* ignore */ }
  syncAuxBackends(); renderPanel();
}
function embedApiCfg() {
  try {
    const c = JSON.parse(localStorage.getItem(LS_EMBED_API) || "{}");
    return { url: c.url || "", key: c.key || "", model: c.model || "" };
  } catch { return { url: "", key: "", model: "" }; }
}
function rerankApiCfg() {
  try {
    const c = JSON.parse(localStorage.getItem(LS_RERANK_API) || "{}");
    return { url: c.url || "", key: c.key || "", model: c.model || "" };
  } catch { return { url: "", key: "", model: "" }; }
}
function saveEmbedApiCfg(c) {
  try { localStorage.setItem(LS_EMBED_API, JSON.stringify(c)); } catch { /* ignore */ }
  syncAuxBackends();
}
function saveRerankApiCfg(c) {
  try { localStorage.setItem(LS_RERANK_API, JSON.stringify(c)); } catch { /* ignore */ }
  syncAuxBackends();
}
function embedAvailable(b = embedBackend()) {
  if (b === "tabbyapi") return !!(S.feat && S.feat.embeddings);
  if (b === "api") { const c = embedApiCfg(); return !!(c.url && c.key); }
  return false;
}
function rerankAvailable(b = rerankBackend()) {
  if (b === "tabbyapi") return !!(S.feat && S.feat.rerank);
  if (b === "api") { const c = rerankApiCfg(); return !!(c.url && c.key); }
  return false;
}
const LS_TTS_BACKEND = "rpchat-tts-backend";
const LS_TTS_API = "rpchat-tts-api";
function ttsBackend() {
  try {
    const v = localStorage.getItem(LS_TTS_BACKEND);
    if (["none", "tabbyapi", "api"].includes(v)) return v;
  } catch { /* storage unavailable */ }
  return "tabbyapi";
}
function setTtsBackend(v) {
  try { localStorage.setItem(LS_TTS_BACKEND, v); } catch { /* ignore */ }
  syncAuxBackends(); refreshVoices(); renderPanel();
}
function ttsApiCfg() {
  try {
    const c = JSON.parse(localStorage.getItem(LS_TTS_API) || "{}");
    return { url: c.url || "", key: c.key || "", model: c.model || "", voice: c.voice || "" };
  } catch { return { url: "", key: "", model: "", voice: "" }; }
}
function saveTtsApiCfg(c) {
  try { localStorage.setItem(LS_TTS_API, JSON.stringify(c)); } catch { /* ignore */ }
  syncAuxBackends(); refreshVoices();
}
function ttsAvailable(b = ttsBackend()) {
  if (b === "tabbyapi") return !!(S.feat && S.feat.tts);
  if (b === "api") { const c = ttsApiCfg(); return !!(c.url && c.key); }
  return false;
}
async function refreshVoices() {
  if (ttsBackend() === "tabbyapi" && !(S.feat && S.feat.tts)) { S.voices = []; S.ttsDefaultVoice = ""; return; }
  if (ttsBackend() === "none") { S.voices = []; S.ttsDefaultVoice = ""; return; }
  try {
    const v = await api.voices();
    S.voices = v.voices || [];
    S.ttsDefaultVoice = v.default_voice || "";
  } catch { S.voices = []; S.ttsDefaultVoice = ttsBackend() === "api" ? (ttsApiCfg().voice || "") : ""; }
}
function syncAuxBackends() {
  api.setAuxBackends(
    { backend: embedBackend(), cfg: embedApiCfg() },
    { backend: rerankBackend(), cfg: rerankApiCfg() },
    { backend: ttsBackend(), cfg: ttsApiCfg() },
  );
}
syncAuxBackends();

// ---------------------------------------------------------------- portable config
// A small JSON carrying login credentials + provider/backend selections, so a
// user can sign in on a new browser/device without re-entering everything.
// Unlike "Backup everything" (which deliberately excludes keys), this file
// CONTAINS API keys — it is sensitive and meant to be kept private.
function buildChatConfig() {
  const mode = S.customOnly ? "custom" : S.bnetOnly ? "beavernet" : "server";
  return {
    readyart_chat_config: 1,
    savedAt: new Date().toISOString(),
    login: {
      mode,
      serverUrl: location.origin,
      key: S.key || "",
      label: S.keyLabel || "",
      custom: {
        url: (S.custom && S.custom.url) || "",
        key: (S.custom && S.custom.key) || "",
        model: (S.custom && (S.custom.custom || S.custom.model)) || "",
      },
      bnetKey: (S.bnet && S.bnet.key) || "",
    },
    backends: {
      image: { backend: imageBackend(), runpod: runpodCfg() },
      embed: { backend: embedBackend(), cfg: embedApiCfg() },
      rerank: { backend: rerankBackend(), cfg: rerankApiCfg() },
      tts: { backend: ttsBackend(), cfg: ttsApiCfg() },
    },
  };
}
function applyChatConfigBackends(b) {
  if (!b) return;
  try {
    if (b.image) {
      localStorage.setItem(LS_IMG_BACKEND, b.image.backend || "none");
      if (b.image.runpod) localStorage.setItem(LS_RUNPOD, JSON.stringify(b.image.runpod));
    }
    if (b.embed) {
      localStorage.setItem(LS_EMBED_BACKEND, b.embed.backend || "tabbyapi");
      if (b.embed.cfg) localStorage.setItem(LS_EMBED_API, JSON.stringify(b.embed.cfg));
    }
    if (b.rerank) {
      localStorage.setItem(LS_RERANK_BACKEND, b.rerank.backend || "tabbyapi");
      if (b.rerank.cfg) localStorage.setItem(LS_RERANK_API, JSON.stringify(b.rerank.cfg));
    }
    if (b.tts) {
      localStorage.setItem(LS_TTS_BACKEND, b.tts.backend || "tabbyapi");
      if (b.tts.cfg) localStorage.setItem(LS_TTS_API, JSON.stringify(b.tts.cfg));
    }
  } catch { /* storage unavailable */ }
  syncAuxBackends();
}
async function loadChatConfigAndEnter(cfg, ov) {
  if (!cfg || cfg.readyart_chat_config !== 1) {
    toast("Not a ReadyArt chat config file.", "bad", 6000); return;
  }
  applyChatConfigBackends(cfg.backends);
  const L = cfg.login || {};
  if (L.mode === "custom" && L.custom && L.custom.url) {
    await enterCustomOnly(L.custom.url, L.custom.key, L.custom.model, { remember: true });
  } else if (L.mode === "beavernet") {
    await enterBnetOnly(L.bnetKey || "");
  } else if (L.key) {
    await enter(L.key, L.label || "key", true);
  } else if (ov) {
    const k = ov.querySelector("#login-key"); if (k) k.value = L.key || "";
    toast("Config loaded — no key in file; enter your key to sign in.", "warn", 6000);
  }
}

// Expire every cookie readable by this origin (host-only + domain variants,
// root + current path). The server is header-auth only and sets no cookies, so
// this clears any client/third-party cookies for the site on logout. HttpOnly
// cookies are invisible to JS and cannot be cleared here (none are set).
function clearSiteCookies() {
  try {
    const host = location.hostname;
    const labels = host.split(".");
    const domains = [null, host, "." + host];
    for (let i = 1; i < labels.length; i++) domains.push("." + labels.slice(i).join("."));
    const paths = ["/", location.pathname];
    for (const part of (document.cookie || "").split(";")) {
      const name = part.split("=")[0].trim();
      if (!name) continue;
      for (const d of domains) {
        for (const p of paths) {
          document.cookie = name + "=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=" + p +
            (d ? "; domain=" + d : "");
        }
      }
    }
  } catch { /* storage blocked */ }
}

function logout() {
  // Works for every login mode — server key, encrypted sync (same-origin or
  // cross-origin), BeaverNet and Custom API. SYNC.stop() drops the in-memory
  // sync DEK + engine state; the session flag and cookies go too.
  SYNC.stop();
  S.syncActive = false;
  S.syncQuota = null;
  store.clearSessionKey();
  clearSiteCookies();
  api.setKey(null);
  S.key = null;
  S.keyLabel = "";
  S.bnetOnly = false;
  S.customOnly = false;
  // Drop any in-memory remote credentials (cross-origin encrypted sync / Custom
  // API / BeaverNet) so nothing lingers after sign-out. Reloaded from prefs on
  // the next login.
  S.custom = { enabled: false, url: "", key: "", model: "", custom: "", isFork: false };
  S.bnet = { enabled: false, key: "", model: "beaverlite", custom: "" };
  showLogin(store.rememberedKeys());
}

// Always-available topbar logout: works with no chat open, confirms, then signs
// out + clears the site's cookies (chats and remembered keys stay on device).
async function confirmLogout() {
  const ok = await confirmDlg(
    "Log out",
    "<p>Sign out of this browser and clear this site's cookies?</p>" +
    "<p class=\"dim small\">Your chats and remembered keys stay on this device — you can sign back in anytime.</p>",
    "Log out"
  );
  if (ok) logout();
}

// ---------------------------------------------------------------- sidebar

function uniLabel(u) {
  const s = String(u || "").trim().replace(/\s+/g, " ");
  const cut = s.split(/(?<=[.!?])\s/)[0] || s;
  return (cut.length > 42 ? cut.slice(0, 42) + "…" : cut) || "Universe";
}

function renderSidebar() {
  const asst = isAgentMode();
  document.querySelectorAll("#side-tabs button").forEach((b) => {
    b.hidden = asst && !["chats", "knowledge"].includes(b.dataset.tab);
    b.classList.toggle("active", b.dataset.tab === S.sideTab);
  });
  if (S.sideTab !== S._lastSideTab) {
    S.tagFilter = null;
    S.tagQuery = "";
    const si = $("side-tag-search");
    if (si) si.value = "";
    S._lastSideTab = S.sideTab;
  }
  // Item filter: an active chip wins; otherwise the search text matches any
  // tag by substring.
  const hasTag = (r) => S.tagFilter
    ? (r.tags || []).includes(S.tagFilter)
    : !S.tagQuery || (r.tags || []).some((t) => t.includes(S.tagQuery));
  // Tag bar: top tags of the current tab, narrowed by the search text (the
  // search shows ALL matching tags, not just the top 12).
  const tagRecords = S.sideTab === "chats" ? modeChats()
    : S.sideTab === "characters" ? S.characters
    : S.sideTab === "books" ? S.books
    : S.sideTab === "personas" ? S.personas : [];
  const tagBar = $("side-tags");
  const searchWrap = $("side-tag-search-wrap");
  const counts = new Map();
  for (const r of tagRecords) for (const t of r.tags || []) counts.set(t, (counts.get(t) || 0) + 1);
  if (S.tagFilter && !counts.has(S.tagFilter)) S.tagFilter = null;
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const shownTags = S.tagQuery
    ? ranked.filter(([t]) => t.includes(S.tagQuery)).slice(0, 30)
    : ranked.slice(0, 12);
  searchWrap.hidden = !counts.size;
  tagBar.hidden = !shownTags.length && !S.tagFilter;
  tagBar.innerHTML = shownTags.map(([t, n]) =>
    `<button class="tag-chip${S.tagFilter === t ? " active" : ""}" data-tag="${h(t)}">${h(t)} <span class="tag-n">${n}</span></button>`
  ).join("") + (S.tagFilter ? `<button class="tag-chip tag-clear" data-tag="">✕</button>` : "");
  tagBar.querySelectorAll(".tag-chip").forEach((b) => b.addEventListener("click", () => {
    S.tagFilter = b.dataset.tag || null;
    renderSidebar();
  }));
  const list = $("side-list");
  const newBtn = $("side-new");
  $("side-gen").hidden = asst || !["characters", "books", "personas"].includes(S.sideTab);
  $("side-gen").textContent = S.sideTab === "books" ? "✨ Generate lorebook"
    : S.sideTab === "personas" ? "✨ Generate persona" : "✨ Generate character";
  $("side-scenario").hidden = asst || S.sideTab !== "chats";
  $("btn-import-card").hidden = asst;
  $("btn-import-book").hidden = asst;
  $("kb-export").hidden = S.sideTab !== "knowledge";
  $("kb-import").hidden = S.sideTab !== "knowledge";
  if (S.sideTab === "chats") {
    const chats = modeChats();
    newBtn.textContent = isAgentic() ? "+ New agent run" : asst ? "+ New assistant chat" : "+ New chat";
    // Story-continuation sub-chats render indented under their parent (which
    // keeps its updatedAt order). Orphans — parent deleted or in another mode
    // — fall back to top level. visited guards against imported parentId cycles.
    const byId = new Map(chats.map((c) => [c.id, c]));
    const kids = new Map();
    const tops = [];
    for (const c of chats) {
      if (c.parentId && byId.has(c.parentId)) {
        if (!kids.has(c.parentId)) kids.set(c.parentId, []);
        kids.get(c.parentId).push(c);
      } else tops.push(c);
    }
    // Universe grouping (roleplay): chats sharing the same universe text nest
    // under a collapsible universe parent; groups and ungrouped chats interleave
    // by recency. Continuation sub-chats stay under their parent chat.
    const uniKey = (c) => (c.universe || "").trim().replace(/\s+/g, " ").toLowerCase();
    const groups = new Map();
    const loose = [];
    for (const c of tops) {
      const k = !asst ? uniKey(c) : "";
      if (k) {
        if (!groups.has(k)) groups.set(k, { label: uniLabel(c.universe), ts: 0, tops: [] });
        const g = groups.get(k);
        g.tops.push(c);
        g.ts = Math.max(g.ts, c.updatedAt || 0);
      } else loose.push(c);
    }
    const units = [
      ...[...groups.entries()].map(([k, g]) => ({ uni: k, g, ts: g.ts })),
      ...loose.map((c) => ({ c, ts: c.updatedAt || 0 })),
    ].sort((a, b) => b.ts - a.ts);
    const ordered = [];
    const visited = new Set();
    const walk = (c, depth, force = false) => {
      if (visited.has(c.id)) return;
      visited.add(c.id);
      const show = force || hasTag(c);
      if (show) ordered.push({ c, depth });
      for (const k of (kids.get(c.id) || []).slice().sort((a, b) => a.createdAt - b.createdAt)) walk(k, depth + 1, show);
    };
    for (const u of units) {
      if (u.uni) {
        const anyVisible = u.g.tops.some((c) => hasTag(c) || (kids.get(c.id) || []).some(hasTag));
        if (!anyVisible) continue;
        ordered.push({ uni: u.uni, label: u.g.label, count: u.g.tops.length });
        if (S.uniCollapsed.has(u.uni)) continue;
        for (const c of u.g.tops) walk(c, 1);
      } else walk(u.c, 0);
    }
    list.innerHTML = ordered.length
      ? ordered
          .map((it) => it.uni
            ? `<div class="side-item uni-group${S.uniCollapsed.has(it.uni) ? " collapsed" : ""}" data-uni="${h(it.uni)}" title="Click to collapse/expand this universe">
                <span class="uni-caret">${S.uniCollapsed.has(it.uni) ? "▸" : "▾"}</span>
                <div class="si-main"><div class="si-title">🌌 ${h(it.label)}</div>
                <div class="si-sub">${it.count} chat${it.count === 1 ? "" : "s"} in this universe</div></div>
              </div>`
            : (() => { const { c, depth } = it; return `<div class="side-item${depth ? " sub-chat" : ""}${S.chat && c.id === S.chat.id ? " active" : ""}" data-id="${c.id}"${depth ? ` style="margin-left:${Math.min(depth, 3) * 16}px"` : ""}>
                <div class="si-main"><div class="si-title">${asst ? "🤖 " : depth ? "↳ " : ""}${h(c.title)}</div>
                <div class="si-sub">${asst
                  ? `${(c.messages || []).filter((m) => m.role === "user" && m.kind !== "summary").length} messages · ${fmtTime(c.updatedAt)}`
                  : `${depth > 1 ? "continuation · " : ""}${(c.characterIds || []).length} character${(c.characterIds || []).length === 1 ? "" : "s"} · ${fmtTime(c.updatedAt)}`}</div></div>
                <button class="icon-btn si-del" data-id="${c.id}" title="Delete chat">🗑</button>
              </div>`; })()
          )
          .join("")
      : (S.tagFilter || S.tagQuery)
        ? `<div class="empty">No chats match “${h(S.tagFilter || S.tagQuery)}”.</div>`
        : asst
          ? `<div class="empty">No assistant chats yet. Create one for general questions and agentic tasks (code, tools, MCP servers).</div>`
          : `<div class="empty">No chats yet. Create one to start roleplaying.</div>`;
    list.querySelectorAll(".side-item").forEach((el) =>
      el.addEventListener("click", (e) => {
        if (e.target.closest(".si-del")) return;
        if (el.dataset.uni != null) {
          if (S.uniCollapsed.has(el.dataset.uni)) S.uniCollapsed.delete(el.dataset.uni);
          else S.uniCollapsed.add(el.dataset.uni);
          renderSidebar();
          return;
        }
        openChat(el.dataset.id);
        closeDrawersOnMobile();
      })
    );
    list.querySelectorAll(".si-del").forEach((b) =>
      b.addEventListener("click", async (e) => {
        e.stopPropagation();
        const c = S.chats.find((x) => x.id === b.dataset.id);
        const subs = S.chats.filter((x) => x.parentId === c.id).length;
        if (!(await confirmDlg("Delete chat", `<p>Delete <strong>${h(c.title)}</strong> and its messages? This cannot be undone.</p>` +
          (subs ? `<p class="dim small">Its ${subs} continuation sub-chat${subs === 1 ? "" : "s"} will be kept (moved to the top level).</p>` : ""), "Delete"))) return;
        await store.del("chats", c.id);
        S.chats = S.chats.filter((x) => x.id !== c.id);
        if (S.chat && S.chat.id === c.id) S.chat = modeChats()[0] || null;
        renderAll();
      })
    );
  } else if (S.sideTab === "characters") {
    newBtn.textContent = "+ New character";
    const shown = S.characters.filter(hasTag);
    list.innerHTML = shown.length
      ? shown
          .map(
            (c) =>
              `<div class="side-item" data-id="${c.id}">
                ${avatarHtml(c, 34)}
                <div class="si-main"><div class="si-title">${h(c.name)}</div>
                <div class="si-sub">${h((c.personality || c.description || "").slice(0, 60))}</div></div>
                <button class="icon-btn si-del" data-id="${c.id}" title="Delete">🗑</button>
              </div>`
          )
          .join("")
      : (S.tagFilter || S.tagQuery)
        ? `<div class="empty">No characters match “${h(S.tagFilter || S.tagQuery)}”.</div>`
        : `<div class="empty">No characters yet.</div>`;
    list.querySelectorAll(".side-item").forEach((el) =>
      el.addEventListener("click", (e) => {
        if (e.target.closest(".si-del")) return;
        characterEditor(S.characters.find((c) => c.id === el.dataset.id));
      })
    );
    list.querySelectorAll(".si-del").forEach((b) =>
      b.addEventListener("click", async (e) => {
        e.stopPropagation();
        const c = S.characters.find((x) => x.id === b.dataset.id);
        if (!(await confirmDlg("Delete character", `<p>Delete <strong>${h(c.name)}</strong>? Existing chats keep their history but lose the card.</p>`, "Delete"))) return;
        await store.del("characters", c.id);
        S.characters = S.characters.filter((x) => x.id !== c.id);
        renderAll();
      })
    );
  } else if (S.sideTab === "books") {
    newBtn.textContent = "+ New lorebook";
    const shown = S.books.filter(hasTag);
    list.innerHTML = shown.length
      ? shown
          .map(
            (b) =>
              `<div class="side-item" data-id="${b.id}">
                <div class="si-main"><div class="si-title">📖 ${h(b.name)}</div>
                <div class="si-sub">${(b.entries || []).length} entries · ${h(b.scope || "world")}${b.characterId ? " · " + h((S.characters.find((c) => c.id === b.characterId) || {}).name || "?") : ""}</div></div>
                <button class="icon-btn si-del" data-id="${b.id}" title="Delete">🗑</button>
              </div>`
          )
          .join("")
      : (S.tagFilter || S.tagQuery)
        ? `<div class="empty">No lorebooks match “${h(S.tagFilter || S.tagQuery)}”.</div>`
        : `<div class="empty">No lorebooks yet. Lorebooks inject world facts into the prompt when their keys appear in recent messages.</div>`;
    list.querySelectorAll(".side-item").forEach((el) =>
      el.addEventListener("click", (e) => {
        if (e.target.closest(".si-del")) return;
        bookEditor(S.books.find((b) => b.id === el.dataset.id));
      })
    );
    list.querySelectorAll(".si-del").forEach((b) =>
      b.addEventListener("click", async (e) => {
        e.stopPropagation();
        const bk = S.books.find((x) => x.id === b.dataset.id);
        if (!(await confirmDlg("Delete lorebook", `<p>Delete <strong>${h(bk.name)}</strong>?</p>`, "Delete"))) return;
        await store.del("books", bk.id);
        S.books = S.books.filter((x) => x.id !== bk.id);
        renderAll();
      })
    );
  } else if (S.sideTab === "personas") {
    newBtn.textContent = "+ New persona";
    const shown = S.personas.filter(hasTag);
    list.innerHTML = shown.length
      ? shown
          .map(
            (p) =>
              `<div class="side-item" data-id="${p.id}">
                ${avatarHtml(p, 34)}
                <div class="si-main"><div class="si-title">${h(p.name)}</div>
                <div class="si-sub">${h((p.description || "").slice(0, 60))}</div></div>
                <button class="icon-btn si-del" data-id="${p.id}" title="Delete">🗑</button>
              </div>`
          )
          .join("")
      : (S.tagFilter || S.tagQuery)
        ? `<div class="empty">No personas match “${h(S.tagFilter || S.tagQuery)}”.</div>`
        : `<div class="empty">No personas yet. A persona is who YOU play in the story.</div>`;
    list.querySelectorAll(".side-item").forEach((el) =>
      el.addEventListener("click", (e) => {
        if (e.target.closest(".si-del")) return;
        personaEditor(S.personas.find((p) => p.id === el.dataset.id));
      })
    );
    list.querySelectorAll(".si-del").forEach((b) =>
      b.addEventListener("click", async (e) => {
        e.stopPropagation();
        const p = S.personas.find((x) => x.id === b.dataset.id);
        if (!(await confirmDlg("Delete persona", `<p>Delete <strong>${h(p.name)}</strong>?</p>`, "Delete"))) return;
        await store.del("personas", p.id);
        S.personas = S.personas.filter((x) => x.id !== p.id);
        renderAll();
      })
    );
  } else if (S.sideTab === "knowledge") {
    newBtn.textContent = "+ Add knowledge";
    list.innerHTML = kbBrowserHtml();
    bindKnowledgeTree(list);
  }
}

// Filesystem-style browser for the Knowledge library. A current directory
// (S.kbCwd) is navigated into (click a folder to enter, breadcrumb / Up to go
// back); the LLM is told this active folder and retrieval is scoped to it.
function kbCwdDoc() {
  return S.kbCwd ? S.knowledge.find((d) => d.id === S.kbCwd.docId) || null : null;
}
function validateKbCwd() {
  if (!S.kbCwd) return;
  const d = kbCwdDoc();
  if (!d || d.kind !== "directory" || (S.kbCwd.dir && !K.treeNode(d.files, S.kbCwd.dir))) S.kbCwd = null;
}
function kbCwdLabel() {
  const d = kbCwdDoc();
  if (!d) return "";
  return d.name + (S.kbCwd.dir ? "/" + S.kbCwd.dir : "");
}
function kbScope() {
  const d = kbCwdDoc();
  if (!d) return null;
  const node = S.kbCwd.dir ? K.treeNode(d.files, S.kbCwd.dir) : null;
  return { docId: d.id, prefix: node ? node.path : "" };
}
// The live Open-Terminal sandbox directory the assistant Files panel is browsing.
function sandboxCwd() {
  if (!isAgentMode()) return "";
  const f = S.files;
  if (f.dir && f.dir.dir) return f.dir.dir;
  if (f.file && f.file.path) return A.parentPath(f.file.path);
  if (f.path && f.path !== ".") return f.path;
  return "";
}

function kbBrowserHtml() {
  validateKbCwd();
  const cwd = S.kbCwd;
  const doc = kbCwdDoc();
  // Breadcrumb: Library / <doc> / <dir segments…>, each crumb navigable.
  const crumbs = [`<button class="kb-crumb" data-kb-nav="root">📚 Library</button>`];
  if (doc) {
    crumbs.push(`<span class="kb-sep">/</span><button class="kb-crumb" data-kb-nav="doc">${h(doc.name)}</button>`);
    if (cwd.dir) {
      const segs = cwd.dir.split("/");
      segs.forEach((s, i) => {
        crumbs.push(`<span class="kb-sep">/</span><button class="kb-crumb" data-kb-nav="${h(segs.slice(0, i + 1).join("/"))}">${h(s)}</button>`);
      });
    }
  }
  const nav = `<div class="kb-nav">
      <button class="icon-btn" id="kb-up" title="Up one level" ${cwd ? "" : "disabled"}>⬆</button>
      <div class="kb-crumbs">${crumbs.join("")}</div>
    </div>`;
  let rows;
  if (!doc) {
    const docs = knowledgeLibrary().slice().sort((a, b) =>
      (a.kind === b.kind ? a.name.localeCompare(b.name) : a.kind === "directory" ? -1 : 1));
    rows = docs.length ? docs.map((d) => kbRootRow(d)).join("")
      : `<div class="empty">No knowledge documents yet. Add files or a directory (local upload), then attach them to a chat in the Knowledge panel tab. Roleplay and coding libraries are separate.</div>`;
  } else {
    const nodes = K.treeChildren(doc.files, cwd.dir);
    rows = nodes.length ? nodes.map((n) => kbNodeRow(doc, n)).join("")
      : `<div class="empty">(empty folder)</div>`;
  }
  return nav + `<div class="kb-list">${rows}</div>`;
}

function kbRootRow(d) {
  const badge = d.fullContext ? "full context" : "semantic";
  if (d.kind !== "directory") {
    return `<div class="kb-row" data-kb-view-doc="${d.id}" title="${h(d.name)} — click to view">
      <span class="kb-ico">📄</span><span class="kb-name">${h(d.name)}</span>
      <span class="kb-meta dim small">${h(A.fmtSize(K.docSize(d)))} · ${badge}</span>
      <button class="icon-btn" data-kb-edit-doc="${d.id}" title="Edit details / full context / re-upload">⚙</button>
      <button class="icon-btn" data-kb-rename-doc="${d.id}" title="Rename">✎</button>
      <button class="icon-btn" data-kb-del-doc="${d.id}" title="Delete">🗑</button>
    </div>`;
  }
  return `<div class="kb-row" data-kb-enter-doc="${d.id}" title="${h(d.name)} — click to open">
      <span class="kb-ico">📁</span><span class="kb-name">${h(d.name)}</span>
      <span class="kb-meta dim small">${(d.files || []).length} files · ${badge}</span>
      <button class="icon-btn" data-kb-edit-doc="${d.id}" title="Edit / view">⚙</button>
      <button class="icon-btn" data-kb-rename-doc="${d.id}" title="Rename">✎</button>
      <button class="icon-btn" data-kb-del-doc="${d.id}" title="Delete">🗑</button>
    </div>`;
}

function kbNodeRow(doc, n) {
  if (n.type === "dir") {
    return `<div class="kb-row" data-kb-enter-dir="${h(n.rel)}" title="${h(n.path)} — click to open">
      <span class="kb-ico">📁</span><span class="kb-name">${h(n.name)}</span>
      <button class="icon-btn" data-kb-rename-node="${doc.id}" data-path="${h(n.path)}" data-dir="1" title="Rename folder">✎</button>
      <button class="icon-btn" data-kb-del-node="${doc.id}" data-path="${h(n.path)}" data-dir="1" title="Delete folder">🗑</button>
    </div>`;
  }
  return `<div class="kb-row" data-kb-open="${doc.id}" data-path="${h(n.path)}" title="${h(n.path)} — click to view">
      <span class="kb-ico">📄</span><span class="kb-name">${h(n.name)}</span>
      <span class="kb-meta dim small">${h(A.fmtSize((n.file && n.file.text || "").length))}</span>
      <button class="icon-btn" data-kb-rename-node="${doc.id}" data-path="${h(n.path)}" title="Rename file">✎</button>
      <button class="icon-btn" data-kb-del-node="${doc.id}" data-path="${h(n.path)}" title="Delete file">🗑</button>
    </div>`;
}

function bindKnowledgeTree(list) {
  const stop = (e) => e.stopPropagation();
  const rowClick = (sel, fn) => list.querySelectorAll(sel).forEach((el) =>
    el.addEventListener("click", (e) => { if (e.target.closest("button")) return; fn(el); }));
  const btnClick = (sel, fn) => list.querySelectorAll(sel).forEach((b) =>
    b.addEventListener("click", async (e) => { stop(e); await fn(b); }));
  const up = list.querySelector("#kb-up");
  if (up) up.addEventListener("click", () => {
    if (!S.kbCwd) return;
    if (!S.kbCwd.dir) S.kbCwd = null;
    else S.kbCwd.dir = S.kbCwd.dir.split("/").slice(0, -1).join("/");
    renderSidebar();
  });
  list.querySelectorAll("[data-kb-nav]").forEach((b) =>
    b.addEventListener("click", () => {
      const v = b.dataset.kbNav;
      if (v === "root") S.kbCwd = null;
      else if (v === "doc") S.kbCwd.dir = "";
      else S.kbCwd.dir = v;
      renderSidebar();
    })
  );
  rowClick("[data-kb-enter-doc]", (el) => { S.kbCwd = { docId: el.dataset.kbEnterDoc, dir: "" }; renderSidebar(); });
  rowClick("[data-kb-enter-dir]", (el) => { S.kbCwd.dir = el.dataset.kbEnterDir; renderSidebar(); });
  rowClick("[data-kb-open]", (el) => { const d = S.knowledge.find((x) => x.id === el.dataset.kbOpen); if (d) knowledgeViewer(d, el.dataset.path || null); });
  rowClick("[data-kb-view-doc]", (el) => { const d = S.knowledge.find((x) => x.id === el.dataset.kbViewDoc); if (d) knowledgeViewer(d); });
  btnClick("[data-kb-edit-doc]", (b) => knowledgeEditor(S.knowledge.find((x) => x.id === b.dataset.kbEditDoc)));
  btnClick("[data-kb-rename-doc]", (b) => renameKnowledgeDoc(S.knowledge.find((x) => x.id === b.dataset.kbRenameDoc)));
  btnClick("[data-kb-del-doc]", (b) => deleteKnowledgeDoc(S.knowledge.find((x) => x.id === b.dataset.kbDelDoc)));
  btnClick("[data-kb-rename-node]", (b) => renameKnowledgeNode(S.knowledge.find((x) => x.id === b.dataset.kbRenameNode), b.dataset.path, b.dataset.dir === "1"));
  btnClick("[data-kb-del-node]", (b) => deleteKnowledgeNode(S.knowledge.find((x) => x.id === b.dataset.kbDelNode), b.dataset.path, b.dataset.dir === "1"));
}

function avatarHtml(entity, size) {
  if (entity && entity.avatar) {
    return `<img class="avatar" style="width:${size}px;height:${size}px" src="${h(entity.avatar)}" alt="">`;
  }
  const color = validColor(entity && entity.color) || "var(--bg3)";
  const letter = ((entity && entity.name) || "?").charAt(0).toUpperCase();
  return `<span class="avatar letter" style="width:${size}px;height:${size}px;background:${color}">${h(letter)}</span>`;
}

// ---------------------------------------------------------------- chat view

async function openChat(id) {
  S.chat = S.chats.find((c) => c.id === id) || null;
  await store.setPref(S.ns, activeChatPref(), id);
  renderAll();
}

function renderAll() {
  renderModeSwitch();
  renderSidebar();
  renderChatHeader();
  renderMessages();
  renderPanel();
  renderComposerOpts();
  renderPendingRoll();
  renderDiceAutoBadge();
  const asst = isAgentMode();
  $("btn-dice").hidden = asst;
  $("btn-gallery").hidden = asst;
  $("btn-files").hidden = !asst;
  $("btn-macros").hidden = !!(S.chat && S.chat.settings.macrosCommandsEnabled === false);
  $("reply-as").hidden = asst;
  $("input").placeholder = asst
    ? "Ask anything — questions, code, agentic tasks…"
    : "Write your action or dialogue…";
  if (asst) {
    S.diceTrayOpen = false;
    $("dice-tray").hidden = true;
    $("pending-roll").hidden = true;
  } else if (S.diceTrayOpen) {
    if (S.chat) renderDiceTray();
    else { S.diceTrayOpen = false; $("dice-tray").hidden = true; }
  }
  updateCtxMeter();
  renderAgenticBar();
  $("btn-attach").hidden = remoteOnly();
  // Model-switch votes are a local-server feature (key-gated).
  $("btn-vote").hidden = remoteOnly();
}

function renderChatHeader() {
  $("chat-title").textContent = S.chat ? S.chat.title : "No chat selected";
  const gt = $("btn-gen-title");
  gt.hidden = !S.chat;
  gt.disabled = !S.chat || S.streaming;
  renderEndpointBadge();
}

// Top-of-page indicator of the active chat endpoint: Local (TabbyAPI) vs
// BeaverNet. Updates whenever the endpoint/model changes.
function renderEndpointBadge() {
  const el = $("endpoint-badge");
  if (!el) return;
  const remote = remoteActive();
  el.textContent = remote ? remoteLabel() : "Local";
  el.classList.toggle("bnet", remote);
  el.classList.toggle("local", !remote);
  el.title = remote
    ? "Chat replies via " + remoteLabel() + (remoteModel() ? " (" + remoteModel() + ")" : "")
    : "Chat replies via the local TabbyAPI server";
  // Persistent RunPod indicator: image prompts leave this device for the
  // RunPod API. Shown whenever RunPod is the selected backend with a key,
  // regardless of the chat text endpoint (works on BeaverNet too).
  const rb = $("runpod-badge");
  if (rb) rb.hidden = !(imageBackend() === "runpod" && !!runpodCfg().apiKey);
}

function renderComposerOpts() {
  const sel = $("reply-as");
  const chars = cast();
  sel.innerHTML =
    `<option value="auto">Reply: auto</option>` +
    chars.map((c) => `<option value="${h(c.name)}">Reply as ${h(c.name)}</option>`).join("");
  sel.value = S.chat && S.chat.settings.replyAs ? S.chat.settings.replyAs : "auto";
  const thinkCb = $("think-cb");
  const effort = S.chat ? S.chat.settings.reasoningEffort : "auto";
  thinkCb.checked = effort !== "none" && effort !== "minimal" && effort !== "auto";
  $("think-label").textContent = effort === "auto" ? "Thinking: auto" : "Thinking: " + effort;
}

// ---------------------------------------------------------------- assistant rendering

function toolCallArgs(chat, toolCallId) {
  for (const m of chat.messages) {
    if (m.role === "assistant" && m.toolCalls) {
      const tc = m.toolCalls.find((t) => t.id === toolCallId);
      if (tc) return tc.arguments || {};
    }
  }
  return {};
}

// Live "preparing tool call" card shown WHILE the model generates a tool call
// (delta.tool_text). Large write_file calls take minutes at high max_tokens —
// this shows the tool, its path, live size/token/elapsed stats and a growing
// tail of the content being written. Display-only; replaced by the real tool
// card once the call parses and executes.
function toolPrepHtml(m, tailOpen) {
  const info = A.toolPrepInfo(m.toolText || "");
  const lbl = info.name ? A.toolLabel(info.name) : { label: "Tool call", icon: "🔧" };
  const keyArg = info.name ? A.toolKeyArg(info.name, info.params) : "";
  const keyShort = keyArg.length > 90 ? keyArg.slice(0, 90) + "…" : keyArg;
  const secs = Math.max(0, Math.round((Date.now() - (m.ts || Date.now())) / 1000));
  const tok = P.estimateTokens(m.toolText || "", S.chat ? S.chat.calib : 0);
  const stats = `${A.fmtSize(info.chars)} · ~${tok} tok · ${secs}s`;
  const tail = info.openText ? info.openText.slice(-2000) : "";
  const tailHtml = tail
    ? `<details class="tool-result prep-tail"${tailOpen ? " open" : ""}><summary>Live content${info.openKey ? " — " + h(info.openKey) : ""} (${A.fmtSize(info.openText.length)})</summary><pre>${h(tail)}</pre></details>`
    : "";
  return `<div class="tool-card st-running tool-prep">
    <div class="tool-head"><span class="tool-icon">${lbl.icon}</span> <span class="tool-name">${h(lbl.label)}</span> ${keyShort ? `<span class="tool-keyarg mono" title="${h(keyArg)}">${h(keyShort)}</span>` : ""} <span class="tool-status running">preparing…</span></div>
    <div class="prep-stats dim small mono">${stats}</div>
    ${tailHtml}
  </div>`;
}

function toolCardHtml(m) {
  const status = m.status || (m.isError ? "error" : "ok");
  const badge = status === "running" ? '<span class="tool-status running">running…</span>'
    : status === "error" ? '<span class="tool-status error">✗ failed</span>'
    : '<span class="tool-status ok">✓ done</span>';
  const callArgs = toolCallArgs(S.chat, m.toolCallId);
  const args = JSON.stringify(callArgs, null, 2);
  const { label, icon, base } = SUB.isSubagentTool(m.name) ? SUB.subagentLabel(m.name) : A.toolLabel(m.name);
  const keyArg = A.toolKeyArg(m.name, callArgs);
  const keyShort = keyArg.length > 90 ? keyArg.slice(0, 90) + "…" : keyArg;
  const keyHtml = keyArg ? `<span class="tool-keyarg mono" title="${h(keyArg)}">${h(keyShort)}</span>` : "";
  const isCmd = base === "run_command";
  const cmd = isCmd ? (m.cmd || A.parseCommandResult(m.content || "")) : null;
  const exitBadge = isCmd && cmd && cmd.exitCode != null && status !== "running"
    ? (cmd.exitCode === 0 ? '<span class="tool-status ok">✓ exit 0</span>'
      : `<span class="tool-status error">✗ exit ${cmd.exitCode}</span>`) : "";
  const images = m.images && m.images.length
    ? `<div class="msg-images tool-images">${m.images.map((u) => `<img src="${h(u)}" alt="tool image" title="Click to enlarge">`).join("")}</div>`
    : "";
  const fileBtn = (base === "read_file" || base === "display_file") && status === "ok"
    ? `<button class="icon-btn act-file" data-id="${m.id}" title="Open in Files viewer">📂</button>` : "";
  // Size + execution time: written bytes for file edits, result size otherwise.
  const editInfo = A.fileEditInfo(m.name, callArgs);
  const written = editInfo ? (editInfo.kind === "write" ? editInfo.content
    : editInfo.kind === "edit" ? editInfo.newText : editInfo.patch) : null;
  const metaParts = [];
  if (status !== "running") {
    metaParts.push(written != null
      ? A.fmtSize(written.length) + " written"
      : A.fmtSize((m.content || "").length) + " result");
    if (m.doneTs && m.ts) metaParts.push(((m.doneTs - m.ts) / 1000).toFixed(1) + "s");
  }
  const metaHtml = metaParts.length ? `<span class="tool-meta dim small mono">${metaParts.join(" · ")}</span>` : "";
  // Command output: labeled stdout/stderr, auto-open while running AND when done.
  const openResult = status !== "ok" || isCmd;
  let resultDetails;
  if (isCmd && cmd) {
    const out = cmd.stdout ? `<div class="cmd-stream"><span class="cmd-label dim small">stdout</span><pre>${h(cmd.stdout)}</pre></div>` : "";
    const err = cmd.stderr ? `<div class="cmd-stream"><span class="cmd-label dim small">stderr</span><pre class="cmd-err">${h(cmd.stderr)}</pre></div>` : "";
    const body = (out || err) ? out + err : `<pre>${h(status === "running" ? "…" : "(no output)")}</pre>`;
    resultDetails = `<details class="tool-result" ${openResult ? "open" : ""}><summary>Output${m.isError ? " (error)" : ""}</summary>${body}</details>`;
  } else {
    const result = m.content || (status === "running" ? "…" : "(empty result)");
    resultDetails = `<details class="tool-result" ${openResult ? "open" : ""}><summary>Result${m.isError ? " (error)" : ""}</summary><pre>${h(result)}</pre></details>`;
  }
  return `<div class="msg tool" data-id="${m.id}">
    <div class="tool-card st-${status}">
      <div class="tool-head"><span class="tool-icon">${icon}</span> <span class="tool-name" title="${h(m.name || "tool")}">${h(label)}</span> ${keyHtml} ${badge}${exitBadge} ${metaHtml}
        <span class="spacer"></span>
        ${fileBtn}<button class="icon-btn act-del" data-id="${m.id}" title="Delete result">🗑</button></div>
      <div class="tool-rawname dim small mono">${h(m.name || "tool")}</div>
      <details class="tool-args"><summary>Arguments</summary><pre>${h(args)}</pre></details>
      ${m.diff ? A.diffHtml(m.diff) : ""}
      ${resultDetails}
      ${images}
    </div>
  </div>`;
}

// Render-only text pipeline: the chat's display rules plus the optional
// built-in asterisk plain-text pass (settings.plainAsterisks). Display-only —
// stored content, exports, sync and the prompt are never affected.
function displayText(text) {
  const s = S.chat ? S.chat.settings : null;
  let out = P.applyDisplayRules(text || "", s ? s.displayRules : []);
  if (s && s.plainAsterisks) out = P.stripAsteriskEmphasis(out);
  return out;
}

function assistantMsgHtml(m, isLastAssistant) {
  if (m.role === "tool") return toolCardHtml(m);
  if (m.kind === "summary") {
    return `<div class="summary-msg"><details><summary>📜 Conversation summary (compacted)</summary><div class="md">${mdAssistant(m.content)}</div></details></div>`;
  }
  const isUser = m.role === "user";
  const name = isUser ? "You" : "Assistant";
  // Display-only: assistant replies start clean (drop leading post-think whitespace).
  let shown = isUser ? m.content : String(m.content || "").replace(/^\s+/, "");
  if (!isUser && isAnimusModel()) shown = animusParagraphSpacing(shown);
  let bodyHtml = (isUser ? "" : sceneImgHtml(m)) + `<div class="md md-assistant">${mdAssistant(displayText(shown))}</div>`;
  if (isUser && m.images && m.images.length) {
    bodyHtml += `<div class="msg-images">${m.images.map((u) => `<img src="${h(u)}" alt="attachment">`).join("")}</div>`;
  }
  if (!isUser && m.toolCalls && m.toolCalls.length) {
    bodyHtml += `<div class="tool-chips">${m.toolCalls.map((tc) => {
      const res = S.chat.messages.find((x) => x.role === "tool" && x.toolCallId === tc.id);
      const st = res ? (res.status || (res.isError ? "error" : "ok")) : "running";
      return `<span class="tool-chip st-${st}" title="${h(tc.name)}">🔧 ${h(tc.name)} ${st === "ok" ? "✓" : st === "error" ? "✗" : "…"}</span>`;
    }).join("")}</div>`;
  }
  const thinking = m.reasoning
    ? `<details class="thought"><summary>💭 Thinking</summary><div class="md">${mdAssistant(m.reasoning)}</div></details>`
    : "";
  // Display-only record of the knowledge injected this turn (never sent to the
  // model — buildAssistantMessages ignores it, so the prompt cache stays intact).
  const kbUsed = (!isUser && Array.isArray(m.kbUsed) && m.kbUsed.length)
    ? `<details class="thought kb-used"><summary>📚 Knowledge used (${m.kbUsed.length})</summary><div class="kb-used-list">${m.kbUsed.map((k) =>
        `<div class="kb-used-item"><span class="kb-used-name">${k.full ? "📗" : "📄"} ${h(k.name)}${k.path && k.path !== k.name ? " · " + h(k.path) : ""}</span>${k.full
          ? '<span class="dim small">full context</span>'
          : `<span class="dim small">${k.score != null ? "score " + Number(k.score).toFixed(2) : ""}</span><div class="kb-used-snippet dim small">${h(k.snippet || "")}</div>`}</div>`).join("")}</div></details>`
    : "";
  const usage = m.usage
    ? `<span class="dim small">${m.usage.completion_tokens || 0} tok${m.usage.completion_tokens_per_sec ? " · " + Number(m.usage.completion_tokens_per_sec).toFixed(1) + " t/s" : ""}${m.bnetModel ? " · via " + h(m.bnetModel) : ""}</span>`
    : m.bnetModel ? `<span class="dim small">via ${h(m.bnetModel)}</span>` : "";
  const actions = isUser
    ? `<div class="msg-actions">
        <button class="icon-btn act-edit" data-id="${m.id}" title="Edit">✎</button>
        <button class="icon-btn act-del" data-id="${m.id}" title="Delete">🗑</button>
      </div>`
    : `<div class="msg-actions">
        ${ttsAvailable() ? `<button class="icon-btn act-tts" data-id="${m.id}" title="Read aloud">🔊</button>` : ""}
        ${m.logprobs && m.logprobs.length ? `<button class="icon-btn act-lp" data-id="${m.id}" title="Token logprobs">📊</button>` : ""}
        <button class="icon-btn act-copy" data-id="${m.id}" title="Copy">⧉</button>
        <button class="icon-btn act-edit" data-id="${m.id}" title="Edit">✎</button>
        <button class="icon-btn act-del" data-id="${m.id}" title="Delete">🗑</button>
        ${!S.streaming ? `<button class="icon-btn act-fork" data-id="${m.id}" title="Fork — new chat with the history up to this reply">⑂</button>` : ""}
        ${isLastAssistant && !S.streaming ? `<button class="icon-btn act-regen" data-id="${m.id}" title="Regenerate">↻</button>` : ""}
        ${isLastAssistant && !S.streaming && m.content ? `<button class="icon-btn act-continue" data-id="${m.id}" title="Continue this reply">⏵</button>` : ""}
      </div>`;
  // Display-only failure notice: tool text streamed but no call parsed (token
  // limit hit mid-call, or malformed). Never sent to the model.
  const truncWarn = (!isUser && (m.truncated || m.toolParseFailed))
    ? `<div class="cast-warning tool-trunc">${m.truncated
        ? "⚠️ The reply hit the token limit mid-tool-call — nothing was executed. Raise Max tokens (⚙ → Samplers) and retry."
        : "⚠️ The model's tool call could not be parsed — nothing was executed. Retry the reply."}</div>`
    : "";
  return `<div class="msg ${m.role}" data-id="${m.id}">
    <div class="msg-head"><span class="msg-name">${h(name)}</span>${usage}</div>
    ${thinking}${kbUsed}${truncWarn}<div class="msg-body">${bodyHtml || (truncWarn ? "" : '<span class="dim">…</span>')}</div>${actions}
  </div>`;
}

function msgHtml(m, isLastAssistant) {
  if (isAgentMode()) return assistantMsgHtml(m, isLastAssistant);
  if (m.kind === "lore") {
    return `<div class="lore-chip" title="${h(m.content)}">📖 ${h(m.title || m.name || "lore")} <span class="dim small">injected</span></div>`;
  }
  if (m.kind === "dice") {
    const oc = (m.roll && m.roll.outcome) || "roll";
    if (oc === "chaos") {
      return `<div class="dice-chip oc-critical_failure" title="${h(m.content)}">⚡ Chaos strikes — 1d${h(String(m.roll.die))} = ${h(String(m.roll.total))}</div>`;
    }
    return `<div class="dice-chip oc-${oc}" title="${h(m.content)}">🎲 ${h(D.chipLabel(m))}</div>`;
  }
  if (m.kind === "summary") {
    const label = S.chat && S.chat.parentId ? "Story summary (story continuation)" : "Story summary (compacted)";
    return `<div class="summary-msg"><details><summary>📜 ${label}</summary><div class="md">${P.md(m.content)}</div></details></div>`;
  }
  const who = m.role === "user" ? persona() : null;
  const name = m.role === "user" ? (who ? who.name : "You") : (m.name || "Assistant");
  let bodyHtml;
  if (m.role === "assistant") {
    bodyHtml = assistantBodyHtml(m);
  } else {
    bodyHtml = `<div class="md">${P.md(displayText(m.content))}</div>`;
    if (m.images && m.images.length) {
      bodyHtml += `<div class="msg-images">${m.images.map((u) => `<img src="${h(u)}" alt="attachment">`).join("")}</div>`;
    }
  }
  const thinking = m.reasoning
    ? `<details class="thought"><summary>💭 Thinking</summary><div class="md">${P.md(m.reasoning)}</div></details>`
    : "";
  const usage = m.usage
    ? `<span class="dim small">${m.usage.completion_tokens || 0} tok${m.usage.completion_tokens_per_sec ? " · " + Number(m.usage.completion_tokens_per_sec).toFixed(1) + " t/s" : ""}${m.bnetModel ? " · via " + h(m.bnetModel) : ""}</span>`
    : m.bnetModel ? `<span class="dim small">via ${h(m.bnetModel)}</span>` : "";
  const castFlag = m.castViolation
    ? `<span class="cast-violation" title="${h(m.castViolation)}">⚠ cast drift</span>` : "";
  // Opt-in choices: clickable only on the latest assistant reply while idle;
  // older replies keep their choices hidden (stale once the story moves on).
  const choices = (m.role === "assistant" && isLastAssistant && !S.streaming
    && Array.isArray(m.choices) && m.choices.length)
    ? `<div class="choice-options">${m.choices.map((c, i) =>
        `<button class="choice-opt" data-choice="${h(c)}"><span class="choice-num">${i + 1}</span><span>${h(c)}</span></button>`).join("")}</div>`
    : "";
  const actions =
    m.role === "assistant"
      ? `<div class="msg-actions">
          ${ttsAvailable() ? `<button class="icon-btn act-tts" data-id="${m.id}" title="Read aloud">🔊</button>` : ""}
          ${m.logprobs && m.logprobs.length ? `<button class="icon-btn act-lp" data-id="${m.id}" title="Token logprobs">📊</button>` : ""}
          <button class="icon-btn act-copy" data-id="${m.id}" title="Copy">⧉</button>
          <button class="icon-btn act-edit" data-id="${m.id}" title="Edit">✎</button>
          <button class="icon-btn act-del" data-id="${m.id}" title="Delete">🗑</button>
          ${!S.streaming ? `<button class="icon-btn act-fork" data-id="${m.id}" title="Fork — new chat with the history up to this reply">⑂</button>` : ""}
          ${isLastAssistant && !S.streaming ? `<button class="icon-btn act-regen" data-id="${m.id}" title="Regenerate">↻</button>` : ""}
          ${isLastAssistant && !S.streaming && m.content ? `<button class="icon-btn act-continue" data-id="${m.id}" title="Continue this reply">⏵</button>` : ""}
        </div>`
      : `<div class="msg-actions">
          <button class="icon-btn act-edit" data-id="${m.id}" title="Edit">✎</button>
          <button class="icon-btn act-del" data-id="${m.id}" title="Delete">🗑</button>
        </div>`;
  return `<div class="msg ${m.role}" data-id="${m.id}">
    <div class="msg-head">${m.role === "user" ? avatarHtml(who, 26) : ""}<span class="msg-name">${h(name)}</span>${usage}${castFlag}</div>
    ${thinking}<div class="msg-body">${bodyHtml || '<span class="dim">…</span>'}</div>${choices}${actions}
  </div>`;
}

// Character colors are stored as picked (pastels suit the dark palette). On
// light themes mix them toward the foreground at render time so names stay
// readable while keeping their hue; stored colors are never mutated.
function speakerColor(color) {
  if (!color) return "";
  const t = document.documentElement.dataset.theme;
  return (t === "light" || t === "winter") ? `color-mix(in srgb, ${color} 55%, var(--fg))` : color;
}

// Assistant body = optional per-reply scene illustration + the reply text.
// The image is display-only (asset id on the message); it never enters the
// prompt — buildMessages sends assistant content + reasoning_content (the thought).
function sceneImgHtml(m) {
  const url = m && m.sceneImage ? sceneImgCache.get(m.sceneImage) : null;
  return url ? `<div class="msg-scene-img"><img src="${h(url)}" alt="Scene illustration"></div>` : "";
}

function assistantBodyHtml(m) {
  return sceneImgHtml(m) + renderAssistantHtml(m.content || "");
}

// Animus (L3.3-70B-Animus-*) emits single newlines between narration paragraphs
// and speaker lines; other models already space correctly. Gate every spacing
// normalization to Animus so no other family's rendering changes.
function isAnimusModel() {
  const m = S.info && S.info.model;
  if (!m) return false;
  return m.family === "animus" || /animus/i.test(m.name || "");
}

// Display-only: turn single line breaks between prose blocks into blank-line
// paragraph breaks (Animus). Existing blank lines are preserved; fenced code
// blocks are passed through untouched.
function animusParagraphSpacing(text) {
  const parts = String(text || "").split(/(```[\s\S]*?```)/g);
  return parts.map((seg, i) =>
    i % 2 === 1 ? seg : seg.replace(/(?<=\S)\n(?=\S)/g, "\n\n")
  ).join("");
}

function renderAssistantHtml(content) {
  // Display-only: drop leading whitespace (the structural post-think-closer
  // space/newlines) so the reply starts clean at the first sentence.
  let txt = String(content || "").replace(/^\s+/, "");
  if (isAnimusModel()) txt = animusParagraphSpacing(txt);
  let html = P.md(displayText(txt));
  html = html.replace(/<strong>([^<]{1,40})<\/strong>(\s*\[([a-zA-Z ]{1,24})\])?/g, (match, name, _br, emo, offset, full) => {
    const c = castByName(name);
    const color = speakerColor(c ? validColor(c.color) : "");
    // In the chat output itself, show a plain (emotion) tag after the name when
    // dynamic emotions are enabled — NOT the emoji (emoji stay in cast badges /
    // panels). With emotions off, no tag is shown.
    const emoKey = emo ? emo.trim().toLowerCase() : "";
    const tag = (S.chat && S.chat.settings.emotions && emoKey && P.EMOTION_ICON[emoKey])
      ? ` <span class="emo-tag" title="${h(emoKey)}">(${h(emoKey)})</span>` : "";
    // A speaker line (bold "Name:") starts a new paragraph. When only a single
    // line break separates it from the preceding narration, add one so a blank
    // line separates them — matching the model's two-newline paragraph format.
    // Display-only; already-blank-lined or inline speakers are left untouched.
    let lead = "";
    if (/:\s*$/.test(name)) {
      const before = full.slice(Math.max(0, offset - 8), offset);
      if (before.endsWith("<br>") && !before.endsWith("<br><br>")) lead = "<br>";
    }
    return `${lead}<strong class="spk"${color ? ` style="color:${color}"` : ""}>${name}</strong>${tag}`;
  });
  // Quoted dialogue gets its own color (distinct from narration prose) so speech
  // is easy to pick out while reading. The speaker head is OPTIONAL: a quote may
  // follow a **Name** speaker tag OR sit mid-narration with no tag — every quoted
  // span is highlighted, not just the first one after a speaker tag. The head
  // (when present) only matches a tag IMMEDIATELY before the quote (whitespace/
  // colon between), so it never grabs a distant tag across narration.
  html = html.replace(
    /(<strong class="spk"(?:\s+style="[^"]*")?>[^<]*<\/strong>(?:\s*<span class="emo-tag"[^>]*>[^<]*<\/span>)?\s*:?\s*)?&quot;([\s\S]*?)&quot;/g,
    (match, head, body) => `${head || ""}<span class="dlg">&quot;${body}&quot;</span>`
  );
  // Gamer System: [System: ...] notifications render as styled interface boxes
  // (display-only — the raw text the model sees is untouched). The prompt rules
  // forbid nested brackets inside a box, so the non-greedy match is safe.
  if (S.chat && S.chat.gamer && S.chat.gamer.enabled) {
    const sysName = h(S.chat.gamer.systemName || "The System");
    html = html.replace(/\[System:\s*([\s\S]*?)\]/g,
      (_, body) => `<div class="system-box"><span class="system-box-head">🔷 ${sysName}</span><div class="system-box-body">${body.trim()}</div></div>`);
  }
  return html;
}

function renderMessages() {
  const box = $("messages");
  if (!S.chat) {
    box.innerHTML = isAgentMode()
      ? `<div class="empty big">Create an assistant chat from the sidebar to begin.<br><span class="dim small">General questions, code, and agentic tasks with MCP tools (⚙ → Tools).</span></div>`
      : `<div class="empty big">Create a chat from the sidebar to begin.<br><span class="dim small">Characters, lorebooks and personas are managed there too.</span></div>`;
    return;
  }
  const msgs = S.chat.messages;
  let lastAsstIdx = -1;
  for (let i = msgs.length - 1; i >= 0; i--) {
    if (msgs[i].role === "assistant" && msgs[i].kind !== "summary") { lastAsstIdx = i; break; }
  }
  box.innerHTML = msgs.map((m, i) => msgHtml(m, i === lastAsstIdx)).join("");
  bindMessageActions(box);
  box.scrollTop = box.scrollHeight;
  applyBackground();
  hydrateSceneImages();
  updateSandboxChip();
}

// Load any per-reply scene images not yet in the URL cache (e.g. after a
// reload or chat switch), then re-render once. Missing assets are marked so
// they are never re-fetched in a loop.
function hydrateSceneImages() {
  if (!S.chat) return;
  const missing = [...new Set(S.chat.messages.map((m) => m.sceneImage).filter((id) => id && !sceneImgCache.has(id)))];
  if (!missing.length) return;
  Promise.all(missing.map(async (id) => {
    try {
      const a = await store.get("assets", id);
      sceneImgCache.set(id, a && a.blob ? URL.createObjectURL(a.blob) : null);
    } catch {
      sceneImgCache.set(id, null);
    }
  })).then(() => { if (S.chat) renderMessages(); });
}

function bindMessageActions(box) {
  box.querySelectorAll(".act-tts").forEach((b) => b.addEventListener("click", () => {
    const m = S.chat.messages.find((x) => x.id === b.dataset.id);
    if (m) speakMessage(m);
  }));
  box.querySelectorAll(".act-lp").forEach((b) => b.addEventListener("click", () => {
    const m = S.chat.messages.find((x) => x.id === b.dataset.id);
    if (m) logprobInspector(m);
  }));
  box.querySelectorAll(".act-copy").forEach((b) => b.addEventListener("click", () => {
    const m = S.chat.messages.find((x) => x.id === b.dataset.id);
    if (m) navigator.clipboard.writeText(m.content || "").then(() => toast("Copied"));
  }));
  box.querySelectorAll(".act-edit").forEach((b) => b.addEventListener("click", () => editMessage(b.dataset.id)));
  box.querySelectorAll(".act-del").forEach((b) => b.addEventListener("click", () => deleteMessage(b.dataset.id)));
  box.querySelectorAll(".act-regen").forEach((b) => b.addEventListener("click", () => regenerate()));
  box.querySelectorAll(".act-continue").forEach((b) => b.addEventListener("click", () => continueReply()));
  box.querySelectorAll(".act-fork").forEach((b) => b.addEventListener("click", () => forkChat(b.dataset.id)));
  box.querySelectorAll(".choice-opt").forEach((b) => b.addEventListener("click", () => chooseOption(b.dataset.choice)));
  box.querySelectorAll(".tool-images img").forEach((img) => img.addEventListener("click", () => {
    modal(
      `<div class="tool-img-view"><img src="${h(img.src)}" alt="tool image">
       <div class="modal-actions"><button class="secondary" data-close>Close</button></div></div>`,
      { wide: true }
    );
  }));
  box.querySelectorAll(".act-file").forEach((b) => b.addEventListener("click", () => {
    const m = S.chat.messages.find((x) => x.id === b.dataset.id);
    if (!m) return;
    const { map } = A.mcpToolDefs(S.mcpServers, S.mcpTools);
    const target = map[m.name];
    if (!target) { toast("Server removed or tools stale — refresh in ⚙ → Tools.", "warn"); return; }
    const disp = A.parseFileDisplay(m.content);
    const args = toolCallArgs(S.chat, m.toolCallId);
    const path = (disp && disp.path) || (typeof args.path === "string" ? args.path : "");
    if (!path) { toast("No file path in this tool result.", "warn"); return; }
    openInFiles(target.serverId, path);
  }));
}

// Fork a chat at a reply: create a fresh top-level chat carrying the entire
// history up to and including that reply, with the same characters / books /
// persona / settings. The source chat is untouched. Works in every mode — the
// whole record is cloned, so mode-specific fields survive. Message ids are
// regenerated; internal tool-call ids are preserved so tool chips/results link.
async function forkChat(atMessageId) {
  const chat = S.chat;
  if (!chat || S.streaming) return;
  const fork = A.forkChatRecord(chat, atMessageId, store.uid, Date.now());
  if (!fork) return;
  await store.put("chats", fork);
  S.chats.unshift(fork);
  await openChat(fork.id);
  toast("Forked — a new chat carries the history up to that reply.", "ok", 5000);
}

function updateStreamingNode(m) {
  const box = $("messages");
  const node = box.querySelector(`.msg[data-id="${m.id}"] .msg-body`);
  if (!node) { renderMessages(); return; }
  if (isAgentMode()) {
    const prevTail = node.querySelector(".prep-tail");
    const tailOpen = prevTail ? prevTail.open : true;
    const prep = m.toolText ? toolPrepHtml(m, tailOpen) : "";
    const body = m.content
      ? `<div class="md md-assistant">${mdAssistant(displayText(m.content))}</div>`
      : prep ? "" : `<span class="dim">${m.queue ? h(m.queue) : "…"}</span>`;
    node.innerHTML = sceneImgHtml(m) + body + prep;
    if (m.reasoning) {
      let thought = box.querySelector(`.msg[data-id="${m.id}"] .thought`);
      if (!thought) {
        thought = document.createElement("details");
        thought.className = "thought";
        thought.open = true;
        thought.innerHTML = "<summary>💭 Thinking</summary><div class='md'></div>";
        node.parentNode.insertBefore(thought, node);
      }
      thought.querySelector(".md").innerHTML = mdAssistant(m.reasoning);
    }
    const tailPre = node.querySelector(".prep-tail pre");
    if (tailPre) tailPre.scrollTop = tailPre.scrollHeight;
    box.scrollTop = box.scrollHeight;
    return;
  }
  node.innerHTML = assistantBodyHtml(m) || `<span class="dim">${m.queue ? h(m.queue) : "…"}</span>`;
  if (m.reasoning) {
    let thought = box.querySelector(`.msg[data-id="${m.id}"] .thought`);
    if (!thought) {
      thought = document.createElement("details");
      thought.className = "thought";
      thought.open = true;
      thought.innerHTML = "<summary>💭 Thinking</summary><div class='md'></div>";
      node.parentNode.insertBefore(thought, node);
    }
    thought.querySelector(".md").innerHTML = P.md(m.reasoning);
  }
  box.scrollTop = box.scrollHeight;
}

async function applyBackground() {
  const pane = $("chatpane");
  if (pane.dataset.bgUrl) {
    URL.revokeObjectURL(pane.dataset.bgUrl);
    delete pane.dataset.bgUrl;
  }
  if (!S.chat || !S.chat.backgroundAsset) {
    pane.style.backgroundImage = "";
    return;
  }
  const a = await store.get("assets", S.chat.backgroundAsset);
  if (a && a.blob) {
    const url = URL.createObjectURL(a.blob);
    // Scrim follows the theme background so message text stays readable over
    // custom chat backgrounds in light/winter themes too.
    pane.style.backgroundImage = `linear-gradient(color-mix(in srgb, var(--bg) 82%, transparent), color-mix(in srgb, var(--bg) 88%, transparent)), url(${url})`;
    pane.dataset.bgUrl = url;
  }
}

// ---------------------------------------------------------------- context meter

function ctxStats() {
  if (!S.chat) return { used: 0, budget: 1 };
  if (isAgentMode()) {
    return {
      used: A.assistantTokenEstimate(S.chat, kbSystemFor(S.chat)),
      budget: P.contextBudget(S.info, S.chat, activeContextLen()),
    };
  }
  let used = P.chatTokenEstimate(S.chat, cast(), persona(), chatBooks(), kbSystemFor(S.chat),
                                 P.effectiveTopSystem(S.chat, S.topSystem));
  const slot = C.assistantReplyCount(S.chat) + 1;
  if (castActive(S.chat) && S.chat.cast) {
    // Ephemeral request-time cast note (pure peek — no state mutation).
    const note = C.castNote(S.chat, cast().map((c) => c.name), slot);
    used += P.estimateTokens(note, S.chat.calib);
  }
  // Ephemeral persona breakthrough block (depth0, pure).
  used += P.estimateTokens(PB.breakthroughBlock(S.chat, cast(), slot), S.chat.calib);
  // Ephemeral RPG state note (depth0, pure).
  used += P.estimateTokens(P.rpgStateNote(S.chat), S.chat.calib);
  // Ephemeral isekai state note (depth0, pure).
  used += P.estimateTokens(P.isekaiNote(S.chat), S.chat.calib);
  // Ephemeral Gamer state note (depth0, pure).
  used += P.estimateTokens(P.gamerNote(S.chat), S.chat.calib);
  // Ephemeral reputation state note (depth0, pure).
  used += P.estimateTokens(P.reputationNote(S.chat), S.chat.calib);
  // Ephemeral patron-quest note (depth0, pure).
  used += P.estimateTokens(P.patronNote(S.chat), S.chat.calib);
  const budget = P.contextBudget(S.info, S.chat, activeContextLen());
  return { used, budget };
}

function updateCtxMeter() {
  renderEndpointBadge();
  const { used, budget } = ctxStats();
  const pct = Math.min(100, Math.round((used / budget) * 100));
  $("ctx-bar").style.width = pct + "%";
  $("ctx-bar").className = pct > 90 ? "bad" : pct > 75 ? "warn" : "";
  $("ctx-text").textContent = S.chat ? `~${used.toLocaleString()} / ${budget.toLocaleString()} tok` : "";
  const banner = $("compact-banner");
  // Continuation mode uses the fixed 75% auto-run threshold; compaction mode
  // keeps the user's compactThreshold.
  const bannerAt = (!isAgentMode() && S.chat && !S.chat.settings.compactEnabled)
    ? CONTINUE_AUTO_THRESHOLD
    : ((S.chat && S.chat.settings.compactThreshold) || 0.85);
  if (S.chat && used >= budget * bannerAt) {
    banner.hidden = false;
    if (!isAgentMode() && !S.chat.settings.compactEnabled) {
      banner.innerHTML = `Context is ${pct}% full. <button class="primary small" id="banner-continue">Continue story</button>
        <span class="dim small">Summarizes the story into a new sub-chat (this chat stays untouched).</span>`;
      banner.querySelector("#banner-continue").addEventListener("click", () => continueStory());
    } else {
      banner.innerHTML = `Context is ${pct}% full. <button class="primary small" id="banner-compact">Compact chat</button>
        <span class="dim small">Summarizes older messages (one re-prefill).</span>`;
      banner.querySelector("#banner-compact").addEventListener("click", compactChat);
    }
  } else {
    banner.hidden = true;
  }
}

// ---------------------------------------------------------------- generation

// castNote/castFix (Scene Cast) and the persona breakthrough block are
// EPHEMERAL request-time text, ALWAYS depth0: appended to the final user
// message, never persisted into history and never in the system prompt. The
// raw history stays a valid cached prefix — only the note's own tail tokens
// are ever recomputed.
function buildRequest(chat, chars, pers, books, castNote = "", castFix = "", kbNote = "", kbSystem = "", opts = {}) {
  const s = chat.settings;
  const body = {
    messages: P.buildMessages(chat, chars, pers, books, kbSystem,
                              P.effectiveTopSystem(chat, S.topSystem)),
  };
  // Continue mode: the last message is a partial assistant reply. Prefill the
  // model with it (trailing assistant + add_generation_prompt=false) and let
  // it finish the same reply. Ephemeral depth0 notes would append a fresh user
  // turn and break the continuation, and a response_prefix would corrupt the
  // partial text — both are suppressed here.
  if (opts.continue) body.add_generation_prompt = false;
  const slot = C.assistantReplyCount(chat) + 1;
  const personaNote = PB.breakthroughBlock(
    chat, chars, slot, (t) => P.macros(t, { persona: pers, characters: chars }));
  const extra = opts.continue ? "" : [personaNote, castNote, castFix, kbNote, P.rpgStateNote(chat), P.isekaiNote(chat), P.gamerNote(chat), P.reputationNote(chat), P.patronNote(chat)].filter(Boolean).join("\n\n");
  if (extra) {
    const last = body.messages[body.messages.length - 1];
    if (last && last.role === "user" && typeof last.content === "string") {
      last.content += (last.content ? "\n\n" : "") + extra;
    } else if (last && last.role === "user" && Array.isArray(last.content)) {
      last.content.push({ type: "text", text: extra });
    } else {
      body.messages.push({ role: "user", content: extra });
    }
  }
  if (s.maxTokens > 0) body.max_tokens = s.maxTokens;
  for (const [k, v] of Object.entries(s.samplers || {})) {
    if (v !== null && v !== undefined && v !== "") body[k] = v;
  }
  // The chat's creation seed rides on every reply; chats created before seed
  // support have no settings.seed and stay unseeded (server seed=None).
  if (s.seed !== null && s.seed !== undefined && s.seed !== "") body.seed = s.seed;
  const stop = [...(s.stop || [])];
  if (pers && pers.name) stop.push(`\n${pers.name}:`);
  if (stop.length) body.stop = stop;
  const bans = PR.mergedBanRegex(s);
  if (bans.length) body.ban_regex = bans;
  const slop = PR.mergedSlopList(s);
  if (slop.length) body.ban_slop = slop;
  if (s.reasoningEffort && s.reasoningEffort !== "auto") body.reasoning_effort = s.reasoningEffort;
  if (s.reasoningBudget > 0) body.reasoning_budget_tokens = s.reasoningBudget;
  // Thinking OFF: the server force-injects the reasoning opener on every Muse
  // generation, gated on template_vars.enable_thinking (default true). Sending false
  // skips that injection so the model answers directly -- reasoning_effort "none"
  // does NOT do this (Muse aliases none -> low).
  if (s.enableThinking === false) {
    body.chat_template_kwargs = { ...(body.chat_template_kwargs || {}), enable_thinking: false };
  }
  if (s.logprobs) {
    body.logprobs = Math.max(1, s.topLogprobs || 3);
    body.top_logprobs = Math.max(1, s.topLogprobs || 3);
  }
  if (s.replyAs && s.replyAs !== "auto" && !opts.continue) {
    body.response_prefix = s.emotions ? `**${s.replyAs}** [` : `**${s.replyAs}**: `;
  }
  return body;
}

async function runLore(chat, chars, pers, pendingText) {
  const books = chatBooks();
  if (!books.length) return;
  const acts = P.keywordActivations(chat, books, pers, chars, pendingText);
  const seen = new Set(acts.map((a) => a.uid));
  if (chat.settings.loreSemantic && embedAvailable()) {
    for (const a of await P.semanticActivations(chat, books, pers, chars, pendingText)) {
      if (!seen.has(a.uid)) { acts.push(a); seen.add(a.uid); }
    }
  }
  let loreTokens = chat.messages
    .filter((m) => m.kind === "lore")
    .reduce((s, m) => s + P.estimateTokens(m.content, chat.calib), 0);
  const budget = chat.settings.loreBudget || 25000;
  for (const a of acts) {
    const msg = P.loreMessage(a, pers, chars);
    const cost = P.estimateTokens(msg.content, chat.calib);
    if (loreTokens + cost > budget) {
      toast("Lore budget full — further entries skipped this chat.", "warn");
      break;
    }
    loreTokens += cost;
    chat.messages.push(msg);
    chat.activated.push(a.uid);
  }
}

// ---------------------------------------------------------------- macros & commands
// Template-macro context for a chat. lastMessages is the history BEFORE the
// message being composed; input is the raw user text (for {{input}}).
function macroCtx(chat, chars, pers, text) {
  return {
    persona: pers, characters: chars, chat,
    input: text || "",
    model: (S.info && S.info.model) || (chat && chat.settings && chat.settings.model) || "",
    lastMessages: (chat && chat.messages) || [],
    now: Date.now(),
  };
}

// Full (dynamic) expansion for an outgoing user message — frozen into history.
function expandUserText(chat, text, chars, pers) {
  return MC.expandMacros(text, macroCtx(chat, chars, pers, text), { dynamic: true });
}

async function saveUserMacros() {
  await store.setPref(S.ns, "macros", S.userMacros);
}

// Handle a slash command. Returns true when fully handled (the caller clears the
// input and stops); false when it replaced the input (macro body / roll action)
// and normal send should continue with the new value.
async function runCommand(raw) {
  const chat = S.chat;
  const resolved = CMD.resolveCommand(raw, S.userMacros);
  if (!resolved) return false;
  const chars = cast(), pers = persona();
  if (resolved.type === "unknown") {
    toast(`Unknown command /${resolved.name} — try /help.`, "warn");
    return true;
  }
  if (resolved.type === "macro") {
    const body = MC.expandMacros(resolved.macro.body || "", macroCtx(chat, chars, pers, resolved.arg), { dynamic: true });
    if (!body.trim()) { toast(`Macro /${resolved.name} is empty.`, "warn"); return true; }
    $("input").value = body;
    autoGrow();
    return false;
  }
  switch (resolved.name) {
    case "btw":
      openSideChat(resolved.arg);
      return true;
    case "help":
      showMacrosHelp();
      return true;
    case "sys":
      chat.systemOverride = resolved.arg;
      await saveChat();
      if (S.panelTab === "system") renderPanel();
      toast(resolved.arg ? "System override set (editable in the System tab)." : "System override cleared.", "ok");
      return true;
    case "continue":
      await continueReply();
      return true;
    case "regen":
      await regenerate();
      return true;
    case "roll": {
      if (isAgentMode()) { toast("Dice rolls are a roleplay feature — switch to Roleplay mode.", "warn"); return true; }
      const { notation, dc } = CMD.parseRollArg(resolved.arg);
      const n = D.parseNotation(notation);
      if (!n) { toast("Usage: /roll 1d20+5 [dc 15]", "warn"); return true; }
      const r = D.roll(n);
      const j = D.judge(r, dc);
      S.pendingRoll = { chatId: chat.id, roll: r, judge: j, dc, attempt: "" };
      $("input").value = `I roll ${D.notation(n)}.`;
      autoGrow();
      renderPendingRoll();
      return false;
    }
  }
  return false;
}

function showMacrosHelp() {
  const cmds = CMD.BUILTIN_COMMANDS.map((c) => `<li><span class="mono">/${h(c.name)}${c.args ? " " + h(c.args) : ""}</span> — ${h(c.desc)}</li>`).join("");
  const macros = MC.MACRO_REFERENCE.map(([n, kind, desc]) => `<li><span class="mono">${h(n)}</span> <span class="dim small">(${kind})</span> — ${h(desc)}</li>`).join("");
  const user = S.userMacros.length
    ? S.userMacros.map((m) => `<li><span class="mono">/${h(m.name)}</span> — ${h((m.body || "").slice(0, 80))}</li>`).join("")
    : "<li class='dim'>none yet — add them in the Macros panel</li>";
  modal(
    `<h3>Commands & macros</h3>
     <h4>Slash commands</h4><ul class="plain small">${cmds}</ul>
     <h4>Your macros</h4><ul class="plain small">${user}</ul>
     <h4>Template macros</h4>
     <p class="dim small">Static macros expand everywhere; dynamic macros expand in your messages (and stay literal in the cached system prefix to protect the prompt cache).</p>
     <ul class="plain small">${macros}</ul>
     <div class="modal-actions"><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
}

// Composer ⌘ picker: click a macro/command to insert it into the input.
function showMacroPicker() {
  const user = S.userMacros.map((m) =>
    `<button class="macro-pick" data-cmd="/${h(m.name)}"><span class="mono">/${h(m.name)}</span><span class="dim small">${h((m.body || "").slice(0, 60))}</span></button>`).join("");
  const cmds = CMD.BUILTIN_COMMANDS.map((c) =>
    `<button class="macro-pick" data-cmd="/${h(c.name)}"><span class="mono">/${h(c.name)}${c.args ? " " + h(c.args) : ""}</span><span class="dim small">${h(c.desc)}</span></button>`).join("");
  const { root, close } = modal(
    `<h3>Macros & commands</h3>
     <p class="dim small">Click to insert into the composer, then Send. Manage your macros in the Macros panel.</p>
     <h4>Your macros</h4>
     <div class="macro-pick-list">${user || '<div class="empty">No macros yet.</div>'}</div>
     <h4>Commands</h4>
     <div class="macro-pick-list">${cmds}</div>
     <div class="modal-actions"><button class="secondary" id="macro-manage">Manage macros</button><span class="spacer"></span><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
  root.querySelectorAll(".macro-pick").forEach((b) => b.addEventListener("click", () => {
    const inp = $("input");
    inp.value = b.dataset.cmd + " ";
    autoGrow();
    close();
    inp.focus();
    inp.setSelectionRange(inp.value.length, inp.value.length);
  }));
  root.querySelector("#macro-manage").addEventListener("click", () => {
    close();
    S.panelTab = "macros";
    $("panel").classList.add("open");
    renderPanel();
  });
}

// ---------------------------------------------------------------- /btw side chat
// A separate Q&A conversation ABOUT the current chat. The main chat's transcript
// is injected as reference context; the side chat keeps its own message list and
// never writes into the main chat (its prompt cache/history stay untouched).
const SIDE_CONTEXT_CHARS = 24000; // ~6k tokens of transcript context

function sideMainChat() {
  return S.chats.find((c) => c.id === S.sideChat.chatId) || S.chat;
}

function boundTranscript(text) {
  if (text.length <= SIDE_CONTEXT_CHARS) return text;
  return "[… earlier transcript trimmed to fit …]\n" + text.slice(text.length - SIDE_CONTEXT_CHARS);
}

function buildSideMessages() {
  const main = sideMainChat();
  const transcript = main ? T.chatToText(main) : "(no chat)";
  const sys =
    "You are a helpful assistant in a SIDE conversation about the chat whose transcript is below. " +
    "The user is asking questions ABOUT this chat — its story, characters, events, motives, choices, tone, continuity, etc. " +
    "Answer accurately and concisely from the transcript; if something is not in the transcript, say so rather than inventing it. " +
    "Do NOT continue the story, roleplay, or write new scenes — just answer the user's questions. Reference characters and events by name.\n\n" +
    "=== CHAT TRANSCRIPT ===\n" + boundTranscript(transcript) + "\n=== END TRANSCRIPT ===";
  const msgs = [{ role: "system", content: sys }];
  for (const m of S.sideChat.messages) msgs.push({ role: m.role, content: m.content });
  return msgs;
}

function openSideChat(question) {
  if (!S.chat) { toast("Open a chat first.", "warn"); return; }
  S.sideChat = { open: true, chatId: S.chat.id, title: S.chat.title, messages: [], busy: false, error: "" };
  $("side-chat").hidden = false;
  renderSideChat();
  if (question && question.trim()) {
    $("side-input").value = question.trim();
    void askSideChat();
  } else {
    $("side-input").focus();
  }
}

function closeSideChat() {
  S.sideChat.open = false;
  $("side-chat").hidden = true;
}

function renderSideChat() {
  const sc = S.sideChat;
  $("side-title").textContent = sc.title || "chat";
  const box = $("side-messages");
  box.innerHTML = sc.messages.length
    ? sc.messages.map((m) => m.role === "user"
        ? `<div class="side-msg user"><div class="side-who">You</div><div class="side-body">${h(m.content)}</div></div>`
        : `<div class="side-msg assistant"><div class="side-who">Assistant</div><div class="side-body md">${mdAssistant(m.content || "")}</div></div>`).join("")
    : `<div class="empty">Ask anything about this chat — characters, plot, motives, continuity. The main conversation is untouched.</div>`;
  if (sc.busy) box.innerHTML += `<div class="side-msg assistant"><div class="side-who">Assistant</div><div class="side-body dim">…thinking</div></div>`;
  if (sc.error) box.innerHTML += `<div class="cast-warning">${h(sc.error)}</div>`;
  box.scrollTop = box.scrollHeight;
  $("side-ask").disabled = sc.busy;
}

async function askSideChat() {
  const sc = S.sideChat;
  if (sc.busy) return;
  const inp = $("side-input");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  sc.messages.push({ role: "user", content: q });
  sc.busy = true; sc.error = "";
  renderSideChat();
  try {
    const resp = await chatOnceAuto({ messages: buildSideMessages(), max_tokens: genMaxTokens(1024), temperature: 0.4 });
    const reply = resp && resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
    sc.messages.push({ role: "assistant", content: (reply || "").trim() || "(no answer returned)" });
  } catch (e) {
    sc.error = api.featureNotice(e);
  }
  sc.busy = false;
  renderSideChat();
  $("side-input").focus();
}

async function send() {
  if (S.streaming) return;
  if (!S.chat) { toast("Create a chat first.", "warn"); return; }
  // Slash commands / quick macros (intercepted for both modes). A handled command
  // stops the send; a macro/roll replaces the input and falls through to send it.
  // Gated by the per-chat "Macros & commands" toggle (default on) so the whole
  // layer can be disabled to isolate problems.
  const macrosOn = !S.chat || S.chat.settings.macrosCommandsEnabled !== false;
  const rawCmd = $("input").value.trim();
  if (macrosOn && rawCmd.startsWith("/")) {
    const handled = await runCommand(rawCmd);
    if (handled) { $("input").value = ""; autoGrow(); return; }
  }
  if (isAgentMode()) return sendAssistant();
  let text = $("input").value.trim();
  let pending = S.pendingRoll && S.pendingRoll.chatId === S.chat.id ? S.pendingRoll : null;
  if (!text && !S.attachments.length && !pending) return;
  if (S.attachments.length && !S.feat.vision) {
    toast("No vision model is loaded on this server — remove the attachments.", "bad");
    return;
  }
  const chat = S.chat;
  // Auto mode (settings.dice.auto, default OFF — per-chat opt-in): when enabled,
  // every sent action rolls the chat's saved dice setup — no tray clicks. A
  // manual pending roll wins (never double-roll); an empty send never auto-rolls.
  const ds = D.diceSettings(chat);
  if (!pending && text && ds.auto) {
    pending = { chatId: chat.id, ...D.autoRoll(ds), attempt: "" };
  }
  const chars = cast(), pers = persona();
  // Expand template macros in the outgoing message (dynamic allowed — the result
  // freezes into history, so the cached system prefix is untouched). Skipped when
  // the chat's "Macros & commands" toggle is off.
  if (macrosOn) text = expandUserText(chat, text, chars, pers);
  // The roll commits as a permanent dice event right AFTER the action it
  // judges (append-only; the message carries its own narrator directive).
  const diceMsg = pending
    ? D.diceMessage(pending.roll, pending.judge, pending.dc, pending.attempt || text)
    : null;
  const { used, budget } = ctxStats();
  const incoming = P.estimateTokens(text, chat.calib) +
    (diceMsg ? P.estimateTokens(diceMsg.content, chat.calib) : 0);
  if (used + incoming > budget * 0.98) {
    toast(chat.settings.compactEnabled
      ? "Context is full — compact the chat first (Scene tab)."
      : "Context is full — continue the story in a new sub-chat (Scene tab).", "bad");
    return;
  }
  await runLore(chat, chars, pers, text);
  if (text || S.attachments.length) {
    const msg = {
      id: store.uid(), role: "user", kind: "normal",
      content: text, images: S.attachments.splice(0), ts: Date.now(),
    };
    chat.messages.push(msg);
  }
  if (diceMsg) {
    chat.messages.push(diceMsg);
    S.pendingRoll = null;
    renderPendingRoll();
    renderDiceResult();
  }
  // Isekai chaos fate: a client-side 1-in-N roll on every sent action. A hit
  // commits a binding chaos event right after the action (the dice pattern —
  // append-only, self-contained directive, cache-safe).
  const ik = chat.isekai;
  if (ik && ik.enabled && text && ik.chaosChance > 0) {
    const n = IK.clampChance(ik.chaosChance);
    const r = D.randomInt(n);
    if (r === 1) {
      chat.messages.push(IK.chaosMessage(n, r, text));
      toast("⚡ Chaos strikes — fate turns cruel.", "warn", 6000);
    }
  }
  chat.turnsSinceCompact = (chat.turnsSinceCompact || 0) + 1;
  $("input").value = "";
  autoGrow();
  renderAttachments();
  await saveChat();
  renderMessages();
  await generate();
}

// ---------------------------------------------------------------- assistant generation

async function sendAssistant() {
  const chat = S.chat;
  let text = $("input").value.trim();
  if (!text && !S.attachments.length) return;
  if (S.attachments.length && !S.feat.vision) {
    toast("No vision model is loaded on this server — remove the attachments.", "bad");
    return;
  }
  // Assistant/Agentic macro expansion is opt-in (settings.macrosEnabled, default
  // off) so the assistant's behavior is unchanged unless the user enables it.
  if (chat.settings.macrosEnabled && chat.settings.macrosCommandsEnabled !== false && text) {
    text = expandUserText(chat, text, cast(), persona());
  }
  const { used, budget } = ctxStats();
  if (used + P.estimateTokens(text, chat.calib) > budget * 0.98) {
    toast("Context is full — compact the chat first (System tab).", "bad");
    return;
  }
  chat.messages.push({
    id: store.uid(), role: "user", kind: "normal",
    content: text, images: S.attachments.splice(0), ts: Date.now(),
  });
  chat.turnsSinceCompact = (chat.turnsSinceCompact || 0) + 1;
  $("input").value = "";
  autoGrow();
  renderAttachments();
  await saveChat();
  renderMessages();
  await generateAssistant();
}

function buildAssistantRequest(chat, tools, kbNote = "", kbSystem = "") {
  const s = chat.settings;
  const body = { messages: A.buildAssistantMessages(chat, kbSystem) };
  // Ephemeral semantic KB excerpts ride the last user message (depth0), never
  // persisted — keeps the tool sequence and the append-only prefix intact.
  if (kbNote) {
    for (let i = body.messages.length - 1; i >= 0; i--) {
      const m = body.messages[i];
      if (m.role !== "user") continue;
      if (typeof m.content === "string") m.content += (m.content ? "\n\n" : "") + kbNote;
      else if (Array.isArray(m.content)) m.content.push({ type: "text", text: kbNote });
      break;
    }
  }
  if (s.maxTokens > 0) body.max_tokens = s.maxTokens;
  for (const [k, v] of Object.entries(s.samplers || {})) {
    if (v !== null && v !== undefined && v !== "") body[k] = v;
  }
  if (s.stop && s.stop.length) body.stop = [...s.stop];
  const bans = PR.mergedBanRegex(s);
  if (bans.length) body.ban_regex = bans;
  const slop = PR.mergedSlopList(s);
  if (slop.length) body.ban_slop = slop;
  if (s.reasoningEffort && s.reasoningEffort !== "auto") body.reasoning_effort = s.reasoningEffort;
  if (s.reasoningBudget > 0) body.reasoning_budget_tokens = s.reasoningBudget;
  // Thinking OFF: the server force-injects the reasoning opener on every Muse
  // generation, gated on template_vars.enable_thinking (default true). Sending false
  // skips that injection so the model answers directly -- reasoning_effort "none"
  // does NOT do this (Muse aliases none -> low).
  if (s.enableThinking === false) {
    body.chat_template_kwargs = { ...(body.chat_template_kwargs || {}), enable_thinking: false };
  }
  if (s.logprobs) {
    body.logprobs = Math.max(1, s.topLogprobs || 3);
    body.top_logprobs = Math.max(1, s.topLogprobs || 3);
  }
  if (tools && tools.length) {
    body.tools = tools;
    body.tool_choice = "auto";
  }
  return body;
}

function parseToolArgs(raw) {
  if (!raw) return {};
  try {
    const v = JSON.parse(raw);
    return v && typeof v === "object" && !Array.isArray(v) ? v : {};
  } catch {
    return {};
  }
}

// Agentic loop: stream a reply; when the model emits tool calls, execute
// them through the MCP bridge, append role:"tool" results and continue.
// History stays append-only (cache-safe): assistant tool_calls + tool
// results are permanent records replayed verbatim on the next turn.
async function generateAssistant() {
  const chat = S.chat;
  abortAuxPasses();   // interactive reply owns the GPU; cancel any bookkeeping pass
  S.streaming = true;
  S.abort = new AbortController();
  updateSendButton();
  const maxRounds = Math.min(A.MAX_TOOL_ROUNDS, Math.max(0, Math.round(chat.settings.toolRounds ?? A.DEFAULT_TOOL_ROUNDS)));
  // Knowledge base (coding library): full-context system block + one semantic
  // retrieval for the turn, reused across the agent loop's rounds. Also tell the
  // model which live Open-Terminal sandbox directory the Files panel is browsing.
  const kbSystem = kbSystemFor(chat);
  const kbRes = await kbContextForWithHits(chat);
  let kbNote = kbRes.block;
  // Display-only record of what knowledge this turn injected (semantic excerpts
  // + full-context docs); attached to the first assistant record of the turn.
  const kbUsed = kbRes.hits.map((x) => ({ name: x.name, path: x.path, score: x.score, snippet: (x.text || "").slice(0, 200) }));
  for (const d of chatKnowledge(chat)) if (d.fullContext && K.docText(d).trim()) kbUsed.push({ name: d.name, full: true });
  const sb = sandboxCwd();
  if (sb) kbNote = (kbNote ? kbNote + "\n\n" : "") + `[Sandbox — user is currently browsing directory: ${sb}]`;
  let errored = false;
  let asst = null;

  try {
    for (let round = 0; ; round++) {
      const { tools, map } = await assistantToolDefs(chat);
      const body = buildAssistantRequest(chat, tools, kbNote, kbSystem);
      // Build the request BEFORE pushing the streaming placeholder (the
      // empty assistant turn must not appear in its own prompt).
      asst = {
        id: store.uid(), role: "assistant", kind: "normal",
        content: "", reasoning: "", logprobs: [], ts: Date.now(),
      };
      if (round === 0 && kbUsed.length) asst.kbUsed = kbUsed;
      chat.messages.push(asst);
      renderMessages();
      setActivity(`Agent round ${round + 1}/${maxRounds} · thinking…`);
      let lastPaint = 0;
      let prepName = null;
      const paint = () => {
        const now = performance.now();
        if (now - lastPaint > 90) { lastPaint = now; updateStreamingNode(asst); }
      };
      const cb = {
        onContent: (t) => { asst.queue = null; asst.content += t; paint(); },
        onReasoning: (t) => { asst.queue = null; asst.reasoning += t; paint(); },
        // Live tool-call progress: raw tool-phase text while the call generates
        // (large writes take minutes — show a preparing card, not a silent stall).
        // Display-only: toolText is stripped before any save and never sent.
        onToolText: (delta, full) => {
          asst.queue = null;
          asst.toolText = full;
          const nm = A.toolPrepInfo(full).name;
          if (nm !== prepName) {
            prepName = nm;
            setActivity(`Agent round ${round + 1}/${maxRounds} · preparing ${nm ? A.toolLabel(nm).label : "tool call"}…`);
          }
          paint();
        },
        onLogprobs: (arr) => { if (chat.settings.logprobs) asst.logprobs.push(...arr); },
        onDone: ({ usage, finishReason }) => { asst.usage = usage; asst.finishReason = finishReason; },
        onQueue: (info) => {
          if (asst.content || asst.reasoning) return;
          asst.queue = info.type === "queue" ? `Waiting in BeaverNet queue — position ${info.position}…`
            : info.type === "processing" ? "BeaverNet is processing the prompt…" : null;
          paint();
        },
      };
      const hasImages = body.messages.some((m) => Array.isArray(m.content));
      const viaRemote = remoteActive() && !hasImages;
      if (remoteActive() && hasImages) toast("Images in context — this reply uses the local server (" + remoteLabel() + " is text-only).");
      const res = viaRemote
        ? await chatStreamAuto(body, cb, S.abort.signal, asst)
        : await api.chatStream(body, cb, S.abort.signal);
      if (asst.usage && asst.usage.prompt_tokens) {
        let charsTotal = 0;
        for (const m of body.messages) {
          if (typeof m.content === "string") charsTotal += m.content.length;
          else if (Array.isArray(m.content)) {
            for (const part of m.content) if (part.type === "text") charsTotal += (part.text || "").length;
          }
        }
        if (charsTotal > 0) chat.calib = asst.usage.prompt_tokens / charsTotal;
      }

      const calls = (res && res.toolCalls) || [];
      delete asst.toolText;
      if (!calls.length) {
        if (res && res.toolText) {
          // Tool text streamed but no call parsed: the body was truncated at
          // the token limit (or malformed). Surface it instead of a silent
          // "(empty reply)" — display-only flags, never sent to the model.
          asst.truncated = res.finishReason === "length";
          asst.toolParseFailed = !asst.truncated;
          if (asst.truncated) {
            toast("Reply hit the token limit mid-tool-call — nothing was executed. Raise Max tokens (⚙ → Samplers) and retry.", "bad", 8000);
          }
        } else if (!asst.content && !asst.reasoning) {
          asst.content = "(empty reply)";
        }
        break;
      }
      asst.toolCalls = calls.map((tc) => ({
        id: tc.id || "call_" + store.uid(),
        name: tc.name,
        arguments: parseToolArgs(tc.arguments),
      }));
      await saveChat();
      renderMessages();
      if (round >= maxRounds) {
        for (const tc of asst.toolCalls) {
          chat.messages.push({
            id: store.uid(), role: "tool", kind: "tool_result", toolCallId: tc.id,
            name: tc.name, content: "(not executed — tool round limit reached)",
            isError: true, status: "error", ts: Date.now(),
          });
        }
        toast(`Tool round limit (${maxRounds}) reached — raise it in ⚙ → Tools.`, "warn", 6000);
        break;
      }
      for (const tc of asst.toolCalls) {
        const rec = {
          id: store.uid(), role: "tool", kind: "tool_result", toolCallId: tc.id,
          name: tc.name, content: "", isError: false, status: "running", ts: Date.now(),
        };
        chat.messages.push(rec);
        renderMessages();
        // Subagent delegation — browser-orchestrated on the subagent's own
        // BeaverNet/Custom endpoint, so it runs regardless of the main endpoint.
        const subTarget = map[tc.name];
        if (subTarget && subTarget.subagentId) {
          const sub = SUB.subagentById(S.subagents, subTarget.subagentId);
          if (!sub) {
            rec.content = "Unknown subagent (removed — refresh in ⚙ → Subagents).";
            rec.isError = true; rec.status = "error";
          } else {
            rec.subagent = sub.name;
            setActivity(`Agent round ${round + 1}/${maxRounds} · delegating to ${sub.name}…`);
            try {
              rec.content = await runSubagent(sub, tc.arguments, S.abort.signal, round, maxRounds);
              rec.status = "ok";
            } catch (e) {
              if (e.name === "AbortError") {
                rec.content = "(cancelled)"; rec.isError = true; rec.status = "error";
                await saveChat(); throw e;
              }
              rec.content = "Subagent failed: " + api.featureNotice(e);
              rec.isError = true; rec.status = "error";
            }
          }
          rec.doneTs = Date.now();
          await saveChat();
          renderMessages();
          continue;
        }
        setActivity(`Agent round ${round + 1}/${maxRounds} · ${A.toolLabel(tc.name).label}…`);
        // MCP runs ONLY through the TabbyAPI backend with full key permissions.
        // BeaverNet/Custom API are browser-direct text endpoints with no MCP
        // path — never execute tool calls their streams emit (defense in depth
        // on top of the empty tool map assistantToolDefs returns for remotes).
        if (remoteActive()) {
          rec.content = "(not executed — MCP tools run only on the local TabbyAPI server)";
          rec.isError = true;
          rec.status = "error";
          continue;
        }
        const target = map[tc.name];
        const srv = target && S.mcpServers.find((s) => s.id === target.serverId);
        if (!srv) {
          rec.content = "Unknown tool: " + tc.name + " (server removed or tools stale — refresh in ⚙ → Tools).";
          rec.isError = true;
          rec.status = "error";
        } else {
          try {
            // File edits show as a diff of JUST the change in the tool card.
            // For full-file writes, capture the pre-edit content first
            // (best-effort read_file; never blocks or fails the edit itself).
            const editInfo = A.fileEditInfo(tc.name, tc.arguments);
            let oldText = null;
            if (editInfo && editInfo.kind === "write") {
              const tl = S.mcpTools[srv.id];
              const hasRead = tl && Array.isArray(tl.tools)
                && tl.tools.some((t) => t && t.name === "read_file");
              if (hasRead) {
                try {
                  const r = await serverCall(srv, "read_file", { path: editInfo.path }, S.abort.signal);
                  if (!r.isError) {
                    const p = A.parseFileRead(r.content);
                    if (p && typeof p.text === "string") oldText = p.text;
                  }
                } catch { /* new/unreadable file — diff against empty */ }
              }
            }
            const result = await serverCall(srv, target.tool, tc.arguments, S.abort.signal);
            rec.content = A.toolResultText(result.content);
            const imgs = A.toolResultImages(result.content);
            if (imgs.length) rec.images = imgs;
            rec.isError = !!result.isError;
            rec.status = rec.isError ? "error" : "ok";
            // Parse command output from the FULL result (rec.content is capped at
            // 16k for the model; the card renders stdout/stderr + exit code).
            if (A.toolLabel(tc.name).base === "run_command") rec.cmd = A.parseCommandResult(result.content);
            if (!rec.isError) {
              const fp = A.fileTouchPath(tc.name, tc.arguments);
              if (fp) trackRecentFile(srv.id, fp);
            }
            if (editInfo && !rec.isError) {
              rec.diff = editInfo.kind === "patch"
                ? { path: editInfo.path, patch: editInfo.patch.slice(0, 20000) }
                : editInfo.kind === "write"
                  ? A.unifiedDiff(oldText || "", editInfo.content, editInfo.path)
                  : A.unifiedDiff(editInfo.oldText, editInfo.newText, editInfo.path);
            }
            // Open-Terminal display_file contract: the client presents the
            // file in its own viewer (the tool returns only path + exists).
            if (target.tool === "display_file" && !rec.isError) {
              const disp = A.parseFileDisplay(result.content);
              if (disp && disp.exists) openInFiles(srv.id, disp.path);
            }
          } catch (e) {
            if (e.name === "AbortError") {
              rec.content = "(cancelled)";
              rec.isError = true;
              rec.status = "error";
              await saveChat();
              throw e;
            }
            rec.content = "Tool call failed: " + api.featureNotice(e);
            rec.isError = true;
            rec.status = "error";
          }
          rec.doneTs = Date.now();
        }
        await saveChat();
        renderMessages();
      }
      // Next round: the model sees the tool results and continues.
    }
  } catch (e) {
    errored = true;
    if (e.name === "AbortError") {
      toast("Generation stopped.");
    } else {
      if (asst && !asst.content && !asst.reasoning && !asst.toolCalls) {
        const i = chat.messages.indexOf(asst);
        if (i >= 0) chat.messages.splice(i, 1);
      }
      toast((remoteActive() ? remoteLabel() + ": " : "") + api.featureNotice(e), "bad", 7000);
    }
  }

  if (asst) delete asst.toolText;
  S.streaming = false;
  S.abort = null;
  clearActivity();
  updateSendButton();
  await saveChat();
  renderMessages();
  renderPanel();
  updateCtxMeter();
}

// ---------------------------------------------------------------- subagents

async function saveSubagents() { await store.setPref(S.ns, "subagents", S.subagents); renderAgenticBar(); }

// Resolve a subagent's remote endpoint. BeaverNet reuses the user's bn key;
// Custom uses the subagent's own URL/key/model (browser-direct).
function subagentEndpoint(sub) {
  if (sub.endpoint === "custom") {
    return { base: api.normalizeBase(sub.url), key: sub.key || "", model: (sub.model || "").trim(), beaver: false };
  }
  return {
    base: api.BNET_BASE,
    key: sub.key || (S.bnet && S.bnet.key) || "",
    model: (sub.model || bnetModel() || "beaverlite").trim() || "beaverlite",
    beaver: true,
  };
}

// Run a delegated subagent and return its final answer text. "single" = one
// remote reply; "agentic" = its own MCP tool loop (tools execute on the local
// TabbyAPI bridge) before a final answer. Progress rides the activity strip.
async function runSubagent(sub, args, signal, round, maxRounds) {
  const ep = subagentEndpoint(sub);
  if (!ep.base) throw new Error("Subagent has no endpoint URL configured.");
  const msgs = SUB.buildSubagentMessages(sub, args);
  const say = (txt) => setActivity(`Agent round ${round + 1}/${maxRounds} · ${sub.name}: ${txt}`);
  const subRounds = sub.mode === "agentic"
    ? Math.min(SUB.MAX_SUBAGENT_ROUNDS, Math.max(0, Math.round(sub.rounds ?? SUB.DEFAULT_SUBAGENT_ROUNDS)))
    : 0;
  // An agentic subagent may use the connected tools (Open-Terminal REST is
  // browser-direct; MCP needs the local bridge). Cached tool lists only.
  let tools = [], map = {};
  if (sub.mode === "agentic") {
    const mcp = A.mcpToolDefs(eligibleServers(), S.mcpTools);
    tools = mcp.tools; map = mcp.map;
  }
  let finalText = "";
  for (let r = 0; ; r++) {
    const body = { messages: msgs };
    if (tools.length) { body.tools = tools; body.tool_choice = "auto"; }
    const req = api.bnetBody(body, ep.model, false);
    let content = "";
    say(sub.mode === "agentic" ? `working (step ${r + 1}/${subRounds + 1})…` : "thinking…");
    const cb = { onContent: (t) => { content += t; }, onReasoning: () => {} };
    const res = await api.extChatStream(ep.base, req, ep.key, cb, signal, null, ep.beaver);
    finalText = content;
    const calls = (res && res.toolCalls) || [];
    if (!calls.length || sub.mode !== "agentic") break;
    msgs.push({
      role: "assistant", content: content || "",
      tool_calls: calls.map((tc) => ({
        id: tc.id || "call_" + store.uid(), type: "function",
        function: { name: tc.name, arguments: typeof tc.arguments === "string" ? tc.arguments : JSON.stringify(tc.arguments || {}) },
      })),
    });
    if (r >= subRounds) {
      for (const tc of calls) msgs.push({ role: "tool", tool_call_id: tc.id, content: "(not executed — subagent round limit reached)" });
      break;
    }
    for (const tc of calls) {
      const target = map[tc.name];
      const srv = target && S.mcpServers.find((x) => x.id === target.serverId);
      let resultText;
      if (!srv) {
        resultText = "Unknown tool: " + tc.name;
      } else {
        say(`${A.toolLabel(tc.name).label}…`);
        try {
          const result = await serverCall(srv, target.tool, parseToolArgs(tc.arguments), signal);
          resultText = A.toolResultText(result.content);
          if (result.isError) resultText = "(tool error) " + resultText;
        } catch (e) {
          if (e.name === "AbortError") throw e;
          resultText = "Tool call failed: " + api.featureNotice(e);
        }
      }
      msgs.push({ role: "tool", tool_call_id: tc.id, content: resultText });
    }
  }
  return (finalText || "").trim() || "(subagent returned no text)";
}

// ---------------------------------------------------------------- file mutations
// Open-Terminal has no dedicated delete/rename tools, so the Files browser uses
// run_command (mv / rm / mkdir) with shell-quoted paths; write_file makes files.

async function fileRunCommand(cmd) {
  const srv = fileServer();
  if (!srv) throw new Error("Select an MCP server first.");
  const res = await serverCall(srv, "run_command", { command: cmd });
  if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
  const parsed = A.parseCommandResult(res.content);
  if (parsed.exitCode != null && parsed.exitCode !== 0) {
    throw new Error((parsed.stderr || parsed.stdout || "command failed").trim().slice(0, 300));
  }
  return parsed;
}

function refreshCurrentDir() {
  const f = S.files;
  void loadFileDir(f.dir ? f.dir.dir : (f.path || "."));
}

// Small name-input modal shared by rename / new-file / new-folder.
function fileNameDialog(title, initial, onSave) {
  const { root, close } = modal(
    `<h3>${h(title)}</h3>
     <label>Name</label>
     <input id="fn-name" class="mono" value="${h(initial)}" spellcheck="false" autocomplete="off">
     <div class="msg" id="fn-msg"></div>
     <div class="modal-actions"><span class="spacer"></span>
       <button class="secondary" data-close>Cancel</button>
       <button class="primary" id="fn-save">Save</button></div>`
  );
  const inp = root.querySelector("#fn-name");
  inp.focus(); inp.select();
  const submit = async () => {
    const v = inp.value.trim();
    const msg = root.querySelector("#fn-msg");
    if (!v || v === "." || v === ".." || /[\/\\]/.test(v)) {
      msg.textContent = "Enter a single name (no slashes)."; msg.className = "msg bad"; return;
    }
    const btn = root.querySelector("#fn-save"); btn.disabled = true;
    try { await onSave(v); close(); }
    catch (e) { msg.textContent = api.featureNotice(e); msg.className = "msg bad"; btn.disabled = false; }
  };
  root.querySelector("#fn-save").addEventListener("click", submit);
  inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
}

function renameFileEntry(path, name, type) {
  fileNameDialog(`Rename ${type === "directory" ? "folder" : "file"}`, name, async (newName) => {
    if (newName === name) return;
    const newPath = A.joinPath(A.parentPath(path), newName);
    await fileRunCommand(A.fileRenameCommand(path, newPath));
    toast(`Renamed to ${newName}.`, "ok");
    refreshCurrentDir();
  });
}

async function deleteFileEntry(path, name, type) {
  const isDir = type === "directory";
  const ok = await confirmDlg(
    `Delete ${isDir ? "folder" : "file"}`,
    `<p>Delete <strong>${h(name)}</strong>${isDir ? " and everything inside it" : ""}? This cannot be undone.</p>`,
    "Delete"
  );
  if (!ok) return;
  try {
    await fileRunCommand(A.fileDeleteCommand(path, isDir));
    toast(`Deleted ${name}.`, "ok");
    refreshCurrentDir();
  } catch (e) { toast(api.featureNotice(e), "bad", 6000); }
}

function newFileEntry() {
  fileNameDialog("New file", "", async (name) => {
    const f = S.files;
    const path = A.joinPath(f.dir ? f.dir.dir : (f.path || "."), name);
    const srv = fileServer();
    const res = await serverCall(srv, "write_file", { path, content: "" });
    if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
    toast(`Created ${name}.`, "ok");
    refreshCurrentDir();
  });
}

function newFolderEntry() {
  fileNameDialog("New folder", "", async (name) => {
    const f = S.files;
    const path = A.joinPath(f.dir ? f.dir.dir : (f.path || "."), name);
    await fileRunCommand(A.makeDirCommand(path));
    toast(`Created ${name}/.`, "ok");
    refreshCurrentDir();
  });
}

// ---------------------------------------------------------------- terminal panel
// A real interactive shell: an Open-Terminal PTY over WebSocket, rendered by
// xterm.js. Sessions are created/listed/ended over REST; keystrokes flow as
// binary WS frames and output streams back live (no polling). The xterm
// instance + socket survive panel re-renders (re-mounted into #term-host).
// Requires an Open-Terminal REST connection (one server); MCP servers remain
// available for the assistant's other tools.

let XTERM = null; // lazy-loaded {Terminal, FitAddon} — keeps ~290KB off the boot path
async function loadXterm() {
  if (!XTERM) {
    const [x, f] = await Promise.all([import("./vendor/xterm.js"), import("./vendor/fit.js")]);
    XTERM = { Terminal: x.Terminal, FitAddon: f.FitAddon };
  }
  return XTERM;
}

function terminalServers() {
  return S.mcpServers.filter((s) => s.enabled !== false && A.isRestServer(s));
}

function terminalServer() {
  const servers = terminalServers();
  if (!servers.length) return null;
  const t = S.terminal;
  if (!t.serverId || !servers.some((s) => s.id === t.serverId)) t.serverId = servers[0].id;
  return servers.find((s) => s.id === t.serverId) || null;
}

const TERM_STATUS = {
  idle: ["dim", "idle"],
  connecting: ["dim", "connecting…"],
  open: ["ok", "live"],
  closed: ["bad", "disconnected"],
  error: ["bad", "connection error"],
};

function termStatusLabel() {
  const t = S.terminal;
  const [cls, label] = TERM_STATUS[t.status] || TERM_STATUS.idle;
  const extra = t.status === "closed" && t.closeInfo ? " — " + t.closeInfo : "";
  return { cls, text: "● " + label + extra };
}

function termStatusHtml() {
  const s = termStatusLabel();
  return `<span class="term-status ${s.cls}" id="term-status">${h(s.text)}</span>`;
}

// Lightweight status refresh (no full re-render, so streaming output / focus
// are not disturbed).
function updateTermStatus() {
  const el = $("term-status");
  if (!el) return;
  const s = termStatusLabel();
  el.className = "term-status " + s.cls;
  el.textContent = s.text;
}

function updateTermSessionLabel() {
  const sel = $("term-session");
  const t = S.terminal;
  if (!sel || !t.sessionId) return;
  const s = t.sessions.find((x) => x.session_id === t.sessionId);
  const opt = sel.querySelector(`option[value="${t.sessionId}"]`);
  if (opt && s) opt.textContent = s.session_id.slice(0, 8) + (s.command ? " · " + s.command : "");
}

// Re-attach the persistent xterm element into the freshly rendered host.
function mountTerminal() {
  const t = S.terminal;
  if (S.panelTab !== "terminal" || !t.term) return;
  const host = $("term-host");
  if (!host) return;
  if (t.term.element && t.term.element.parentNode !== host) host.appendChild(t.term.element);
  try { t.fit && t.fit.fit(); } catch { /* not measurable yet */ }
}

// Close the socket + dispose the renderer (session may stay alive server-side).
function detachTerminal() {
  const t = S.terminal;
  if (t.sock) { try { t.sock.close(); } catch { /* already closed */ } t.sock = null; }
  if (t.ro) { try { t.ro.disconnect(); } catch { /* ignore */ } t.ro = null; }
  if (t.term) { try { t.term.dispose(); } catch { /* ignore */ } t.term = null; t.fit = null; }
}

function panelTerminal() {
  const t = S.terminal;
  const servers = terminalServers();
  if (!servers.length) {
    const hasOther = S.mcpServers.some((s) => s.enabled !== false);
    return `<h4>Terminal</h4>
      <div class="empty">No Open-Terminal REST server connected.</div>
      <p class="dim small">The terminal is a live shell over WebSocket, so it needs an Open-Terminal <strong>REST</strong> connection (one server). Add it in the Tools tab — choose “Open-Terminal (REST + WebSocket)”, then enter the REST base URL (e.g. <span class="mono">http://host:8000</span>) and API key.${hasOther ? " Your MCP servers stay available for the assistant's other tools." : ""}</p>
      <button class="secondary small" id="term-goto-tools">Open Tools tab</button>`;
  }
  const opts = servers.map((s) => `<option value="${s.id}" ${s.id === t.serverId ? "selected" : ""}>${h(s.name)}</option>`).join("");
  const sessOpts = t.sessions.map((s) => `<option value="${h(s.session_id)}" ${s.session_id === t.sessionId ? "selected" : ""}>${h(s.session_id.slice(0, 8))}${s.command ? " · " + h(s.command) : ""}</option>`).join("");
  const canReconnect = t.sessionId && (t.status === "closed" || t.status === "error" || t.status === "idle");
  return `
    <h4>Terminal</h4>
    <p class="dim small">A live shell on the Open-Terminal server, shared with the assistant. Type directly — arrows, Tab, Ctrl+C and full-screen programs (vim, top, less) work. Output streams over WebSocket.</p>
    <label>Server</label>
    <select id="term-server">${opts}</select>
    <div class="term-bar">
      <button class="primary small" id="term-open">+ Open terminal</button>
      ${t.sessions.length ? `<select id="term-session" title="Active terminal session">${sessOpts}</select>` : ""}
      ${t.sessionId ? `<button class="secondary small" id="term-refresh" title="Reload the session list">⟳</button>` : ""}
      ${canReconnect ? `<button class="secondary small" id="term-reconnect" title="Reattach to this session">Reconnect</button>` : ""}
      ${t.sessionId ? `<button class="danger small" id="term-close" title="End this terminal session">Close</button>` : ""}
      ${termStatusHtml()}
    </div>
    ${t.loading ? `<div class="empty">Opening shell…</div>` : ""}
    ${t.error ? `<div class="cast-warning">${h(t.error)}</div>` : ""}
    ${t.sessionId ? `<div class="term-host" id="term-host"></div>
    <div class="term-keys">
      <button class="secondary small" data-termkey="ctrlc" title="Interrupt (Ctrl+C)">Ctrl+C</button>
      <button class="secondary small" data-termkey="ctrld" title="EOF (Ctrl+D)">Ctrl+D</button>
      <button class="secondary small" data-termkey="tab">Tab</button>
      <button class="secondary small" data-termkey="escape">Esc</button>
      <button class="secondary small" data-termkey="up">↑</button>
      <button class="secondary small" data-termkey="down">↓</button>
      <button class="secondary small" data-termkey="left">←</button>
      <button class="secondary small" data-termkey="right">→</button>
      <button class="secondary small" data-termkey="ctrll" title="Clear screen (Ctrl+L)">Clear</button>
    </div>` : `<div class="empty">Open a terminal to start an interactive shell.</div>`}`;
}

function terminalRender() {
  if (S.panelTab === "terminal") renderPanel();
}

function otJson(res) {
  const text = (res && res.content && res.content[0] && res.content[0].text) || "";
  try { return JSON.parse(text); } catch { return null; }
}

async function openTerminal() {
  const t = S.terminal;
  const srv = terminalServer();
  if (!srv) { t.error = "Add an Open-Terminal REST server first."; terminalRender(); return; }
  const seq = ++t.seq;
  t.loading = true; t.error = ""; terminalRender();
  try {
    const res = await api.otRequest(srv.url, serverKey(srv), "POST", "/api/terminals", { body: {} });
    if (seq !== t.seq) return;
    if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
    const json = otJson(res);
    const created = OT.parseRestTerminalCreate(json);
    if (!created) throw new Error("Unexpected terminal create result.");
    t.sessionId = created.session_id;
    t.sessions = [{ session_id: created.session_id, command: null, pid: (json && json.pid) ?? null }];
    t.loading = false; t.status = "idle"; t.closeInfo = "";
    terminalRender();
    await attachTerminal();
  } catch (e) {
    if (seq !== t.seq) return;
    t.loading = false; t.error = api.featureNotice(e); terminalRender();
  }
}

// Create (once) the xterm renderer and attach a WebSocket to the active session.
async function attachTerminal() {
  const t = S.terminal;
  const srv = terminalServer();
  if (!srv || !t.sessionId) return;
  const seq = t.seq;
  let X;
  try { X = await loadXterm(); } catch (e) {
    if (seq === t.seq) { t.error = "Failed to load the terminal renderer: " + api.featureNotice(e); terminalRender(); }
    return;
  }
  if (seq !== t.seq) return;
  const host = $("term-host");
  if (!host) return; // terminal panel not currently shown
  if (!t.term) {
    t.term = new X.Terminal({
      fontSize: 13, lineHeight: 1.2,
      fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace',
      theme: { background: "#0c0c0c", foreground: "#e5e5e5", cursor: "#e5e5e5", selectionBackground: "#264f78" },
      cursorBlink: true, scrollback: 5000, convertEol: false,
    });
    t.fit = new X.FitAddon();
    t.term.loadAddon(t.fit);
    t.term.open(host);
    t.term.onData((d) => { if (t.sock) t.sock.sendInput(d); });
    t.term.onResize(({ cols, rows }) => { if (t.sock) t.sock.resize(cols, rows); });
    if (typeof ResizeObserver !== "undefined") {
      t.ro = new ResizeObserver(() => {
        if (S.panelTab === "terminal" && t.fit) { try { t.fit.fit(); } catch { /* ignore */ } }
      });
      t.ro.observe($("panel"));
    }
  } else if (t.term.element && t.term.element.parentNode !== host) {
    host.appendChild(t.term.element);
  }
  try { t.fit.fit(); } catch { /* ignore */ }
  t.term.focus();
  if (t.sock) { t.sock.close(); t.sock = null; }
  t.status = "connecting"; t.closeInfo = ""; updateTermStatus();
  const url = OT.wsUrl(srv.url, "/api/terminals/" + encodeURIComponent(t.sessionId));
  if (!url) { t.status = "error"; t.error = "Invalid Open-Terminal REST URL."; terminalRender(); return; }
  t.sock = new OT.TerminalSocket(url, serverKey(srv), {
    onReady: () => {
      if (seq !== t.seq) return;
      t.status = "open"; t.error = ""; updateTermStatus();
      if (t.sock) {
        t.sock.activity(S.panelTab === "terminal" && !document.hidden);
        if (t.term) t.sock.resize(t.term.cols, t.term.rows);
      }
    },
    onData: (bytes) => { if (seq === t.seq && t.term) t.term.write(bytes); },
    onProcess: (m) => {
      if (seq !== t.seq) return;
      const s = t.sessions.find((x) => x.session_id === t.sessionId);
      if (s && m && typeof m.name === "string") { s.command = m.name; updateTermSessionLabel(); }
    },
    onClose: (code, reason) => {
      if (seq !== t.seq) return;
      t.status = "closed";
      t.closeInfo = code === 4004 ? "session ended" : code === 4001 ? "invalid API key" : (reason || "code " + code);
      terminalRender();
    },
    onError: () => {
      if (seq !== t.seq) return;
      t.status = "error"; terminalRender();
    },
  });
}

// Reload the server's session list (the ⟳ button); keeps known command labels.
async function refreshTerminalSessions() {
  const t = S.terminal;
  const srv = terminalServer();
  if (!srv) return;
  try {
    const res = await api.otRequest(srv.url, serverKey(srv), "GET", "/api/terminals");
    if (res.isError) return;
    const list = OT.parseRestTerminalList(otJson(res));
    const cmds = new Map(t.sessions.map((s) => [s.session_id, s.command]));
    t.sessions = list.map((s) => ({ ...s, command: cmds.get(s.session_id) || null }));
    if (t.sessionId && !t.sessions.some((s) => s.session_id === t.sessionId)) {
      t.sessions.push({ session_id: t.sessionId, command: (cmds.get(t.sessionId) || null), pid: null });
    }
    terminalRender();
  } catch { /* non-fatal */ }
}

function switchTerminalSession(sid) {
  const t = S.terminal;
  if (!sid || sid === t.sessionId) return;
  t.seq++;
  if (t.sock) { t.sock.close(); t.sock = null; }
  t.sessionId = sid; t.status = "idle"; t.closeInfo = ""; t.error = "";
  if (t.term) { try { t.term.reset(); } catch { /* ignore */ } }
  terminalRender();
  attachTerminal();
}

function reconnectTerminal() {
  const t = S.terminal;
  if (!t.sessionId) return;
  t.seq++;
  if (t.sock) { t.sock.close(); t.sock = null; }
  t.status = "idle"; t.closeInfo = ""; t.error = "";
  if (t.term) { try { t.term.reset(); } catch { /* ignore */ } }
  terminalRender();
  attachTerminal();
}

async function closeTerminal() {
  const t = S.terminal;
  const srv = terminalServer();
  const sid = t.sessionId;
  detachTerminal();
  if (srv && sid) {
    try { await api.otRequest(srv.url, serverKey(srv), "DELETE", "/api/terminals/" + encodeURIComponent(sid)); } catch { /* best-effort */ }
  }
  t.sessionId = null; t.sessions = []; t.status = "idle"; t.closeInfo = ""; t.error = ""; t.seq++;
  terminalRender();
}

// Report tab visibility so the server picks the active shell; no polling — the
// WebSocket pushes output. Called on panel render and visibility changes.
function syncTerminalActivity() {
  const t = S.terminal;
  if (t.sock && t.sock.ready) t.sock.activity(S.panelTab === "terminal" && !document.hidden);
}

// ---------------------------------------------------------------- browser panel
// Open-Terminal Browser viewer (manage_browser create/screenshot/view/delete)
// over REST (browser-direct) or the MCP bridge, depending on the server kind.

function browserServer() {
  const servers = eligibleServers();
  if (!servers.length) return null;
  const b = S.browser;
  if (!b.serverId || !servers.some((s) => s.id === b.serverId)) b.serverId = servers[0].id;
  return servers.find((s) => s.id === b.serverId) || null;
}

function panelBrowser() {
  const b = S.browser;
  const servers = eligibleServers();
  if (!servers.length) {
    const hasMcp = S.mcpServers.some((s) => s.enabled !== false && !A.isRestServer(s));
    return `<h4>Browser</h4>${hasMcp ? mcpGateNote("The browser") : ""}<div class="empty">No servers connected.</div>
      <p class="dim small">Add an Open-Terminal server in the Tools tab to open a browser here.</p>
      <button class="secondary small" id="br-goto-tools">Open Tools tab</button>`;
  }
  const srv = browserServer();
  const opts = servers.map((s) => `<option value="${s.id}" ${s.id === b.serverId ? "selected" : ""}>${h(s.name)}</option>`).join("");
  const tabOpts = b.tabs.map((t) => `<option value="${h(t.session_id)}" ${t.session_id === b.sessionId ? "selected" : ""}>${h(t.title || t.url || t.session_id.slice(0, 8))}</option>`).join("");
  const view = b.loading
    ? `<div class="empty">Loading…</div>`
    : b.error
      ? `<div class="cast-warning">${h(b.error)}</div>`
      : b.shot
        ? `<div class="br-shotwrap"><img class="br-shot" src="${h(b.shot)}" alt="browser screenshot" title="Click to enlarge"></div>`
        : `<div class="empty">Open a URL to see the page.</div>`;
  return `
    <h4>Browser</h4>
    <p class="dim small">A Chrome tab on the Open-Terminal server (<span class="mono">manage_browser</span>), shared with the assistant. Open a URL and view screenshots.</p>
    <label>Server</label>
    <select id="br-server">${opts}</select>
    <div class="br-urlrow">
      <input id="br-url" class="mono" value="${h(b.url)}" placeholder="https://example.com" spellcheck="false">
      <button class="primary small" id="br-open">Open</button>
      ${b.sessionId ? `<button class="secondary small" id="br-refresh" title="Refresh screenshot">⟳</button>
      <button class="danger small" id="br-close" title="Close this tab">Close</button>` : ""}
    </div>
    ${b.tabs.length ? `<label>Open tabs</label><select id="br-tab">${tabOpts}</select>` : ""}
    ${b.title ? `<div class="dim small br-title">${h(b.title)}${b.url ? ` — <span class="mono">${h(b.url)}</span>` : ""}</div>` : ""}
    ${view}`;
}

function browserRender() {
  if (isAgentMode() && S.panelTab === "browser") renderPanel();
}

async function openBrowser(url) {
  const b = S.browser;
  const srv = browserServer();
  if (!srv) { b.error = "Select an MCP server first."; browserRender(); return; }
  if (!/^https?:\/\//i.test(url)) { b.error = "Enter an http or https URL."; browserRender(); return; }
  const seq = ++b.seq;
  b.loading = true; b.error = ""; b.url = url; browserRender();
  try {
    const tools = await serverToolList(srv);
    if (!tools.some((x) => x && x.name === "manage_browser")) throw new Error(`"${srv.name}" does not expose manage_browser (Open-Terminal browser).`);
    const res = await serverCall(srv, "manage_browser", { method: "create", url });
    if (seq !== b.seq) return;
    if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
    const created = BRW.parseBrowserCreate(res.content);
    b.sessionId = (created && created.session_id) || null;
    b.title = (created && created.title) || "";
    b.loading = false;
    await refreshBrowserView(seq);
    await refreshBrowserShot(seq);
  } catch (e) {
    if (seq !== b.seq) return;
    b.loading = false; b.error = api.featureNotice(e);
  }
  browserRender();
}

async function refreshBrowserView(seq) {
  const b = S.browser;
  const srv = browserServer();
  if (!srv) return;
  const mySeq = seq != null ? seq : b.seq;
  try {
    const res = await serverCall(srv, "manage_browser", { method: "view", session_id: b.sessionId });
    if (mySeq !== b.seq) return;
    if (!res.isError) {
      const v = BRW.parseBrowserView(res.content);
      if (v) {
        b.tabs = v.tabs;
        if (!b.sessionId && v.tabs.length) b.sessionId = (v.tabs.find((t) => t.active) || v.tabs[0]).session_id;
        if (v.url) b.url = v.url;
        if (v.title) b.title = v.title;
      }
    }
  } catch { /* non-fatal */ }
}

async function refreshBrowserShot(seq) {
  const b = S.browser;
  const srv = browserServer();
  if (!srv || !b.sessionId) return;
  const mySeq = seq != null ? seq : b.seq;
  try {
    const res = await serverCall(srv, "manage_browser", { method: "screenshot", session_id: b.sessionId });
    if (mySeq !== b.seq) return;
    if (res.isError) { b.error = A.toolResultText(res.content).slice(0, 300); browserRender(); return; }
    const img = BRW.browserScreenshot(res.content);
    if (img) { b.shot = img; b.error = ""; }
  } catch (e) {
    if (mySeq !== b.seq) return;
    b.error = api.featureNotice(e);
  }
  browserRender();
}

async function closeBrowser() {
  const b = S.browser;
  const srv = browserServer();
  if (!srv || !b.sessionId) return;
  try {
    await serverCall(srv, "manage_browser", { method: "delete", session_id: b.sessionId });
  } catch { /* best-effort */ }
  b.sessionId = null; b.shot = null; b.tabs = []; b.title = ""; b.seq++;
  browserRender();
}

// ---------------------------------------------------------------- dice tool

function toggleDiceTray() {
  if (!S.chat) { toast("Create a chat first.", "warn"); return; }
  S.diceTrayOpen = !S.diceTrayOpen;
  $("dice-tray").hidden = !S.diceTrayOpen;
  if (S.diceTrayOpen) renderDiceTray();
}

function renderDiceTray() {
  const tray = $("dice-tray");
  const d = D.diceSettings(S.chat);
  const dcSel = d.dc === null ? "none"
    : D.DC_PRESETS.some((p) => p.dc === d.dc) ? String(d.dc) : "custom";
  tray.innerHTML = `
    <div class="dice-controls">
      <select id="dice-die" title="Die">${D.DICE.map((s) => `<option value="${s}" ${d.die === s ? "selected" : ""}>d${s}</option>`).join("")}</select>
      <label class="dice-num" title="Number of dice">×<input id="dice-count" type="number" min="1" max="20" value="${d.count}"></label>
      <label class="dice-num" title="Modifier">+<input id="dice-mod" type="number" min="-20" max="20" value="${d.mod}"></label>
      <select id="dice-dc" title="Difficulty class">
        <option value="none" ${dcSel === "none" ? "selected" : ""}>No DC (plain roll)</option>
        ${D.DC_PRESETS.map((p) => `<option value="${p.dc}" ${dcSel === String(p.dc) ? "selected" : ""}>${p.label}</option>`).join("")}
        <option value="custom" ${dcSel === "custom" ? "selected" : ""}>Custom DC…</option>
      </select>
      <input id="dice-dc-custom" type="number" min="1" max="40" value="${d.dc || 15}" ${dcSel === "custom" ? "" : "hidden"} title="Custom difficulty class">
      <input id="dice-attempt" type="text" maxlength="500" placeholder="What are you attempting? (optional — defaults to your message)">
      <label class="check dice-auto" title="Roll these dice automatically with every sent action"><input type="checkbox" id="dice-auto" ${d.auto ? "checked" : ""}> Auto-roll on send</label>
      <button id="dice-roll" class="primary small">Roll</button>
      <button id="dice-close" class="secondary small">Close</button>
    </div>
    <div id="dice-result"></div>`;
  $("dice-dc").addEventListener("change", (e) => {
    $("dice-dc-custom").hidden = e.target.value !== "custom";
  });
  $("dice-auto").addEventListener("change", (e) => {
    S.chat.settings.dice = { ...D.diceSettings(S.chat), auto: e.target.checked };
    void saveChat();
    renderDiceAutoBadge();
  });
  $("dice-roll").addEventListener("click", doRoll);
  $("dice-close").addEventListener("click", () => {
    S.diceTrayOpen = false;
    $("dice-tray").hidden = true;
  });
  renderDiceResult();
}

function doRoll() {
  if (!S.chat) return;
  const die = Number($("dice-die").value);
  const count = Math.min(20, Math.max(1, Math.round(Number($("dice-count").value) || 1)));
  const mod = Math.min(20, Math.max(-20, Math.round(Number($("dice-mod").value) || 0)));
  const dcSel = $("dice-dc").value;
  const dc = dcSel === "none" ? null
    : dcSel === "custom" ? Math.min(40, Math.max(1, Math.round(Number($("dice-dc-custom").value) || 15)))
    : Number(dcSel);
  const r = D.roll({ die, count, mod });
  const j = D.judge(r, dc);
  S.pendingRoll = {
    chatId: S.chat.id, roll: r, judge: j, dc,
    attempt: $("dice-attempt").value.trim(),
  };
  S.chat.settings.dice = { ...D.diceSettings(S.chat), die, count, mod, dc };
  void saveChat();
  renderDiceResult();
  renderPendingRoll();
}

function renderDiceResult() {
  const box = $("dice-result");
  if (!box) return;
  const p = S.pendingRoll && S.chat && S.pendingRoll.chatId === S.chat.id ? S.pendingRoll : null;
  if (!p) { box.innerHTML = ""; return; }
  box.innerHTML = `
    <div class="dice-result oc-${p.judge.outcome}">🎲 ${h(D.detail(p.roll, p.judge, p.dc))}</div>
    <div class="dim small">Sent with your next message — the reply must narrate this outcome.
      <button class="secondary small" id="dice-discard">Discard roll</button>
    </div>`;
  $("dice-discard").addEventListener("click", discardPendingRoll);
}

function discardPendingRoll() {
  S.pendingRoll = null;
  renderPendingRoll();
  renderDiceResult();
}

// Composer 🎲 button shows when auto mode is active (accent ring).
function renderDiceAutoBadge() {
  const b = $("btn-dice");
  if (!b) return;
  const on = !!(S.chat && D.diceSettings(S.chat).auto);
  b.classList.toggle("auto-on", on);
  b.title = on ? "Dice: auto-roll on send — click to configure" : "Dice tray (DnD check)";
}

function renderPendingRoll() {
  const el = $("pending-roll");
  if (!el) return;
  const p = S.pendingRoll && S.chat && S.pendingRoll.chatId === S.chat.id ? S.pendingRoll : null;
  if (!p) { el.innerHTML = ""; el.hidden = true; return; }
  el.hidden = false;
  el.innerHTML = `<span class="dice-chip pending oc-${p.judge.outcome}" title="Will be sent with your next message">🎲 ${h(D.summary(p.roll, p.judge, p.dc))}</span>
    <button class="icon-btn" id="pending-roll-x" title="Discard roll">✕</button>`;
  $("pending-roll-x").addEventListener("click", discardPendingRoll);
}

async function generate() {
  const chat = S.chat;
  abortAuxPasses();   // interactive reply owns the GPU; cancel any bookkeeping pass
  // Per-reply scene image (opt-in): generation starts BEFORE the reply text,
  // from the user's action + current scene; it attaches to the reply when done.
  if (chat.settings.imgReplyScene && imageGenAvailable()) startReplyImage(chat);
  // Scene Cast: the client owns the schedule; the model only narrates it.
  // Works with any endpoint (fork or BeaverNet) — all logic is client-side.
  const sc = sceneCastSettings(chat);
  // A scene-director decision that landed mid-stream applies before this
  // request's cast note is built (never mutate cast state mid-generation).
  if (pendingDirector && pendingDirector.chatId === chat.id) {
    const pd = pendingDirector;
    pendingDirector = null;
    await applyDirectorDecision(chat, pd.decision, sc);
  }
  const chars = cast(), pers = persona(), books = chatBooks();
  // Knowledge base: full-context docs ride the system block; semantic excerpts
  // are retrieved once for this turn and appended at depth0 (cache-safe).
  const kbSystem = kbSystemFor(chat);
  const kbNote = await kbContextFor(chat);
  const names = chars.map((c) => c.name);
  const castOn = sc.enabled && names.length >= 2;
  if (castOn) C.syncCast(chat, names, sc);
  const slot = C.assistantReplyCount(chat) + 1;
  const maxRounds = Math.max(0, Math.round(sc.maxRounds ?? 2));
  let fixNote = "";
  let asst = null;
  let errored = false;
  let viaRemote = false;

  for (let attempt = 0; ; attempt++) {
    // Build the request BEFORE pushing the streaming placeholder: an empty
    // assistant turn in the prompt breaks the append-only prefix contract
    // (the next request would carry its filled content at the same index).
    const note = castOn ? C.castNote(chat, names, slot) : "";
    if (castOn) C.transitionsForSlot(chat, slot); // issue directives (badge state)
    const body = buildRequest(chat, chars, pers, books, note, fixNote, kbNote, kbSystem);
    asst = {
      id: store.uid(), role: "assistant", kind: "normal",
      content: "", reasoning: "", logprobs: [], ts: Date.now(),
    };
    chat.messages.push(asst);
    S.streaming = true;
    S.abort = new AbortController();
    updateSendButton();
    renderMessages();
    let lastPaint = 0;
    const paint = () => {
      const now = performance.now();
      if (now - lastPaint > 90) { lastPaint = now; updateStreamingNode(asst); }
    };
    // Text-only external endpoint: any image in the prompt routes this reply
    // to the local fork instead (vision stays a fork feature).
    const hasImages = body.messages.some((m) => Array.isArray(m.content));
    viaRemote = remoteActive() && !hasImages;
    if (remoteActive() && hasImages) toast("Images in context — this reply uses the local server (" + remoteLabel() + " is text-only).");
    const cb = {
      onContent: (t) => {
        asst.queue = null;
        asst.content += t;
        if (P.extractEmotions(asst.content, chat, names)) renderCastEmotions();
        paint();
      },
      onReasoning: (t) => { asst.queue = null; asst.reasoning += t; paint(); },
      onLogprobs: (arr) => { if (chat.settings.logprobs) asst.logprobs.push(...arr); },
      onDone: ({ usage, finishReason }) => {
        asst.usage = usage; asst.finishReason = finishReason;
        // LOCALIZER (turn-N thinks-but-no-reply): capture the failing request shape.
        if (!asst.content && asst.reasoning) {
          const ms = body.messages || [];
          const asstMsgs = ms.filter((m) => m.role === "assistant");
          const lastUser = [...ms].reverse().find((m) => m.role === "user");
          console.warn("[think-no-reply]", JSON.stringify({
            finishReason,
            completion_tokens: usage && usage.completion_tokens,
            prompt_tokens: usage && usage.prompt_tokens,
            reasoning_chars: asst.reasoning.length,
            n_messages: ms.length,
            n_assistant: asstMsgs.length,
            n_assistant_with_reasoning: asstMsgs.filter((m) => m.reasoning_content).length,
            total_chars: ms.reduce((a, m) => a + (typeof m.content === "string" ? m.content.length : 0), 0),
            last_user_chars: lastUser && typeof lastUser.content === "string" ? lastUser.content.length : null,
            max_tokens: body.max_tokens, stop: body.stop,
            reasoning_effort: body.reasoning_effort,
            reasoning_tail: asst.reasoning.slice(-100),
            persona_in_reasoning: (body.stop || []).some((s) => s && asst.reasoning.includes(s)),
          }));
        }
      },
      onQueue: (info) => {
        if (asst.content || asst.reasoning) return;
        asst.queue = info.type === "queue" ? `Waiting in BeaverNet queue — position ${info.position}…`
          : info.type === "processing" ? "BeaverNet is processing the prompt…" : null;
        paint();
      },
    };
    errored = false;
    try {
      const res = viaRemote
        ? await chatStreamAuto(body, cb, S.abort.signal, asst)
        : await api.chatStream(body, cb, S.abort.signal);
      if (asst.usage && asst.usage.prompt_tokens) {
        let charsTotal = 0;
        for (const m of body.messages) {
          if (typeof m.content === "string") charsTotal += m.content.length;
          else if (Array.isArray(m.content)) {
            for (const part of m.content) if (part.type === "text") charsTotal += (part.text || "").length;
          }
        }
        if (charsTotal > 0) chat.calib = asst.usage.prompt_tokens / charsTotal;
      }
    } catch (e) {
      errored = true;
      if (e.name === "AbortError") {
        toast("Generation stopped.");
      } else {
        chat.messages.pop();
        toast((viaRemote ? remoteLabel() + ": " : "") + api.featureNotice(e), "bad", 7000);
      }
    }
    if (errored) break;
    if (!asst.content && !asst.reasoning) {
      asst.content = "(empty reply)";
      break;
    }
    if (castOn && asst.content) {
      const { violations } = C.advanceCast(chat, slot, asst.content, names);
      if (violations.length && attempt < maxRounds) {
        // Same-slot rewrite with a fix directive appended (ephemeral).
        fixNote = C.continuityFixNote(violations);
        chat.messages.pop();
        toast(`Scene cast: ${[...new Set(violations.map((v) => v.name))].join(", ")} may not speak or act — rewriting (fix ${attempt + 1}/${maxRounds}).`, "warn", 6000);
        continue;
      }
      if (violations.length) {
        // Chat adaptation of the generator's drop policy: an interactive
        // conversation cannot be dropped — keep the reply, flag it visibly.
        asst.castViolation = violations.map((v) => `${v.name}: ${v.kind}`).join("; ");
        if (chat.cast) chat.cast.events.push({ slot, name: violations[0].name, event: "continuity_violation" });
        toast("Cast continuity still violated after fixes — reply kept and flagged.", "bad", 7000);
      }
    }
    break;
  }

  // Auto-track: register characters the narrator introduced in this reply
  // (full profiles from scene context), keep the auto lifecycle armed, and
  // kick the background scene-director pass when enabled.
  if (!errored && asst && asst.content && sc.enabled && sc.autoTrack && chat.narrationMode) {
    await trackNewCharacters(chat, asst.content, slot, sc);
    if (chat.cast) C.autoSchedule(chat, sc, slot + 1);
    if (sc.sceneShift) void runSceneDirector(chat, sc);
  }

  S.streaming = false;
  S.abort = null;
  updateSendButton();
  if (errored && asst && !asst.content && !asst.reasoning) {
    const i = chat.messages.indexOf(asst);
    if (i >= 0) chat.messages.splice(i, 1);
  }
  await saveChat();
  renderMessages();
  renderPanel();
  updateCtxMeter();
  // Auto story continuation at 75% context (compaction off). Runs BEFORE
  // TTS/auto-images so those don't attach to a chat we just switched away from.
  const continued = !errored && await maybeAutoContinue();
  // Opt-in: attach 4 clickable next-action choices to this reply (best-effort,
  // never blocks/breaks the reply; display-only field, ignored by buildRequest).
  if (!errored && !continued && asst && asst.content && chat.settings.choicesEnabled) {
    void (async () => {
      try {
        const choices = await generateChoices(chat);
        if (choices.length) { asst.choices = choices; await saveChat(); renderMessages(); }
        else toast("Choices: the model returned no usable options.", "warn", 5000);
      } catch (e) {
        toast("Choices failed: " + (e && e.message ? e.message : "endpoint error"), "warn", 6000);
      }
    })();
  }
  // Gamer System: this reply consumed the pending level-up announcement (its
  // note rode the request). Clear it BEFORE the bookkeeping pass below, which
  // may set a fresh one from this reply's XP.
  if (!errored && !continued && asst && asst.content && chat.gamer && chat.gamer.pendingAnnounce) {
    chat.gamer.pendingAnnounce = null;
    void saveChat();
  }
  // Opt-in bookkeeping: one short post-reply pass updates the RPG sheet, Gamer
  // skills/levels and reputation standings from what actually happened
  // (best-effort, never blocks/breaks the reply). Runs for reputation even
  // when RPG mode is off.
  if (!errored && !continued && asst && asst.content
      && ((chat.rpg && chat.rpg.enabled) || (chat.reputation && chat.reputation.enabled))) {
    void runRpgUpdate(chat, asst);
  }
  // Isekai: while the power is still latent, a short post-reply pass checks
  // whether it just awakened in dire need (best-effort; stops after reveal).
  if (!errored && !continued && asst && asst.content && chat.isekai && chat.isekai.enabled && chat.isekai.power && !chat.isekai.powerRevealed) {
    void runIsekaiReveal(chat);
  }
  // Opt-in higher power: every N replies the patron may speak / issue a quest.
  if (!errored && !continued && asst && asst.content && chat.patron && chat.patron.enabled) {
    const every = Math.max(1, chat.patron.every || 3);
    if (C.assistantReplyCount(chat) % every === 0) void runPatronPass(chat, false);
  }
  if (!errored && !continued && asst && asst.content && chat.settings.ttsAuto && ttsAvailable()) speakMessage(asst);
  if (!errored && !continued) autoImages();
}

function updateSendButton() {
  const b = $("btn-send");
  b.textContent = S.streaming ? "Stop" : "Send";
  b.classList.toggle("stop", S.streaming);
  $("btn-gen-title").disabled = !S.chat || S.streaming;
  renderAgenticBar();
}

async function regenerate() {
  if (S.streaming || !S.chat) return;
  const msgs = S.chat.messages;
  if (isAgentMode()) {
    // Rewind the whole last agent turn (assistant replies + tool results).
    while (msgs.length && (msgs[msgs.length - 1].role === "assistant" || msgs[msgs.length - 1].role === "tool")) msgs.pop();
    if (!msgs.length) { toast("Nothing to regenerate.", "warn"); return; }
    await saveChat();
    renderMessages();
    await generateAssistant();
    return;
  }
  while (msgs.length && msgs[msgs.length - 1].role === "assistant") msgs.pop();
  if (!msgs.length) { toast("Nothing to regenerate.", "warn"); return; }
  await saveChat();
  renderMessages();
  await generate();
}

// Continue a partial assistant reply in place: keep the last assistant
// message, prefill the model with its content (trailing assistant message +
// add_generation_prompt=false) and stream the remainder into the SAME
// message instead of starting a new reply. Assistant-mode tool turns are
// excluded (a partial tool call must be regenerated, not continued).
async function continueReply() {
  if (S.streaming || !S.chat) return;
  const chat = S.chat;
  abortAuxPasses();   // interactive reply owns the GPU; cancel any bookkeeping pass
  const asst = chat.messages[chat.messages.length - 1];
  if (!asst || asst.role !== "assistant" || !asst.content || asst.kind === "lore" || asst.kind === "summary" || asst.kind === "dice") {
    toast("Nothing to continue — the last message is not a partial assistant reply.", "warn");
    return;
  }
  if (isAgentMode() && asst.toolCalls && asst.toolCalls.length) {
    toast("Cannot continue a tool-call reply — regenerate it instead.", "warn");
    return;
  }
  let body;
  if (isAgentMode()) {
    body = buildAssistantRequest(chat, [], "", kbSystemFor(chat));
  } else {
    body = buildRequest(chat, cast(), persona(), chatBooks(), "", "", "", kbSystemFor(chat), { continue: true });
  }
  body.add_generation_prompt = false;
  const hasImages = body.messages.some((m) => Array.isArray(m.content));
  const viaRemote = remoteActive() && !hasImages;
  if (remoteActive() && hasImages) toast("Images in context — this reply uses the local server (" + remoteLabel() + " is text-only).");
  S.streaming = true;
  S.abort = new AbortController();
  updateSendButton();
  renderMessages();
  let lastPaint = 0;
  const paint = () => {
    const now = performance.now();
    if (now - lastPaint > 90) { lastPaint = now; updateStreamingNode(asst); }
  };
  const before = asst.content;
  const cb = {
    onContent: (t) => { asst.queue = null; asst.content += t; paint(); },
    onReasoning: (t) => { asst.queue = null; asst.reasoning = (asst.reasoning || "") + t; paint(); },
    onLogprobs: (arr) => { if (chat.settings.logprobs) asst.logprobs.push(...arr); },
    onDone: ({ usage, finishReason }) => { asst.usage = usage; asst.finishReason = finishReason; },
    onQueue: (info) => {
      if (asst.content !== before) return;
      asst.queue = info.type === "queue" ? `Waiting in BeaverNet queue — position ${info.position}…`
        : info.type === "processing" ? "BeaverNet is processing the prompt…" : null;
      paint();
    },
  };
  try {
    await (viaRemote
      ? chatStreamAuto(body, cb, S.abort.signal, asst)
      : api.chatStream(body, cb, S.abort.signal));
  } catch (e) {
    if (e.name !== "AbortError") toast((viaRemote ? remoteLabel() + ": " : "") + api.featureNotice(e), "bad", 7000);
  }
  S.streaming = false;
  S.abort = null;
  updateSendButton();
  await saveChat();
  renderMessages();
  renderPanel();
  updateCtxMeter();
}

// ---------------------------------------------------------------- auto-track / scene director

const AUTO_COLORS = ["#e8a33d", "#9ecbff", "#7fd1a8", "#e08fb8", "#c9a7eb", "#f0d264", "#8fd6e8", "#e8927c", "#a8c97f", "#d4a5a5"];
const AUTO_COLORS_LIGHT = ["#b97a1a", "#2b74b4", "#2e8b5f", "#b04a98", "#7a4fc9", "#9a7110", "#1f8a99", "#c2453a", "#5f7a1f", "#a34a4a"];

function autoColor() {
  const t = document.documentElement.dataset.theme;
  const pal = (t === "light" || t === "winter") ? AUTO_COLORS_LIGHT : AUTO_COLORS;
  const used = new Set(cast().map((c) => (c.color || "").toLowerCase()));
  return pal.find((c) => !used.has(c)) || pal[Math.floor(Math.random() * pal.length)];
}

// Recent transcript for profile/director context (newest kept, capped).
function sceneTranscript(chat, cap = 5000) {
  const msgs = (chat.messages || []).filter((m) => m.kind !== "lore" && m.content).slice(-8);
  let out = "";
  for (let i = msgs.length - 1; i >= 0; i--) {
    const line = `${msgs[i].role === "assistant" ? "Narrator" : "User"}: ${msgs[i].content}\n`;
    if (out && out.length + line.length > cap) break;
    out = line + out;
  }
  return out.slice(0, cap);
}

// JSON-only generator calls: on the LOCAL fork, constrain decoding to valid
// JSON (kbnf grammar; the Muse thought-gate keeps channel headers out of it).
// Remote endpoints (BeaverNet/Custom) may not support response_format — they
// keep the tolerant repair parser instead.
function jsonMode(req) {
  if (!remoteActive()) req.response_format = { type: "json_object" };
  return req;
}

async function llmOnce(req, signal) {
  return chatOnceAuto(jsonMode(req), signal);
}

// Auxiliary best-effort passes (reputation/RPG bookkeeping, choices, patron,
// isekai, scene director, title, summary) must never share the GPU with the
// interactive stream: a concurrent batched decode roughly halves the reply's
// throughput (reputation on dropped 52 -> 41 t/s). The aux_pass server marker
// only exempts these from the reprocess-abuse hold — it does not stop them
// competing for compute. So serialize them: wait for the stream to be idle, run
// one at a time, and let a new interactive reply abort the in-flight pass so the
// user's reply always gets the full GPU. Aborted/skipped passes return an empty
// result (every caller reads resp.choices[0].message and no-ops on empty).
let auxAbort = null;
let auxBusy = false;
function abortAuxPasses() {
  if (auxAbort) { auxAbort.abort(); auxAbort = null; }
}
async function auxOnce(req) {
  while (S.streaming || auxBusy) await new Promise((r) => setTimeout(r, 250));
  auxBusy = true;
  const ctl = new AbortController();
  auxAbort = ctl;
  if (S.streaming) { auxBusy = false; auxAbort = null; return { choices: [] }; }
  try {
    return await llmOnce(req, ctl.signal);
  } catch (e) {
    if (e && e.name === "AbortError") return { choices: [] };
    throw e;
  } finally {
    if (auxAbort === ctl) auxAbort = null;
    auxBusy = false;
  }
}

// Opt-in roleplay choices: one short extra generation grounded in the recent
// transcript produces 4 distinct next-action options for the user to pick.
async function generateChoices(chat) {
  const transcript = sceneTranscript(chat, 1800);
  const universe = (chat.universe || "").slice(0, 400);
  const scene = (chat.cast && chat.cast.scene) || "";
  const states = (chat.cast && chat.cast.states) || {};
  const present = Object.keys(states).filter((n) => states[n] === "present");
  const sys = "You write the FOUR choices a player picks from to continue an interactive roleplay scene. " +
    "Make each choice IRRESISTIBLE — a hook the player is curious to click, never a generic menu item.\n" +
    "- Ground every choice in THIS scene: the actual characters (by name), objects, secrets, tensions and stakes just established. Never invent unrelated elements.\n" +
    "- Each choice is one vivid, concrete present-tense action phrased as what the player does (e.g. 'Slide the sealed letter across the table and watch her face change'). One sentence, ~12-20 words.\n" +
    "- Imply a consequence, risk or reveal in each so the player wonders 'what happens if I pick this?'. Favor intrigue, tension, desire, danger or a surprising twist over safe, bland actions.\n" +
    "- Make the four DISTINCT in flavor and direction: e.g. one bold/confrontational, one sly/deceptive, one intimate/emotional, one reckless/curious. Not four versions of the same move.\n" +
    "- No generic filler ('look around', 'ask a question', 'continue', 'investigate'), no clichés, no numbering.\n" +
    "Respond ONLY with JSON: {\"choices\":[\"...\",\"...\",\"...\",\"...\"]}.";
  // CYOA grounding: choices can leverage the player's purchased powers or
  // play into the active complications of their point-buy build.
  const cyoa = chat.cyoa && chat.cyoa.picks && chat.cyoa.picks.origin ? chat.cyoa : null;
  const cyoaBlock = cyoa
    ? `Player's CYOA build — origin: ${cyoa.picks.origin}; powers: ${(cyoa.picks.powers || []).join(", ") || "none"}; active complications: ${(cyoa.picks.complications || []).map((c) => c.name).join(", ") || "none"}.\n` +
      `Choices can leverage the player's purchased powers or play into the active complications.\n`
    : "";
  // Chaos-gacha grounding: choices can leverage the rolled boons or play into
  // the rolled curse, same as the CYOA build above.
  const gacha = chat.gacha && chat.gacha.cards && chat.gacha.cards.length ? chat.gacha : null;
  const gachaBlock = gacha
    ? `Player's chaos gacha pull — ${gacha.cards.map((c) => `${c.name} (${(CG.GACHA_TIERS[c.tier] || {}).name || "?"} ${c.slot})`).join("; ")}.\n` +
      `Choices can leverage the rolled power/trait/item/companion or play into the rolled curse.\n`
    : "";
  // Gamer System grounding: choices can train skills, chase quests or spend
  // stat points, same as the CYOA/gacha grounding above.
  const gamer = chat.gamer && chat.gamer.enabled ? chat.gamer : null;
  const gamerBlock = gamer
    ? `Player's Gamer System — skills: ${(gamer.skills || []).map((s) => `${s.name} Lv.${s.level}`).join(", ") || "none"}; active quests drive rewards.\n` +
      `Choices can train a skill, pursue a quest objective, or spend stat points.\n`
    : "";
  // Reputation grounding: choices can build or burn standing with the factions
  // the player currently deals with, same as the CYOA/gacha grounding above.
  const rep = chat.reputation && chat.reputation.enabled ? chat.reputation : null;
  const repBlock = rep
    ? `Player's reputation — ${(rep.tracks || []).map((t) => `${t.name} ${t.score > 0 ? "+" : ""}${t.score} (${REP.repTier(t.score, t.kind)})`).join("; ")}.\n` +
      `Choices can build or burn standing, play factions against each other, or leverage a friendly contact.\n`
    : "";
  const user = `Story so far:\n${transcript}\n\n` +
    (universe ? `Universe: ${universe}\n` : "") + (scene ? `Scene: ${scene}\n` : "") +
    (present.length ? `Characters present: ${present.join(", ")}\n` : "") +
    cyoaBlock +
    gachaBlock +
    gamerBlock +
    repBlock +
    `Write 4 enticing, scene-specific next-action choices for the player — varied, vivid, and full of consequence.`;
  const req = {
    messages: [{ role: "system", content: sys }, { role: "user", content: user }],
    // Muse thinks before answering (none->low alias); 400 tokens truncated the JSON
    // mid-array ("no usable options"). Give the thought + 4-choice JSON room.
    max_tokens: genMaxTokens(1200), temperature: 0.9, top_p: 0.95,
    seed: CG.randomSeedInt(), reasoning_effort: genReasoningEffort(),
  };
  const resp = await auxOnce(req);
  const msg = resp.choices && resp.choices[0] && resp.choices[0].message;
  const text = (msg && (msg.content || msg.reasoning_content)) || "";
  return CG.parseChoices(text);
}

// Clicking a choice sends it as the user's next action (verbatim, editable).
function chooseOption(text) {
  if (S.streaming || !S.chat || !text) return;
  $("input").value = text;
  autoGrow();
  send();
}

// RPG bookkeeping pass: read the latest exchange, apply justified sheet
// changes. Mirrors the choices feature — one short generation, best-effort.
async function generateRpgUpdate(chat, asst) {
  const pers = persona();
  const r = chat.rpg;
  const ctx = {
    stats: (r && r.stats) || [], quests: (r && r.quests) || [],
    inventory: (r && r.inventory) || [], npcs: (r && r.npcs) || [],
    universe: (chat.universe || "").slice(0, 400),
    personaName: pers ? pers.name : "",
    transcript: sceneTranscript(chat, 1800),
    // Gamer System: the skills ledger rides the same pass (no extra generation).
    gamer: chat.gamer && chat.gamer.enabled ? { skills: chat.gamer.skills || [] } : undefined,
    // Reputation: the standings ledger rides the same pass — and runs even
    // when RPG mode is off (reputation is a standalone layer).
    reputation: chat.reputation && chat.reputation.enabled ? { tracks: chat.reputation.tracks || [] } : undefined,
  };
  const req = {
    messages: CG.buildRpgUpdateMessages(ctx),
    max_tokens: genMaxTokens(1200), temperature: 0.3, top_p: 0.95,
    seed: CG.randomSeedInt(), reasoning_effort: genReasoningEffort(),
  };
  const resp = await auxOnce(req);
  const msg = resp.choices && resp.choices[0] && resp.choices[0].message;
  const text = (msg && (msg.content || msg.reasoning_content)) || "";
  return CG.parseRpgUpdate(text);
}

// Higher-power pass: the patron watches the latest exchange and may speak,
// issue a quest or update one. Best-effort, never blocks/breaks the reply.
// forced = the "Summon a quest" button (ignores the every-N schedule).
async function runPatronPass(chat, forced) {
  const p = chat.patron;
  if (!p || !p.enabled) return;
  try {
    const pers = persona();
    const questStore = (chat.rpg && chat.rpg.enabled) ? (chat.rpg.quests || []) : (p.quests || []);
    const ctx = {
      name: p.name, nature: p.nature,
      universe: (chat.universe || "").slice(0, 400),
      personaName: pers ? pers.name : "",
      quests: questStore.filter((q) => q.source === "patron"),
      transcript: sceneTranscript(chat, 1800),
    };
    const req = {
      messages: CG.buildPatronMessages(ctx),
      max_tokens: genMaxTokens(1200), temperature: 0.9, top_p: 0.95,
      seed: CG.randomSeedInt(), reasoning_effort: genReasoningEffort(),
    };
    const resp = await auxOnce(req);
    const msg = resp.choices && resp.choices[0] && resp.choices[0].message;
    const text = (msg && (msg.content || msg.reasoning_content)) || "";
    const upd = CG.parsePatronUpdate(text);
    // The chat may have switched while the pass was in flight.
    if (S.chat !== chat || !chat.patron || !chat.patron.enabled) return;
    const res = CG.applyPatronUpdate(chat, upd, store.uid);
    if (upd.speak && upd.speak.trim()) {
      chat.messages.push({
        id: store.uid(), role: "assistant", kind: "normal", name: p.name || "The ROB",
        content: upd.speak.trim(), ts: Date.now(),
      });
    }
    if (res.questAdded || res.updated || (upd.speak && upd.speak.trim())) {
      await saveChat();
      if (S.chat === chat) { renderMessages(); renderPanel(); updateCtxMeter(); }
      if (res.questAdded) toast(`${p.name || "The ROB"} demands: ${res.questAdded}`, "warn", 8000);
    } else if (forced) {
      toast(`${p.name || "The ROB"} watches in silence — no demand this time.`, "ok", 5000);
    }
  } catch (e) {
    toast("Patron pass failed: " + (e && e.message ? e.message : "endpoint error"), "warn", 6000);
  }
}

async function runRpgUpdate(chat, asst) {
  try {
    const upd = await generateRpgUpdate(chat, asst);
    // The chat may have switched while the pass was in flight.
    if (S.chat !== chat) return;
    const rpgOn = !!(chat.rpg && chat.rpg.enabled);
    const repOn = !!(chat.reputation && chat.reputation.enabled);
    if (!rpgOn && !repOn) return;
    let changed = false;
    let hpZero = false;
    if (rpgOn) {
      const res = CG.applyRpgUpdate(chat.rpg, upd, store.uid);
      changed = res.changed;
      hpZero = res.hpZero;
    }
    // Gamer System: skill proficiency + the client-side level engine (XP →
    // level, stat points, pending System announcement) ride this same pass.
    const g = chat.gamer;
    if (g && g.enabled && rpgOn) {
      const sk = GM.applySkillUpdates(g, upd.skills, store.uid);
      if (sk.changed) {
        changed = true;
        chat.rpg.log.unshift(...sk.entries);
        if (chat.rpg.log.length > 60) chat.rpg.log.length = 60;
      }
      const ann = GM.applyXpLevel(g, chat.rpg);
      if (ann) {
        changed = true;
        toast(`🔷 LEVEL UP ${ann.from} → ${ann.to} — +${ann.points} stat points. The System will announce it.`, "ok", 8000);
      }
    }
    // Reputation: standings changes ride the same pass (standalone when RPG off).
    if (repOn) {
      const rp = REP.applyReputationUpdate(chat.reputation, upd.reputation, store.uid);
      if (rp.changed) {
        changed = true;
        if (rpgOn) {
          chat.rpg.log.unshift(...rp.entries);
          if (chat.rpg.log.length > 60) chat.rpg.log.length = 60;
        }
      }
    }
    if (changed) {
      await saveChat();
      if (S.chat === chat) { renderPanel(); updateCtxMeter(); }
    }
    if (hpZero) toast("Health reached 0 — the story should reflect it.", "warn", 7000);
  } catch (e) {
    toast("Bookkeeping update failed: " + (e && e.message ? e.message : "endpoint error"), "warn", 6000);
  }
}

// ---------------------------------------------------------------- isekai mode

// Flip the latent power to revealed (automatic pass or the manual button).
// The reveal rides the ephemeral depth-0 note — the stable prefix is untouched,
// so awakening never re-prefills the chat.
async function revealIsekaiPower(chat, moment) {
  const ik = chat.isekai;
  if (!ik || ik.powerRevealed) return;
  ik.powerRevealed = true;
  ik.revealMoment = String(moment || "").trim().slice(0, 300);
  if (chat.rpg && chat.rpg.enabled) {
    chat.rpg.log.unshift({ ts: Date.now(), text: `⚡ Power revealed: ${ik.power}${ik.revealMoment ? " — " + ik.revealMoment : ""}` });
    if (chat.rpg.log.length > 60) chat.rpg.log.length = 60;
  }
  await saveChat();
  if (S.chat === chat) { renderPanel(); updateCtxMeter(); }
  toast(`⚡ Power revealed: ${ik.power}`, "warn", 8000);
}

// Post-reply reveal check: one short best-effort generation while the power is
// latent. A failed check is silent — it must never break or spam the reply.
async function runIsekaiReveal(chat) {
  try {
    const ik = chat.isekai;
    const pers = persona();
    const ctx = { power: ik.power, personaName: pers ? pers.name : "", transcript: sceneTranscript(chat, 1800) };
    const req = {
      messages: IK.buildIsekaiRevealMessages(ctx),
      max_tokens: genMaxTokens(400), temperature: 0.2, top_p: 0.95,
      seed: CG.randomSeedInt(), reasoning_effort: genReasoningEffort(),
    };
    const resp = await auxOnce(req);
    const msg = resp.choices && resp.choices[0] && resp.choices[0].message;
    const text = (msg && (msg.content || msg.reasoning_content)) || "";
    const upd = IK.parseIsekaiReveal(text);
    // The chat may have switched (or the power revealed) while in flight.
    if (S.chat !== chat || !chat.isekai || !chat.isekai.enabled || chat.isekai.powerRevealed) return;
    if (upd.revealed) await revealIsekaiPower(chat, upd.moment);
  } catch { /* best-effort: a failed reveal check never breaks the reply */ }
}

// ⚡ Begin: generate the opening scene (extreme peril, identity + starting
// goal) against the active endpoint and push it as the first assistant
// message. Blocks sends while in flight (the continueStory pattern). Retries
// on empty/malformed replies with a fresh seed (Muse mid-thought EOS).
async function runIsekaiOpening(chat) {
  const ik = chat.isekai;
  if (!ik || !ik.enabled) return;
  if (chat.messages.length) { toast("The story has already begun — the opening can't be regenerated.", "warn"); return; }
  const pers = persona();
  if (!pers || !pers.name) {
    toast("Pick a persona (you) in the Scene tab first — the isekai plays your persona's name.", "warn", 7000);
    return;
  }
  S.streaming = true;
  updateSendButton();
  toast(`Dropping ${pers.name} into ${ik.world}…`);
  try {
    const ctx = {
      world: ik.world, power: ik.power, amnesia: ik.amnesia,
      personaName: pers.name,
      personaDesc: P.macros(pers.description || "", { persona: pers, characters: cast() }, { dynamic: true }),
    };
    let parsed = null;
    for (let attempt = 0; attempt < 3 && !parsed; attempt++) {
      const req = {
        messages: IK.buildIsekaiOpeningMessages(ctx),
        max_tokens: genMaxTokens(3000), temperature: 1.0, top_p: 0.95,
        seed: CG.randomSeedInt(), reasoning_effort: genReasoningEffort(),
      };
      const resp = await auxOnce(req);
      const msg = resp.choices && resp.choices[0] && resp.choices[0].message;
      const text = (msg && (msg.content || msg.reasoning_content)) || "";
      if (!text.trim()) continue;
      try { parsed = IK.parseIsekaiOpening(text); } catch { /* malformed → retry */ }
    }
    if (!parsed) throw new Error("The endpoint returned no usable opening.");
    if (S.chat !== chat) return;
    ik.identity = parsed.identity;
    ik.goal = parsed.goal;
    // The starting goal enters the RPG sheet as the first quest.
    if (chat.rpg && chat.rpg.enabled && parsed.goal) {
      chat.rpg.quests.push({ id: store.uid(), title: "Survive: " + parsed.goal, status: "active", notes: [], createdAt: Date.now() });
    }
    chat.messages.push({
      id: store.uid(), role: "assistant", kind: "normal", name: "",
      content: P.macros(parsed.opening, { persona: pers, characters: cast(), now: Date.now() }, { dynamic: true }),
      ts: Date.now(),
    });
    await saveChat();
    if (S.chat === chat) { renderMessages(); renderPanel(); updateCtxMeter(); }
    toast(`⚡ The isekai begins — ${ik.world}.`, "ok", 6000);
  } catch (e) {
    toast("Isekai opening failed: " + (e && e.message ? e.message : "endpoint error"), "bad", 7000);
  } finally {
    S.streaming = false;
    updateSendButton();
  }
}

// Full character profile grounded in the scene context (the character generator
// machinery, but faithful to the transcript instead of a random creative seed).
async function generateTrackedProfile(name, chat, { excerpt = "", role = "" }) {
  const pers = persona();
  const chars = cast();
  const ctx = {
    universe: (chat.universe || "").slice(0, 1200),
    scene: (chat.cast && chat.cast.scene) || "",
    personaName: pers ? pers.name : "",
    knownNames: chars.map((c) => c.name),
    role,
    transcript: sceneTranscript(chat),
    excerpt,
  };
  const messages = CG.buildTrackMessages(name, ctx, chars.map((c) => CG.fingerprint(c)));
  const req = { messages, max_tokens: genMaxTokens(2500), temperature: 0.7, top_p: 0.95, seed: CG.randomSeedInt(), reasoning_effort: genReasoningEffort() };
  const resp = await auxOnce(req);
  const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
  if (!text || !text.trim()) throw new Error("Empty profile reply.");
  return CG.parseTrackedCharacter(text, name);
}

// Create + register an auto-tracked character. They enter the cast as PRESENT
// (syncCast); a director introduction is flipped to absent + an arrival beat by
// the caller. Profile generation falls back to the transcript excerpt on any
// endpoint failure (anonymous BeaverNet's 512-token cap can't fit the call).
async function addAutoCharacter(chat, name, { excerpt = "", role = "", sc }) {
  let profile = null;
  if (sc.autoProfile && !(S.bnetOnly && !S.bnet.key)) {
    try { profile = await generateTrackedProfile(name, chat, { excerpt, role }); }
    catch { profile = null; }
  }
  const c = {
    id: store.uid(), ns: S.ns, name,
    description: profile ? profile.description
      : (excerpt ? `Introduced in this scene: ${excerpt}` : role || "A character introduced by the narrator."),
    backstory: profile ? profile.backstory : "",
    personality: profile ? profile.personality : "",
    speechStyle: profile ? profile.speechStyle : "",
    innerPersonality: profile ? profile.innerPersonality : "",
    relationships: profile ? profile.relationships : "",
    personaBreakthrough: false,
    appearance: profile ? profile.appearance : "",
    outfitHomewear: profile ? profile.outfitHomewear : "",
    outfitWorkwear: profile ? profile.outfitWorkwear : "",
    outfitSleepwear: profile ? profile.outfitSleepwear : "",
    outfitTops: profile ? profile.outfitTops : "",
    outfitBottoms: profile ? profile.outfitBottoms : "",
    accessories: profile ? profile.accessories : "",
    favoriteFoods: profile ? profile.favoriteFoods : "",
    dislikedFoods: profile ? profile.dislikedFoods : "",
    scenario: profile ? profile.scenario : "",
    firstMessage: "",
    exampleDialogue: profile ? profile.exampleDialogue : "",
    voice: "", voiceInstruct: "", color: autoColor(),
    tags: [...new Set(["auto-tracked", ...((profile && profile.tags) || [])])].slice(0, 8),
    avatar: null, lorebookId: null, autoTracked: true, createdAt: Date.now(),
  };
  await store.put("characters", c);
  S.characters.push(c);
  chat.characterIds.push(c.id);
  // Persona breakthrough counts their OWN replies from this introduction.
  (chat.charJoinReply ||= {})[c.id] = C.assistantReplyCount(chat);
  C.syncCast(chat, cast().map((x) => x.name), sc);
  C.markAuto(chat, name);
  queueAutoAvatar(c);
  return c;
}

// Mechanical tracking of narrator-introduced characters (awaited in generate).
async function trackNewCharacters(chat, replyText, slot, sc) {
  const pers = persona();
  const found = C.detectNewCharacters(replyText, cast().map((c) => c.name), {
    personaName: pers ? pers.name : "",
    dismissed: chat.castDismissed || [],
  });
  let added = 0;
  for (const f of found.slice(0, 2)) {
    await addAutoCharacter(chat, f.name, { excerpt: f.excerpt, sc });
    if (chat.cast) chat.cast.events.push({ slot, name: f.name, event: "introduced" });
    added++;
    toast(`Scene cast: ${f.name} joined the cast (profile from scene context).`, "ok", 5000);
  }
  return added;
}

// Background scene-director pass: who still fits the scene after this reply.
// Never blocks the conversation — decisions apply when idle (or at the start of
// the next generation). One pass in flight; a reply landing mid-pass re-runs it.
let directorBusy = false;
let directorRerun = false;
let pendingDirector = null; // {chatId, decision}

async function runSceneDirector(chat, sc) {
  if (directorBusy) { directorRerun = true; return; }
  if (S.bnetOnly && !S.bnet.key) return; // anonymous cap can't fit the pass
  directorBusy = true;
  try {
    const pers = persona();
    const reply = [...chat.messages].reverse().find((m) => m.role === "assistant" && m.kind !== "summary" && m.content);
    if (!reply) return;
    const ctx = {
      universe: (chat.universe || "").slice(0, 1000),
      scene: (chat.cast && chat.cast.scene) || "",
      personaName: pers ? pers.name : "",
      minPresent: sc.minPresent,
      cast: cast().map((c) => ({ name: c.name, state: (chat.cast && chat.cast.states[c.name]) || "present" })),
      reply: reply.content.slice(0, 3500),
    };
    const req = { messages: CG.buildDirectorMessages(ctx), max_tokens: 500, temperature: 0.3, reasoning_effort: genReasoningEffort() };
    const resp = await auxOnce(req);
    const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
    if (!text || !text.trim()) return;
    const decision = CG.parseDirectorDecision(text);
    if (S.streaming || S.chat !== chat) pendingDirector = { chatId: chat.id, decision };
    else await applyDirectorDecision(chat, decision, sc);
  } catch (e) {
    console.warn("[chat] scene director pass failed:", e);
  } finally {
    directorBusy = false;
    if (directorRerun) {
      directorRerun = false;
      if (S.chat === chat && !S.streaming) void runSceneDirector(chat, sc);
    }
  }
}

// Apply a director decision: register missing present characters, arm
// context-fit exits (never below min_present), returns and introductions.
async function applyDirectorDecision(chat, decision, sc) {
  if (!chat.cast || !sc.enabled || !sc.autoTrack || !sc.sceneShift) return;
  const c = chat.cast;
  if (decision.scene) c.scene = decision.scene;
  const slot = C.assistantReplyCount(chat) + 1; // next reply
  const known = new Set(cast().map((x) => x.name.toLowerCase()));
  const pers = persona();
  const persLower = pers ? pers.name.toLowerCase() : "";
  const dismissed = (chat.castDismissed || []).map((d) => d.toLowerCase());
  const okName = (n) => n && n.length >= 2 && n.length <= 40 &&
    !known.has(n.toLowerCase()) && n.toLowerCase() !== persLower && !dismissed.includes(n.toLowerCase());

  // 1) Named characters the reply shows as present who are missing from the cast.
  for (const np of decision.newPresent) {
    if (!okName(np.name)) continue;
    await addAutoCharacter(chat, np.name, { role: np.role, sc });
    known.add(np.name.toLowerCase());
    c.events.push({ slot, name: np.name, event: "introduced" });
    toast(`Scene cast: ${np.name} joined the cast.`, "ok", 5000);
  }

  // 2) Contextual exits — characters who no longer fit the shifted scene.
  const minPresent = Math.max(1, Math.round(sc.minPresent || 2));
  let present = Object.values(c.states).filter((s) => ["present", "exiting", "arriving"].includes(s)).length;
  for (const ex of decision.exits) {
    if (!c.plan[ex.name] || c.states[ex.name] !== "present") continue;
    if (present - 1 < minPresent) break;
    if (C.scheduleBeat(chat, ex.name, "exit", slot, ex.reason)) {
      present--;
      c.events.push({ slot, name: ex.name, event: "exit_scheduled" });
    }
  }

  // 3) Returns — absent/exited cast members who fit the current scene again.
  for (const rt of decision.returns) {
    if (!c.plan[rt.name] || !["absent", "exited"].includes(c.states[rt.name])) continue;
    if (C.scheduleBeat(chat, rt.name, "join", slot, rt.reason)) {
      c.events.push({ slot, name: rt.name, event: "return_scheduled" });
    }
  }

  // 4) Introductions — new context-fit characters, arriving on the next reply
  //    so the cast shifts together with the scene.
  for (const intro of decision.introductions) {
    if (!okName(intro.name)) continue;
    await addAutoCharacter(chat, intro.name, { role: intro.role, sc });
    known.add(intro.name.toLowerCase());
    c.states[intro.name] = "absent";
    C.scheduleBeat(chat, intro.name, "join", slot, intro.entrance || intro.role);
    c.events.push({ slot, name: intro.name, event: "introduced" });
    toast(`Scene cast: ${intro.name} will enter the scene.`, "ok", 5000);
  }

  await saveChat();
  if (S.chat === chat) { renderPanel(); renderMessages(); updateCtxMeter(); }
}

async function editMessage(id) {
  const chat = S.chat;
  const idx = chat.messages.findIndex((m) => m.id === id);
  if (idx < 0) return;
  const m = chat.messages[idx];
  const { root, close } = modal(
    `<h3>Edit message</h3>
     <textarea id="edit-text" rows="10">${h(m.content || "")}</textarea>
     <p class="dim small">Editing an older message reprocesses everything after it on the next generation.</p>
     <div class="modal-actions"><button class="secondary" data-close>Cancel</button><button class="primary" id="edit-save">Save</button></div>`,
    { wide: true }
  );
  root.querySelector("#edit-save").addEventListener("click", async () => {
    m.content = root.querySelector("#edit-text").value;
    close();
    await saveChat();
    renderMessages();
    updateCtxMeter();
  });
}

async function deleteMessage(id) {
  const chat = S.chat;
  const idx = chat.messages.findIndex((m) => m.id === id);
  if (idx < 0) return;
  const suffix = chat.messages.slice(idx + 1).reduce((s, m) => s + P.estimateTokens(m.content, chat.calib), 0);
  const ok = await confirmDlg(
    "Delete message",
    `<p>Delete this ${h(chat.messages[idx].role)} message?</p>` +
      (suffix > 50 ? `<p class="dim small">~${suffix.toLocaleString()} tokens after it will reprocess on the next generation.</p>` : ""),
    "Delete"
  );
  if (!ok) return;
  chat.messages.splice(idx, 1);
  await saveChat();
  renderMessages();
  updateCtxMeter();
}

// ---------------------------------------------------------------- compaction

async function compactChat() {
  const chat = S.chat;
  if (!chat || S.streaming) return;
  // Roleplay compaction is user-enabled (Scene tab, default OFF). Assistant
  // compaction stays always available.
  if (!isAgentMode() && !chat.settings.compactEnabled) {
    toast("Prompt compaction is off — enable it in the Scene tab, or use “Continue story in new chat”.", "warn", 6000);
    return;
  }
  const normal = chat.messages.filter((m) => m.kind !== "lore");
  const keep = chat.settings.compactKeep || 8;
  if (normal.length < 10) { toast("Need at least 10 messages to compact.", "warn"); return; }
  const now = Date.now();
  if (chat.lastCompactTs && now - chat.lastCompactTs < 10 * 60 * 1000) {
    toast("Compaction cooldown — wait a few minutes (anti-abuse).", "warn");
    return;
  }
  const asst = isAgentMode();
  const estimate = asst ? A.assistantTokenEstimate(chat)
    : P.chatTokenEstimate(chat, cast(), persona(), chatBooks(), "", P.effectiveTopSystem(chat, S.topSystem));
  const newTokens = estimate - (chat.lastCompactTokens || 0);
  if (chat.lastCompactTs && newTokens < 2000) {
    toast("Not enough new content since the last compaction (2000-token minimum).", "warn");
    return;
  }
  const cut = chat.messages.length - keep;
  const toCompact = chat.messages.slice(0, cut);
  const compactTokens = toCompact.reduce((s, m) => s + P.estimateTokens(m.content, chat.calib), 0);
  const ok = await confirmDlg(
    "Compact chat",
    `<p>Summarize the first <strong>${toCompact.length}</strong> messages (~${compactTokens.toLocaleString()} tokens) into a ${asst ? "conversation" : "story"} summary, keeping the last <strong>${keep}</strong> messages verbatim.</p>
     <p class="dim small">The next generation re-prefills the new prompt once (unavoidable when history is rewritten).${asst ? "" : " Lore entries may re-activate afterwards."}</p>`,
    "Compact"
  );
  if (!ok) return;
  const chars = cast(), pers = persona(), books = chatBooks();
  const msgs = asst
    ? [
        { role: "system", content: A.assistantSystem(chat) },
        ...toCompact
          .filter((m) => m.role !== "tool")
          .map((m) => ({ role: m.role === "assistant" ? "assistant" : "user", content: m.content || "" })),
        { role: "user", content: "Summarize the conversation so far into a dense working summary: the user's goals, key facts and decisions, code snippets or file paths that matter, tool results worth remembering, and the current task state. Plain prose, no preamble. Keep every fact that matters for continuing the work." },
      ]
    : [
        { role: "system", content: P.buildSystem(chat, chars, pers, books, "", P.effectiveTopSystem(chat, S.topSystem)) },
        ...toCompact.map((m) => ({ role: m.role === "assistant" ? "assistant" : "user", content: m.content || "" })),
        { role: "user", content: "Summarize the story so far into a dense continuity summary: key events, revelations, relationships, emotional states, locations, unresolved threads and important items. Third person, plain prose, no preamble. Keep every fact that matters for continuing the story." },
      ];
  toast("Compacting…");
  try {
    const summaryReq = { messages: msgs, max_tokens: 800, temperature: 0.3 };
    const resp = await chatOnceAuto(summaryReq);
    const summary = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
    if (!summary || !summary.trim()) throw new Error("Empty summary returned.");
    const kept = chat.messages.slice(cut);
    chat.messages = [
      { id: store.uid(), role: "user", kind: "summary", content: (asst ? "[Conversation summary so far]\n" : "[Story summary so far]\n") + summary.trim(), ts: Date.now() },
      ...kept,
    ];
    chat.activated = [];
    chat.lastCompactTs = Date.now();
    chat.lastCompactTokens = asst ? A.assistantTokenEstimate(chat)
      : P.chatTokenEstimate(chat, chars, pers, books, "", P.effectiveTopSystem(chat, S.topSystem));
    chat.turnsSinceCompact = 0;
    await saveChat();
    renderMessages();
    updateCtxMeter();
    toast("Chat compacted. The next message re-prefills once.", "ok");
  } catch (e) {
    toast("Compaction failed: " + (remoteActive() ? remoteLabel() + ": " : "") + api.featureNotice(e), "bad", 7000);
  }
}

// ---------------------------------------------------------------- story continuation

// Opt-in alternative to compaction (offered while compaction is disabled):
// summarize the WHOLE story into a ≤8000-token continuity summary, then open
// a NEW sub-chat under this one (indented in the sidebar) carrying the summary
// plus the last N messages. The original chat is never rewritten — the next
// user prompt continues the story in the sub-chat with a fresh context.
const CONTINUE_SUMMARY_TOKENS = 8000;
// Auto-run: while compaction is off, continuation fires by itself once the
// story reaches this fraction of the context budget (after a completed reply).
const CONTINUE_AUTO_THRESHOLD = 0.75;

async function continueStory(auto = false) {
  const chat = S.chat;
  if (!chat || S.streaming || isAgentMode()) return false;
  if (chat.settings.compactEnabled) {
    if (!auto) toast("Story continuation is offered while prompt compaction is off (Scene tab).", "warn");
    return false;
  }
  if (chat.messages.length < 2) {
    if (!auto) toast("Nothing to continue yet — write a few messages first.", "warn");
    return false;
  }
  const keep = chat.settings.compactKeep || 8;
  const chars = cast(), pers = persona(), books = chatBooks();
  const storyTokens = chat.messages.reduce((s, m) => s + P.estimateTokens(m.content, chat.calib), 0);
  if (!auto) {
    const ok = await confirmDlg(
      "Continue story in a new chat",
      `<p>Summarize the whole story (~${storyTokens.toLocaleString()} tokens) into a continuity summary of at most <strong>${CONTINUE_SUMMARY_TOKENS.toLocaleString()} tokens</strong>, then create a <strong>new sub-chat</strong> under “${h(chat.title)}” carrying the summary and the last <strong>${keep}</strong> messages.</p>
       <p class="dim small">This chat stays untouched. The sub-chat appears indented under it, and your next message continues the story there (fresh context, one prefill). Lore entries may re-activate in the sub-chat.</p>`,
      "Continue story"
    );
    if (!ok) return false;
    if (S.streaming) return false; // a generation started while the dialog was open
  }
  // Block sends while the summary is in flight — a new message must not land
  // in a chat we are about to switch away from.
  S.streaming = true;
  updateSendButton();
  const msgs = [
    { role: "system", content: P.buildSystem(chat, chars, pers, books, "", P.effectiveTopSystem(chat, S.topSystem)) },
    ...chat.messages.map((m) => ({ role: m.role === "assistant" ? "assistant" : "user", content: m.content || "" })),
    { role: "user", content: `Summarize the ENTIRE story so far into one comprehensive continuity summary that fits within ${CONTINUE_SUMMARY_TOKENS} tokens. Third person, plain prose, no preamble. Cover the full sequence of key events and revelations; every character's arc, relationships, emotional state and current goals; locations and world facts that matter; unresolved threads, promises, secrets and important items; and the exact current scene state (where everyone is, what just happened, what is pending). The story will continue from this summary plus the most recent replies — keep every fact that matters for continuing it seamlessly. Be dense but complete; never exceed ${CONTINUE_SUMMARY_TOKENS} tokens.` },
  ];
  toast(auto ? "Context reached 75% — summarizing the story into a continuation sub-chat…" : "Summarizing the story…");
  try {
    const resp = await chatOnceAuto({ messages: msgs, max_tokens: genMaxTokens(CONTINUE_SUMMARY_TOKENS), temperature: 0.3 });
    const summary = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
    if (!summary || !summary.trim()) throw new Error("Empty summary returned.");
    const kept = chat.messages.slice(-keep).map((m) => ({ ...m, id: store.uid() }));
    const sub = store.newChatRecord(S.ns, {
      title: chat.title + " — continued",
      parentId: chat.id,
      characterIds: [...(chat.characterIds || [])],
      personaId: chat.personaId,
      bookIds: [...(chat.bookIds || [])],
      universe: chat.universe,
      world: chat.world ? JSON.parse(JSON.stringify(chat.world)) : null,
      cyoa: chat.cyoa ? JSON.parse(JSON.stringify(chat.cyoa)) : null,
      gacha: chat.gacha ? JSON.parse(JSON.stringify(chat.gacha)) : null,
      rpg: chat.rpg ? JSON.parse(JSON.stringify(chat.rpg)) : null,
      patron: chat.patron ? JSON.parse(JSON.stringify(chat.patron)) : null,
      isekai: chat.isekai ? JSON.parse(JSON.stringify(chat.isekai)) : null,
      gamer: chat.gamer ? JSON.parse(JSON.stringify(chat.gamer)) : null,
      reputation: chat.reputation ? JSON.parse(JSON.stringify(chat.reputation)) : null,
      narrationMode: chat.narrationMode,
      narrationPrompt: chat.narrationPrompt,
      settings: JSON.parse(JSON.stringify(chat.settings)),
    });
    sub.systemOverride = chat.systemOverride || "";
    sub.topSystem = chat.topSystem || "";
    sub.charJoinReply = { ...(chat.charJoinReply || {}) };
    sub.cast = chat.cast ? JSON.parse(JSON.stringify(chat.cast)) : null;
    sub.castDismissed = [...(chat.castDismissed || [])];
    sub.backgroundAsset = chat.backgroundAsset || null;
    sub.emotions = { ...(chat.emotions || {}) };
    sub.calib = chat.calib || 0;
    sub.messages = [
      { id: store.uid(), role: "user", kind: "summary", content: "[Story summary so far]\n" + summary.trim(), ts: Date.now() },
      ...kept,
    ];
    await store.put("chats", sub);
    S.chats.unshift(sub);
    await openChat(sub.id);
    // Loop guard: if the fresh sub-chat ALREADY sits at/above the auto-run
    // threshold (tiny context budget), auto-continuing again would chain
    // summaries forever — pause auto for it (manual continuation still works).
    const fresh = ctxStats();
    if (fresh.used >= fresh.budget * CONTINUE_AUTO_THRESHOLD) {
      sub.autoContinueDisabled = true;
      await saveChat();
      toast("Story continued — but the sub-chat is already near the context limit, so automatic continuation is paused for it.", "warn", 8000);
    } else {
      toast("Story continued — your next message picks up in the new sub-chat.", "ok", 6000);
    }
    return true;
  } catch (e) {
    toast("Story continuation failed: " + (remoteActive() ? remoteLabel() + ": " : "") + api.featureNotice(e), "bad", 7000);
    return false;
  } finally {
    S.streaming = false;
    updateSendButton();
  }
}

// After a completed roleplay reply: auto-run story continuation once the
// story reaches 75% of the context budget (only while compaction is off).
async function maybeAutoContinue() {
  const chat = S.chat;
  if (!chat || isAgentMode() || S.streaming) return false;
  if (chat.settings.compactEnabled || chat.autoContinueDisabled) return false;
  const { used, budget } = ctxStats();
  if (used < budget * CONTINUE_AUTO_THRESHOLD) return false;
  return continueStory(true);
}

// ---------------------------------------------------------------- TTS

function voiceFor(name) {
  const c = name ? castByName(name) : null;
  if (c && c.voice) return c.voice;
  return (S.chat && S.chat.settings.ttsNarratorVoice) || S.ttsDefaultVoice || "";
}

function instructFor(name) {
  const c = name ? castByName(name) : null;
  return (c && c.voiceInstruct) || "";
}

async function speakMessage(m) {
  if (!ttsAvailable()) { toast("TTS is not available (no backend selected / unavailable for your key).", "warn"); return; }
  if (S.speakingMsg === m.id) { M.ttsStop(); S.speakingMsg = null; return; }
  M.ttsStop();
  S.speakingMsg = m.id;
  const segments = isAgentMode()
    ? [{ name: null, text: m.content || "" }]
    : P.parseSegments(m.content || "", cast().map((c) => c.name));
  const speed = (S.chat && S.chat.settings.ttsSpeed) || 1;
  try {
    for (const seg of segments) {
      const text = P.stripForSpeech(seg.text);
      if (!text) continue;
      const voice = voiceFor(seg.name);
      const instruct = instructFor(seg.name);
      for (const chunk of P.chunkText(text, 500)) {
        if (S.speakingMsg !== m.id) return;
        const blob = await api.speech(chunk, voice, speed, "wav", instruct);
        if (S.speakingMsg !== m.id) return;
        await new Promise((resolve) => M.ttsEnqueue(blob, resolve));
      }
    }
  } catch (e) {
    toast("TTS: " + api.featureNotice(e), "bad");
  }
  S.speakingMsg = null;
}

// ---------------------------------------------------------------- images

// Active style mode for ALL image generations. Chats saved before the style
// option existed have no imgStyle → fall to the line-art default.
function imgStyle() {
  return (S.chat && S.chat.settings.imgStyle) || "lineart";
}
function styledImgPrompt(prompt) {
  return M.applyImageStyle(prompt, imgStyle());
}

function sceneHint() {
  if (!S.chat) return "";
  const recent = S.chat.messages
    .filter((m) => m.kind === "normal")
    .slice(-4)
    .map((m) => P.stripForSpeech(m.content || ""))
    .join(" ");
  return recent.slice(-600);
}

function portraitPrompt(c, emotion) {
  const appearance = c.appearance || c.description || "";
  const emo = emotion && emotion !== "neutral" ? `, ${emotion} expression` : ", expressive face";
  return `Character portrait of ${c.name}. ${appearance.slice(0, 1200)}${emo}. ${S.chat && S.chat.universe ? "Setting: " + S.chat.universe.slice(0, 300) + "." : ""} High quality, detailed face and clothing, single character, looking at viewer.`;
}

function scenePrompt() {
  const uni = S.chat && S.chat.universe ? S.chat.universe.slice(0, 400) : "";
  return `Scene illustration. ${uni} Recent events: ${sceneHint().slice(0, 500)}. Cinematic composition, detailed environment, storybook quality.`;
}

function backgroundPrompt() {
  const uni = S.chat && S.chat.universe ? S.chat.universe.slice(0, 600) : "";
  return `Environment background art, no people, no characters. ${uni} ${sceneHint().slice(0, 200)}. Wide establishing shot, atmospheric, detailed.`;
}

// ---------------------------------------------------------------- per-reply scene image

// assetId → objectURL (null = asset missing/pruned; never re-fetched).
const sceneImgCache = new Map();

// Prompt for the image of what is happening in the scene RIGHT NOW: built
// from the user's just-sent action + the preceding scene, before the reply
// exists. Cast appearances keep character looks consistent across images.
function replyScenePrompt(chat) {
  const msgs = chat.messages.filter((m) => m.kind === "normal" && m.content);
  const lastUser = [...msgs].reverse().find((m) => m.role === "user");
  const action = lastUser ? P.stripForSpeech(lastUser.content).slice(0, 500) : "";
  const recent = msgs.slice(-4, -1).map((m) => P.stripForSpeech(m.content)).join(" ").slice(-450);
  const uni = chat.universe ? chat.universe.slice(0, 350) : "";
  const present = cast()
    .map((c) => `${c.name}${c.appearance ? " (" + c.appearance.slice(0, 160) + ")" : ""}`)
    .join("; ").slice(0, 700);
  const scene = chat.cast && chat.cast.scene ? chat.cast.scene.slice(0, 200) : "";
  return `Scene illustration of the current moment. ` +
    (action ? `Happening now: ${action}. ` : "") +
    (scene ? `Scene: ${scene}. ` : "") +
    (uni ? `World: ${uni}. ` : "") +
    (present ? `Characters present: ${present}. ` : "") +
    (recent ? `Recent events: ${recent}. ` : "") +
    `Cinematic composition, detailed environment, storybook quality, consistent character appearances.`;
}

// Attach a generated scene asset to the reply it was started for. Binding by
// index alone is fragile (cast-fix rewrites pop/re-push, aux passes append,
// chat switches), so resolve the target by creation timestamp: the first
// assistant reply created at/after the image was started. Retries briefly if
// the reply has not been pushed yet (image finished first). Display-only.
async function attachSceneToReply(chatId, assetId, startedAt, idx) {
  for (let attempt = 0; attempt < 12; attempt++) {
    const c = S.chats.find((x) => x.id === chatId);
    const assts = c ? c.messages.filter((m) => m.role === "assistant" && m.kind !== "summary") : [];
    let target = assts.find((m) => (m.ts || 0) >= startedAt && !m.sceneImage);
    if (!target && idx != null && assts[idx] && !assts[idx].sceneImage) target = assts[idx];
    if (target) {
      target.sceneImage = assetId;
      await store.put("chats", c);
      if (S.chat && S.chat.id === chatId) {
        renderMessages();
        const imgEl = document.querySelector(`.msg[data-id="${target.id}"] .msg-scene-img`);
        if (imgEl) imgEl.scrollIntoView({ block: "nearest" });
      }
      return true;
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  console.warn("[scene-img] no reply to attach to", { chatId, assetId, idx });
  return false;
}

// Manually-generated image (Images dialog): attach to the LATEST assistant
// reply, replacing any image already on it (the user explicitly asked for this
// one). Display-only — the asset id rides the message, never the prompt.
async function attachSceneToLastReply(chatId, assetId) {
  const c = S.chats.find((x) => x.id === chatId);
  const assts = c ? c.messages.filter((m) => m.role === "assistant" && m.kind !== "summary") : [];
  const target = assts[assts.length - 1];
  if (!target) { toast("No reply to attach to yet.", "warn"); return false; }
  target.sceneImage = assetId;
  await store.put("chats", c);
  if (S.chat && S.chat.id === chatId) {
    renderMessages();
    const imgEl = document.querySelector(`.msg[data-id="${target.id}"] .msg-scene-img`);
    if (imgEl) imgEl.scrollIntoView({ block: "nearest" });
  }
  return true;
}

// Start the per-reply scene image on the serialized image queue. When it
// lands, attach it to the reply it was started for (see attachSceneToReply).
// Never blocks the text reply.
function startReplyImage(chat) {
  const prompt = replyScenePrompt(chat);
  const s = chat.settings;
  const preset = M.IMAGE_PRESETS.scene;
  const chatId = chat.id;
  const idx = C.assistantReplyCount(chat);
  const startedAt = Date.now();
  S.imgQueue = S.imgQueue.then(async () => {
    try {
      const blob = await M.generateImage({
        prompt: styledImgPrompt(prompt).slice(0, 6000), model: s.imgModel || "", steps: s.imgSteps || 8,
        width: preset.width, height: preset.height, seed: Math.floor(Math.random() * 2 ** 48),
      }, () => {}, ...imageGenArgs());
      const asset = {
        id: store.uid(), ns: S.ns, kind: "scene", chatId,
        characterId: null, emotion: null, prompt, blob, createdAt: Date.now(),
      };
      await store.putAsset(S.ns, asset);
      sceneImgCache.set(asset.id, URL.createObjectURL(blob));
      await attachSceneToReply(chatId, asset.id, startedAt, idx);
    } catch (e) {
      toast("Reply image: " + api.featureNotice(e), "warn");
    }
  });
}

async function imageDialog(kind, character, emotion) {
  if (!imageGenAvailable()) { toast(imageBackend() === "runpod" ? "RunPod API key not set — add it in the Images panel." : "Image generation is not available (no backend selected / ComfyUI unavailable for your key).", "warn"); return; }
  const preset = M.IMAGE_PRESETS[kind];
  const defaultPrompt =
    kind === "portrait" ? portraitPrompt(character, emotion) : kind === "scene" ? scenePrompt() : backgroundPrompt();
  const s = S.chat ? S.chat.settings : {};
  const { root, close } = modal(
    `<h3>Generate ${h(kind)}${character ? " — " + h(character.name) : ""}${emotion ? " (" + h(emotion) + ")" : ""}</h3>
     <label>Prompt</label><textarea id="img-prompt" rows="7">${h(defaultPrompt)}</textarea>
     <div class="grid2">
       <div><label>Model (unet)</label><input id="img-model" value="${h(s.imgModel || "")}" placeholder="default from workflow"></div>
       <div><label>Steps</label><input id="img-steps" type="number" min="1" max="50" value="${s.imgSteps || 8}"></div>
       <div><label>Width</label><input id="img-w" type="number" step="8" value="${preset.width}"></div>
       <div><label>Height</label><input id="img-h" type="number" step="8" value="${preset.height}"></div>
     </div>
     <label class="check"><input type="checkbox" id="img-bg" ${kind === "background" ? "checked" : ""}> Set as chat background</label>
     <label class="check"><input type="checkbox" id="img-attach" ${kind === "scene" ? "checked" : ""}> Attach to latest reply <span class="dim small">— show it above the most recent reply</span></label>
     <div class="dim small">Style: ${imgStyle() === "lineart" ? "line art" : "illustration (color)"} — change in the Images panel. Applied on top of the prompt above.</div>
     <div class="modal-actions"><button class="secondary" data-close>Cancel</button><button class="primary" id="img-go">Generate</button></div>
     <div class="dim small" id="img-status"></div>`,
    { wide: true }
  );
  root.querySelector("#img-go").addEventListener("click", async () => {
    const opts = {
      prompt: styledImgPrompt(root.querySelector("#img-prompt").value).slice(0, 6000),
      model: root.querySelector("#img-model").value.trim(),
      steps: Math.max(1, Math.min(50, parseInt(root.querySelector("#img-steps").value, 10) || 8)),
      width: parseInt(root.querySelector("#img-w").value, 10) || preset.width,
      height: parseInt(root.querySelector("#img-h").value, 10) || preset.height,
      seed: Math.floor(Math.random() * 2 ** 48),
    };
    const asBg = root.querySelector("#img-bg").checked;
    const attachReply = root.querySelector("#img-attach").checked;
    const status = root.querySelector("#img-status");
    const goBtn = root.querySelector("#img-go");
    goBtn.disabled = true;
    // Serialize generations (shared GPU).
    S.imgQueue = S.imgQueue.then(async () => {
      try {
        const blob = await M.generateImage(opts, (st) => { status.textContent = "Status: " + st + "…"; }, undefined, ...imageGenArgs());
        const asset = {
          id: store.uid(), ns: S.ns, kind,
          chatId: S.chat ? S.chat.id : null,
          characterId: character ? character.id : null,
          emotion: emotion || null,
          prompt: opts.prompt, blob, createdAt: Date.now(),
        };
        await store.putAsset(S.ns, asset);
        if (asBg && S.chat) {
          S.chat.backgroundAsset = asset.id;
          await saveChat();
          applyBackground();
        } else if (attachReply && S.chat) {
          sceneImgCache.set(asset.id, URL.createObjectURL(blob));
          await attachSceneToLastReply(S.chat.id, asset.id);
        }
        status.textContent = "Done.";
        toast(`${kind} generated.`, "ok");
        renderPanel();
        close();
      } catch (e) {
        status.textContent = "";
        toast("Image: " + api.featureNotice(e), "bad", 7000);
        goBtn.disabled = false;
      }
    });
  });
}

function autoImages() {
  const chat = S.chat;
  if (!chat || !imageGenAvailable()) return;
  const s = chat.settings;
  // Per-reply scene images supersede the every-N-turn auto scene (no double gen).
  if (s.imgAutoScene && !s.imgReplyScene && chat.turnsSinceCompact > 0 && chat.turnsSinceCompact % (s.imgAutoSceneEvery || 10) === 0) {
    queueAutoImage("scene", null, null, scenePrompt());
  }
}

async function queueAutoImage(kind, character, emotion, prompt) {
  const preset = M.IMAGE_PRESETS[kind];
  const s = S.chat.settings;
  const chatId = S.chat.id;
  const startedAt = Date.now();
  S.imgQueue = S.imgQueue.then(async () => {
    try {
      const blob = await M.generateImage({
        prompt: styledImgPrompt(prompt).slice(0, 6000), model: s.imgModel || "", steps: s.imgSteps || 8,
        width: preset.width, height: preset.height, seed: Math.floor(Math.random() * 2 ** 48),
      }, () => {}, ...imageGenArgs());
      const asset = {
        id: store.uid(), ns: S.ns, kind, chatId,
        characterId: character ? character.id : null, emotion: emotion || null,
        prompt, blob, createdAt: Date.now(),
      };
      await store.putAsset(S.ns, asset);
      // Scene images ride above the reply they illustrate (same as the
      // per-reply path); portraits/other kinds stay gallery-only.
      if (kind === "scene") {
        sceneImgCache.set(asset.id, URL.createObjectURL(blob));
        const c = S.chats.find((x) => x.id === chatId);
        const assts = c ? c.messages.filter((m) => m.role === "assistant" && m.kind !== "summary") : [];
        await attachSceneToReply(chatId, asset.id, startedAt, assts.length ? assts.length - 1 : null);
      }
      toast(`Auto ${kind} generated.`, "ok");
      renderPanel();
    } catch (e) {
      toast("Auto image: " + api.featureNotice(e), "warn");
    }
  });
}

// Auto avatar for a newly created character (manual save, Generate Character,
// auto-tracked cast introduction, card import) or persona (persona editor).
// Rides the same serialized image queue as every other generation; only fires
// when this key has ComfyUI access and the entity has no avatar. Never
// overwrites an avatar the user sets while the generation is queued.
function queueAutoAvatar(c, persona = false) {
  if (!imageGenAvailable() || !S.autoAvatar || !c || c.avatar) return;
  const s = S.chat ? S.chat.settings : {};
  const preset = M.IMAGE_PRESETS.portrait;
  const prompt = portraitPrompt(c, null);
  S.imgQueue = S.imgQueue.then(async () => {
    try {
      const blob = await M.generateImage({
        prompt: styledImgPrompt(prompt).slice(0, 6000), model: s.imgModel || "", steps: s.imgSteps || 8,
        width: preset.width, height: preset.height, seed: Math.floor(Math.random() * 2 ** 48),
      }, () => {}, ...imageGenArgs());
      await store.putAsset(S.ns, {
        id: store.uid(), ns: S.ns, kind: "portrait",
        chatId: S.chat ? S.chat.id : null, characterId: persona ? null : c.id, emotion: null,
        prompt, blob, createdAt: Date.now(),
      });
      const cur = (persona ? S.personas : S.characters).find((x) => x.id === c.id);
      if (!cur || cur.avatar) return; // deleted, or the user set one meanwhile
      // Match the upload paths: characters 512px, personas 256px.
      cur.avatar = await M.downscaleImage(blob, persona ? 256 : 512, 0.9);
      await store.put(persona ? "personas" : "characters", cur);
      renderAll();
      toast(`Avatar generated for ${cur.name}.`, "ok");
    } catch (e) {
      toast("Auto avatar: " + api.featureNotice(e), "warn");
    }
  });
}

// Manual avatar generation from the character / persona editor. Rides the
// serialized image queue like every other generation; the result lands in
// the editor's avatar preview (persisted on Save) and in the gallery.
// Unlike auto-avatar this replaces an existing avatar on demand. onDone
// receives the downscaled data-URL, or null on failure.
function queueEditorAvatar(entity, persona, onDone) {
  if (!imageGenAvailable()) {
    toast(imageBackend() === "runpod" ? "RunPod API key not set — add it in the Images panel." : "Image generation is not available (no backend selected / ComfyUI unavailable for your key).", "warn");
    onDone(null);
    return;
  }
  const s = S.chat ? S.chat.settings : {};
  const preset = M.IMAGE_PRESETS.portrait;
  const prompt = portraitPrompt(entity, null);
  S.imgQueue = S.imgQueue.then(async () => {
    try {
      const blob = await M.generateImage({
        prompt: styledImgPrompt(prompt).slice(0, 6000), model: s.imgModel || "", steps: s.imgSteps || 8,
        width: preset.width, height: preset.height, seed: Math.floor(Math.random() * 2 ** 48),
      }, () => {}, ...imageGenArgs());
      await store.putAsset(S.ns, {
        id: store.uid(), ns: S.ns, kind: "portrait",
        chatId: S.chat ? S.chat.id : null, characterId: persona ? null : entity.id, emotion: null,
        prompt, blob, createdAt: Date.now(),
      });
      const av = await M.downscaleImage(blob, persona ? 256 : 512, 0.9);
      toast(`Avatar generated for ${entity.name || (persona ? "persona" : "character")}.`, "ok");
      onDone(av);
    } catch (e) {
      toast("Avatar: " + api.featureNotice(e), "bad", 7000);
      onDone(null);
    }
  });
}

async function gallery() {
  const assets = (await store.allByNs("assets", S.ns)).sort((a, b) => b.createdAt - a.createdAt);
  const { root, close } = modal(
    `<h3>Image gallery</h3>
     <div class="gallery">${assets.length ? "" : '<div class="empty">No images yet.</div>'}</div>
     <div class="modal-actions"><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
  const g = root.querySelector(".gallery");
  for (const a of assets) {
    const url = a.blob ? URL.createObjectURL(a.blob) : "";
    const item = document.createElement("div");
    item.className = "gal-item";
    item.innerHTML = `<img src="${url}" alt="">
      <div class="gal-meta">${h(a.kind)}${a.emotion ? " · " + h(a.emotion) : ""} · ${fmtTime(a.createdAt)}</div>
      <div class="gal-actions">
        <button class="secondary small gal-bg">Set background</button>
        <button class="secondary small gal-dl">Download</button>
        <button class="secondary small gal-del">Delete</button>
      </div>`;
    item.querySelector(".gal-bg").addEventListener("click", async () => {
      if (!S.chat) return toast("Open a chat first.", "warn");
      S.chat.backgroundAsset = a.id;
      await saveChat();
      applyBackground();
      toast("Background set.", "ok");
    });
    item.querySelector(".gal-dl").addEventListener("click", () => download(`${a.kind}-${a.id.slice(0, 8)}.png`, a.blob));
    item.querySelector(".gal-del").addEventListener("click", async () => {
      await store.del("assets", a.id);
      if (S.chat && S.chat.backgroundAsset === a.id) { S.chat.backgroundAsset = null; await saveChat(); applyBackground(); }
      item.remove();
    });
    g.appendChild(item);
  }
}

// ---------------------------------------------------------------- logprobs

function logprobInspector(m) {
  const rows = (m.logprobs || []).slice(0, 2000).map((lp) => {
    const prob = Math.exp(lp.logprob);
    const alts = (lp.top_logprobs || [])
      .map((t) => `<span class="lp-alt" title="logprob ${t.logprob.toFixed(3)}">${h(t.token)} <span class="dim">${(Math.exp(t.logprob) * 100).toFixed(1)}%</span></span>`)
      .join("");
    return `<div class="lp-row"><span class="lp-tok">${h(lp.token)}</span>
      <span class="lp-bar"><span style="width:${Math.max(1, prob * 100).toFixed(1)}%"></span></span>
      <span class="lp-pct">${(prob * 100).toFixed(1)}%</span><span class="lp-alts">${alts}</span></div>`;
  }).join("");
  modal(
    `<h3>Token logprobs</h3><p class="dim small">${(m.logprobs || []).length} tokens. Server note: logprobs are returned on the single-job path only.</p>
     <div class="lp-list">${rows || '<div class="empty">No logprobs stored.</div>'}</div>
     <div class="modal-actions"><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
}

// ---------------------------------------------------------------- right panel

const PANEL_TABS = [
  ["scene", "Scene"], ["cast", "Cast"], ["rpg", "RPG"], ["isekai", "Isekai"], ["gamer", "Gamer"], ["reputation", "Reputation"], ["samplers", "Samplers"], ["rules", "Rules"], ["macros", "Macros"],
  ["lore", "Lore"], ["knowledge", "Knowledge"], ["images", "Images"], ["voice", "Voice"], ["provider", "Provider"], ["advanced", "Advanced"],
];

const ASSISTANT_PANEL_TABS = [
  ["system", "System"], ["knowledge", "Knowledge"], ["tools", "Tools"], ["files", "Files"], ["terminal", "Terminal"],
  ["browser", "Browser"], ["macros", "Macros"], ["samplers", "Samplers"], ["provider", "Provider"], ["advanced", "Advanced"],
];

// Agentic workspace: one cohesive "Agent" setup tab (endpoint + persona + tools
// + knowledge + rounds), a Subagents manager, then the shared tool/file panels.
const AGENTIC_PANEL_TABS = [
  ["agent", "Agent"], ["subagents", "Subagents"], ["tools", "Tools"], ["knowledge", "Knowledge"],
  ["files", "Files"], ["terminal", "Terminal"], ["browser", "Browser"], ["macros", "Macros"], ["samplers", "Samplers"], ["advanced", "Advanced"],
];

function renderPanel() {
  const tabs = isAgentic() ? AGENTIC_PANEL_TABS : isAssistant() ? ASSISTANT_PANEL_TABS : PANEL_TABS;
  if (!tabs.some(([id]) => id === S.panelTab)) S.panelTab = tabs[0][0];
  // Widen the right panel while a file is open in the viewer (code/HTML/MD
  // need room); reverts on directory browsing or any other tab.
  $("layout").classList.toggle("files-expanded", S.panelTab === "files" && !!S.files.file);
  const nav = $("panel-tabs");
  nav.innerHTML = tabs.map(([id, label]) =>
    `<button data-tab="${id}" class="${S.panelTab === id ? "active" : ""}">${label}</button>`
  ).join("");
  nav.querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => { S.panelTab = b.dataset.tab; renderPanel(); })
  );
  const body = $("panel-body");
  if (!S.chat) {
    body.innerHTML = `<div class="empty">Open or create a chat to configure it.</div>`;
    return;
  }
  const renderers = {
    scene: panelScene, cast: panelCast, rpg: panelRpg, isekai: panelIsekai, gamer: panelGamer, reputation: panelReputation, samplers: panelSamplers, rules: panelRules, macros: panelMacros,
    lore: panelLore, knowledge: panelKnowledge, images: panelImages, voice: panelVoice, provider: panelProvider,
    advanced: panelAdvanced, system: panelSystem, tools: panelTools, files: panelFiles,
    agent: panelAgent, subagents: panelSubagents, terminal: panelTerminal, browser: panelBrowser,
  };
  body.innerHTML = renderers[S.panelTab]();
  bindPanel(body);
  mountTerminal();
  syncTerminalActivity();
}

// ---------------------------------------------------------------- panel resize / pop-out
// The right panel can be resized (drag its left edge), collapsed, or popped out
// into a floating window that is moved by dragging its toolbar. Width, popped
// state and floating position persist per browser (localStorage).
const LS_PANEL_W = "rpchat.panel.w", LS_PANEL_POP = "rpchat.panel.pop", LS_PANEL_POS = "rpchat.panel.pos";
const PANEL_MIN_W = 280, PANEL_MAX_W = 900;

function lsGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); } catch { /* blocked */ } }

function applyPanelWidth(w) {
  const cw = Math.max(PANEL_MIN_W, Math.min(PANEL_MAX_W, Math.round(w)));
  $("layout").style.setProperty("--panel-w", cw + "px");
  return cw;
}

function setPanelPopped(pop, persist = true) {
  const panel = $("panel"), layout = $("layout");
  panel.classList.toggle("floating", pop);
  layout.classList.toggle("panel-popped", pop);
  const btn = $("panel-pop");
  if (btn) { btn.textContent = pop ? "⧉" : "⧉"; btn.title = pop ? "Dock the panel back" : "Pop out into a floating window"; btn.classList.toggle("active", pop); }
  if (pop) {
    let pos = null; try { pos = JSON.parse(lsGet(LS_PANEL_POS) || "null"); } catch { /* ignore */ }
    const w = panel.offsetWidth || 380;
    const x = pos && Number.isFinite(pos.x) ? pos.x : Math.max(20, window.innerWidth - w - 40);
    const y = pos && Number.isFinite(pos.y) ? pos.y : 80;
    placePanel(x, y);
  }
  if (persist) lsSet(LS_PANEL_POP, pop ? "1" : "0");
}

function placePanel(x, y) {
  const panel = $("panel");
  const w = panel.offsetWidth || 380, h = panel.offsetHeight || 400;
  const cx = Math.max(0, Math.min(window.innerWidth - 60, x));
  const cy = Math.max(0, Math.min(window.innerHeight - 40, y));
  panel.style.left = cx + "px";
  panel.style.top = cy + "px";
  lsSet(LS_PANEL_POS, JSON.stringify({ x: cx, y: cy }));
}

function initPanelControls() {
  const panel = $("panel"), layout = $("layout");
  applyPanelWidth(parseInt(lsGet(LS_PANEL_W) || "350", 10) || 350);
  setPanelPopped(lsGet(LS_PANEL_POP) === "1", false);

  // Resize by dragging the left-edge grip (docked or floating).
  const grip = $("panel-resize");
  grip.addEventListener("mousedown", (e) => {
    e.preventDefault();
    const startX = e.clientX, startW = panel.getBoundingClientRect().width;
    grip.classList.add("active"); document.body.classList.add("panel-resizing");
    const move = (ev) => applyPanelWidth(startW + (startX - ev.clientX));
    const up = () => {
      document.removeEventListener("mousemove", move); document.removeEventListener("mouseup", up);
      grip.classList.remove("active"); document.body.classList.remove("panel-resizing");
      lsSet(LS_PANEL_W, String(parseInt(getComputedStyle(layout).getPropertyValue("--panel-w"), 10) || 350));
    };
    document.addEventListener("mousemove", move); document.addEventListener("mouseup", up);
  });

  // Pop out / dock.
  $("panel-pop").addEventListener("click", () => {
    setPanelPopped(!panel.classList.contains("floating"));
  });

  // Collapse / expand ("reduce").
  $("panel-min").addEventListener("click", () => {
    const min = panel.classList.toggle("minimized");
    $("panel-min").textContent = min ? "▸" : "▾";
    $("panel-min").title = min ? "Expand the panel" : "Collapse the panel";
  });

  // Move the floating window by dragging its toolbar (grip).
  $("panel-tools").addEventListener("mousedown", (e) => {
    if (!panel.classList.contains("floating")) return;
    if (e.target.closest("button")) return;
    e.preventDefault();
    const rect = panel.getBoundingClientRect();
    const dx = e.clientX - rect.left, dy = e.clientY - rect.top;
    document.body.classList.add("panel-dragging");
    const move = (ev) => {
      panel.style.left = Math.max(0, Math.min(window.innerWidth - 60, ev.clientX - dx)) + "px";
      panel.style.top = Math.max(0, Math.min(window.innerHeight - 40, ev.clientY - dy)) + "px";
    };
    const up = () => {
      document.removeEventListener("mousemove", move); document.removeEventListener("mouseup", up);
      document.body.classList.remove("panel-dragging");
      lsSet(LS_PANEL_POS, JSON.stringify({ x: parseInt(panel.style.left, 10) || 0, y: parseInt(panel.style.top, 10) || 0 }));
    };
    document.addEventListener("mousemove", move); document.addEventListener("mouseup", up);
  });

  // Keep the floating window on-screen when the viewport shrinks.
  window.addEventListener("resize", () => {
    if (panel.classList.contains("floating")) placePanel(parseInt(panel.style.left, 10) || 0, parseInt(panel.style.top, 10) || 0);
  });
}

// Agentic "Agent" tab — one cohesive setup surface: endpoint/model, persona,
// tools + delegation, knowledge and compaction. Reuses the Provider/System
// markup (and their bindPanel handlers) so nothing is wired twice.
function panelAgent() {
  const s = S.chat.settings;
  const activeSubs = S.subagents.filter((x) => x.enabled !== false).length;
  const mcpCount = S.mcpServers.filter((x) => x.enabled !== false).length;
  return `
    <div class="agent-setup">
    <h4>🧠 Model &amp; endpoint</h4>
    ${panelProvider()}
    <h4>🎭 Persona / system prompt</h4>
    ${panelSystem()}
    <h4>🔧 Tools &amp; delegation</h4>
    <label class="check"><input type="checkbox" data-set="useTools" ${s.useTools !== false ? "checked" : ""}> Use tools in this run (MCP + subagents)</label>
    <div class="grid2">
      <div><label>Max tool rounds per reply</label><input type="number" data-set="toolRounds" data-num="1" min="0" max="${A.MAX_TOOL_ROUNDS}" value="${s.toolRounds ?? A.DEFAULT_TOOL_ROUNDS}"></div>
      <div><label>Active subagents</label><input value="${activeSubs} enabled · ${mcpCount} MCP server${mcpCount === 1 ? "" : "s"}" disabled></div>
    </div>
    <label class="check"><input type="checkbox" data-set="useSubagents" ${s.useSubagents !== false ? "checked" : ""}> Allow delegation to subagents</label>
    <label class="check"><input type="checkbox" data-set="toolImagesToModel" ${s.toolImagesToModel ? "checked" : ""}> Send tool-result images to the model (vision)</label>
    <div class="row wrap">
      <button class="secondary small" id="agent-goto-subs">🤖 Manage subagents</button>
      <button class="secondary small" id="agent-goto-tools">🔌 Manage MCP servers</button>
    </div>
    <p class="dim small">Each round = one model reply + its tool calls. Subagents are specialists on BeaverNet / a Custom OpenAI server; the model delegates to them via injected tools. MCP tools run on the local server.</p>
    <h4>📚 Knowledge</h4>
    <label class="check"><input type="checkbox" data-set="kbSemantic" ${s.kbSemantic !== false ? "checked" : ""}> Semantic retrieval from the coding library</label>
    <div class="grid2">
      <div><label>Excerpts (top K)</label><input type="number" data-set="kbTopK" data-num="1" min="1" max="12" value="${s.kbTopK || 4}"></div>
      <div><label>Budget (tokens)</label><input type="number" data-set="kbBudget" data-num="1" min="200" max="8000" value="${s.kbBudget || 2000}"></div>
    </div>
    </div>`;
}

// Agentic Subagents tab — manage delegatable specialists. Each enabled
// subagent injects a delegate tool into the main model's toolset.
function panelSubagents() {
  const rows = S.subagents.map(subagentRow).join("");
  return `
    <h4>Subagents</h4>
    <p class="dim small">Specialist agents the main model can delegate to. Each enabled subagent becomes a tool (<span class="mono">subagent__name</span>) the model calls with a task; the browser runs it on its endpoint and returns the answer. <strong>Single-shot</strong> = one reply; <strong>Agentic</strong> = its own MCP tool loop. Configs live only in this browser.</p>
    ${rows || '<div class="empty">No subagents yet — add a specialist to let the agent delegate.</div>'}
    <div class="row wrap">
      <button class="secondary small" id="sub-add">+ Add subagent</button>
      <button class="secondary small" id="sub-example-coding" title="Add a ready-made agentic coding specialist (edit it afterwards)">💻 Coding specialist example</button>
    </div>`;
}

function subagentRow(sub) {
  const ep = sub.endpoint === "custom" ? (sub.url || "Custom API") : "BeaverNet";
  const modeBadge = sub.mode === "agentic"
    ? `<span class="badge on" title="Runs its own MCP tool loop">agentic · ${sub.rounds ?? SUB.DEFAULT_SUBAGENT_ROUNDS} rounds</span>`
    : `<span class="badge off" title="One remote reply">single-shot</span>`;
  return `<div class="mcp-row" data-id="${sub.id}">
    <div class="mcp-main">
      <div class="mcp-name">${h(sub.name)} ${modeBadge}</div>
      <div class="mcp-url mono small dim" title="${h(ep)}">${h(ep)}${sub.model ? " · " + h(sub.model) : ""}</div>
      ${sub.description ? `<div class="dim small">${h(sub.description.slice(0, 140))}</div>` : ""}
    </div>
    <div class="mcp-btns">
      <label class="check" title="Inject this subagent's delegate tool"><input type="checkbox" data-sub-enable="${sub.id}" ${sub.enabled !== false ? "checked" : ""}></label>
      <button class="icon-btn sub-edit" data-id="${sub.id}" title="Edit">✎</button>
      <button class="icon-btn sub-del" data-id="${sub.id}" title="Remove">🗑</button>
    </div>
  </div>`;
}

function subagentDialog(existing) {
  const sub = existing || SUB.newSubagentRecord({});
  const { root, close } = modal(
    `<h3>${existing ? "Edit" : "Add"} subagent</h3>
     <label>Name</label><input id="sub-name" maxlength="40" value="${h(sub.name)}" placeholder="e.g. Researcher">
     <label>What it does (shown to the main model as the tool description)</label>
     <input id="sub-desc" maxlength="200" value="${h(sub.description)}" placeholder="e.g. Searches the web and summarizes findings">
     <label>System prompt (its specialist persona)</label>
     <textarea id="sub-sys" rows="5" placeholder="Leave empty for the built-in specialist prompt.">${h(sub.systemPrompt)}</textarea>
     <label>Behavior</label>
     <select id="sub-mode">
       <option value="single" ${sub.mode !== "agentic" ? "selected" : ""}>Single-shot — one remote reply</option>
       <option value="agentic" ${sub.mode === "agentic" ? "selected" : ""}>Agentic — its own MCP tool loop</option>
     </select>
     <div id="sub-rounds-wrap" ${sub.mode === "agentic" ? "" : "hidden"}>
       <label>Max tool rounds</label><input id="sub-rounds" type="number" min="0" max="${SUB.MAX_SUBAGENT_ROUNDS}" value="${sub.rounds ?? SUB.DEFAULT_SUBAGENT_ROUNDS}">
     </div>
     <label>Endpoint</label>
     <select id="sub-endpoint">
       <option value="bnet" ${sub.endpoint !== "custom" ? "selected" : ""}>BeaverNet</option>
       <option value="custom" ${sub.endpoint === "custom" ? "selected" : ""}>Custom OpenAI server</option>
     </select>
     <div id="sub-bnet-wrap" ${sub.endpoint === "custom" ? "hidden" : ""}>
       <label>BeaverNet API key (bn-…)</label>
       <input id="sub-bnkey" type="password" value="${h(sub.endpoint !== "custom" ? (sub.key || (S.bnet && S.bnet.key) || "") : "")}" placeholder="blank = your logged-in BeaverNet key">
       <label>Model (auto-detected from BeaverNet)</label>
       <select id="sub-bnmodel"><option value="beaverlite">Automatic (beaverlite)</option></select>
       <div class="row"><button class="secondary small" id="sub-bnrefresh" type="button">↻ Refresh models</button><span class="dim small" id="sub-bnstatus"></span></div>
     </div>
     <div id="sub-custom-wrap" ${sub.endpoint === "custom" ? "" : "hidden"}>
       <label>Base URL</label><input id="sub-url" value="${h(sub.url)}" placeholder="https://your-host/v1">
       <label>API key</label><input id="sub-key" type="password" value="${h(sub.endpoint === "custom" ? sub.key : "")}" placeholder="your API key">
     </div>
     <label id="sub-model-label">${sub.endpoint === "custom" ? "Model" : "Custom model or pool (optional — overrides the dropdown)"}</label>
     <input id="sub-model" value="${h(sub.model)}" placeholder="${sub.endpoint === "custom" ? "model id" : "provider/model or @pool"}">
     <div class="msg" id="sub-status"></div>
     <div class="modal-actions">
       <span class="spacer"></span>
       <button class="secondary" data-close>Cancel</button>
       <button class="primary" id="sub-save">${existing ? "Save" : "Add"}</button>
     </div>`,
    { wide: true }
  );
  const modeSel = root.querySelector("#sub-mode");
  const epSel = root.querySelector("#sub-endpoint");
  const bnKeyInp = root.querySelector("#sub-bnkey");
  const bnModelSel = root.querySelector("#sub-bnmodel");
  const bnStatus = root.querySelector("#sub-bnstatus");
  const modelLabel = root.querySelector("#sub-model-label");
  modeSel.addEventListener("change", () => { root.querySelector("#sub-rounds-wrap").hidden = modeSel.value !== "agentic"; });
  // Auto-detect BeaverNet models for the entered key (or the logged-in one).
  let bnLoading = false;
  async function loadBnModels() {
    if (bnLoading) return;
    bnLoading = true;
    bnStatus.textContent = "Loading models…";
    const key = bnKeyInp.value.trim() || (S.bnet && S.bnet.key) || "";
    const prev = bnModelSel.value;
    try {
      const list = await api.bnetModels(key);
      const seen = new Set();
      const opts = [];
      for (const m of list || []) {
        if (!m || !m.id || seen.has(m.id) || m.is_alias) continue;
        seen.add(m.id);
        opts.push(m);
      }
      opts.sort((a, z) => (a.is_pool ? 0 : 1) - (z.is_pool ? 0 : 1) || String(a.id).localeCompare(String(z.id)));
      bnModelSel.textContent = "";
      const auto = document.createElement("option");
      auto.value = "beaverlite"; auto.textContent = "Automatic (beaverlite)";
      bnModelSel.appendChild(auto);
      for (const m of opts) {
        const o = document.createElement("option");
        o.value = m.id;
        const cl = m.limits && m.limits.context_length;
        o.textContent = m.id + (m.is_pool ? " (pool)" : "") + (cl ? " — ctx " + cl : "");
        bnModelSel.appendChild(o);
      }
      const want = (existing && existing.endpoint !== "custom" && existing.model) ? existing.model : prev;
      if (want && [...bnModelSel.options].some((o) => o.value === want)) bnModelSel.value = want;
      bnStatus.textContent = `${opts.length} models`;
    } catch (e) {
      bnStatus.textContent = "Model list failed: " + api.featureNotice(e);
    }
    bnLoading = false;
  }
  function syncEndpoint() {
    const custom = epSel.value === "custom";
    root.querySelector("#sub-custom-wrap").hidden = !custom;
    root.querySelector("#sub-bnet-wrap").hidden = custom;
    modelLabel.textContent = custom ? "Model" : "Custom model or pool (optional — overrides the dropdown)";
    if (!custom) loadBnModels();
  }
  epSel.addEventListener("change", syncEndpoint);
  root.querySelector("#sub-bnrefresh").addEventListener("click", loadBnModels);
  bnKeyInp.addEventListener("change", loadBnModels);
  if (sub.endpoint !== "custom") loadBnModels();
  root.querySelector("#sub-save").addEventListener("click", async () => {
    const name = root.querySelector("#sub-name").value.trim() || "Subagent";
    const endpoint = epSel.value;
    const url = root.querySelector("#sub-url").value.trim();
    if (endpoint === "custom" && !/^https?:\/\//i.test(url)) {
      const st = root.querySelector("#sub-status");
      st.textContent = "Custom endpoint needs an http or https base URL."; st.className = "msg bad";
      return;
    }
    const override = root.querySelector("#sub-model").value.trim();
    const model = endpoint === "custom"
      ? override
      : (override || (bnModelSel.value !== "beaverlite" ? bnModelSel.value : ""));
    const fields = {
      name,
      description: root.querySelector("#sub-desc").value.trim(),
      systemPrompt: root.querySelector("#sub-sys").value,
      mode: modeSel.value,
      rounds: parseInt(root.querySelector("#sub-rounds").value, 10),
      endpoint,
      url,
      key: endpoint === "custom" ? root.querySelector("#sub-key").value.trim() : bnKeyInp.value.trim(),
      model,
    };
    if (existing) Object.assign(existing, fields, { rounds: SUB.newSubagentRecord(fields).rounds });
    else S.subagents.push(SUB.newSubagentRecord(fields));
    await saveSubagents();
    close();
    renderPanel();
    toast(existing ? "Subagent saved." : `Subagent "${name}" added — its delegate tool is now available.`, "ok");
  });
}

function panelSystem() {
  const preset = S.chat.systemPrompt === A.CODING_ASSISTANT_SYSTEM ? "coding" : "general";
  return `
    <h4>System prompt</h4>
    <div class="row wrap">
      <select id="sys-preset" title="Prompt preset">
        <option value="general" ${preset === "general" ? "selected" : ""}>General (built-in)</option>
        <option value="coding" ${preset === "coding" ? "selected" : ""}>Coding (Open-Terminal)</option>
      </select>
      <button class="secondary small" id="sys-preset-apply">Apply preset</button>
    </div>
    <textarea data-set="systemPrompt" rows="12" placeholder="${h(A.DEFAULT_ASSISTANT_SYSTEM)}">${h(S.chat.systemPrompt || "")}</textarea>
    <button class="secondary small" id="sys-reset">Reset to built-in prompt</button>
    <p class="dim small">Empty = the built-in assistant prompt (markdown answers, tool use when available). The Coding preset targets an Open-Terminal MCP server (inspect → edit → run → verify). Editing the system prompt re-prefills the conversation once.</p>
    <h4>Compaction</h4>
    <div class="grid2">
      <div><label>Trigger at % of context</label><input type="number" data-set="compactThreshold" data-num="1" min="50" max="95" value="${Math.round((S.chat.settings.compactThreshold || 0.85) * 100)}"></div>
      <div><label>Keep last N messages</label><input type="number" data-set="compactKeep" data-num="1" min="2" max="50" value="${S.chat.settings.compactKeep || 8}"></div>
    </div>
    <button class="primary small" id="compact-now">Compact now</button>
    <p class="dim small">Guards: ≥10 messages, ≥2000 new tokens since last compaction, 10-min cooldown, confirmation required.</p>`;
}

function mcpServerRow(srv) {
  const entry = S.mcpTools[srv.id];
  const count = entry && Array.isArray(entry.tools) ? entry.tools.length : null;
  const status = entry && entry.error
    ? `<span class="mcp-status bad" title="${h(entry.error)}">✗ ${h(entry.error.slice(0, 60))}</span>`
    : count !== null
      ? `<span class="mcp-status ok">✓ ${count} tool${count === 1 ? "" : "s"}</span>`
      : `<span class="mcp-status dim">not tested</span>`;
  const toolList = entry && entry.tools && entry.tools.length
    ? `<details class="mcp-tools"><summary>Tools (${entry.tools.length})</summary><ul>${
        entry.tools.map((t) => `<li><span class="mono small">${h(t.name)}</span>${t.description ? ` <span class="dim small">— ${h(String(t.description).slice(0, 120))}</span>` : ""}</li>`).join("")
      }</ul></details>`
    : "";
  const rest = A.isRestServer(srv);
  const kindBadge = rest
    ? `<span class="mcp-kind rest" title="Open-Terminal, browser-direct REST + WebSocket">REST</span>`
    : `<span class="mcp-kind mcp" title="MCP server proxied by the TabbyAPI bridge">MCP</span>`;
  const testOk = rest || mcpAvailable();
  return `<div class="mcp-row" data-id="${srv.id}">
    <div class="mcp-main">
      <div class="mcp-name">${h(srv.name)} ${kindBadge} ${status}</div>
      <div class="mcp-url mono small dim" title="${h(srv.url)}">${h(srv.url)}</div>
      ${toolList}
    </div>
    <div class="mcp-btns">
      <label class="check" title="Use this server's tools in assistant chats"><input type="checkbox" data-mcp-enable="${srv.id}" ${srv.enabled !== false ? "checked" : ""}></label>
      <button class="icon-btn mcp-test" data-id="${srv.id}" ${testOk ? "" : "disabled"} title="${testOk ? "Test connection / refresh tools" : "MCP needs a TabbyAPI login with MCP access (allow_mcp)"}">🔌</button>
      <button class="icon-btn mcp-edit" data-id="${srv.id}" title="Edit">✎</button>
      <button class="icon-btn mcp-del" data-id="${srv.id}" title="Remove">🗑</button>
    </div>
  </div>`;
}

function panelTools() {
  const s = S.chat.settings;
  const rows = S.mcpServers.map(mcpServerRow).join("");
  const gateNote = !mcpAvailable()
    ? (remoteOnly()
        ? `<p class="cast-warning">MCP tools need the built-in TabbyAPI server (${S.customOnly ? "Custom API" : "BeaverNet-only"} mode is text chat).</p>`
        : S.feat && !S.feat.mcp
          ? `<p class="cast-warning">The MCP bridge is disabled on this server (mcp.enable).</p>`
          : `<p class="cast-warning">Your key lacks MCP access — an admin can grant it on the console's Keys tab (MCP column).</p>`)
    : "";
  const bnetNote = remoteActive() && mcpAvailable()
    ? `<p class="dim small">${h(remoteLabel())} is the active chat endpoint — tools run only on the local server. Switch the Provider tab to Local to use them.</p>`
    : "";
  return `
    <h4>Servers</h4>
    <p class="dim small">Connect tool servers for the assistant. <strong>Open-Terminal (REST + WebSocket)</strong> is browser-direct — one server, live terminal, files and browser; the operator allowlists this origin (CORS). <strong>MCP</strong> servers (Streamable HTTP or legacy SSE) are proxied by this server. Configs live only in this browser.</p>
    ${gateNote}${bnetNote}
    ${rows || '<div class="empty">No servers yet.</div>'}
    <button class="secondary small" id="mcp-add">+ Add server</button>
    <h4>Agent</h4>
    <label class="check"><input type="checkbox" data-set="useTools" ${s.useTools !== false ? "checked" : ""}> Use tools in this chat</label>
    <div class="grid2">
      <div><label>Max tool rounds per reply</label><input type="number" data-set="toolRounds" data-num="1" min="0" max="${A.MAX_TOOL_ROUNDS}" value="${s.toolRounds ?? A.DEFAULT_TOOL_ROUNDS}"></div>
    </div>
    <p class="dim small">Each round = one model reply + its tool calls. 0 = tools listed but the loop stops after the first call batch. The Stop button cancels generation and pending calls.</p>
    <label class="check"><input type="checkbox" data-set="toolImagesToModel" ${s.toolImagesToModel ? "checked" : ""}> Send tool-result images to the model (vision)</label>
    <p class="dim small">Off by default: you see screenshots/images in the tool cards, the model only gets a text placeholder. When on, tool images enter the prompt so the model can act on them — needs a vision model on the local server${S.feat && !S.feat.vision ? " (none loaded right now)" : ""}, uses context, and counts against the server's per-prompt image limit.</p>`;
}

function mcpServerDialog(existing) {
  const srv = existing || { name: "", url: "", headers: {}, kind: "mcp" };
  const startKind = A.isRestServer(srv) ? "rest" : "mcp";
  const { root, close } = modal(
    `<h3>${existing ? "Edit" : "Add"} server</h3>
     <label>Connection</label>
     <select id="mcp-kind">
       <option value="rest">Open-Terminal (REST + WebSocket)</option>
       <option value="mcp">MCP server (via TabbyAPI bridge)</option>
     </select>
     <label>Name</label><input id="mcp-name" maxlength="60" value="${h(srv.name)}" placeholder="e.g. Open Terminal">
     <label id="mcp-url-label">URL</label><input id="mcp-url" maxlength="2048" value="${h(srv.url)}" placeholder="">
     <div id="mcp-rest-fields">
       <label>API key</label><input id="mcp-key" maxlength="512" value="${h(OT.bearerFromHeaders(srv.headers))}" placeholder="Open-Terminal API key" spellcheck="false" autocomplete="off">
       <p class="dim small">Browser-direct: the chat calls Open-Terminal's REST API and terminal WebSocket directly (one server, default port 8000). The key stays in this browser. The server must allow this origin via <span class="mono">OPEN_TERMINAL_CORS_ALLOWED_ORIGINS</span>; an HTTPS page needs an HTTPS Open-Terminal.</p>
     </div>
     <div id="mcp-mcp-fields">
       <label>Headers (one per line, "Name: value")</label>
       <textarea id="mcp-headers" rows="3" placeholder="Authorization: Bearer …">${h(A.headersToText(srv.headers))}</textarea>
       <p class="dim small">Proxied by this server (needs a TabbyAPI login with MCP access). Testing never runs through BeaverNet/Custom API.</p>
     </div>
     <div class="msg" id="mcp-test-status"></div>
     <div class="modal-actions">
       <button class="secondary" id="mcp-test-btn">Test connection</button>
       <span class="spacer"></span>
       <button class="secondary" data-close>Cancel</button>
       <button class="primary" id="mcp-save">${existing ? "Save" : "Add"}</button>
     </div>`,
    { wide: true }
  );
  const kindSel = root.querySelector("#mcp-kind");
  kindSel.value = startKind;
  const urlInput = root.querySelector("#mcp-url");
  const urlLabel = root.querySelector("#mcp-url-label");
  const restFields = root.querySelector("#mcp-rest-fields");
  const mcpFields = root.querySelector("#mcp-mcp-fields");
  const testBtn = root.querySelector("#mcp-test-btn");
  const applyKind = () => {
    const rest = kindSel.value === "rest";
    restFields.style.display = rest ? "" : "none";
    mcpFields.style.display = rest ? "none" : "";
    urlLabel.textContent = rest ? "REST base URL" : "URL (Streamable HTTP or SSE endpoint)";
    urlInput.placeholder = rest ? "http://127.0.0.1:8000" : "http://127.0.0.1:8001/mcp";
    testBtn.disabled = !rest && !mcpAvailable();
    testBtn.title = !rest && !mcpAvailable() ? "MCP testing needs a TabbyAPI login with MCP access (allow_mcp)" : "";
  };
  kindSel.addEventListener("change", applyKind);
  applyKind();
  const readForm = () => {
    const kind = kindSel.value === "rest" ? "rest" : "mcp";
    let headers;
    if (kind === "rest") {
      const key = root.querySelector("#mcp-key").value.trim();
      headers = key ? { Authorization: "Bearer " + key } : {};
    } else {
      headers = A.parseHeaders(root.querySelector("#mcp-headers").value);
    }
    return {
      name: root.querySelector("#mcp-name").value.trim() || (kind === "rest" ? "Open Terminal" : "MCP server"),
      url: urlInput.value.trim(),
      headers,
      kind,
    };
  };
  const setStatus = (text, ok) => {
    const el = root.querySelector("#mcp-test-status");
    el.textContent = text;
    el.className = "msg " + (ok ? "ok" : "bad");
  };
  // Discover tools over the right transport; returns {count, info, tools, ops}.
  const testServer = async (f) => {
    if (f.kind === "rest") {
      const res = await api.otTools(f.url, OT.bearerFromHeaders(f.headers));
      return { count: res.tools.length, info: "Open-Terminal REST", tools: res.tools, ops: res.ops };
    }
    const res = await api.mcpTest(f.url, f.headers);
    const info = res.serverInfo ? `${res.serverInfo.name || "server"}${res.serverInfo.version ? " " + res.serverInfo.version : ""}` : "server";
    return { count: (res.tools || []).length, info: `${info}, ${res.transport}`, tools: res.tools || [] };
  };
  testBtn.addEventListener("click", async () => {
    const f = readForm();
    if (!f.url) { setStatus("Enter a URL first.", false); return; }
    setStatus("Connecting…", true);
    try {
      const r = await testServer(f);
      setStatus(`✓ Connected (${r.info}) — ${r.count} tools.`, true);
      if (existing) S.mcpTools[existing.id] = { tools: r.tools, ops: r.ops, ts: Date.now() };
    } catch (e) {
      setStatus(api.featureNotice(e), false);
    }
  });
  root.querySelector("#mcp-save").addEventListener("click", async () => {
    const f = readForm();
    if (!f.url || !/^https?:\/\//i.test(f.url)) { setStatus("URL must be an http or https address.", false); return; }
    if (existing) {
      Object.assign(existing, f);
      delete S.mcpTools[existing.id];
    } else {
      S.mcpServers.push(A.newServerRecord(f));
    }
    await saveMcpServers();
    close();
    renderPanel();
    toast(existing ? "Server saved." : "Server added — testing…", "ok");
    if (!existing) {
      const rec = S.mcpServers[S.mcpServers.length - 1];
      try {
        const r = await testServer(rec);
        S.mcpTools[rec.id] = { tools: r.tools, ops: r.ops, ts: Date.now() };
        toast(`"${rec.name}": ${r.count} tools available.`, "ok");
      } catch (e) {
        S.mcpTools[rec.id] = { tools: [], ts: Date.now(), error: api.featureNotice(e) };
        toast(`"${rec.name}": ${api.featureNotice(e)}`, "warn", 6000);
      }
      if (S.panelTab === "tools") renderPanel();
    }
  });
}

// ---------------------------------------------------------------- file viewer
// Assistant Files panel: browse + view files on a connected MCP server that
// exposes Open-Terminal-style file tools (list_files / read_file). Read-only;
// display_file tool calls and read_file tool cards open files here too.

function fileServer() {
  return eligibleServers().find((s) => s.id === S.files.serverId) || null;
}

// Whether the browsed server exposes write_file (gates the Files editor).
function fileWriteSupport() {
  const srv = fileServer();
  const entry = srv && S.mcpTools[srv.id];
  const tools = entry && Array.isArray(entry.tools) ? entry.tools : [];
  return tools.some((t) => t && t.name === "write_file");
}

function fileCrumbsHtml(path) {
  if (!path || path === "." || !path.startsWith("/")) return "";
  const parts = path.split("/").filter(Boolean);
  let acc = "";
  const chips = parts.map((p) => {
    acc += "/" + p;
    return `<button class="file-crumb" data-path="${h(acc)}">${h(p)}</button>`;
  });
  return `<div class="file-crumbs"><button class="file-crumb" data-path="/">/</button>${chips.join('<span class="dim">/</span>')}</div>`;
}

function fileViewHtml(f) {
  const name = f.path.split("/").pop() || f.path;
  const lang = A.langForPath(f.path);
  const isMd = lang === "markdown";
  const isHtml = /\.(html?|xhtml)$/i.test(name);
  const canPreview = isMd || isHtml;
  const editing = S.files.editing;
  const actions = [];
  if (editing) {
    actions.push(`<button class="primary small" id="files-save">Save</button>`);
    actions.push(`<button class="secondary small" id="files-cancel">Cancel</button>`);
  } else {
    if (canPreview) actions.push(`<button class="secondary small" id="files-md">${S.files.mdPreview ? "Source" : "Preview"}</button>`);
    if (fileWriteSupport() && !(f.images && f.images.length)) actions.push(`<button class="secondary small" id="files-edit">✎ Edit</button>`);
    if (f.text) {
      actions.push(`<button class="secondary small" id="files-copy">⧉ Copy</button>`);
      actions.push(`<button class="secondary small" id="files-dl">⬇ Download</button>`);
    }
  }
  let body;
  if (editing) {
    body = `<textarea id="files-edit-area" class="kbv-edit" spellcheck="false">${h(f.text || "")}</textarea>`;
  } else if (f.images && f.images.length) {
    body = `<div class="file-imgs">${f.images.map((u) => `<img src="${h(u)}" alt="${h(name)}" title="Click to enlarge">`).join("")}</div>`;
  } else if (!f.text) {
    body = `<div class="empty">(empty file)</div>`;
  } else if (canPreview && S.files.mdPreview) {
    // HTML renders in a fully sandboxed iframe (no scripts, forms, popups or
    // navigation; opaque origin) — previewing server files must not run code.
    body = isHtml
      ? `<iframe class="file-html" sandbox srcdoc="${h(f.text)}"></iframe>
         <p class="dim small">HTML preview — scripts, forms and navigation are disabled.</p>`
      : `<div class="md md-assistant file-md">${mdAssistant(f.text)}</div>`;
  } else {
    const lines = f.text.split("\n");
    if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
    const shown = Math.min(S.files.shown, lines.length);
    const chunk = lines.slice(0, shown).join("\n");
    const gutter = Array.from({ length: shown }, (_, i) => i + 1).join("\n");
    body = `<div class="file-code-wrap"><pre class="file-gutter">${gutter}</pre><pre class="file-code"><code>${highlight(chunk, lang)}</code></pre></div>`;
    if (lines.length > shown) {
      body += `<div class="file-pager dim small">Showing ${shown.toLocaleString()} of ${lines.length.toLocaleString()} lines
        <button class="secondary small" id="files-more">Show next ${Math.min(A.FILE_PAGE_LINES, lines.length - shown).toLocaleString()}</button>
        <button class="secondary small" id="files-all">Show all</button></div>`;
    }
  }
  const meta = f.images && f.images.length ? "image"
    : f.text ? `${f.totalLines.toLocaleString()} lines · ${A.fmtSize(f.text.length)}` : "";
  return `
    <div class="file-toolbar">
      <button class="secondary small" id="files-back">← Back</button>
      <span class="file-title mono small" title="${h(f.path)}">${h(name)}</span>
      <span class="dim small">${h(meta)}</span>
      <span class="spacer"></span>
      ${actions.join("")}
    </div>
    ${fileCrumbsHtml(f.path)}
    ${body}`;
}

function panelFiles() {
  const f = S.files;
  const servers = eligibleServers();
  if (!servers.length) {
    const hasMcp = S.mcpServers.some((s) => s.enabled !== false && !A.isRestServer(s));
    return `<h4>Files</h4>${hasMcp ? mcpGateNote("The file viewer") : ""}<div class="empty">No servers connected.</div>
      <p class="dim small">Add an Open-Terminal server in the Tools tab — its files become browsable here.</p>
      <button class="secondary small" id="files-goto-tools">Open Tools tab</button>`;
  }
  if (!f.serverId || !servers.some((s) => s.id === f.serverId)) f.serverId = servers[0].id;
  const srv = fileServer();
  const sup = A.fileToolSupport((S.mcpTools[srv.id] || {}).tools || []);
  const canMutate = sup.run;   // rename / delete / mkdir via run_command
  const canWrite = sup.write;  // new empty file via write_file
  const opts = servers.map((s) => `<option value="${s.id}" ${s.id === f.serverId ? "selected" : ""}>${h(s.name)}</option>`).join("");
  const curPath = f.file ? f.file.path : f.dir ? f.dir.dir : f.path;
  let body;
  if (f.loading) body = `<div class="empty">Loading…</div>`;
  else if (f.error) body = `<div class="cast-warning">${h(f.error)}</div>`;
  else if (f.file) body = fileViewHtml(f.file);
  else if (f.dir) {
    const rows = f.dir.entries.map((e) => {
      const icon = e.type === "directory" ? "📁" : A.isImagePath(e.name) ? "🖼" : "📄";
      const full = A.joinPath(f.dir.dir, e.name);
      const acts = canMutate
        ? `<span class="file-acts">
            <button class="icon-btn file-rename" data-path="${h(full)}" data-name="${h(e.name)}" data-type="${e.type}" title="Rename / move">✎</button>
            <button class="icon-btn file-del" data-path="${h(full)}" data-name="${h(e.name)}" data-type="${e.type}" title="Delete">🗑</button>
          </span>`
        : "";
      return `<div class="file-row" data-path="${h(full)}" data-type="${e.type}" title="${h(full)}">
        <span class="file-icon">${icon}</span>
        <span class="file-name">${h(e.name)}${e.type === "directory" ? "/" : ""}</span>
        <span class="file-size dim small">${e.type === "directory" ? "" : h(A.fmtSize(e.size))}</span>
        <span class="file-date dim small">${e.modified ? h(fmtTime(e.modified * 1000)) : ""}</span>
        ${acts}
      </div>`;
    }).join("");
    body = fileCrumbsHtml(f.dir.dir) + (rows || `<div class="empty">(empty directory)</div>`);
  } else body = `<div class="empty">Press Go to list the server's working directory.</div>`;
  return `
    <h4>Files</h4>
    <p class="dim small">Browse and manage files on the Open-Terminal server. View files, and rename/delete${canMutate ? "" : " (needs the server's run_command tool)"}; the assistant's <span class="mono">display_file</span> calls open here automatically.</p>
    <label>Server</label>
    <select id="files-server">${opts}</select>
    <div class="file-pathrow">
      <input id="files-path" class="mono" value="${h(curPath)}" placeholder="path (relative to the server home)" spellcheck="false">
      <button class="primary small" id="files-go">Go</button>
      <button class="icon-btn" id="files-up" title="Parent directory">⬆</button>
      <button class="icon-btn" id="files-home" title="Server home (working directory)">⌂</button>
      <button class="icon-btn" id="files-refresh" title="Refresh">⟳</button>
    </div>
    ${f.dir && (canMutate || canWrite) ? `<div class="file-actions">
      ${canWrite ? `<button class="secondary small" id="files-newfile">+ New file</button>` : ""}
      ${canMutate ? `<button class="secondary small" id="files-newfolder">+ New folder</button>` : ""}
    </div>` : ""}
    ${isAgentMode() && S.recentFiles.length ? `<details class="recent-files" open><summary>🕘 Recent files (${S.recentFiles.length})</summary><div class="recent-list">${S.recentFiles.map((x) => {
      const srv = S.mcpServers.find((s) => s.id === x.serverId);
      return `<div class="recent-file" data-server="${h(x.serverId)}" data-path="${h(x.path)}" title="${h(x.path)}${srv ? " · " + h(srv.name) : ""}"><span class="file-icon">${A.isImagePath(x.path) ? "🖼" : "📄"}</span><span class="recent-name mono">${h(x.path)}</span></div>`;
    }).join("")}</div></details>` : ""}
    ${body}`;
}

async function ensureFileTools(srv) {
  return serverToolList(srv);
}

function filesRender() {
  if (isAgentMode() && S.panelTab === "files") renderPanel();
  updateSandboxChip();
}

async function loadFileDir(path) {
  const f = S.files;
  const srv = fileServer();
  if (!srv) { f.error = "Select an MCP server first."; filesRender(); return; }
  const seq = ++f.seq;
  f.loading = true; f.error = ""; f.file = null;
  filesRender();
  try {
    const tools = await ensureFileTools(srv);
    const sup = A.fileToolSupport(tools);
    if (!sup.list || !sup.read) throw new Error(`"${srv.name}" does not expose list_files/read_file (Open-Terminal file tools).`);
    const res = await serverCall(srv, "list_files", { directory: path || "." });
    if (seq !== f.seq) return;
    if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
    const parsed = A.parseFileList(res.content);
    if (!parsed) throw new Error("Unexpected list_files result: " + A.toolResultText(res.content).slice(0, 200));
    f.dir = parsed; f.path = parsed.dir; f.loading = false;
  } catch (e) {
    if (seq !== f.seq) return;
    f.loading = false; f.dir = null; f.error = api.featureNotice(e);
  }
  filesRender();
}

async function openFilePath(path) {
  const f = S.files;
  const srv = fileServer();
  if (!srv) { f.error = "Select an MCP server first."; filesRender(); return; }
  const seq = ++f.seq;
  f.loading = true; f.error = "";
  filesRender();
  try {
    const res = await serverCall(srv, "read_file", { path });
    if (seq !== f.seq) return;
    if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
    const parsed = A.parseFileRead(res.content);
    f.file = { path: parsed.path || path, text: parsed.text, totalLines: parsed.totalLines, images: parsed.images };
    f.path = f.file.path;
    f.shown = A.FILE_PAGE_LINES; f.mdPreview = true; f.editing = false; f.loading = false;
  } catch (e) {
    if (seq !== f.seq) return;
    f.loading = false; f.file = null; f.error = api.featureNotice(e);
  }
  filesRender();
}

// Open a file in the viewer from outside the panel (display_file tool call,
// read_file tool card). Switches to the Files tab and reveals the panel.
function openInFiles(serverId, path) {
  if (!serverId || !path) return;
  S.files.serverId = serverId;
  S.files.path = path;
  S.panelTab = "files";
  $("panel").classList.add("open");
  renderPanel();
  void openFilePath(path);
}

function panelRpg() {
  const r = S.chat.rpg;
  const on = !!(r && r.enabled);
  let html = `<h4>RPG mode</h4>
    <label class="check"><input type="checkbox" id="rpg-enable" ${on ? "checked" : ""}> Track stats, quests, inventory &amp; NPCs</label>
    <p class="dim small">When on, a short game-engine pass after each reply updates the sheet from what actually happened in the story, and the current state rides along with every turn (cache-safe, never re-prefills). The narrator plays by the numbers.</p>`;
  if (!on) {
    if (r) html += `<p class="dim small">The sheet is kept while disabled — re-enable to resume where you left off.</p>`;
    return html;
  }
  html += `<button class="secondary small" id="rpg-edit">✎ Edit sheet</button>`;
  html += `<h4>Stats</h4>`;
  html += (r.stats || []).map((s) => {
    if (s.kind === "pool") {
      const pct = s.max > 0 ? Math.max(0, Math.min(100, Math.round((s.cur / s.max) * 100))) : 0;
      const cls = pct <= 15 ? "crit" : pct <= 40 ? "low" : "";
      return `<div class="rpg-stat">
        <div class="rpg-stat-head"><span title="${h(s.meaning || "")}">${h(s.name)}</span><span class="rpg-val">${s.cur} / ${s.max}</span></div>
        <div class="rpg-bar ${cls}"><div style="width:${pct}%"></div></div>
      </div>`;
    }
    return `<div class="rpg-stat"><div class="rpg-stat-head"><span title="${h(s.meaning || "")}">${h(s.name)}</span><span class="rpg-val">${s.cur}</span></div></div>`;
  }).join("") || `<p class="dim small">No stats — add some in the sheet editor.</p>`;
  html += `<h4>Quests</h4>`;
  html += (r.quests || []).map((q) => {
    const note = q.notes && q.notes.length ? q.notes[q.notes.length - 1] : "";
    return `<div class="rpg-quest"><span class="rpg-qstatus ${q.status}">${q.status}</span><span>${h(q.title)}${note ? ` <span class="rpg-qnote">— ${h(note)}</span>` : ""}</span></div>`;
  }).join("") || `<p class="dim small">No quests yet — they appear as the story establishes them.</p>`;
  html += `<h4>Inventory</h4>`;
  html += (r.inventory || []).length
    ? `<div class="rpg-chips">${r.inventory.map((it) => `<span class="rpg-chip" title="${h(it.note || "")}">${h(it.name)} ×${it.qty}</span>`).join("")}</div>`
    : `<p class="dim small">Empty.</p>`;
  html += `<h4>NPCs met</h4>`;
  html += (r.npcs || []).length
    ? `<div class="rpg-chips">${r.npcs.map((n) => `<span class="rpg-chip" title="${h([n.role, n.note].filter(Boolean).join(" — "))}">${h(n.name)} · ${h(n.disposition || "neutral")}</span>`).join("")}</div>`
    : `<p class="dim small">Nobody tracked yet.</p>`;
  html += `<h4>Recent changes</h4>`;
  html += (r.log || []).length
    ? `<div class="rpg-log">${r.log.slice(0, 30).map((l) => `<div>${h(l.text)}</div>`).join("")}</div>`
    : `<p class="dim small">Nothing yet — changes land here after each reply.</p>`;
  return html;
}

function panelIsekai() {
  const ik = S.chat.isekai;
  const on = !!(ik && ik.enabled);
  let html = `<h4>Isekai mode</h4>
    <label class="check"><input type="checkbox" id="isekai-enable" ${on ? "checked" : ""}> Drop me into another world</label>
    <p class="dim small">A text-adventure system: you are torn from an ordinary life into a preset world at a moment of extreme peril, with amnesia (your name survives) and a latent superpower that awakens only in dire need. Fate is cruel — roughly 1 in N actions goes horribly wrong. Your persona's name and description play the lead; health &amp; inventory are tracked on the RPG sheet.</p>`;
  if (!on) {
    if (ik) html += `<p class="dim small">The setup is kept while disabled — re-enable to resume where you left off.</p>`;
    return html;
  }
  const worldOpts = IK.WORLDS.map((w) => `<option value="${h(w.name)}" ${ik.world === w.name ? "selected" : ""}>${h(w.name)}</option>`).join("");
  const powerOpts = IK.POWERS.map((p) => `<option value="${h(p.name)}" ${ik.power === p.name ? "selected" : ""}>${h(p.name)}</option>`).join("");
  const revealed = !!ik.powerRevealed;
  const badge = revealed ? `<span class="cast-state st-present">revealed</span>` : `<span class="cast-state st-auto">latent</span>`;
  const empty = !S.chat.messages.length;
  html += `
    <div class="grid2">
      <div><label>World</label><select id="isekai-world">${worldOpts}</select></div>
      <div><label>Hidden power ${badge}</label><select id="isekai-power" ${revealed ? "disabled" : ""}>${powerOpts}</select></div>
    </div>
    <button class="secondary small" id="isekai-roll">🎲 Roll world &amp; power</button>
    <div class="grid2">
      <div><label>Chaos fate — 1 in N actions (0 = off)</label><input type="number" id="isekai-chaos" min="0" max="1000" value="${IK.clampChance(ik.chaosChance)}"></div>
      <div><label>&nbsp;</label><label class="check"><input type="checkbox" id="isekai-amnesia" ${ik.amnesia ? "checked" : ""}> Amnesia (name remembered)</label></div>
    </div>
    <label>In-world identity</label><input id="isekai-identity" maxlength="300" value="${h(ik.identity || "")}" placeholder="Generated by ⚡ Begin — who you are in this world">
    <label>Starting goal</label><input id="isekai-goal" maxlength="300" value="${h(ik.goal || "")}" placeholder="Generated by ⚡ Begin — your immediate goal">
    ${empty
      ? `<button class="primary small" id="isekai-begin">⚡ Begin — drop me into peril</button>
         <p class="dim small">Generates the opening against the active endpoint: a random moment of extreme peril in ${h(ik.world)}, fought for your life, playing your persona. Pick a persona (you) in the Scene tab first.</p>`
      : `<p class="dim small">The story has begun. Editing world/power/identity/goal changes the stable prefix — the next generation re-prefills it once.</p>`}
    ${revealed
      ? `<p class="dim small">⚡ ${h(ik.power)} awakened${ik.revealMoment ? ` — ${h(ik.revealMoment)}` : ""}.</p>`
      : `<button class="secondary small" id="isekai-reveal">👁 Reveal the power now</button>`}
    <p class="dim small">Health, inventory, quests &amp; NPCs live in the RPG tab (auto-armed with an isekai sheet). The power reveal is also detected automatically after replies; the chaos roll commits as a binding fate event when you send an action.</p>`;
  return html;
}

function panelGamer() {
  const g = S.chat.gamer;
  const on = !!(g && g.enabled);
  let html = `<h4>Gamer System</h4>
    <label class="check"><input type="checkbox" id="gamer-enable" ${on ? "checked" : ""}> Reality runs on game rules (the Gamer)</label>
    <p class="dim small">The classic Gamer system: a private interface only your persona can see — status screen, levels &amp; XP, stats, skills that grow with use, quests with rewards, and bracketed System notifications. The RPG engine bookkeeps it all; the client derives levels from XP and grants stat points. Stacks with Isekai, CYOA, gacha, patron and dice.</p>`;
  if (!on) {
    if (g) html += `<p class="dim small">The System is kept while disabled — re-enable to resume your progress.</p>`;
    return html;
  }
  const r = S.chat.rpg;
  const stats = (r && r.stats) || [];
  const xp = (stats.find((s) => /^xp$/i.test(s.name)) || {}).cur || 0;
  const sp = (stats.find((s) => /^stat points?$/i.test(s.name)) || {}).cur || 0;
  const lv = GM.levelFromXp(xp);
  const pct = lv.need > 0 ? Math.max(0, Math.min(100, Math.round((lv.into / lv.need) * 100))) : 0;
  const toneOpts = GM.SYSTEM_TONES.map((t) => `<option value="${t}" ${g.tone === t ? "selected" : ""}>${t}</option>`).join("");
  html += `
    <div class="grid2">
      <div><label>System name</label><input id="gamer-name" maxlength="80" value="${h(g.systemName || "The System")}"></div>
      <div><label>System voice</label><select id="gamer-tone">${toneOpts}</select></div>
    </div>
    <label class="check"><input type="checkbox" id="gamer-private" ${g.privateHud ? "checked" : ""}> Private HUD (NPCs can't perceive the System)</label>
    <h4>Level ${lv.level}</h4>
    <div class="rpg-stat">
      <div class="rpg-stat-head"><span>XP</span><span class="rpg-val">${lv.into} / ${lv.need}</span></div>
      <div class="rpg-bar"><div style="width:${pct}%"></div></div>
    </div>
    <p class="dim small">Unspent stat points: <strong>${sp}</strong> — allocate them in-story ("put 2 into STR"). +${GM.POINTS_PER_LEVEL} points per level; the engine derives Level from XP.</p>
    <button class="secondary small" id="gamer-status">📊 Status window</button>
    <button class="secondary small" id="gamer-skills">✎ Edit skills</button>
    <h4>Skills</h4>` +
    ((g.skills && g.skills.length)
      ? `<div class="rpg-chips">${g.skills.map((s) => `<span class="rpg-chip" title="${h(s.note || "")}">${h(s.name)} Lv.${s.level} · ${s.prof}/${s.profMax}</span>`).join("")}</div>`
      : `<p class="dim small">None yet — skills are acquired through practice, observation or instruction, and grow with use.</p>`) +
    `<h4>System log</h4>` +
    ((g.log && g.log.length)
      ? `<div class="rpg-log">${g.log.slice(0, 20).map((l) => `<div>${h(l.text)}</div>`).join("")}</div>`
      : `<p class="dim small">No level-ups yet.</p>`) +
    `<p class="dim small">HP/MP, stats, XP, quests &amp; inventory live in the RPG tab (a Gamer sheet is armed automatically when RPG mode is off; existing sheets gain the missing Gamer stats). Editing the System name/voice changes the stable prefix — one re-prefill.</p>`;
  return html;
}

// The classic status screen — read-only, assembled from the RPG sheet + the
// Gamer state. Pure presentation of what the engine already tracks.
function statusWindow(chat) {
  const g = chat.gamer;
  const r = chat.rpg;
  const pers = persona();
  const stats = (r && r.stats) || [];
  const xp = (stats.find((s) => /^xp$/i.test(s.name)) || {}).cur || 0;
  const lv = GM.levelFromXp(xp);
  const pools = stats.filter((s) => s.kind === "pool");
  const counters = stats.filter((s) => s.kind !== "pool" && !/^xp$/i.test(s.name));
  const quests = ((r && r.quests) || []).filter((q) => q.status === "active");
  const inv = (r && r.inventory) || [];
  const poolHtml = pools.map((s) => {
    const pct = s.max > 0 ? Math.max(0, Math.min(100, Math.round((s.cur / s.max) * 100))) : 0;
    const cls = pct <= 15 ? "crit" : pct <= 40 ? "low" : "";
    return `<div class="rpg-stat"><div class="rpg-stat-head"><span>${h(s.name)}</span><span class="rpg-val">${s.cur} / ${s.max}</span></div><div class="rpg-bar ${cls}"><div style="width:${pct}%"></div></div></div>`;
  }).join("");
  const { root, close } = modal(
    `<h3>📊 Status — ${h(pers ? pers.name : "the player")}</h3>
     <div class="modal-body">
      <p><strong>Level ${lv.level}</strong> · XP ${lv.into}/${lv.need}${g && g.systemName ? ` · ${h(g.systemName)}` : ""}</p>
      ${poolHtml || '<p class="dim small">No pools.</p>'}
      <div class="rpg-chips">${counters.map((s) => `<span class="rpg-chip" title="${h(s.meaning || "")}">${h(s.name)} ${s.cur}</span>`).join("") || '<span class="dim small">No stats.</span>'}</div>
      <h4>Skills</h4>
      ${g && g.skills && g.skills.length
        ? `<div class="rpg-chips">${g.skills.map((s) => `<span class="rpg-chip" title="${h(s.note || "")}">${h(s.name)} Lv.${s.level} · ${s.prof}/${s.profMax}</span>`).join("")}</div>`
        : `<p class="dim small">None.</p>`}
      <h4>Active quests</h4>
      ${quests.length ? quests.map((q) => `<div class="rpg-quest"><span class="rpg-qstatus ${q.status}">${q.status}</span><span>${h(q.title)}</span></div>`).join("") : `<p class="dim small">None.</p>`}
      <h4>Inventory</h4>
      ${inv.length ? `<div class="rpg-chips">${inv.map((it) => `<span class="rpg-chip" title="${h(it.note || "")}">${h(it.name)} ×${it.qty}</span>`).join("")}</div>` : `<p class="dim small">Empty.</p>`}
     </div>
     <div class="modal-actions"><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
  void close;
}

// Skill ledger editor (Gamer tab): name/level/proficiency/note rows, the same
// structured-list pattern as the RPG sheet editor.
function gamerSkillEditor(chat) {
  const g = chat.gamer;
  const { root, close } = modal(
    `<h3>Skills</h3>
     <div class="modal-body">
      <div id="ge-skills"></div>
      <button class="secondary small" id="ge-skill-add">+ Add skill</button>
      <p class="dim small">Proficiency fills toward the next level (100 × level). The engine grows skills from what actually happens in the story — edit here to correct or seed them.</p>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="ge-save">Save</button></div>`,
    { wide: true }
  );
  const skills = JSON.parse(JSON.stringify(g.skills || []));
  const renderAll = () => {
    const box = root.querySelector("#ge-skills");
    box.innerHTML = skills.map((s, i) => `
      <div class="grid2 re-row">
        <input data-i="${i}" data-f="name" value="${h(s.name)}" placeholder="Skill name">
        <div class="ce-avatar-btns">
          <input type="number" data-i="${i}" data-f="level" value="${s.level}" min="1" title="Level" style="flex:0 0 70px">
          <input type="number" data-i="${i}" data-f="prof" value="${s.prof}" min="0" title="Proficiency" style="flex:1;min-width:0">
          <input data-i="${i}" data-f="note" value="${h(s.note || "")}" placeholder="Note" style="flex:2;min-width:0">
          <button class="icon-btn ge-del" data-i="${i}" title="Delete skill">✕</button>
        </div>
      </div>`).join("");
    box.querySelectorAll("[data-i][data-f]").forEach((inp) => {
      const i = parseInt(inp.dataset.i, 10);
      inp.addEventListener("input", () => {
        const f = inp.dataset.f;
        if (f === "level" || f === "prof") skills[i][f] = parseFloat(inp.value) || 0;
        else skills[i][f] = inp.value;
      });
    });
    box.querySelectorAll(".ge-del").forEach((btn) => btn.addEventListener("click", () => {
      skills.splice(parseInt(btn.dataset.i, 10), 1);
      renderAll();
    }));
  };
  renderAll();
  root.querySelector("#ge-skill-add").addEventListener("click", () => {
    skills.push({ id: store.uid(), name: "", level: 1, prof: 0, profMax: 100, note: "" });
    renderAll();
  });
  root.querySelector("#ge-save").addEventListener("click", async () => {
    g.skills = skills
      .map((s) => ({ ...s, name: (s.name || "").trim(), level: Math.max(1, Math.round(s.level || 1)), prof: Math.max(0, Math.round(s.prof || 0)), profMax: GM.skillProfMax(s.level), note: (s.note || "").trim() }))
      .filter((s) => s.name)
      .slice(0, GM.MAX_SKILLS);
    await saveChat();
    close();
    renderPanel();
    toast("Skills saved.", "ok");
  });
}

function panelReputation() {
  const rep = S.chat.reputation;
  const on = !!(rep && rep.enabled);
  let html = `<h4>Reputation</h4>
    <label class="check"><input type="checkbox" id="rep-enable" ${on ? "checked" : ""}> Track how the world sees me</label>
    <p class="dim small">Fame, infamy and standing with each faction — maintained by the same post-reply engine pass as the RPG sheet (works even with RPG mode off). Standings shape how NPCs and factions treat you; the current scores ride every turn (cache-safe, never re-prefills). Personal NPC dispositions stay on the RPG sheet — reputation is the faction-level layer.</p>`;
  if (!on) {
    if (rep) html += `<p class="dim small">The standings are kept while disabled — re-enable to resume.</p>`;
    return html;
  }
  html += `<button class="secondary small" id="rep-edit">✎ Edit tracks</button>`;
  const factions = (S.chat.world && S.chat.world.factions) || [];
  if (factions.length) html += ` <button class="secondary small" id="rep-seed">🌍 Seed from world factions (${factions.length})</button>`;
  html += `<h4>Standings</h4>`;
  html += (rep.tracks || []).map((t) => {
    const pct = Math.max(0, Math.min(100, Math.round(((t.score + 100) / 200) * 100)));
    const cls = t.score < 0 ? "neg" : t.score > 0 ? "pos" : "";
    const tier = REP.repTier(t.score, t.kind);
    return `<div class="rpg-stat">
      <div class="rpg-stat-head"><span title="${h(t.note || "")}">${h(t.name)}${t.kind !== "faction" ? ` <span class="dim small">(${t.kind})</span>` : ""}</span><span class="rpg-val">${t.score > 0 ? "+" : ""}${t.score} · ${h(tier)}</span></div>
      <div class="rpg-bar rep-bar ${cls}"><div style="width:${pct}%"></div></div>
    </div>`;
  }).join("") || `<p class="dim small">No tracks — add some in the editor.</p>`;
  html += `<h4>Recent changes</h4>`;
  html += (rep.log || []).length
    ? `<div class="rpg-log">${rep.log.slice(0, 20).map((l) => `<div>${h(l.text)}</div>`).join("")}</div>`
    : `<p class="dim small">Nothing yet — standings shift as the story witnesses your deeds.</p>`;
  html += `<p class="dim small">Ladder: Hated ≤-60 / Hostile -59..-30 / Wary -29..-10 / Neutral -9..9 / Friendly 10..29 / Honored 30..59 / Revered 60..89 / Exalted ≥90. Fame and infamy use their own ladders (Unknown→Legendary / Nobody→Legendary).</p>`;
  return html;
}

// Reputation track editor: name/kind/score/note rows — the same structured-list
// pattern as the RPG sheet and Gamer skill editors.
function repEditor(chat) {
  const rep = chat.reputation;
  const { root, close } = modal(
    `<h3>Reputation tracks</h3>
     <div class="modal-body">
      <div id="re-tracks"></div>
      <button class="secondary small" id="re-track-add">+ Add track</button>
      <p class="dim small">Scores run -100..100. Kind "faction" uses the standing ladder; "fame"/"infamy" use their own. The engine moves scores from what actually happens — edit here to correct or seed them.</p>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="re-save">Save</button></div>`,
    { wide: true }
  );
  const tracks = JSON.parse(JSON.stringify(rep.tracks || []));
  const renderAll = () => {
    const box = root.querySelector("#re-tracks");
    box.innerHTML = tracks.map((t, i) => `
      <div class="grid2 re-row">
        <input data-i="${i}" data-f="name" value="${h(t.name)}" placeholder="Faction / group name">
        <div class="ce-avatar-btns">
          <select data-i="${i}" data-f="kind" style="flex:0 0 auto">
            <option value="faction" ${t.kind === "faction" ? "selected" : ""}>faction</option>
            <option value="fame" ${t.kind === "fame" ? "selected" : ""}>fame</option>
            <option value="infamy" ${t.kind === "infamy" ? "selected" : ""}>infamy</option>
          </select>
          <input type="number" data-i="${i}" data-f="score" value="${t.score}" min="-100" max="100" title="Score" style="flex:0 0 80px">
          <input data-i="${i}" data-f="note" value="${h(t.note || "")}" placeholder="Note" style="flex:2;min-width:0">
          <button class="icon-btn re-track-del" data-i="${i}" title="Delete track">✕</button>
        </div>
      </div>`).join("");
    box.querySelectorAll("[data-i][data-f]").forEach((inp) => {
      const i = parseInt(inp.dataset.i, 10);
      const evt = inp.tagName === "SELECT" ? "change" : "input";
      inp.addEventListener(evt, () => {
        const f = inp.dataset.f;
        if (f === "score") tracks[i][f] = parseFloat(inp.value) || 0;
        else tracks[i][f] = inp.value;
      });
    });
    box.querySelectorAll(".re-track-del").forEach((btn) => btn.addEventListener("click", () => {
      tracks.splice(parseInt(btn.dataset.i, 10), 1);
      renderAll();
    }));
  };
  renderAll();
  root.querySelector("#re-track-add").addEventListener("click", () => {
    tracks.push({ id: store.uid(), name: "", kind: "faction", score: 0, note: "" });
    renderAll();
  });
  root.querySelector("#re-save").addEventListener("click", async () => {
    rep.tracks = tracks
      .map((t) => ({ ...t, name: (t.name || "").trim(), score: REP.clampScore(t.score), note: (t.note || "").trim() }))
      .filter((t) => t.name)
      .slice(0, REP.MAX_TRACKS);
    await saveChat();
    close();
    renderPanel();
    updateCtxMeter();
    toast("Reputation tracks saved.", "ok");
  });
}

function panelWorldDetails() {
  const w = S.chat.world;
  const meta = w ? [w.genre, w.tone].filter(Boolean).join(" · ") : "";
  const tl = w && w.timeline ? w.timeline.length : 0;
  const fc = w && w.factions ? w.factions.length : 0;
  const bits = [];
  if (meta) bits.push(h(meta));
  if (tl) bits.push(`🕰 ${tl} timeline event${tl === 1 ? "" : "s"}`);
  if (fc) bits.push(`⚔ ${fc} faction${fc === 1 ? "" : "s"}: ${h(w.factions.map((f) => f.name).join(", "))}`);
  const summary = bits.length
    ? `<p class="dim small">${bits.join(" — ")}</p>`
    : `<p class="dim small">No timeline or factions yet — the Scenario Builder can generate them, or add them here.</p>`;
  return `<h4>World details</h4>
    ${summary}
    <button class="secondary small" id="world-edit">🌍 Edit timeline &amp; factions</button>
    <p class="dim small">Injected into the system prompt after the universe: history that shaped the present, and the powers competing inside it. Editing them changes the stable prefix — the next generation re-prefills it once.</p>`;
}

function panelCyoa() {
  const c = S.chat.cyoa;
  const has = c && c.sheet && c.picks && c.picks.origin;
  let summary;
  if (has) {
    const t = CG.cyoaTotals(c.sheet, c.picks);
    summary = `<p class="dim small">🎲 ${h(c.picks.origin)} · ${h(c.picks.difficulty || "no difficulty")} · ${(c.picks.powers || []).length} powers · ${(c.picks.perks || []).length} perks · ${(c.picks.complications || []).length} complications · ${t.left} pts left</p>`;
  } else {
    summary = `<p class="dim small">No CYOA build — freeform roleplay. The Scenario Builder can generate a point-buy sheet.</p>`;
  }
  const left = has ? CG.cyoaTotals(c.sheet, c.picks).left : 0;
  return `<h4>CYOA build</h4>
    ${summary}
    <button class="secondary small" id="cyoa-edit">🎲 View build</button>
    ${has && left > 0 ? `<button class="secondary small" id="cyoa-spend">✨ Spend leftover points (${left})</button>` : ""}
    <p class="dim small">Point-buy setup, locked at creation: origin + difficulty set your point budget; powers and perks spend it; complications grant more. Your build is injected into every prompt. Unspent points stay available — spend them mid-story on additional powers/perks (one re-prefill).</p>`;
}

function panelGacha() {
  const g = S.chat.gacha;
  const has = g && g.cards && g.cards.length;
  const summary = has
    ? `<p class="dim small">🎰 ${g.cards.map((c) => `${h(c.name)} (${h((CG.GACHA_TIERS[c.tier] || {}).name || "?")})`).join(" · ")}</p>`
    : `<p class="dim small">No gacha pull — the Scenario Builder's Chaos Gacha option rolls a random setup (setting, power, trait, item, companion, curse) with rarity tiers.</p>`;
  return `<h4>Chaos Gacha pull</h4>
    ${summary}
    ${has ? `<button class="secondary small" id="gacha-view">🎰 View pull</button>` : ""}
    <p class="dim small">The rolled setup, locked at creation: you have the rolled power/trait/item, the companion is real, and the curse drives the story. Injected into every prompt.</p>`;
}

function panelPatron() {
  const p = S.chat.patron;
  const on = !!(p && p.enabled);
  let html = `<h4>Higher power (patron)</h4>
    <label class="check"><input type="checkbox" id="patron-enable" ${on ? "checked" : ""}> A higher power issues quests as the story progresses</label>
    <p class="dim small">A ROB (Random Omnipotent Being) or any higher power watches the story: it speaks in-character, issues demands with concrete rewards and penalties, and judges completion. Demands bind the story and affect your character.</p>`;
  if (!on) return html;
  const questStore = (S.chat.rpg && S.chat.rpg.enabled) ? (S.chat.rpg.quests || []) : (p.quests || []);
  const pq = questStore.filter((q) => q.source === "patron");
  html += `
    <div class="grid2">
      <div><label>Name</label><input id="patron-name" maxlength="80" value="${h(p.name || "The ROB")}"></div>
      <div><label>Nature</label><select id="patron-nature">${CG.PATRON_NATURES.map((n) => `<option value="${n}" ${p.nature === n ? "selected" : ""}>${n}</option>`).join("")}</select></div>
    </div>
    <label>Issue quests every N replies</label>
    <input type="number" id="patron-every" min="1" max="20" value="${p.every || 3}">
    <button class="secondary small" id="patron-summon">📨 Summon a quest now</button>
    <h4>Patron demands</h4>` +
    (pq.length
      ? pq.map((q) => `<div class="rpg-quest"><span class="rpg-qstatus ${q.status}">${q.status}</span><span>${h(q.title)}${q.reward ? ` <span class="rpg-qnote">reward: ${h(q.reward)}</span>` : ""}${q.penalty ? ` <span class="rpg-qnote">penalty: ${h(q.penalty)}</span>` : ""}</span></div>`).join("")
      : `<p class="dim small">No demands yet — the patron watches.</p>`);
  return html;
}

function panelScene() {
  const s = S.chat.settings;
  const persOptions = S.personas.map((p) => `<option value="${p.id}" ${S.chat.personaId === p.id ? "selected" : ""}>${h(p.name)}</option>`).join("");
  return `
    <h4>Scene</h4>
    <label>Universe</label>
    <textarea data-set="universe" rows="4" placeholder="The world the roleplay takes place in…">${h(S.chat.universe)}</textarea>
    ${panelWorldDetails()}
    ${panelCyoa()}
    ${panelGacha()}
    ${panelPatron()}
    <label>Persona (you)</label>
    <select data-set="personaId"><option value="">— none —</option>${persOptions}</select>
    <label>Tags</label>
    <div class="ce-avatar-btns">
      <input data-set="tags" value="${h((S.chat.tags || []).join(", "))}" placeholder="auto-generated if empty" style="flex:1;min-width:0">
      <button class="secondary small" id="scene-tags-auto" title="Regenerate tags from the chat's universe, characters and opening">✨ Auto</button>
    </div>
    <p class="dim small">Auto-extracted locally (genre, names, keywords). Filter chats by tag in the sidebar; chats sharing a universe group under it.</p>
    <h4>Narration</h4>
    <label class="check"><input type="checkbox" data-set="narrationMode" ${S.chat.narrationMode ? "checked" : ""}> Narrator mode (NPC controller)</label>
    <textarea data-set="narrationPrompt" rows="8" placeholder="Narrator system prompt ({{user}} is replaced)">${h(S.chat.narrationPrompt || P.DEFAULT_NARRATION)}</textarea>
    <button class="secondary small" id="narration-reset">Reset to default narrator</button>
    <h4>System prompts</h4>
    <label>Top prompt — global (every roleplay chat)</label>
    <textarea id="top-global" rows="3" placeholder="Prepended to the system prompt of ALL roleplay chats, above everything else. Empty = none.">${h(S.topSystem)}</textarea>
    <label>Top prompt — this chat (overrides the global)</label>
    <textarea data-set="topSystem" rows="3" placeholder="Empty = use the global top prompt. Non-empty replaces it for this chat only.">${h(S.chat.topSystem || "")}</textarea>
    <p class="dim small">Sits at the very top of the system message — above the roleplay engine instructions and any override below. {{user}}/{{char}} macros work. Assistant mode is unaffected.</p>
    <label>System prompt override</label>
    <textarea data-set="systemOverride" rows="4" placeholder="Leave empty to use the built system prompt (universe + narration + characters + lore).">${h(S.chat.systemOverride)}</textarea>
    <p class="dim small">Editing the universe, narration or prompts changes the stable prefix — the next generation re-prefills it once.</p>
    <h4>Reply options</h4>
    <label class="check"><input type="checkbox" data-set="choicesEnabled" ${s.choicesEnabled ? "checked" : ""}> Offer 4 choice options after each reply</label>
    <p class="dim small">Off by default. When on, each reply ends with 4 clickable next-action options (one extra short generation); picking one sends it as your next action.</p>
    <h4>Context management</h4>
    <p class="cast-warning">💡 <strong>For roleplay, use Story continuation — compaction is discouraged.</strong> Compaction summarizes older messages in place, which can flatten narrative detail, character voice and pacing. Continuation instead carries a faithful summary plus the recent scene into a fresh sub-chat, keeping the story coherent as it grows.</p>
    <button class="primary small" id="continue-story">Continue story in new chat</button>
    <p class="dim small">Runs automatically when the story reaches <strong>75% of context</strong>, or on demand here. Summarizes the whole story (≤8000 tokens) into a new sub-chat under this one, indented in the chat list, carrying the summary and the last ${s.compactKeep || 8} messages. This chat stays untouched — your next message continues the story in the sub-chat.</p>
    <label class="check"><input type="checkbox" data-set="compactEnabled" ${s.compactEnabled ? "checked" : ""}> Enable prompt compaction (discouraged for roleplay)</label>
    ${s.compactEnabled ? `
    <div class="grid2">
      <div><label>Trigger at % of context</label><input type="number" data-set="compactThreshold" data-num="1" min="50" max="95" value="${Math.round((s.compactThreshold || 0.85) * 100)}"></div>
      <div><label>Keep last N messages</label><input type="number" data-set="compactKeep" data-num="1" min="2" max="50" value="${s.compactKeep || 8}"></div>
    </div>
    <button class="primary small" id="compact-now">Compact now</button>
    <p class="dim small">Guards: ≥10 messages, ≥2000 new tokens since last compaction, 10-min cooldown, confirmation required. Prefer Story continuation above for roleplay.</p>
    ` : `
    <p class="dim small">Off by default. When enabled, older messages can be summarized in place (one re-prefill) — prefer Story continuation for roleplay.</p>
    `}`;
}

function panelCast() {
  const chars = cast();
  const available = S.characters.filter((c) => !S.chat.characterIds.includes(c.id));
  const sc = sceneCastSettings(S.chat);
  const castOn = sc.enabled && chars.length >= 2;
  const rows = chars.map((c) => {
    const emo = S.chat.emotions[c.name];
    const st = castOn && S.chat.cast ? S.chat.cast.states[c.name] : null;
    const stateBadge = st ? `<span class="cast-state st-${st}">${st}</span>` : "";
    return `<div class="cast-row" data-id="${c.id}">
      ${avatarHtml(c, 40)}
      <div class="cast-main">
        <div class="cast-name" style="color:${speakerColor(validColor(c.color)) || "inherit"}">${h(c.name)}
          <span class="emo-badge" data-name="${h(c.name)}"><span class="emo">${emo ? P.EMOTION_ICON[emo.emotion] || "😐" : "😐"}</span> ${emo ? h(emo.emotion) : "neutral"}</span>
          ${stateBadge}
          ${c.autoTracked ? '<span class="cast-state st-auto" title="Auto-tracked: introduced by the narrator / scene director">auto</span>' : ""}
        </div>
        <div class="cast-voice dim small">voice: ${h(c.voice || "narrator default")}</div>
      </div>
      <div class="cast-btns">
        <button class="icon-btn cast-edit" title="Edit character">✎</button>
        <button class="icon-btn cast-portrait" ${S.feat.comfyui ? "" : "disabled"} title="${S.feat.comfyui ? "Generate portrait" : "ComfyUI unavailable — needs a TabbyAPI key with ComfyUI access"}">🎨</button>
        <button class="icon-btn cast-remove" title="Remove from chat">✕</button>
      </div>
    </div>
    <div class="cast-sprites" data-id="${c.id}"></div>`;
  }).join("");
  return `
    <h4>Characters in this chat</h4>
    ${rows || '<div class="empty">No characters. Add one below.</div>'}
    <h4>Add character</h4>
    <select id="cast-add-sel"><option value="">— pick —</option>${available.map((c) => `<option value="${c.id}">${h(c.name)}</option>`).join("")}</select>
    <button class="secondary small" id="cast-add">Add to chat</button>
    <button class="secondary small" id="cast-new">Create new character</button>
    <label class="check"><input type="checkbox" data-set="emotions" ${S.chat.settings.emotions ? "checked" : ""}> Dynamic emotion tags</label>
    <p class="dim small">Characters express emotions as **Name** [emotion]: "dialogue" — parsed live into badges and sprites. Inner-personality fields let characters mask their true feelings.</p>
    <div id="cast-emotions"></div>
    ${panelPersonaBreakthrough()}
    ${panelSceneCast(sc, castOn)}`;
}

function panelPersonaBreakthrough() {
  const btChars = cast().filter((c) => PB.breakthroughActive(c));
  const turn = S.chat.settings.personaBreakthroughTurn ?? 2;
  const slot = C.assistantReplyCount(S.chat) + 1;
  const progress = btChars.map((c) => {
    const own = PB.characterReply(S.chat, c, slot);
    return own >= turn
      ? `${h(c.name)}: <span class="cast-state st-present">surfaced</span>`
      : `${h(c.name)}: reply ${Math.max(0, own)}/${turn}`;
  }).join(" · ");
  return `
    <h4>Inner persona breakthrough</h4>
    <p class="dim small">A character's outward personality stays in the profile; their hidden inner persona is withheld until THEY reach the breakthrough reply (counted per character from when they entered this chat), then surfaces at depth0 (cache-safe). Enable per character in the editor (✎).</p>
    <div class="grid2">
      <div><label>Breakthrough reply (1 = first)</label><input type="number" data-set="personaBreakthroughTurn" data-num="1" min="1" max="200" value="${turn}"></div>
    </div>
    ${btChars.length
      ? `<p class="dim small">${progress}</p>`
      : `<p class="dim small">No character has persona breakthrough enabled.</p>`}`;
}

function panelSceneCast(sc, castOn) {
  const c = S.chat.cast;
  const names = cast().map((x) => x.name);
  const status = !sc.enabled ? ""
    : names.length < 2 ? `<p class="dim small">Add at least 2 characters to use Scene Cast.</p>`
    : c && !c.feasible ? `<p class="cast-warning">Scene cast enabled but inactive: ${h(c.reason || "no join or leave is possible in this scene")}.</p>`
    : c ? `<div class="kv"><div><span>Schedule</span><span class="mono small">${h(C.scheduleText(S.chat))}</span></div></div>` : "";
  const events = c && c.events.length
    ? `<div class="sc-events">${c.events.slice(-12).map((e) => `<span class="sc-event ev-${e.event}">${h(e.name)} ${h(e.event)} <span class="dim">r${e.slot}</span></span>`).join("")}</div>` : "";
  const opt = (v, cur, label) => `<option value="${v}" ${cur === v ? "selected" : ""}>${label || v}</option>`;
  return `
    <h4>Scene Cast — characters join and leave</h4>
    <label class="check"><input type="checkbox" data-sc="enabled" ${sc.enabled ? "checked" : ""}> Enable Scene Cast</label>
    <p class="dim small">The client owns the cast schedule; the model only narrates it. Works with any endpoint (local server or BeaverNet). The cast note is appended at depth0 — it never reprocesses history.</p>
    ${sc.enabled ? `
    <div class="grid2">
      <div><label>Shape</label><select data-sc="shape">${opt("minimal", sc.shape)}${opt("churn", sc.shape)}${opt("none", sc.shape)}</select></div>
      <div><label>Min present</label><input type="number" data-sc="minPresent" data-num="1" min="1" max="12" value="${sc.minPresent}"></div>
      <div><label>Max churn (churn shape)</label><input type="number" data-sc="maxChurn" data-num="1" min="1" max="10" value="${sc.maxChurn}"></div>
      <div><label>Max deferrals</label><input type="number" data-sc="maxDeferrals" data-num="1" min="0" max="5" value="${sc.maxDeferrals}"></div>
      <div><label>Exit detection</label><select data-sc="exitDetection">${opt("evidence", sc.exitDetection)}${opt("name", sc.exitDetection)}${opt("always", sc.exitDetection)}</select></div>
      <div><label>Fix rounds (continuity)</label><input type="number" data-sc="maxRounds" data-num="1" min="0" max="4" value="${sc.maxRounds}"></div>
      <div><label>Join reply (0 = auto)</label><input type="number" data-sc="joinSlot" data-num="1" min="0" max="200" value="${sc.joinSlot}"></div>
      <div><label>Exit reply (0 = auto)</label><input type="number" data-sc="exitSlot" data-num="1" min="0" max="200" value="${sc.exitSlot}"></div>
      <div><label>Scene length (replies)</label><input type="number" data-sc="horizon" data-num="1" min="4" max="200" value="${sc.horizon}"></div>
    </div>
    <label>Exit guidance (one per line; empty = built-in defaults)</label>
    <textarea data-sc-list="exitGuidance" rows="4" placeholder="has somewhere to be and says so plainly before going">${h((sc.exitGuidance || []).join("\n"))}</textarea>
    <label>Arrival guidance (one per line; empty = built-in defaults)</label>
    <textarea data-sc-list="arrivalGuidance" rows="3" placeholder="comes in from the street and does not apologise for it">${h((sc.arrivalGuidance || []).join("\n"))}</textarea>
    <label class="check"><input type="checkbox" data-sc="allowCutaway" ${sc.allowCutaway ? "checked" : ""}> Allow cut-away openings (usually leave off)</label>
    <h4>Auto-tracking (narrator mode)</h4>
    <label class="check"><input type="checkbox" data-sc="autoTrack" ${sc.autoTrack ? "checked" : ""}> Track new characters the narrator introduces</label>
    <p class="dim small">New named characters in a reply are added to the cast automatically with a full profile generated from the scene context, then join and leave on the schedule like everyone else. Removing an auto-tracked character blocks re-adding them.</p>
    ${sc.autoTrack ? `
    <label class="check"><input type="checkbox" data-sc="autoProfile" ${sc.autoProfile ? "checked" : ""}> Generate full profiles from scene context (uses the chat endpoint; falls back to the transcript excerpt)</label>
    <label class="check"><input type="checkbox" data-sc="sceneShift" ${sc.sceneShift ? "checked" : ""}> Scene-aware cast shifts (scene director)</label>
    <p class="dim small">After each reply a background scene-director pass checks who still fits the scene. When the scene shifts (a battle ends, the party moves on), characters tied to the old scene exit gracefully and context-fit characters enter or return. One extra endpoint call per reply, applied in the background — it never blocks the conversation.</p>
    ` : ""}
    ${c && c.scene ? `<div class="kv"><div><span>Current scene</span><span class="small">${h(c.scene)}</span></div></div>` : ""}
    ${status}
    ${castOn && c ? `<h4>Cast events</h4>${events || '<span class="dim small">none yet</span>'}
    <button class="secondary small" id="sc-reset">Reset cast schedule</button>
    <p class="dim small">Forgotten exits are cancelled (the character stays); forgotten arrivals are forced present. A blocked character speaking/acting triggers up to ${sc.maxRounds} same-reply fixes, then the reply is kept and flagged. Regenerating does not rewind the schedule — use Reset.</p>` : ""}
    ` : ""}`;
}

function renderCastEmotions() {
  document.querySelectorAll(".emo-badge").forEach((b) => {
    const emo = S.chat && S.chat.emotions[b.dataset.name];
    b.innerHTML = `<span class="emo">${emo ? P.EMOTION_ICON[emo.emotion] || "😐" : "😐"}</span> ${emo ? h(emo.emotion) : "neutral"}`;
  });
}

function panelSamplers() {
  const s = S.chat.settings.samplers || {};
  const groups = SAMPLER_GROUPS.map(([name, fields]) => {
    if (name === "Generation") return ""; // max_tokens handled below
    const rows = fields.map(([key, label, type]) => {
      const val = s[key];
      if (type === "bool") {
        return `<label class="check"><input type="checkbox" data-sampler="${key}" ${val === true ? "checked" : ""}> ${label}</label>`;
      }
      if (type === "text") {
        return `<label>${label}</label><textarea data-sampler="${key}" rows="2">${h(val || "")}</textarea>`;
      }
      if (type === "json") {
        return `<label>${label}</label><input data-sampler="${key}" data-json="1" value="${h(val !== undefined && val !== null ? JSON.stringify(val) : "")}" placeholder="server default">`;
      }
      return `<label>${label}</label><input type="number" step="any" data-sampler="${key}" value="${val !== undefined && val !== null ? h(String(val)) : ""}" placeholder="server default">`;
    }).join("");
    return `<details class="sgroup"><summary>${name}</summary>${rows}</details>`;
  }).join("");
  const presets = Object.keys(S.samplerPresets);
  return `
    <div class="grid2">
      <div><label>Max tokens</label><input type="number" data-set="maxTokens" data-num="1" min="1" max="32768" value="${S.chat.settings.maxTokens || ""}" placeholder="server default"></div>
      <div><label>Preset</label><select id="preset-sel"><option value="">— load —</option>${presets.map((p) => `<option>${h(p)}</option>`).join("")}</select></div>
    </div>
    <div class="row"><input id="preset-name" placeholder="preset name" maxlength="40"><button class="secondary small" id="preset-save">Save preset</button></div>
    ${groups}
    <button class="secondary small" id="samplers-clear">Reset all to server defaults</button>
    <p class="dim small">Empty fields use the server's defaults. Sampler changes apply to the next generation without re-prefill.</p>`;
}

function panelRules() {
  const s = S.chat.settings;
  const serverRules = (S.info && S.info.policies && S.info.policies.regex_rules) || [];
  const banRows = (s.banRegex || []).map((p, i) =>
    `<div class="rule-row"><input data-ban="${i}" value="${h(p)}"><button class="icon-btn ban-del" data-i="${i}">✕</button></div>`
  ).join("");
  const dispRows = (s.displayRules || []).map((r, i) =>
    `<div class="rule-row disp"><input data-disp-find="${i}" placeholder="find (regex)" value="${h(r.find || "")}">
     <input data-disp-repl="${i}" placeholder="replace" value="${h(r.replace || "")}">
     <input data-disp-flags="${i}" placeholder="flags" value="${h(r.flags || "g")}" class="flags">
     <button class="icon-btn disp-del" data-i="${i}">✕</button></div>`
  ).join("");
  const stopRows = (s.stop || []).map((p, i) =>
    `<div class="rule-row"><input data-stop="${i}" value="${h(p)}"><button class="icon-btn stop-del" data-i="${i}">✕</button></div>`
  ).join("");
  const enabledPresets = new Set(s.banPresets || []);
  const presetRemote = remoteActive();
  const slopText = (s.slopList || []).join("\n");
  const presetRows = PR.BAN_PRESETS.map((p) =>
    `<label class="check"><input type="checkbox" data-ban-preset="${p.id}" ${enabledPresets.has(p.id) ? "checked" : ""} ${presetRemote ? "disabled" : ""}>
      <span>${h(p.label)} <span class="dim small">${h(p.desc)}</span></span></label>`
  ).join("");
  return `
    <h4>Server text-filter rules (read-only)</h4>
    <ul class="plain small">${serverRules.map((r) => `<li>${h(r)}</li>`).join("") || "<li class='dim'>none configured</li>"}</ul>
    <h4>Preset rules (antislop) — opt-in</h4>
    ${presetRows}
    <p class="dim small">Off by default. Enabled presets are sent as <span class="mono">ban_regex</span> together with your custom patterns below (replacing the server defaults for this chat).${presetRemote ? " <strong>Not available via " + h(remoteLabel()) + "</strong> — the text-only endpoint strips ban_regex; switch to the local server to use them." : ""}</p>
    <h4>Custom ban regex (this chat)</h4>
    ${banRows}
    <button class="secondary small" id="ban-add">+ Add pattern</button>
    <p class="dim small">Sent as <span class="mono">ban_regex</span> per request. <strong>Custom patterns replace the server defaults for this chat</strong> (the fork's per-request override). Case-insensitive, enforced on a 512-char tail window.</p>
    <h4>Slop list (words / phrases) — opt-in</h4>
    <label class="check"><input type="checkbox" id="slop-preset" ${s.slopPreset ? "checked" : ""} ${presetRemote ? "disabled" : ""}>
      <span>Include common AI-slop words <span class="dim small">(${PR.SLOP_PRESET.length} curated phrases)</span></span></label>
    <textarea id="slop-text" class="mono" rows="6" placeholder="One word or phrase per line, e.g.&#10;delve&#10;a testament to" spellcheck="false">${h(slopText)}</textarea>
    <p class="dim small">Sent as <span class="mono">ban_slop</span> per request (empty = off). Exact phrase matching, case-insensitive, word-boundary aware — a banned word won't fire inside a longer word ("delve" still allows "delved"). Enforced in the engine with no backtracking; cost stays flat even for large lists.${presetRemote ? " <strong>Not available via " + h(remoteLabel()) + "</strong> — the text-only endpoint strips ban_slop; switch to the local server." : ""}</p>
    <h4>Stop strings</h4>
    ${stopRows}
    <button class="secondary small" id="stop-add">+ Add stop string</button>
    <p class="dim small">The persona's name is always added as a stop string to prevent impersonation. Custom stops replace server defaults.</p>
    <h4>Display rules (render-only)</h4>
    <label class="check"><input type="checkbox" data-set="plainAsterisks" ${s.plainAsterisks ? "checked" : ""}>
      <span>Plain-text asterisks <span class="dim small">— render *narration* as regular text (no asterisks, no italics); **bold** stays bold</span></span></label>
    <p class="dim small">Display-only: stored messages and everything sent to the model stay unchanged. Handy for models that wrap all narration in asterisks.</p>
    ${dispRows}
    <button class="secondary small" id="disp-add">+ Add display rule</button>
    <p class="dim small">Regex find/replace applied when rendering messages in this browser only — never sent to the server.</p>`;
}

function panelMacros() {
  const s = S.chat.settings;
  const agent = isAgentMode();
  const rows = S.userMacros.map((m, i) =>
    `<div class="macro-row">
       <input class="macro-name mono" data-macro-name="${i}" value="${h(m.name)}" placeholder="name" maxlength="40" spellcheck="false">
       <textarea class="macro-body" data-macro-body="${i}" rows="2" placeholder="Body — sent as your message when you type /${h(m.name)} (template macros allowed)">${h(m.body)}</textarea>
       <button class="icon-btn macro-del" data-i="${i}" title="Delete macro">🗑</button>
     </div>`).join("");
  const cmds = CMD.BUILTIN_COMMANDS.map((c) =>
    `<li><span class="mono">/${h(c.name)}${c.args ? " " + h(c.args) : ""}</span> <span class="dim small">— ${h(c.desc)}</span></li>`).join("");
  const ref = MC.MACRO_REFERENCE.map(([n, kind, desc]) =>
    `<li><span class="mono">${h(n)}</span> <span class="dim small">(${kind}) — ${h(desc)}</span></li>`).join("");
  return `
    <h4>Macros</h4>
    <p class="dim small">Type <span class="mono">/command</span> in the composer, or define your own quick macros below. Template <span class="mono">{{…}}</span> macros expand in your messages.</p>
    ${agent ? `<label class="check"><input type="checkbox" data-set="macrosEnabled" ${s.macrosEnabled ? "checked" : ""}> Expand template macros in this assistant chat</label>
    <p class="dim small">Off by default. When on, <span class="mono">{{…}}</span> macros expand in your messages and (static ones) in the system prompt.</p>` : ""}
    <h4>Your quick macros</h4>
    ${rows || '<div class="empty">No macros yet. Add one below, then run it with /name.</div>'}
    <div class="macro-add">
      <input id="macro-new-name" class="mono" placeholder="new macro name (e.g. greet)" maxlength="40" spellcheck="false">
      <textarea id="macro-new-body" rows="2" placeholder="Body, e.g. Hello {{char}}! It is {{time}}."></textarea>
      <button class="secondary small" id="macro-add">+ Add macro</button>
    </div>
    <h4>Slash commands</h4>
    <ul class="plain small">${cmds}</ul>
    <h4>Template macros</h4>
    <p class="dim small"><strong>Static</strong> macros expand everywhere (cards, system, messages). <strong>Dynamic</strong> macros (time/random/roll/…) expand in your messages and freeze into history; they stay literal in the cached system prefix so the prompt cache is never re-prefilled.</p>
    <ul class="plain small">${ref}</ul>`;
}

function panelLore() {
  const s = S.chat.settings;
  const attached = new Set(S.chat.bookIds || []);
  const charBooks = cast().map((c) => c.lorebookId).filter(Boolean);
  const rows = S.books.map((b) => {
    const viaChar = charBooks.includes(b.id);
    return `<label class="check"><input type="checkbox" data-book="${b.id}" ${attached.has(b.id) || viaChar ? "checked" : ""} ${viaChar ? "disabled" : ""}>
      ${h(b.name)} <span class="dim small">(${(b.entries || []).length} entries${viaChar ? ", via character" : ""})</span></label>`;
  }).join("");
  const journal = S.chat.messages.filter((m) => m.kind === "lore");
  return `
    <h4>Attached lorebooks</h4>
    ${rows || '<div class="empty">No lorebooks. Create one in the sidebar (Books tab).</div>'}
    <h4>Activation</h4>
    <div class="grid2">
      <div><label>Scan depth (messages)</label><input type="number" data-set="loreScanDepth" data-num="1" min="1" max="20" value="${s.loreScanDepth || 4}"></div>
      <div><label>Lore token budget</label><input type="number" data-set="loreBudget" data-num="1" min="100" max="25000" value="${s.loreBudget || 25000}"></div>
    </div>
    <label class="check"><input type="checkbox" data-set="loreSemantic" ${s.loreSemantic ? "checked" : ""} ${embedAvailable() ? "" : "disabled"}> Semantic activation (embeddings)${embedAvailable() ? "" : " — unavailable"}</label>
    <label class="check"><input type="checkbox" data-set="loreRerank" ${s.loreRerank ? "checked" : ""} ${rerankAvailable() ? "" : "disabled"}> Refine with reranker${rerankAvailable() ? "" : " — unavailable"}</label>
    <div class="grid2"><div><label>Cosine threshold</label><input type="number" step="0.05" min="0" max="1" data-set="loreThreshold" data-num="1" value="${s.loreThreshold || 0.6}"></div></div>
    <p class="dim small">Activated entries are inserted <strong>once</strong> as permanent lore messages — the prompt stays append-only, so lore never causes re-prefill. Constant entries live in the system prompt.</p>
    <h4>Activated this chat (${journal.length})</h4>
    <div class="lore-journal">${journal.map((m) => `<div class="lore-chip" title="${h(m.content)}">📖 ${h(m.title || m.name)}</div>`).join("") || '<span class="dim small">none yet</span>'}</div>`;
}

function panelKnowledge() {
  const s = S.chat.settings;
  const attached = new Set(S.chat.knowledgeIds || []);
  const docs = knowledgeLibrary();
  const rows = docs.map((d) => {
    const icon = d.kind === "directory" ? "📁" : "📄";
    const meta = d.kind === "directory" ? (d.files || []).length + " files" : A.fmtSize(K.docSize(d));
    return `<label class="check"><input type="checkbox" data-kb="${d.id}" ${attached.has(d.id) ? "checked" : ""}>
      ${icon} ${h(d.name)} <span class="dim small">(${meta}, ${d.fullContext ? "full context" : "semantic"})</span></label>`;
  }).join("");
  return `
    <h4>Attached knowledge</h4>
    ${rows || `<div class="empty">No documents in the ${isAgentMode() ? "coding" : "roleplay"} library. Add some in the sidebar (Knowledge tab).</div>`}
    <p class="dim small"><strong>Full context</strong> documents are included whole in every prompt. <strong>Semantic</strong> documents are searched by meaning — only relevant excerpts are added to your message${embedAvailable() ? "" : " (embeddings unavailable)"}. Toggle per document in the sidebar Knowledge tab.</p>
    <h4>Retrieval</h4>
    <label class="check"><input type="checkbox" data-set="kbSemantic" ${s.kbSemantic !== false ? "checked" : ""} ${embedAvailable() ? "" : "disabled"}> Semantic retrieval (embeddings)${embedAvailable() ? "" : " — unavailable"}</label>
    <label class="check"><input type="checkbox" data-set="kbRerank" ${s.kbRerank ? "checked" : ""} ${rerankAvailable() ? "" : "disabled"}> Refine with reranker${rerankAvailable() ? "" : " — unavailable"}</label>
    <div class="grid2">
      <div><label>Cosine threshold</label><input type="number" step="0.05" min="0" max="1" data-set="kbThreshold" data-num="1" value="${s.kbThreshold ?? 0.5}"></div>
      <div><label>Max excerpts (top-k)</label><input type="number" data-set="kbTopK" data-num="1" min="1" max="20" value="${s.kbTopK ?? 4}"></div>
    </div>
    <div class="grid2"><div><label>Knowledge token budget</label><input type="number" data-set="kbBudget" data-num="1" min="100" max="20000" value="${s.kbBudget ?? 2000}"></div></div>
    <h4>Embeddings &amp; rerank backends</h4>
    ${auxBackendSection()}
    <p class="dim small">Retrieved excerpts are added to your message at request time only — never stored in history, so the prompt cache stays intact. The roleplay and coding libraries are separate; documents never cross modes. Use the sidebar Knowledge tab's <strong>Export / Import library</strong> to move a library (content + embeddings) to another browser without re-processing.</p>`;
}

// Backend selector for embeddings + rerank (mirrors the image-gen backend UI):
// None / TabbyAPI (local aux models) / Custom API (browser-direct, key stored
// only in this browser). Shared by the Knowledge panel.
function auxBackendSection() {
  const eb = embedBackend(), rb = rerankBackend();
  const ec = embedApiCfg(), rc = rerankApiCfg();
  const sel = (id, cur, featOk) => `
    <select id="${id}">
      <option value="none" ${cur === "none" ? "selected" : ""}>None (disabled)</option>
      <option value="tabbyapi" ${cur === "tabbyapi" ? "selected" : ""} ${featOk ? "" : "disabled"}>TabbyAPI (local)${featOk ? "" : " — unavailable for your key"}</option>
      <option value="api" ${cur === "api" ? "selected" : ""}>Custom API (remote)</option>
    </select>`;
  const apiFields = (prefix, c, urlPh, modelPh) => `
    <div id="${prefix}-api-settings" ${(prefix === "embed" ? eb : rb) === "api" ? "" : "hidden"}>
      <p class="cast-warning">☁️ <strong>Custom ${prefix === "embed" ? "embeddings" : "rerank"} API (remote).</strong> ${prefix === "embed" ? "Texts" : "Queries and excerpts"} leave this device for the endpoint below. The key is stored only in this browser (localStorage). Works on BeaverNet and Custom API chats too.</p>
      <label>Base URL</label>
      <input id="${prefix}-url" value="${h(c.url || "")}" placeholder="${urlPh}">
      <label>API key</label>
      <input id="${prefix}-key" type="password" value="${h(c.key || "")}" placeholder="stored in this browser only">
      <label>Model</label>
      <input id="${prefix}-model" value="${h(c.model || "")}" placeholder="${modelPh}">
    </div>`;
  return `
    <label>Embeddings backend</label>
    ${sel("embed-backend", eb, !!(S.feat && S.feat.embeddings))}
    ${apiFields("embed", ec, "https://api.openai.com/v1", "text-embedding-3-small")}
    <label>Rerank backend</label>
    ${sel("rerank-backend", rb, !!(S.feat && S.feat.rerank))}
    ${apiFields("rerank", rc, "https://api.jina.ai/v1", "jina-reranker-v2-base-multilingual")}
    <p class="dim small">TabbyAPI uses this server's loaded embedding / rerank models. Custom API uses an OpenAI-compatible <span class="mono">/embeddings</span> endpoint and a Cohere/Jina-style <span class="mono">/rerank</span> endpoint (browser-direct). Changing the embeddings backend/model re-embeds semantic documents on next use.</p>`;
}

function panelImages() {
  const s = S.chat.settings;
  const chars = cast();
  // Backends: None (disabled), ComfyUI (local TabbyAPI proxy — only when the
  // server enabled it AND this key has allow_comfyui), RunPod API (browser-
  // direct; key lives in this browser, works on BeaverNet / Custom API too).
  const backend = imageBackend();
  const comfy = !!S.feat.comfyui;
  const rp = runpodCfg();
  const available = imageGenAvailable();
  const serverComfy = !!(S.info && S.info.aux_models && S.info.aux_models.comfyui
                         && S.info.aux_models.comfyui.loaded);
  const gateNote = backend === "runpod" && !rp.apiKey
    ? `<p class="cast-warning">RunPod API is selected but no API key is set — enter one below. Image prompts will go to RunPod (remote), not this server.</p>`
    : backend === "runpod"
      ? `<p class="cast-warning">☁️ <strong>RunPod API active (remote).</strong> Image prompts leave this device for api.runpod.ai — do not send anything you would not want a third party to see.</p>`
    : backend === "comfyui" && !comfy
      ? (serverComfy
        ? `<p class="cast-warning">Your key lacks ComfyUI access — an admin can grant it on the console's Keys tab (Comfy column).</p>`
        : `<p class="cast-warning">ComfyUI image generation is unavailable on this server.</p>`)
    : "";
  const dis = available ? "" : "disabled";
  return `
    ${gateNote}
    <h4>Generate</h4>
    <div class="row wrap">
      <button class="secondary small" id="img-scene" ${dis}>🌄 Scene image</button>
      <button class="secondary small" id="img-bg" ${dis}>🏞 Background</button>
    </div>
    ${chars.map((c) => {
      const emo = S.chat.emotions[c.name];
      return `<div class="img-char-row"><span>${h(c.name)}</span>
        <button class="secondary small img-portrait" data-id="${c.id}" ${dis}>Portrait</button>
        <select class="img-emo" data-id="${c.id}">${P.EMOTIONS.map((e) => `<option ${emo && emo.emotion === e ? "selected" : ""}>${e}</option>`).join("")}</select>
        <button class="secondary small img-emo-gen" data-id="${c.id}" ${dis}>Emotion sprite</button>
      </div>`;
    }).join("")}
    <h4>Backend</h4>
    <label>Image generation backend</label>
    <select id="img-backend">
      <option value="none" ${backend === "none" ? "selected" : ""}>None (disabled)</option>
      <option value="comfyui" ${backend === "comfyui" ? "selected" : ""} ${comfy ? "" : "disabled"}>ComfyUI (local)${comfy ? "" : " — unavailable for your key"}</option>
      <option value="runpod" ${backend === "runpod" ? "selected" : ""}>RunPod API (remote)</option>
    </select>
    <div id="runpod-settings" ${backend === "runpod" ? "" : "hidden"}>
      <p class="cast-warning">☁️ <strong>RunPod API (remote).</strong> The key is stored only in this browser (localStorage) and sent only to api.runpod.ai. Image prompts leave this device — avoid erotic / sensitive prompts here. Works on BeaverNet and Custom API chats too.</p>
      <label>RunPod API key</label>
      <input id="runpod-key" type="password" value="${h(rp.apiKey || "")}" placeholder="RunPod API key (stored in this browser only)">
      <label>Endpoint ID</label>
      <input id="runpod-endpoint" value="${h(rp.endpointId || "wan-2-6-t2i")}">
      <label class="check"><input type="checkbox" id="runpod-safety" ${rp.safety ? "checked" : ""}> Enable safety checker</label>
    </div>
    <h4>Settings</h4>
    <div class="grid2">
      <div><label>Style</label><select data-set="imgStyle">
        <option value="lineart" ${imgStyle() === "lineart" ? "selected" : ""}>Line art (default)</option>
        <option value="illustration" ${imgStyle() === "illustration" ? "selected" : ""}>Illustration (color)</option>
      </select></div>
      <div><label>Model (unet)</label><input data-set="imgModel" value="${h(s.imgModel || "")}" placeholder="workflow default"></div>
      <div><label>Steps</label><input type="number" data-set="imgSteps" data-num="1" min="1" max="50" value="${s.imgSteps || 8}"></div>
    </div>
    <label class="check"><input type="checkbox" id="img-auto-avatar" ${S.autoAvatar ? "checked" : ""} ${available ? "" : "disabled"}> Auto-generate avatars for new characters &amp; personas (all chats)${available ? "" : " — no image backend available"}</label>
    <label class="check"><input type="checkbox" data-set="imgReplyScene" ${s.imgReplyScene ? "checked" : ""} ${available ? "" : "disabled"}> Scene image on every reply — generation starts before the reply, from your action + the scene${available ? "" : " — no image backend available"}</label>
    <label class="check"><input type="checkbox" data-set="imgAutoScene" ${s.imgAutoScene ? "checked" : ""} ${available ? "" : "disabled"}> Auto scene image every N turns${available ? "" : " — no image backend available"}</label>
    <div class="grid2"><div><label>N turns</label><input type="number" data-set="imgAutoSceneEvery" data-num="1" min="2" max="100" value="${s.imgAutoSceneEvery || 10}"></div></div>
    <p class="dim small">ComfyUI images generate through the server's proxy (one at a time); RunPod images go browser-direct to api.runpod.ai with the key stored in this browser only. The style mode applies to every image — portraits, scenes, backgrounds, avatars and per-reply images; line art is the default. New characters and personas get an auto avatar by default when an image backend is available; auto scene images stay opt-in to keep load low. The per-reply scene image shows what is happening in the scene, appears above the reply when ready and never delays the text; it supersedes the every-N-turn option. ${available ? "" : "<strong>No image backend available.</strong>"}</p>
    <button class="secondary small" id="img-gallery">Open gallery</button>`;
}

function panelVoice() {
  const s = S.chat.settings;
  const voiceOpts = (sel) =>
    `<option value="">narrator default</option>` +
    S.voices.map((v) => `<option value="${h(v.id)}" ${sel === v.id ? "selected" : ""}>${h(v.id)}${v.description ? " — " + h(v.description) : ""}</option>`).join("");
  const charRows = cast().map((c) =>
    `<label>${h(c.name)}</label><select data-charvoice="${c.id}">${voiceOpts(c.voice)}</select>`
  ).join("");
  const backendHtml = ttsBackendSection();
  if (!ttsAvailable()) {
    return `${backendHtml}
    <div class="empty">TTS is unavailable for the selected backend. Choose TabbyAPI (needs a key with TTS access) or a Custom API endpoint above.</div>`;
  }
  return `
    ${backendHtml}
    <label class="check"><input type="checkbox" data-set="ttsEnabled" ${s.ttsEnabled ? "checked" : ""}> Enable voice playback</label>
    <label class="check"><input type="checkbox" data-set="ttsAuto" ${s.ttsAuto ? "checked" : ""}> Auto-read new replies</label>
    <h4>Narrator voice</h4>
    <select data-set="ttsNarratorVoice">${voiceOpts(s.ttsNarratorVoice)}</select>
    <h4>Per-character voices</h4>
    ${charRows || '<div class="dim small">No characters in chat.</div>'}
    <div class="grid2"><div><label>Speed</label><input type="number" step="0.05" min="0.5" max="2" data-set="ttsSpeed" data-num="1" value="${s.ttsSpeed || 1}"></div></div>
    <button class="secondary small" id="tts-stop">⏹ Stop playback</button>
    <p class="dim small">Each character speaks with their own voice; narration uses the narrator voice. Long text is chunked at sentence boundaries.</p>`;
}

// TTS backend selector (mirrors embeddings/rerank): None / TabbyAPI (local) /
// Custom API (browser-direct OpenAI-compatible /audio/speech).
function ttsBackendSection() {
  const tb = ttsBackend();
  const c = ttsApiCfg();
  const featOk = !!(S.feat && S.feat.tts);
  return `
    <h4>Voice backend</h4>
    <label>TTS backend</label>
    <select id="tts-backend">
      <option value="none" ${tb === "none" ? "selected" : ""}>None (disabled)</option>
      <option value="tabbyapi" ${tb === "tabbyapi" ? "selected" : ""} ${featOk ? "" : "disabled"}>TabbyAPI (local)${featOk ? "" : " — unavailable for your key"}</option>
      <option value="api" ${tb === "api" ? "selected" : ""}>Custom API (remote)</option>
    </select>
    <div id="tts-api-settings" ${tb === "api" ? "" : "hidden"}>
      <p class="cast-warning">☁️ <strong>Custom TTS API (remote).</strong> Reply text leaves this device for the endpoint below. The key is stored only in this browser (localStorage). Works on BeaverNet and Custom API chats too.</p>
      <label>Base URL</label>
      <input id="tts-url" value="${h(c.url || "")}" placeholder="https://api.openai.com/v1">
      <label>API key</label>
      <input id="tts-key" type="password" value="${h(c.key || "")}" placeholder="stored in this browser only">
      <label>Model</label>
      <input id="tts-model" value="${h(c.model || "")}" placeholder="gpt-4o-mini-tts">
      <label>Default voice</label>
      <input id="tts-voice" value="${h(c.voice || "")}" placeholder="alloy">
    </div>
    <p class="dim small">TabbyAPI uses this server's loaded TTS model and voice list. Custom API uses an OpenAI-compatible <span class="mono">/audio/speech</span> endpoint (browser-direct); set a default voice above.</p>`;
}

function panelProvider() {
  const b = S.bnet || {};
  const seen = new Set();
  const opts = [];
  for (const m of S.bnetModels || []) {
    if (!m || !m.id || seen.has(m.id) || m.is_alias) continue;
    seen.add(m.id);
    opts.push(m);
  }
  opts.sort((a, z) =>
    (a.is_pool ? 0 : 1) - (z.is_pool ? 0 : 1) ||
    (a.unstable ? 1 : 0) - (z.unstable ? 1 : 0) ||
    String(a.id).localeCompare(String(z.id))
  );
  const modelOpts = opts.map((m) => {
    const lim = m.limits || {};
    const info = [lim.context_length ? `ctx ${lim.context_length}` : "", lim.max_tokens ? `max ${lim.max_tokens}` : "", m.unstable ? "unstable" : ""].filter(Boolean).join(" · ");
    return `<option value="${h(m.id)}" ${b.model === m.id ? "selected" : ""}>${h(m.id)}${m.is_pool ? " (my pool)" : ""}${info ? " — " + h(info) : ""}</option>`;
  }).join("");
  const cu = S.custom || {};
  const kind = remoteKind();
  const cuOpts = (S.customModels || [])
    .filter((m) => m && m.id)
    .map((m) => {
      const cl = (m.limits && m.limits.context_length) || m.context_length || m.max_model_len;
      return `<option value="${h(m.id)}" ${cu.model === m.id ? "selected" : ""}>${h(m.id)}${cl ? " — ctx " + cl : ""}</option>`;
    }).join("");
  return `
    ${S.bnetOnly ? `<div class="provider-login">
      <p class="dim small">You're in <strong>BeaverNet-only mode</strong> (LLM chat only). Log into the TabbyAPI server to unlock embeddings, rerank, vision, TTS and image generation.</p>
      <button class="primary small" id="provider-login">Login to TabbyAPI server</button>
    </div>` : S.customOnly ? `<div class="provider-login">
      <p class="dim small">You're in <strong>Custom API mode</strong> — chat goes straight from this browser to <span class="mono">${h(customBase())}</span>. Text chat only; embeddings, rerank, vision, TTS, image generation and MCP tools need the built-in TabbyAPI server.</p>
      <button class="primary small" id="provider-login">Change server / sign in</button>
    </div>` : ""}
    <h4>Chat endpoint</h4>
    <p class="dim small"><strong>Local</strong> uses this TabbyAPI server (all features). <strong>BeaverNet</strong> and <strong>Custom API</strong> are browser-direct, <strong>text-only</strong> endpoints — chat text goes straight from this browser to the endpoint and this server never sees it. Embeddings, rerank, TTS and image generation always stay on this server. Keys are stored only in this browser.</p>
    <select id="provider-mode" ${remoteOnly() ? "disabled" : ""}>
      <option value="local" ${kind === "local" ? "selected" : ""}>Local — this TabbyAPI server</option>
      <option value="bnet" ${kind === "bnet" ? "selected" : ""}>BeaverNet — net.beaverai.org</option>
      <option value="custom" ${kind === "custom" ? "selected" : ""}>Custom API — your own endpoint</option>
    </select>
    <div id="provider-bnet" ${kind === "custom" ? "hidden" : ""}>
      <h4>BeaverNet</h4>
      <p class="dim small">OpenAI-compatible community providers at <strong>net.beaverai.org</strong>. Get a key at net.beaverai.org/account.</p>
      <label>API key (bn-…)</label>
      <input id="bn-key" type="password" value="${h(b.key || "")}" placeholder="bn-… — empty = keyless (512-token cap)">
      <div class="row"><button class="secondary small" id="bn-check">Check key</button><span class="dim small" id="bn-key-status"></span></div>
      <label>Model / provider</label>
      <select id="bn-model"><option value="beaverlite" ${!b.model || b.model === "beaverlite" ? "selected" : ""}>Automatic (beaverlite)</option>${modelOpts}</select>
      <div class="row"><button class="secondary small" id="bn-refresh">Refresh models</button><span class="dim small" id="bn-status">${h(S.bnetStatus || "")}</span></div>
      <label>Custom model or pool (optional)</label>
      <input id="bn-custom" value="${h(b.custom || "")}" placeholder="provider/model or @pool — overrides the dropdown">
    </div>
    <div id="provider-custom" ${kind !== "custom" ? "hidden" : ""}>
      <h4>Custom API — your own endpoint</h4>
      <p class="dim small">Any OpenAI-compatible API (vLLM, llama.cpp, OpenRouter, …). Enter the base URL (usually ending in <span class="mono">/v1</span>) and your API key. Requests go straight from this browser to that URL — nothing is proxied through this server.</p>
      <p class="dim small" id="cu-fork-note">${cu.isFork
        ? "✓ TabbyAPI fork detected — fork sampling features (antislop ban-regex, response prefix, reasoning budget, logprobs) are sent."
        : "Generic OpenAI-compatible endpoint — fork-only sampling fields are stripped from requests."}</p>
      <label>Base URL</label>
      <input id="cu-url" value="${h(cu.url || "")}" placeholder="https://your-host/v1">
      <label>API key</label>
      <input id="cu-key" type="password" value="${h(cu.key || "")}" placeholder="your API key">
      <div class="row"><button class="secondary small" id="cu-check">Check connection</button><span class="dim small" id="cu-key-status"></span></div>
      <label>Model</label>
      <select id="cu-model"><option value="" ${!cu.model ? "selected" : ""}>— pick or enter a model —</option>${cuOpts}</select>
      <div class="row"><button class="secondary small" id="cu-refresh">Refresh models</button><span class="dim small" id="cu-status">${h(S.customStatus || "")}</span></div>
      <label>Model name (optional override)</label>
      <input id="cu-custom" value="${h(cu.custom || "")}" placeholder="model id — overrides the dropdown">
    </div>
    <p class="dim small">Changes apply to the next message. Replies with images in context use the local server (external endpoints are text-only).</p>`;
}

// Fork detection: the fork's public /web/info carries page+model+api blocks.
// Generic OAI servers 404 or lack the shape → fork-only fields stay stripped.
async function probeCustomFork(base) {
  try { return api.isForkInfo(await api.extWebInfo(base)); }
  catch { return false; }
}

async function refreshCustomModels() {
  if (S.customLoading) return;
  const base = customBase();
  if (!base) {
    S.customStatus = "Enter a base URL first.";
    if (S.panelTab === "provider") renderPanel();
    return;
  }
  S.customLoading = true;
  S.customStatus = "Loading models…";
  if (S.panelTab === "provider") renderPanel();
  try {
    const list = await api.extModels(base, S.custom.key);
    S.customModels = list;
    S.customLoaded = true;
    const ids = new Set(list.map((m) => m && m.id));
    if (S.custom.model && !ids.has(S.custom.model)) {
      S.custom.model = "";
      await saveCustom();
      S.customStatus = `${list.length} models — saved model unavailable, pick one`;
    } else {
      S.customStatus = `${list.length} models loaded`;
    }
  } catch (e) {
    S.customStatus = "Model list failed: " + api.featureNotice(e);
  }
  const fork = await probeCustomFork(base);
  if (!!S.custom.isFork !== fork) { S.custom.isFork = fork; await saveCustom(); }
  S.customLoading = false;
  updateCtxMeter();
  if (S.panelTab === "provider") renderPanel();
}

async function refreshBnetModels() {
  if (S.bnetLoading) return;
  S.bnetLoading = true;
  S.bnetStatus = "Loading models…";
  if (S.panelTab === "provider") renderPanel();
  try {
    const list = await api.bnetModels(S.bnet.key);
    S.bnetModels = list;
    S.bnetLoaded = true;
    const ids = new Set(list.map((m) => m && m.id));
    if (S.bnet.model && S.bnet.model !== "beaverlite" && !ids.has(S.bnet.model)) {
      S.bnet.model = "beaverlite";
      S.bnetPrefer = "";
      await saveBnet();
      S.bnetStatus = `${list.length} models — saved model unavailable, using Automatic`;
    } else {
      S.bnetStatus = `${list.length} models loaded`;
    }
  } catch (e) {
    S.bnetStatus = "Model list failed: " + api.featureNotice(e);
  }
  S.bnetLoading = false;
  updateCtxMeter();
  if (S.panelTab === "provider") renderPanel();
}

function panelAdvanced() {
  const s = S.chat.settings;
  const { used, budget } = ctxStats();
  return `
    <h4>Appearance</h4>
    <label>Theme</label>
    <select data-theme-select aria-label="Color theme"></select>
    <p class="dim small">Dark is the default. The choice applies to the landing page, admin console and chat on this device.</p>
    <h4>Reasoning / thinking</h4>
    <label>reasoning_effort</label>
    <select data-set="reasoningEffort">
      ${["auto", "none", "minimal", "low", "medium", "high", "xhigh"].map((e) => `<option ${s.reasoningEffort === e ? "selected" : ""}>${e}</option>`).join("")}
    </select>
    <label class="check"><input type="checkbox" data-set="enableThinking" ${s.enableThinking !== false ? "checked" : ""}> Enable thinking</label>
    <p class="dim small">Off sends <span class="mono">chat_template_kwargs.enable_thinking=false</span>, which stops the server force-opening the thought channel so the model answers directly. Use for tunes that think but never emit a reply. Note <span class="mono">reasoning_effort: none</span> does NOT disable thinking on Muse (it aliases to low).</p>
    <div class="grid2"><div><label>Reasoning budget tokens (0 = server default)</label><input type="number" data-set="reasoningBudget" data-num="1" min="0" value="${s.reasoningBudget || 0}"></div></div>
    <h4>Macros & commands</h4>
    <label class="check"><input type="checkbox" data-set="macrosCommandsEnabled" ${s.macrosCommandsEnabled !== false ? "checked" : ""}> Enable template macros, slash commands &amp; /btw side chat</label>
    <p class="dim small">On by default. Turn off to disable <span class="mono">{{…}}</span> expansion, <span class="mono">/commands</span> and the ⌘ picker for this chat — the composer then sends your text exactly as typed (useful for isolating problems).</p>
    <h4>Logprobs</h4>
    <label class="check"><input type="checkbox" data-set="logprobs" ${s.logprobs ? "checked" : ""}> Collect token logprobs</label>
    <div class="grid2"><div><label>Top alternatives</label><input type="number" data-set="topLogprobs" data-num="1" min="1" max="5" value="${s.topLogprobs || 3}"></div></div>
    <p class="dim small">Server note: logprobs are returned on the single-job path only (concurrent batch streams return tokens only).</p>
    <h4>Context</h4>
    <div class="kv">
      <div><span>Estimated prompt</span><span>~${used.toLocaleString()} tok</span></div>
      <div><span>Budget (max context − reserve)</span><span>${budget.toLocaleString()} tok</span></div>
      <div><span>Calibration (tok/char)</span><span>${S.chat.calib ? S.chat.calib.toFixed(4) : "uncalibrated"}</span></div>
      <div><span>${remoteActive() ? (remoteKind() === "custom" ? (activeCustomContext() ? "Custom API context (" + h(activeCustomContext().src) + ")" : "Custom API context (estimate)") : (activeBnetContext() ? "BeaverNet context (" + h(activeBnetContext().src) + ")" : "BeaverNet context (estimate)")) : "Server max_seq_len"}</span><span>${activeContextLen().toLocaleString()}</span></div>
    </div>
    <p class="dim small">Continuations are append-only → cached K/V is reused, no re-prefill. Edits to old messages or the system block reprocess their suffix.</p>
    <h4>Data — this chat</h4>
    <div class="row wrap">
      <select id="exp-format" title="Export format">
        <option value="md">Markdown (.md)</option>
        <option value="txt">Plain text (.txt)</option>
        <option value="pdf">PDF (print dialog)</option>
        <option value="json">JSON (re-importable)</option>
      </select>
      <button class="primary small" id="exp-chat">Export chat</button>
      <button class="secondary small" id="imp-chat">Import chat</button>
    </div>
    <label class="check"><input type="checkbox" id="exp-assets"> Include generated images in JSON export</label>
    <p class="dim small">Markdown / text / PDF save the transcript for reading or archiving — PDF opens the browser print dialog (choose “Save as PDF”). JSON keeps the full chat (settings, tool history, optional generated images) and can be re-imported with <strong>Import chat</strong> in either mode.</p>
    <h4>Data — global backup / restore</h4>
    <div class="row wrap">
      <button class="primary small" id="backup-all">Backup everything</button>
      <button class="secondary small" id="restore-all">Restore everything</button>
      <button class="secondary small" id="save-config">Save config (login + backends)</button>
    </div>
    <p class="dim small"><strong>Backup everything</strong> saves ALL chats, characters, lorebooks, personas, generated images and settings (sampler presets, BeaverNet config, active chat) to one JSON file. <strong>Restore</strong> merges it into the current data or replaces everything. Your server API keys are never included.</p>
    <p class="dim small"><strong>Save config</strong> writes a small portable JSON with your login (server key / custom provider / BeaverNet) and the image, embeddings, rerank and TTS backend selections. Use <strong>📂 Load config file</strong> on the login page to sign in on another browser/device. ⚠ This file <strong>contains your API keys</strong> — store it privately.</p>
    <h4>Encrypted server sync</h4>
    ${S.syncActive ? `
    <div id="sync-status">${syncStatusHtml()}</div>
    <div class="row wrap">
      <button class="primary small" id="sync-now">Sync now</button>
      <button class="secondary small" id="sync-pause">${SYNC.isPaused() ? "Resume" : "Pause"}</button>
      <button class="secondary small" id="sync-stop">Sign out of sync</button>
    </div>
    <p class="dim small">Your full library + images auto-sync to the server, end-to-end encrypted (last-write-wins per record). Post-quantum hybrid: a random AES-256-GCM data key is wrapped under your Argon2id passphrase <em>and</em> ML-KEM-1024. The server stores only ciphertext — it cannot read your data. A passphrase is required every session. Simultaneous edits resolve to the newer change.</p>
    ` : `
    <p class="dim small">Optional: keep an end-to-end-encrypted copy of your chats on the TabbyAPI server and auto-sync across devices. Sign out, then use the <strong>🔐 Encrypted sync</strong> login (API key + passphrase) to enable it. Your passphrase never leaves this browser.</p>
    `}
    <h4>Key</h4>
    <div class="kv"><div><span>Signed in as</span><span>${h(S.keyLabel)}</span></div>
    <div><span>Storage namespace</span><span class="mono small">${h(S.ns.slice(0, 12))}…</span></div></div>
    ${remoteOnly() ? `
    <p class="dim small"><strong>${S.customOnly ? "Custom API mode" : "BeaverNet-only mode"}.</strong> LLM chat works; embeddings, rerank, vision, TTS, image generation and MCP tools are disabled. ${S.customOnly ? "Connect to the built-in TabbyAPI server to unlock them." : "Log into the TabbyAPI server to unlock them."}</p>
    <div class="row wrap">
      <button class="primary small" id="key-login-server">${S.customOnly ? "Change server / sign in" : "Login to TabbyAPI server"}</button>
      <button class="secondary small" id="key-logout">Sign out</button>
    </div>` : `
    <div class="row wrap">
      <button class="secondary small" id="key-remember">Remember key on device</button>
      <button class="secondary small" id="key-switch">Switch key</button>
      <button class="secondary small" id="key-logout">Sign out</button>
    </div>`}`;
}

function bindPanel(body) {
  // Theme picker (device-wide; shared with the landing/admin pages)
  const themeSel = body.querySelector("select[data-theme-select]");
  if (themeSel && window.Theme) window.Theme.bindSelect(themeSel);
  // Generic settings bindings
  body.querySelectorAll("[data-set]").forEach((inp) => {
    const key = inp.dataset.set;
    const evt = inp.type === "checkbox" || inp.tagName === "SELECT" ? "change" : "input";
    inp.addEventListener(evt, async () => {
      let val;
      if (inp.type === "checkbox") val = inp.checked;
      else if (inp.dataset.num) val = parseFloat(inp.value) || 0;
      else val = inp.value;
      if (key === "personaId") S.chat.personaId = val || null;
      else if (key === "tags") S.chat.tags = parseTagsInput(val);
      else if (key === "universe" || key === "narrationPrompt" || key === "systemOverride" || key === "narrationMode" || key === "systemPrompt" || key === "topSystem") S.chat[key] = val;
      else if (key === "compactThreshold") S.chat.settings.compactThreshold = Math.min(0.95, Math.max(0.5, val / 100));
      else S.chat.settings[key] = val;
      if (key === "reasoningEffort") renderComposerOpts();
      // Toggling compaction swaps the Scene-tab section (compaction controls
      // vs story continuation) — re-render immediately.
      if (key === "compactEnabled") { await saveChat(); renderPanel(); updateCtxMeter(); return; }
      // Display-only toggle: re-render the transcript immediately.
      if (key === "plainAsterisks") { saveChatSoon(); renderMessages(); return; }
      saveChatSoon();
      updateCtxMeter();
    });
  });
  // Scene Cast
  const SC_SCHEDULE_KEYS = new Set(["enabled", "shape", "minPresent", "maxChurn", "joinSlot", "exitSlot", "horizon"]);
  body.querySelectorAll("[data-sc]").forEach((inp) => {
    const key = inp.dataset.sc;
    const evt = inp.type === "checkbox" || inp.tagName === "SELECT" ? "change" : "input";
    inp.addEventListener(evt, async () => {
      const sc = { ...C.defaultSceneCast(), ...(S.chat.settings.sceneCast || {}) };
      sc[key] = inp.type === "checkbox" ? inp.checked : inp.dataset.num ? (parseFloat(inp.value) || 0) : inp.value;
      S.chat.settings.sceneCast = sc;
      if (SC_SCHEDULE_KEYS.has(key)) {
        const names = cast().map((c) => c.name);
        if (!sc.enabled) {
          // keep runtime state; re-enabling resumes it
        } else if (!S.chat.cast || !S.chat.cast.events.length) {
          C.initCast(S.chat, names, sc);
        } else if (key !== "enabled") {
          toast("Schedule settings apply after “Reset cast schedule” (the scene is already running).", "info");
        }
        await saveChat();
        renderPanel();
        return;
      }
      // autoTrack gates the visibility of the autoProfile / sceneShift options.
      if (key === "autoTrack") { await saveChat(); renderPanel(); return; }
      saveChatSoon();
    });
  });
  body.querySelectorAll("[data-sc-list]").forEach((ta) => {
    ta.addEventListener("input", () => {
      const sc = { ...C.defaultSceneCast(), ...(S.chat.settings.sceneCast || {}) };
      sc[ta.dataset.scList] = ta.value.split("\n");
      S.chat.settings.sceneCast = sc;
      saveChatSoon();
    });
  });
  const scReset = body.querySelector("#sc-reset");
  if (scReset) scReset.addEventListener("click", async () => {
    const ok = await confirmDlg(
      "Reset cast schedule",
      "<p>Rebuild the Scene Cast plan from the next reply: every current character starts present, events are cleared. The transcript is not changed.</p>",
      "Reset"
    );
    if (!ok) return;
    C.initCast(S.chat, cast().map((c) => c.name), sceneCastSettings(S.chat));
    await saveChat();
    renderPanel();
    toast("Cast schedule reset.", "ok");
  });
  // Samplers
  body.querySelectorAll("[data-sampler]").forEach((inp) => {
    const key = inp.dataset.sampler;
    const evt = inp.type === "checkbox" ? "change" : "input";
    inp.addEventListener(evt, () => {
      const s = S.chat.settings.samplers;
      if (inp.type === "checkbox") {
        if (inp.checked) s[key] = true; else delete s[key];
      } else if (inp.value === "") {
        delete s[key];
      } else if (inp.dataset.json) {
        try { s[key] = JSON.parse(inp.value); inp.classList.remove("bad"); }
        catch { inp.classList.add("bad"); }
      } else if (inp.type === "number") {
        const n = parseFloat(inp.value);
        if (!isNaN(n)) s[key] = n;
      } else {
        s[key] = inp.value;
      }
      saveChatSoon();
    });
  });
  // Lorebook attach
  body.querySelectorAll("[data-book]").forEach((inp) =>
    inp.addEventListener("change", async () => {
      const id = inp.dataset.book;
      const set = new Set(S.chat.bookIds || []);
      if (inp.checked) set.add(id); else set.delete(id);
      S.chat.bookIds = [...set];
      await saveChat();
      updateCtxMeter();
    })
  );
  // Knowledge attach
  body.querySelectorAll("[data-kb]").forEach((inp) =>
    inp.addEventListener("change", async () => {
      const id = inp.dataset.kb;
      const set = new Set(S.chat.knowledgeIds || []);
      if (inp.checked) set.add(id); else set.delete(id);
      S.chat.knowledgeIds = [...set];
      await saveChat();
      updateCtxMeter();
    })
  );
  // Per-character voice
  body.querySelectorAll("[data-charvoice]").forEach((sel) =>
    sel.addEventListener("change", async () => {
      const c = S.characters.find((x) => x.id === sel.dataset.charvoice);
      if (c) { c.voice = sel.value; await store.put("characters", c); }
    })
  );
  // Buttons
  const on = (id, fn) => { const el = body.querySelector("#" + id); if (el) el.addEventListener("click", fn); };
  // Login to TabbyAPI from BeaverNet-only mode (replaces the removed banner).
  on("provider-login", () => { store.clearSessionKey(); S.bnetOnly = false; S.customOnly = false; api.setKey(null); S.key = null; showLogin(store.rememberedKeys()); });
  // Chat endpoint selector (Local / BeaverNet / Custom API) — global per-user
  // prefs, browser-only. The two external endpoints are mutually exclusive.
  const modeSel = body.querySelector("#provider-mode");
  if (modeSel) modeSel.addEventListener("change", async () => { await setRemote(modeSel.value); renderPanel(); });
  // BeaverNet config
  const keyInp = body.querySelector("#bn-key");
  if (keyInp) {
    const modelSel = body.querySelector("#bn-model");
    const customInp = body.querySelector("#bn-custom");
    keyInp.addEventListener("change", async () => {
      const k = keyInp.value.trim();
      if (S.bnetOnly) {
        // In public mode the bn- key IS the identity (storage namespace) — re-enter.
        if (k !== S.bnet.key) await enterBnetOnly(k);
        return;
      }
      S.bnet.key = k; await saveBnet();
    });
    modelSel.addEventListener("change", async () => { S.bnet.model = modelSel.value; S.bnetPrefer = ""; await saveBnet(); updateCtxMeter(); });
    customInp.addEventListener("change", async () => { S.bnet.custom = customInp.value.trim(); S.bnetPrefer = ""; await saveBnet(); updateCtxMeter(); });
    on("bn-check", async () => {
      const st = body.querySelector("#bn-key-status");
      S.bnet.key = keyInp.value.trim();
      await saveBnet();
      if (!S.bnet.key) { st.textContent = "No key — keyless mode (512-token cap)."; return; }
      st.textContent = "Checking…";
      try {
        const me = await api.bnetMe(S.bnet.key);
        st.textContent = "✓ Key valid" + (me && me.name ? " — " + me.name : "");
      } catch (e) {
        st.textContent = e.status === 401 ? "Invalid key." : api.featureNotice(e);
      }
    });
    on("bn-refresh", () => refreshBnetModels());
    if (bnetActive() && !S.bnetLoaded && !S.bnetLoading) refreshBnetModels();
  }
  // Custom API config (user-supplied OpenAI-compatible endpoint)
  const cuUrl = body.querySelector("#cu-url");
  if (cuUrl) {
    const cuKey = body.querySelector("#cu-key");
    const cuModelSel = body.querySelector("#cu-model");
    const cuCustom = body.querySelector("#cu-custom");
    cuUrl.addEventListener("change", async () => {
      const v = cuUrl.value.trim();
      if (S.customOnly) {
        // In Custom-API-only mode the server URL + key ARE the identity
        // (storage namespace) — re-enter when they change.
        if (api.normalizeBase(v) !== customBase()) await enterCustomOnly(v, S.custom.key, S.custom.model, {});
        return;
      }
      S.custom.url = v; S.customLoaded = false; await saveCustom();
    });
    cuKey.addEventListener("change", async () => {
      const v = cuKey.value.trim();
      if (S.customOnly) {
        if (v !== S.custom.key) await enterCustomOnly(S.custom.url, v, S.custom.model, {});
        return;
      }
      S.custom.key = v; await saveCustom();
    });
    cuModelSel.addEventListener("change", async () => { S.custom.model = cuModelSel.value; await saveCustom(); updateCtxMeter(); });
    cuCustom.addEventListener("change", async () => { S.custom.custom = cuCustom.value.trim(); await saveCustom(); updateCtxMeter(); });
    on("cu-check", async () => {
      if (S.customOnly) {
        await enterCustomOnly(cuUrl.value, cuKey.value, cuModelSel.value || S.custom.model, {});
        return;
      }
      const st = body.querySelector("#cu-key-status");
      S.custom.url = cuUrl.value.trim();
      S.custom.key = cuKey.value.trim();
      await saveCustom();
      const base = customBase();
      if (!base) { st.textContent = "Enter a base URL first."; return; }
      st.textContent = "Checking…";
      try {
        const list = await api.extModels(base, S.custom.key);
        S.customModels = list; S.customLoaded = true;
        S.custom.isFork = await probeCustomFork(base);
        await saveCustom();
        S.customStatus = "✓ Connected — " + list.length + " models";
        renderPanel();
      } catch (e) {
        st.textContent = e.status === 401 ? "Invalid key (401)." : e.status === 403 ? "Forbidden (403)." : api.featureNotice(e);
      }
    });
    on("cu-refresh", () => refreshCustomModels());
    if (customActive() && customBase() && !S.customLoaded && !S.customLoading) refreshCustomModels();
  }
  on("narration-reset", async () => { S.chat.narrationPrompt = ""; await saveChat(); renderPanel(); });
  on("world-edit", () => worldEditor(S.chat));
  on("cyoa-edit", () => cyoaEditor(S.chat));
  on("cyoa-spend", () => cyoaSpendEditor(S.chat));
  on("gacha-view", () => gachaViewer(S.chat));
  on("rpg-enable", async () => {
    const cb = body.querySelector("#rpg-enable");
    if (!S.chat.rpg) S.chat.rpg = CG.defaultRpg(store.uid);
    else S.chat.rpg.enabled = cb.checked;
    await saveChat();
    renderPanel();
    updateCtxMeter();
  });
  on("rpg-edit", () => rpgEditor(S.chat));
  on("patron-enable", async () => {
    const cb = body.querySelector("#patron-enable");
    if (!S.chat.patron) S.chat.patron = CG.defaultPatron();
    else S.chat.patron.enabled = cb.checked;
    await saveChat();
    renderPanel();
    updateCtxMeter();
  });
  on("patron-summon", () => { if (!S.streaming) void runPatronPass(S.chat, true); });
  const patronName = body.querySelector("#patron-name");
  if (patronName) patronName.addEventListener("change", async () => {
    S.chat.patron.name = patronName.value.trim() || "The ROB";
    await saveChat();
  });
  const patronNature = body.querySelector("#patron-nature");
  if (patronNature) patronNature.addEventListener("change", async () => {
    S.chat.patron.nature = patronNature.value;
    await saveChat();
  });
  const patronEvery = body.querySelector("#patron-every");
  if (patronEvery) patronEvery.addEventListener("change", async () => {
    S.chat.patron.every = Math.max(1, Math.min(20, parseInt(patronEvery.value, 10) || 3));
    await saveChat();
  });
  on("isekai-enable", async () => {
    const cb = body.querySelector("#isekai-enable");
    if (!S.chat.isekai) {
      S.chat.isekai = IK.defaultIsekai();
      // Arm the isekai RPG sheet when RPG mode is off (existing sheets stay).
      if (!S.chat.rpg || !S.chat.rpg.enabled) S.chat.rpg = IK.defaultIsekaiRpg(store.uid);
    } else S.chat.isekai.enabled = cb.checked;
    await saveChat();
    renderPanel();
    updateCtxMeter();
  });
  on("isekai-roll", async () => {
    const ik = S.chat.isekai;
    ik.world = IK.rollWorld();
    ik.power = IK.rollPower();
    ik.powerRevealed = false;
    ik.revealMoment = "";
    await saveChat();
    renderPanel();
    updateCtxMeter();
    toast(`🎲 ${ik.world} — a new hidden power rolled.`, "ok");
  });
  on("isekai-begin", () => { if (!S.streaming) void runIsekaiOpening(S.chat); });
  on("isekai-reveal", () => { void revealIsekaiPower(S.chat, "revealed by the player"); });
  const ikWorld = body.querySelector("#isekai-world");
  if (ikWorld) ikWorld.addEventListener("change", async () => {
    S.chat.isekai.world = ikWorld.value;
    await saveChat();
    updateCtxMeter();
  });
  const ikPower = body.querySelector("#isekai-power");
  if (ikPower) ikPower.addEventListener("change", async () => {
    S.chat.isekai.power = ikPower.value;
    await saveChat();
    updateCtxMeter();
  });
  const ikChaos = body.querySelector("#isekai-chaos");
  if (ikChaos) ikChaos.addEventListener("change", async () => {
    S.chat.isekai.chaosChance = IK.clampChance(ikChaos.value);
    ikChaos.value = S.chat.isekai.chaosChance;
    await saveChat();
  });
  const ikAmnesia = body.querySelector("#isekai-amnesia");
  if (ikAmnesia) ikAmnesia.addEventListener("change", async () => {
    S.chat.isekai.amnesia = ikAmnesia.checked;
    await saveChat();
    updateCtxMeter();
  });
  const ikIdentity = body.querySelector("#isekai-identity");
  if (ikIdentity) ikIdentity.addEventListener("change", async () => {
    S.chat.isekai.identity = ikIdentity.value.trim();
    await saveChat();
    updateCtxMeter();
  });
  const ikGoal = body.querySelector("#isekai-goal");
  if (ikGoal) ikGoal.addEventListener("change", async () => {
    S.chat.isekai.goal = ikGoal.value.trim();
    await saveChat();
    updateCtxMeter();
  });
  on("gamer-enable", async () => {
    const cb = body.querySelector("#gamer-enable");
    if (!S.chat.gamer) {
      S.chat.gamer = GM.defaultGamer();
      // Arm the Gamer sheet when RPG is off; an existing sheet (RPG/Isekai)
      // gains the missing Gamer stats instead — the integration path.
      if (!S.chat.rpg || !S.chat.rpg.enabled) S.chat.rpg = GM.defaultGamerRpg(store.uid);
      else GM.mergeGamerStats(S.chat.rpg, store.uid);
    } else {
      S.chat.gamer.enabled = cb.checked;
      if (cb.checked && S.chat.rpg && S.chat.rpg.enabled) GM.mergeGamerStats(S.chat.rpg, store.uid);
    }
    await saveChat();
    renderPanel();
    updateCtxMeter();
  });
  on("gamer-status", () => statusWindow(S.chat));
  on("gamer-skills", () => gamerSkillEditor(S.chat));
  const gmName = body.querySelector("#gamer-name");
  if (gmName) gmName.addEventListener("change", async () => {
    S.chat.gamer.systemName = gmName.value.trim() || "The System";
    await saveChat();
    updateCtxMeter();
  });
  const gmTone = body.querySelector("#gamer-tone");
  if (gmTone) gmTone.addEventListener("change", async () => {
    S.chat.gamer.tone = gmTone.value;
    await saveChat();
    updateCtxMeter();
  });
  const gmPrivate = body.querySelector("#gamer-private");
  if (gmPrivate) gmPrivate.addEventListener("change", async () => {
    S.chat.gamer.privateHud = gmPrivate.checked;
    await saveChat();
    updateCtxMeter();
  });
  on("rep-enable", async () => {
    const cb = body.querySelector("#rep-enable");
    if (!S.chat.reputation) S.chat.reputation = REP.defaultReputation(store.uid);
    else S.chat.reputation.enabled = cb.checked;
    await saveChat();
    renderPanel();
    updateCtxMeter();
  });
  on("rep-edit", () => repEditor(S.chat));
  on("rep-seed", async () => {
    const added = REP.seedFromFactions(S.chat.reputation, S.chat.world, store.uid);
    await saveChat();
    renderPanel();
    updateCtxMeter();
    toast(added ? `🌍 Seeded ${added} faction track${added === 1 ? "" : "s"}.` : "All world factions already have tracks.", "ok");
  });
  const topGlobal = body.querySelector("#top-global");
  if (topGlobal) topGlobal.addEventListener("change", async () => {
    S.topSystem = topGlobal.value;
    await store.setPref(S.ns, "topSystem", S.topSystem);
    updateCtxMeter();
  });
  on("scene-tags-auto", async () => {
    S.chat.tags = tagsForRecord("chats", S.chat);
    await saveChat();
    renderPanel();
    renderSidebar();
  });
  on("compact-now", compactChat);
  on("continue-story", () => continueStory());
  on("cast-add", async () => {
    const id = body.querySelector("#cast-add-sel").value;
    if (!id) return;
    S.chat.characterIds.push(id);
    // Persona breakthrough counts this character's OWN replies from now.
    (S.chat.charJoinReply ||= {})[id] = C.assistantReplyCount(S.chat);
    // A manual (re-)add unblocks the name for auto-tracking.
    const ch = S.characters.find((x) => x.id === id);
    if (ch && S.chat.castDismissed) {
      S.chat.castDismissed = S.chat.castDismissed.filter((n) => n.toLowerCase() !== ch.name.toLowerCase());
    }
    if (castActive(S.chat)) C.syncCast(S.chat, cast().map((c) => c.name), sceneCastSettings(S.chat));
    await saveChat();
    renderAll();
  });
  on("cast-new", () => characterEditor(null));
  body.querySelectorAll(".cast-edit").forEach((b) => b.addEventListener("click", () => {
    characterEditor(S.characters.find((c) => c.id === b.closest(".cast-row").dataset.id));
  }));
  body.querySelectorAll(".cast-remove").forEach((b) => b.addEventListener("click", async () => {
    const id = b.closest(".cast-row").dataset.id;
    const ch = S.characters.find((x) => x.id === id);
    S.chat.characterIds = S.chat.characterIds.filter((x) => x !== id);
    if (S.chat.charJoinReply) delete S.chat.charJoinReply[id]; // re-adding restarts their count
    // With auto-tracking on, a removed name is blocked from re-detection until
    // the user adds it back manually — removal is an explicit "not in this story".
    if (ch && sceneCastSettings(S.chat).autoTrack) {
      (S.chat.castDismissed ||= []).push(ch.name);
    }
    if (castActive(S.chat)) C.syncCast(S.chat, cast().map((c) => c.name), sceneCastSettings(S.chat));
    await saveChat();
    renderAll();
  }));
  body.querySelectorAll(".cast-portrait").forEach((b) => b.addEventListener("click", () => {
    const c = S.characters.find((x) => x.id === b.closest(".cast-row").dataset.id);
    imageDialog("portrait", c, null);
  }));
  on("preset-save", async () => {
    const name = body.querySelector("#preset-name").value.trim();
    if (!name) return;
    S.samplerPresets[name] = { ...S.chat.settings.samplers };
    await store.setPref(S.ns, "samplerPresets", S.samplerPresets);
    toast("Preset saved.", "ok");
    renderPanel();
  });
  const presetSel = body.querySelector("#preset-sel");
  if (presetSel) presetSel.addEventListener("change", async () => {
    const p = S.samplerPresets[presetSel.value];
    if (!p) return;
    S.chat.settings.samplers = { ...p };
    await saveChat();
    renderPanel();
  });
  on("samplers-clear", async () => { S.chat.settings.samplers = {}; await saveChat(); renderPanel(); });
  // Rules
  const syncRule = (attr, arrKey, idx, val) => {
    S.chat.settings[arrKey][idx] = val;
    saveChatSoon();
  };
  body.querySelectorAll("[data-ban]").forEach((inp) => inp.addEventListener("input", () => syncRule("ban", "banRegex", parseInt(inp.dataset.ban, 10), inp.value)));
  body.querySelectorAll("[data-ban-preset]").forEach((inp) => inp.addEventListener("change", async () => {
    const set = new Set(S.chat.settings.banPresets || []);
    if (inp.checked) set.add(inp.dataset.banPreset);
    else set.delete(inp.dataset.banPreset);
    S.chat.settings.banPresets = [...set];
    await saveChat();
  }));
  const slopPreset = body.querySelector("#slop-preset");
  if (slopPreset) slopPreset.addEventListener("change", async () => {
    S.chat.settings.slopPreset = slopPreset.checked;
    await saveChat();
  });
  const slopText = body.querySelector("#slop-text");
  if (slopText) slopText.addEventListener("input", () => {
    S.chat.settings.slopList = slopText.value.split("\n").map((l) => l.trim()).filter(Boolean);
    saveChatSoon();
  });
  body.querySelectorAll("[data-stop]").forEach((inp) => inp.addEventListener("input", () => syncRule("stop", "stop", parseInt(inp.dataset.stop, 10), inp.value)));
  body.querySelectorAll("[data-disp-find]").forEach((inp) => inp.addEventListener("input", () => {
    const i = parseInt(inp.dataset.dispFind, 10);
    S.chat.settings.displayRules[i].find = inp.value; saveChatSoon();
  }));
  body.querySelectorAll("[data-disp-repl]").forEach((inp) => inp.addEventListener("input", () => {
    const i = parseInt(inp.dataset.dispRepl, 10);
    S.chat.settings.displayRules[i].replace = inp.value; saveChatSoon();
  }));
  body.querySelectorAll("[data-disp-flags]").forEach((inp) => inp.addEventListener("input", () => {
    const i = parseInt(inp.dataset.dispFlags, 10);
    S.chat.settings.displayRules[i].flags = inp.value.slice(0, 6); saveChatSoon();
  }));
  on("ban-add", async () => { S.chat.settings.banRegex.push(""); await saveChat(); renderPanel(); });
  on("stop-add", async () => { S.chat.settings.stop.push(""); await saveChat(); renderPanel(); });
  on("disp-add", async () => { S.chat.settings.displayRules.push({ find: "", replace: "", flags: "g" }); await saveChat(); renderPanel(); });
  body.querySelectorAll(".ban-del").forEach((b) => b.addEventListener("click", async () => {
    S.chat.settings.banRegex.splice(parseInt(b.dataset.i, 10), 1); await saveChat(); renderPanel();
  }));
  body.querySelectorAll(".stop-del").forEach((b) => b.addEventListener("click", async () => {
    S.chat.settings.stop.splice(parseInt(b.dataset.i, 10), 1); await saveChat(); renderPanel();
  }));
  body.querySelectorAll(".disp-del").forEach((b) => b.addEventListener("click", async () => {
    S.chat.settings.displayRules.splice(parseInt(b.dataset.i, 10), 1); await saveChat(); renderPanel();
  }));
  // Macros panel: edit name/body in place (no re-render, keeps focus), add/delete.
  body.querySelectorAll("[data-macro-name]").forEach((inp) => inp.addEventListener("change", async () => {
    const i = parseInt(inp.dataset.macroName, 10);
    const m = S.userMacros[i]; if (!m) return;
    const name = inp.value.trim().replace(/^\/+/, "");
    if (!CMD.validMacroName(name)) { toast("Macro name: letters/digits/_/-, starting with a letter.", "warn"); inp.value = m.name; return; }
    if (S.userMacros.some((x, j) => j !== i && x.name.toLowerCase() === name.toLowerCase())) { toast("A macro with that name exists.", "warn"); inp.value = m.name; return; }
    m.name = name; await saveUserMacros();
  }));
  body.querySelectorAll("[data-macro-body]").forEach((ta) => ta.addEventListener("input", async () => {
    const i = parseInt(ta.dataset.macroBody, 10);
    const m = S.userMacros[i]; if (!m) return;
    m.body = ta.value; await saveUserMacros();
  }));
  body.querySelectorAll(".macro-del").forEach((b) => b.addEventListener("click", async () => {
    S.userMacros.splice(parseInt(b.dataset.i, 10), 1); await saveUserMacros(); renderPanel();
  }));
  on("macro-add", async () => {
    const nameEl = body.querySelector("#macro-new-name"), bodyEl = body.querySelector("#macro-new-body");
    const name = (nameEl.value || "").trim().replace(/^\/+/, "");
    if (!CMD.validMacroName(name)) { toast("Macro name: letters/digits/_/-, starting with a letter.", "warn"); return; }
    if (CMD.BUILTIN_COMMANDS.some((c) => c.name === name.toLowerCase())) { toast("That name is a built-in command.", "warn"); return; }
    if (S.userMacros.some((m) => m.name.toLowerCase() === name.toLowerCase())) { toast("A macro with that name exists.", "warn"); return; }
    S.userMacros.push(store.newMacroRecord({ name, body: bodyEl.value || "" }));
    await saveUserMacros(); renderPanel();
    toast(`Macro /${name} added.`, "ok");
  });
  // Images
  on("img-scene", () => imageDialog("scene", null, null));
  on("img-bg", () => imageDialog("background", null, null));
  on("img-gallery", gallery);
  const backendSel = body.querySelector("#img-backend");
  if (backendSel) backendSel.addEventListener("change", () => setImageBackend(backendSel.value));
  const rpSave = () => {
    const k = body.querySelector("#runpod-key"), e = body.querySelector("#runpod-endpoint"), sf = body.querySelector("#runpod-safety");
    if (!k && !e) return;
    saveRunpodCfg({ apiKey: k ? k.value.trim() : runpodCfg().apiKey, endpointId: e ? e.value.trim() || "wan-2-6-t2i" : runpodCfg().endpointId, safety: sf ? sf.checked : runpodCfg().safety });
    renderPanel();
  };
  const rpKey = body.querySelector("#runpod-key");
  if (rpKey) rpKey.addEventListener("change", rpSave);
  const rpEp = body.querySelector("#runpod-endpoint");
  if (rpEp) rpEp.addEventListener("change", rpSave);
  const rpSf = body.querySelector("#runpod-safety");
  if (rpSf) rpSf.addEventListener("change", rpSave);
  // Embeddings / rerank backend selectors + custom-API fields.
  const embedSel = body.querySelector("#embed-backend");
  if (embedSel) embedSel.addEventListener("change", () => setEmbedBackend(embedSel.value));
  const rerankSel = body.querySelector("#rerank-backend");
  if (rerankSel) rerankSel.addEventListener("change", () => setRerankBackend(rerankSel.value));
  const embedSave = () => {
    const u = body.querySelector("#embed-url"), k = body.querySelector("#embed-key"), m = body.querySelector("#embed-model");
    if (!u && !k && !m) return;
    const prev = embedApiCfg();
    saveEmbedApiCfg({ url: u ? u.value.trim() : prev.url, key: k ? k.value.trim() : prev.key, model: m ? m.value.trim() : prev.model });
  };
  const rerankSave = () => {
    const u = body.querySelector("#rerank-url"), k = body.querySelector("#rerank-key"), m = body.querySelector("#rerank-model");
    if (!u && !k && !m) return;
    const prev = rerankApiCfg();
    saveRerankApiCfg({ url: u ? u.value.trim() : prev.url, key: k ? k.value.trim() : prev.key, model: m ? m.value.trim() : prev.model });
  };
  ["#embed-url", "#embed-key", "#embed-model"].forEach((s) => { const el = body.querySelector(s); if (el) el.addEventListener("change", embedSave); });
  ["#rerank-url", "#rerank-key", "#rerank-model"].forEach((s) => { const el = body.querySelector(s); if (el) el.addEventListener("change", rerankSave); });
  const ttsSel = body.querySelector("#tts-backend");
  if (ttsSel) ttsSel.addEventListener("change", () => setTtsBackend(ttsSel.value));
  const ttsSave = () => {
    const u = body.querySelector("#tts-url"), k = body.querySelector("#tts-key"), m = body.querySelector("#tts-model"), v = body.querySelector("#tts-voice");
    if (!u && !k && !m && !v) return;
    const prev = ttsApiCfg();
    saveTtsApiCfg({ url: u ? u.value.trim() : prev.url, key: k ? k.value.trim() : prev.key, model: m ? m.value.trim() : prev.model, voice: v ? v.value.trim() : prev.voice });
  };
  ["#tts-url", "#tts-key", "#tts-model", "#tts-voice"].forEach((s) => { const el = body.querySelector(s); if (el) el.addEventListener("change", ttsSave); });
  const autoAv = body.querySelector("#img-auto-avatar");
  if (autoAv) autoAv.addEventListener("change", async () => {
    S.autoAvatar = autoAv.checked;
    await store.setPref(S.ns, "autoAvatar", S.autoAvatar);
  });
  body.querySelectorAll(".img-portrait").forEach((b) => b.addEventListener("click", () => {
    imageDialog("portrait", S.characters.find((c) => c.id === b.dataset.id), null);
  }));
  body.querySelectorAll(".img-emo-gen").forEach((b) => b.addEventListener("click", () => {
    const sel = body.querySelector(`.img-emo[data-id="${b.dataset.id}"]`);
    imageDialog("portrait", S.characters.find((c) => c.id === b.dataset.id), sel ? sel.value : "neutral");
  }));
  // Voice
  on("tts-stop", () => { M.ttsStop(); S.speakingMsg = null; });
  // Advanced / data
  on("exp-chat", async () => {
    const fmt = (body.querySelector("#exp-format") || {}).value || "md";
    const base = `rpchat-${S.chat.title.replace(/[^\w-]+/g, "_").slice(0, 40)}`;
    const topts = { userName: (persona() || {}).name || "You" };
    try {
      if (fmt === "json") {
        const bundle = await store.exportBundle(S.ns, { includeAssets: body.querySelector("#exp-assets").checked, chatId: S.chat.id });
        download(base + ".json", new Blob([JSON.stringify(bundle)], { type: "application/json" }));
      } else if (fmt === "md") {
        download(base + ".md", new Blob([T.chatToMarkdown(S.chat, topts)], { type: "text/markdown" }));
      } else if (fmt === "txt") {
        download(base + ".txt", new Blob([T.chatToText(S.chat, topts)], { type: "text/plain" }));
      } else if (fmt === "pdf") {
        printChatPdf(T.chatToPrintHtml(S.chat, topts));
      }
    } catch (e) {
      toast("Export failed: " + e.message, "bad", 7000);
    }
  });
  on("imp-chat", async () => {
    const f = await pickFile(".json,application/json");
    if (!f) return;
    let raw;
    try { raw = JSON.parse(await f.text()); }
    catch { toast("Import failed: the file is not valid JSON.", "bad", 7000); return; }
    if (!raw || raw.rpchat !== store.BUNDLE_VERSION || !Array.isArray(raw.chats) || !raw.chats.length) {
      toast("Import failed: not a Roleplay Chat export containing chats (use Export chat → JSON).", "bad", 7000);
      return;
    }
    const before = new Set(S.chats.map((c) => c.id));
    try {
      const counts = await store.importBundle(S.ns, raw, {});
      await loadData();
      const added = S.chats.filter((c) => !before.has(c.id));
      const target = added[0];
      if (target) {
        const mode = chatMode(target);
        if (S.mode !== mode) await setMode(mode);
        S.chat = target;
        await store.setPref(S.ns, mode === "assistant" ? "activeChatAssistant" : "activeChat", target.id);
      }
      renderAll();
      toast(`Imported ${counts.chats} chat${counts.chats === 1 ? "" : "s"}${target ? ` — opened “${target.title}” (${chatMode(target)} mode)` : ""}.`, "ok", 7000);
    } catch (e) {
      toast("Import failed: " + e.message, "bad", 7000);
    }
  });
  on("save-config", () => {
    try {
      const cfg = buildChatConfig();
      const day = new Date().toISOString().slice(0, 10);
      download(`rpchat-config-${day}.json`, new Blob([JSON.stringify(cfg, null, 2)], { type: "application/json" }));
      toast("Config saved (login + backends). It contains API keys — keep it private.", "ok", 7000);
    } catch (e) {
      toast("Save config failed: " + e.message, "bad", 7000);
    }
  });
  on("backup-all", async () => {
    try {
      const bundle = await store.exportBundle(S.ns, { includeAssets: true, includePrefs: true });
      const day = new Date().toISOString().slice(0, 10);
      download(`rpchat-backup-${day}.json`, new Blob([JSON.stringify(bundle)], { type: "application/json" }));
      toast(`Backup saved: ${bundle.chats.length} chats, ${bundle.characters.length} characters, ${bundle.books.length} books, ${bundle.personas.length} personas, ${(bundle.assets || []).length} images, ${(bundle.prefs || []).length} settings.`, "ok", 7000);
    } catch (e) {
      toast("Backup failed: " + e.message, "bad", 7000);
    }
  });
  on("restore-all", async () => {
    const f = await pickFile(".json,application/json");
    if (!f) return;
    let raw;
    try { raw = JSON.parse(await f.text()); }
    catch { toast("Restore failed: the file is not valid JSON.", "bad", 7000); return; }
    const n = (k) => (raw && Array.isArray(raw[k]) ? raw[k].length : 0);
    const { root, close } = modal(
      `<h3>Restore everything</h3>
       <div class="modal-body">
         <p>This backup contains <strong>${n("chats")} chats, ${n("characters")} characters, ${n("books")} books, ${n("personas")} personas, ${n("assets")} images, ${n("prefs")} settings</strong>.</p>
         <p class="dim small"><strong>Merge</strong> — keep your current data and add the backup contents (ids are remapped; nothing is overwritten).</p>
         <p class="dim small"><strong>Replace</strong> — erase ALL current chat data in this namespace, then restore the backup. This cannot be undone.</p>
       </div>
       <div class="modal-actions">
         <button class="secondary" data-close>Cancel</button>
         <span class="spacer"></span>
         <button class="secondary" id="restore-replace">Replace</button>
         <button class="primary" id="restore-merge">Merge</button>
       </div>`
    );
    const doImport = async (replace) => {
      close();
      try {
        const counts = await store.importBundle(S.ns, raw, { replace });
        toast(`Restored: ${counts.chats} chats, ${counts.characters} characters, ${counts.books} books, ${counts.personas} personas, ${counts.assets} images, ${counts.prefs} settings.`, "ok", 7000);
        await loadData();
        renderAll();
      } catch (e) {
        toast("Restore failed: " + e.message, "bad", 7000);
      }
    };
    root.querySelector("#restore-merge").addEventListener("click", () => doImport(false));
    root.querySelector("#restore-replace").addEventListener("click", () => doImport(true));
  });
  on("key-remember", () => { store.rememberKey(S.keyLabel, S.key, S.ns); toast("Key remembered on this device.", "ok"); });
  on("key-switch", () => { store.clearSessionKey(); showLogin(store.rememberedKeys()); });
  on("key-logout", logout);
  on("key-login-server", () => { store.clearSessionKey(); S.bnetOnly = false; S.customOnly = false; api.setKey(null); S.key = null; showLogin(store.rememberedKeys()); });
  // Encrypted sync controls (Advanced panel).
  on("sync-now", async () => { await SYNC.syncNow(); await refreshSyncQuota(); });
  on("sync-pause", () => { if (SYNC.isPaused()) SYNC.resume(); else SYNC.pause(); renderPanel(); });
  on("sync-stop", stopSync);
  if (S.syncActive && S.panelTab === "advanced") refreshSyncQuota();
  // Assistant: system prompt reset + presets
  on("sys-reset", async () => { S.chat.systemPrompt = ""; await saveChat(); renderPanel(); });
  on("sys-preset-apply", async () => {
    const sel = $("sys-preset");
    const coding = sel && sel.value === "coding";
    S.chat.systemPrompt = coding ? A.CODING_ASSISTANT_SYSTEM : "";
    await saveChat();
    renderPanel();
    toast(coding ? "Coding prompt applied — the next reply re-prefills once." : "Reset to the built-in prompt.", "ok");
  });
  // Assistant: MCP server management
  on("mcp-add", () => mcpServerDialog(null));
  body.querySelectorAll(".mcp-edit").forEach((b) => b.addEventListener("click", () =>
    mcpServerDialog(S.mcpServers.find((s) => s.id === b.dataset.id))));
  body.querySelectorAll(".mcp-del").forEach((b) => b.addEventListener("click", async () => {
    const srv = S.mcpServers.find((s) => s.id === b.dataset.id);
    if (!srv) return;
    if (!(await confirmDlg("Remove MCP server", `<p>Remove <strong>${h(srv.name)}</strong>? Past tool results stay in the chat history.</p>`, "Remove"))) return;
    S.mcpServers = S.mcpServers.filter((s) => s.id !== srv.id);
    delete S.mcpTools[srv.id];
    await saveMcpServers();
    renderPanel();
  }));
  body.querySelectorAll("[data-mcp-enable]").forEach((cb) => cb.addEventListener("change", async () => {
    const srv = S.mcpServers.find((s) => s.id === cb.dataset.mcpEnable);
    if (srv) { srv.enabled = cb.checked; await saveMcpServers(); }
  }));
  // Agentic: subagent management + cohesive-setup quick links.
  on("agent-goto-subs", () => { S.panelTab = "subagents"; renderPanel(); });
  on("agent-goto-tools", () => { S.panelTab = "tools"; renderPanel(); });
  on("sub-add", () => subagentDialog(null));
  on("sub-example-coding", async () => {
    const rec = SUB.newSubagentRecord(SUB.codingExampleFields());
    S.subagents.push(rec);
    await saveSubagents();
    renderPanel();
    toast("Coding specialist added (agentic, BeaverNet) — edit it to set a model or your own endpoint.", "ok", 6000);
  });
  body.querySelectorAll(".sub-edit").forEach((b) => b.addEventListener("click", () =>
    subagentDialog(S.subagents.find((s) => s.id === b.dataset.id))));
  body.querySelectorAll(".sub-del").forEach((b) => b.addEventListener("click", async () => {
    const sub = S.subagents.find((s) => s.id === b.dataset.id);
    if (!sub) return;
    if (!(await confirmDlg("Remove subagent", `<p>Remove <strong>${h(sub.name)}</strong>? Its delegate tool disappears; past delegations stay in the history.</p>`, "Remove"))) return;
    S.subagents = S.subagents.filter((s) => s.id !== sub.id);
    await saveSubagents();
    renderPanel();
  }));
  body.querySelectorAll("[data-sub-enable]").forEach((cb) => cb.addEventListener("change", async () => {
    const sub = S.subagents.find((s) => s.id === cb.dataset.subEnable);
    if (sub) { sub.enabled = cb.checked; await saveSubagents(); }
  }));
  // Terminal panel (Open-Terminal PTY over WebSocket + xterm.js).
  on("term-goto-tools", () => { S.panelTab = "tools"; renderPanel(); });
  const termServerSel = body.querySelector("#term-server");
  if (termServerSel) termServerSel.addEventListener("change", () => {
    detachTerminal();
    S.terminal.serverId = termServerSel.value;
    S.terminal.sessionId = null; S.terminal.sessions = []; S.terminal.status = "idle";
    S.terminal.closeInfo = ""; S.terminal.error = ""; S.terminal.seq++;
    terminalRender();
  });
  on("term-open", () => openTerminal());
  on("term-refresh", () => refreshTerminalSessions());
  on("term-reconnect", () => reconnectTerminal());
  on("term-close", () => closeTerminal());
  const termSessSel = body.querySelector("#term-session");
  if (termSessSel) termSessSel.addEventListener("change", () => switchTerminalSession(termSessSel.value));
  // Touch helper keys (desktop users type directly into xterm).
  body.querySelectorAll("[data-termkey]").forEach((b) => b.addEventListener("click", () => {
    const t = S.terminal;
    if (t.sock) t.sock.sendInput(TERM.TERM_KEYS[b.dataset.termkey] || "");
    if (t.term) t.term.focus();
  }));
  // Browser panel (Open-Terminal manage_browser over the MCP bridge).
  on("br-goto-tools", () => { S.panelTab = "tools"; renderPanel(); });
  const brServerSel = body.querySelector("#br-server");
  if (brServerSel) brServerSel.addEventListener("change", () => {
    S.browser.serverId = brServerSel.value;
    S.browser.sessionId = null; S.browser.tabs = []; S.browser.shot = null; S.browser.title = ""; S.browser.error = ""; S.browser.seq++;
    browserRender();
  });
  const brUrl = body.querySelector("#br-url");
  const openBr = () => { if (brUrl) openBrowser(brUrl.value.trim()); };
  on("br-open", openBr);
  if (brUrl) brUrl.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); openBr(); } });
  on("br-refresh", async () => { await refreshBrowserView(); await refreshBrowserShot(); });
  on("br-close", () => closeBrowser());
  const brTabSel = body.querySelector("#br-tab");
  if (brTabSel) brTabSel.addEventListener("change", async () => {
    S.browser.sessionId = brTabSel.value; S.browser.shot = null; S.browser.seq++;
    browserRender();
    await refreshBrowserView(); await refreshBrowserShot();
  });
  const brShot = body.querySelector(".br-shot");
  if (brShot) brShot.addEventListener("click", () => {
    modal(`<div class="tool-img-view"><img src="${h(brShot.src)}" alt="browser screenshot">
      <div class="modal-actions"><button class="secondary" data-close>Close</button></div></div>`, { wide: true });
  });
  body.querySelectorAll(".mcp-test").forEach((b) => b.addEventListener("click", async () => {
    const srv = S.mcpServers.find((s) => s.id === b.dataset.id);
    if (!srv) return;
    b.disabled = true;
    try {
      const tools = await refreshServerTools(srv);
      toast(`"${srv.name}": ✓ ${tools.length} tools.`, "ok");
    } catch (e) {
      S.mcpTools[srv.id] = { tools: [], ts: Date.now(), error: api.featureNotice(e) };
      toast(`"${srv.name}": ${api.featureNotice(e)}`, "bad", 6000);
    }
    b.disabled = false;
    if (S.panelTab === "tools") renderPanel();
  }));
  // Files panel (assistant file viewer)
  const filesServerSel = body.querySelector("#files-server");
  if (filesServerSel) filesServerSel.addEventListener("change", () => {
    S.files.serverId = filesServerSel.value;
    S.files.dir = null; S.files.file = null; S.files.error = ""; S.files.path = ".";
    void loadFileDir(".");
  });
  const filesPath = body.querySelector("#files-path");
  if (filesPath) filesPath.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); void loadFileDir(filesPath.value.trim() || "."); }
  });
  on("files-go", () => void loadFileDir(($("files-path").value || "").trim() || "."));
  on("files-up", () => {
    const cur = S.files.file ? S.files.file.path : S.files.dir ? S.files.dir.dir : S.files.path;
    void loadFileDir(A.parentPath(cur));
  });
  on("files-home", () => void loadFileDir("."));
  on("files-refresh", () => {
    if (S.files.file) void openFilePath(S.files.file.path);
    else void loadFileDir(S.files.dir ? S.files.dir.dir : S.files.path);
  });
  on("files-goto-tools", () => { S.panelTab = "tools"; renderPanel(); });
  on("files-back", () => {
    const fp = S.files.file ? S.files.file.path : null;
    S.files.file = null; S.files.error = ""; S.files.editing = false;
    if (S.files.dir) filesRender();
    else void loadFileDir(A.parentPath(fp || S.files.path));
  });
  on("files-md", () => { S.files.mdPreview = !S.files.mdPreview; filesRender(); });
  on("files-edit", () => { S.files.editing = true; filesRender(); });
  on("files-cancel", () => { S.files.editing = false; filesRender(); });
  on("files-save", async () => {
    const f = S.files.file; const srv = fileServer();
    const ta = document.querySelector("#files-edit-area");
    if (!f || !srv || !ta) return;
    const content = ta.value;
    try {
      const res = await serverCall(srv, "write_file", { path: f.path, content });
      if (res.isError) throw new Error(A.toolResultText(res.content).slice(0, 300));
      f.text = content; f.totalLines = content.split("\n").length;
      S.files.editing = false;
      toast("File saved.", "ok");
    } catch (e) { toast("Save failed: " + api.featureNotice(e), "bad", 6000); }
    filesRender();
  });
  on("files-more", () => { S.files.shown += A.FILE_PAGE_LINES; filesRender(); });
  on("files-all", () => { S.files.shown = Number.MAX_SAFE_INTEGER; filesRender(); });
  on("files-copy", () => {
    const f = S.files.file;
    if (f) navigator.clipboard.writeText(f.text).then(() => toast("File copied."));
  });
  on("files-dl", () => {
    const f = S.files.file;
    if (!f) return;
    const name = f.path.split("/").pop() || "file.txt";
    download(name, new Blob([f.text], { type: "text/plain;charset=utf-8" }));
  });
  body.querySelectorAll(".file-row").forEach((row) => row.addEventListener("click", () => {
    const p = row.dataset.path;
    if (row.dataset.type === "directory") void loadFileDir(p);
    else void openFilePath(p);
  }));
  body.querySelectorAll(".file-rename").forEach((b) => b.addEventListener("click", (e) => {
    e.stopPropagation();
    renameFileEntry(b.dataset.path, b.dataset.name, b.dataset.type);
  }));
  body.querySelectorAll(".file-del").forEach((b) => b.addEventListener("click", (e) => {
    e.stopPropagation();
    deleteFileEntry(b.dataset.path, b.dataset.name, b.dataset.type);
  }));
  on("files-newfile", () => newFileEntry());
  on("files-newfolder", () => newFolderEntry());
  body.querySelectorAll(".recent-file").forEach((row) => row.addEventListener("click", () => {
    openInFiles(row.dataset.server, row.dataset.path);
  }));
  body.querySelectorAll(".file-crumb").forEach((b) => b.addEventListener("click", () => void loadFileDir(b.dataset.path)));
  body.querySelectorAll(".file-imgs img").forEach((img) => img.addEventListener("click", () => {
    modal(
      `<div class="tool-img-view"><img src="${h(img.src)}" alt="file image">
       <div class="modal-actions"><button class="secondary" data-close>Close</button></div></div>`,
      { wide: true }
    );
  }));
  // Cast sprites (async fill)
  fillCastSprites();
}

async function fillCastSprites() {
  for (const c of cast()) {
    const holder = document.querySelector(`.cast-sprites[data-id="${c.id}"]`);
    if (!holder) continue;
    const emo = S.chat.emotions[c.name];
    let assets = [];
    if (emo) assets = await store.assetsFor(S.ns, { kind: "portrait", characterId: c.id, emotion: emo.emotion });
    if (!assets.length) assets = await store.assetsFor(S.ns, { kind: "portrait", characterId: c.id, emotion: null });
    if (assets.length) {
      const a = assets[assets.length - 1];
      const url = URL.createObjectURL(a.blob);
      holder.innerHTML = `<img class="sprite" src="${url}" alt="${h(c.name)}">`;
    }
  }
}

// ---------------------------------------------------------------- generate character

// Recent-generation fingerprints (per user) injected as an avoid-list so the
// model does not repeat names / core concepts across generations.
function cgAvoidKey() { return "rpchat.chargen.avoid." + (S.ns || "anon"); }
function cgLoadAvoid() {
  try { const a = JSON.parse(localStorage.getItem(cgAvoidKey()) || "[]"); return Array.isArray(a) ? a : []; }
  catch { return []; }
}
function cgPushAvoid(fp) {
  const a = cgLoadAvoid();
  a.unshift(fp);
  try { localStorage.setItem(cgAvoidKey(), JSON.stringify(a.slice(0, 12))); } catch { /* storage full */ }
}

function generateCharacterDialog() {
  const { root, close } = modal(
    `<h3>Generate character</h3>
     <div class="modal-body">
      <label>Your idea (optional)</label>
      <textarea id="cg-prompt" rows="3" placeholder="e.g. a grumpy dwarf who repairs broken music boxes"></textarea>
      <p class="dim small">Each generation draws a fresh random seed (a unique name + concrete details) and avoids your recent characters, so results stay distinct. Your idea, when given, is the mandatory core concept — the random details only add texture. Uses the active chat endpoint (local server or BeaverNet).</p>
      <div id="cg-status" class="dim small"></div>
      <div id="cg-result" hidden>
        <div class="cg-preview"><strong id="cg-name"></strong><p id="cg-desc" class="dim small"></p></div>
      </div>
     </div>
     <div class="modal-actions">
       <button class="secondary" data-close>Cancel</button>
       <span class="spacer"></span>
       <button class="secondary" id="cg-again" hidden>Regenerate</button>
       <button class="secondary" id="cg-use" hidden>Edit &amp; save</button>
       <button class="primary" id="cg-go">Generate</button>
     </div>`
  );
  let last = null;
  let cgFinish = null;
  const status = root.querySelector("#cg-status");
  const go = root.querySelector("#cg-go");
  const again = root.querySelector("#cg-again");
  const use = root.querySelector("#cg-use");
  async function run() {
    const idea = root.querySelector("#cg-prompt").value;
    cgFinish = null;
    go.disabled = true; again.hidden = true; use.hidden = true;
    root.querySelector("#cg-result").hidden = true;
    status.textContent = "Generating…";
    try {
      const seed = CG.drawSeed();
      const reqName = CG.extractRequestedName(idea);
      if (reqName) seed.name = reqName; // a name the user asked for beats the random draw
      const messages = CG.buildGenMessages(idea, seed, cgLoadAvoid());
      const req = {
        messages, max_tokens: genMaxTokens(4096), temperature: 1.1, top_p: 0.95,
        frequency_penalty: 0.5, presence_penalty: 0.5, seed: CG.randomSeedInt(),
        // JSON-only call: genReasoningEffort() (Gemma-4: none; others: medium).
        reasoning_effort: genReasoningEffort(),
      };
      const resp = await chatOnceAuto(jsonMode(req));
      cgFinish = resp.choices && resp.choices[0] && resp.choices[0].finish_reason;
      const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
      if (!text || !text.trim()) throw new Error("Empty reply returned.");
      const char = CG.parseGenCharacter(text, seed.name);
      last = char;
      cgPushAvoid(CG.fingerprint(char));
      root.querySelector("#cg-name").textContent = char.name;
      root.querySelector("#cg-desc").textContent = char.description.slice(0, 240);
      root.querySelector("#cg-result").hidden = false;
      status.textContent = "";
      again.hidden = false; use.hidden = false;
    } catch (e) {
      if (e.rawReply) console.warn("[chat] generator raw reply (parse failed):", e.rawReply);
      const limit = cgFinish === "length"
        ? " — the reply hit the max_tokens limit before completing the JSON; try again or raise this key's token cap"
        : "";
      status.textContent = "Generation failed: " + (remoteActive() ? remoteLabel() + ": " : "") + (e.message || api.featureNotice(e)) + limit;
    } finally {
      go.disabled = false;
    }
  }
  go.addEventListener("click", run);
  again.addEventListener("click", run);
  use.addEventListener("click", () => {
    if (!last) return;
    close();
    characterEditor({
      id: store.uid(), ns: S.ns,
      name: last.name, description: last.description, backstory: last.backstory,
      personality: last.personality, speechStyle: last.speechStyle,
      innerPersonality: last.innerPersonality, relationships: last.relationships,
      personaBreakthrough: false,
      appearance: last.appearance, scenario: last.scenario, firstMessage: last.firstMessage,
      exampleDialogue: last.exampleDialogue, voice: "", voiceInstruct: "", color: "",
      outfitHomewear: last.outfitHomewear, outfitWorkwear: last.outfitWorkwear,
      outfitSleepwear: last.outfitSleepwear, outfitTops: last.outfitTops, outfitBottoms: last.outfitBottoms,
      accessories: last.accessories, favoriteFoods: last.favoriteFoods, dislikedFoods: last.dislikedFoods,
      tags: last.tags || [], avatar: null, lorebookId: null, createdAt: Date.now(),
    });
  });
}

// ---------------------------------------------------------------- generate persona

// Recent-persona fingerprints (per user) injected as an avoid-list, mirroring
// the character generator's uniqueness mechanism.
function pgAvoidKey() { return "rpchat.persongen.avoid." + (S.ns || "anon"); }
function pgLoadAvoid() {
  try { const a = JSON.parse(localStorage.getItem(pgAvoidKey()) || "[]"); return Array.isArray(a) ? a : []; }
  catch { return []; }
}
function pgPushAvoid(fp) {
  const a = pgLoadAvoid();
  a.unshift(fp);
  try { localStorage.setItem(pgAvoidKey(), JSON.stringify(a.slice(0, 12))); } catch { /* storage full */ }
}

function generatePersonaDialog() {
  const { root, close } = modal(
    `<h3>Generate persona</h3>
     <div class="modal-body">
      <label>Your idea (optional)</label>
      <textarea id="pg-prompt" rows="3" placeholder="e.g. a retired ship's cook looking for the vessel that sank with her savings"></textarea>
      <p class="dim small">Invents the character YOU play ({{user}} / {{persona}} in prompts). Each generation draws a fresh random seed (a unique name + concrete details) and avoids your recent personas, so results stay distinct. Your idea, when given, is the mandatory core concept — the random details only add texture. Uses the active chat endpoint (local server or BeaverNet).</p>
      <div id="pg-status" class="dim small"></div>
      <div id="pg-result" hidden>
        <div class="cg-preview"><strong id="pg-name"></strong><p id="pg-desc" class="dim small"></p></div>
      </div>
     </div>
     <div class="modal-actions">
       <button class="secondary" data-close>Cancel</button>
       <span class="spacer"></span>
       <button class="secondary" id="pg-again" hidden>Regenerate</button>
       <button class="secondary" id="pg-use" hidden>Edit &amp; save</button>
       <button class="primary" id="pg-go">Generate</button>
     </div>`
  );
  let last = null;
  let pgFinish = null;
  const status = root.querySelector("#pg-status");
  const go = root.querySelector("#pg-go");
  const again = root.querySelector("#pg-again");
  const use = root.querySelector("#pg-use");
  async function run() {
    const idea = root.querySelector("#pg-prompt").value;
    pgFinish = null;
    go.disabled = true; again.hidden = true; use.hidden = true;
    root.querySelector("#pg-result").hidden = true;
    status.textContent = "Generating…";
    try {
      const seed = CG.drawPersonaSeed();
      const reqName = CG.extractRequestedName(idea);
      if (reqName) seed.name = reqName; // a name the user asked for beats the random draw
      const messages = CG.buildPersonaGenMessages(idea, seed, pgLoadAvoid());
      const req = {
        messages, max_tokens: genMaxTokens(2048), temperature: 1.1, top_p: 0.95,
        frequency_penalty: 0.5, presence_penalty: 0.5, seed: CG.randomSeedInt(),
        // JSON-only call: genReasoningEffort() (Gemma-4: none; others: medium).
        reasoning_effort: genReasoningEffort(),
      };
      const resp = await chatOnceAuto(jsonMode(req));
      pgFinish = resp.choices && resp.choices[0] && resp.choices[0].finish_reason;
      const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
      if (!text || !text.trim()) throw new Error("Empty reply returned.");
      const persona = CG.parseGenPersona(text, seed.name);
      last = persona;
      pgPushAvoid(CG.personaFingerprint(persona));
      root.querySelector("#pg-name").textContent = persona.name;
      root.querySelector("#pg-desc").textContent = persona.description.slice(0, 240);
      root.querySelector("#pg-result").hidden = false;
      status.textContent = "";
      again.hidden = false; use.hidden = false;
    } catch (e) {
      const limit = pgFinish === "length"
        ? " — the reply hit the max_tokens limit before completing the JSON; try again or raise this key's token cap"
        : "";
      status.textContent = "Generation failed: " + (remoteActive() ? remoteLabel() + ": " : "") + (e.message || api.featureNotice(e)) + limit;
    } finally {
      go.disabled = false;
    }
  }
  go.addEventListener("click", run);
  again.addEventListener("click", run);
  use.addEventListener("click", () => {
    if (!last) return;
    close();
    personaEditor({
      id: store.uid(), ns: S.ns,
      name: last.name, description: last.description,
      avatar: null, createdAt: Date.now(),
    });
  });
}

// ---------------------------------------------------------------- generate lorebook

// Recent-book fingerprints (per user) injected as an avoid-list, mirroring
// the character generator's uniqueness mechanism.
function bgAvoidKey() { return "rpchat.bookgen.avoid." + (S.ns || "anon"); }
function bgLoadAvoid() {
  try { const a = JSON.parse(localStorage.getItem(bgAvoidKey()) || "[]"); return Array.isArray(a) ? a : []; }
  catch { return []; }
}
function bgPushAvoid(fp) {
  const a = bgLoadAvoid();
  a.unshift(fp);
  try { localStorage.setItem(bgAvoidKey(), JSON.stringify(a.slice(0, 12))); } catch { /* storage full */ }
}

function generateBookDialog() {
  const { root, close } = modal(
    `<h3>Generate lorebook</h3>
     <div class="modal-body">
      <label>Your idea (optional)</label>
      <textarea id="bg-prompt" rows="3" placeholder="e.g. a desert trade empire built around forgotten water machines"></textarea>
      <p class="dim small">Each generation draws a fresh random world seed (genre, era, conflict, faction, custom, secret…) and avoids your recent lorebooks, so settings stay distinct. Your idea, when given, is the mandatory core concept — the random details only add texture. Entries are detailed world facts with trigger keys; 1-2 constant entries anchor every prompt. Uses the active chat endpoint (local server or BeaverNet).</p>
      <div id="bg-status" class="dim small"></div>
      <div id="bg-result" hidden>
        <div class="cg-preview"><strong id="bg-name"></strong><p id="bg-desc" class="dim small"></p></div>
      </div>
     </div>
     <div class="modal-actions">
       <button class="secondary" data-close>Cancel</button>
       <span class="spacer"></span>
       <button class="secondary" id="bg-again" hidden>Regenerate</button>
       <button class="secondary" id="bg-use" hidden>Edit &amp; save</button>
       <button class="primary" id="bg-go">Generate</button>
     </div>`
  );
  let last = null;
  let finish = null;
  const status = root.querySelector("#bg-status");
  const go = root.querySelector("#bg-go");
  const again = root.querySelector("#bg-again");
  const use = root.querySelector("#bg-use");
  async function run() {
    const idea = root.querySelector("#bg-prompt").value;
    finish = null;
    go.disabled = true; again.hidden = true; use.hidden = true;
    root.querySelector("#bg-result").hidden = true;
    status.textContent = "Generating…";
    try {
      const seed = CG.drawBookSeed();
      const messages = CG.buildBookGenMessages(idea, seed, bgLoadAvoid());
      const req = {
        messages, max_tokens: genMaxTokens(4096), temperature: 1.1, top_p: 0.95,
        frequency_penalty: 0.5, presence_penalty: 0.5, seed: CG.randomSeedInt(),
        // JSON-only call: genReasoningEffort() (Gemma-4: none; others: medium).
        reasoning_effort: genReasoningEffort(),
      };
      const resp = await chatOnceAuto(jsonMode(req));
      finish = resp.choices && resp.choices[0] && resp.choices[0].finish_reason;
      const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
      if (!text || !text.trim()) throw new Error("Empty reply returned.");
      const book = CG.parseGenBook(text);
      last = book;
      bgPushAvoid(CG.bookFingerprint(book));
      root.querySelector("#bg-name").textContent = book.name;
      root.querySelector("#bg-desc").textContent =
        `${book.entries.length} entries (${book.entries.filter((e) => e.constant).length} constant): ` +
        book.entries.slice(0, 6).map((e) => e.comment || e.keys[0]).join(" · ");
      root.querySelector("#bg-result").hidden = false;
      status.textContent = book.partial
        ? "The reply hit the token limit — recovered the complete entries below. Review before saving."
        : "";
      again.hidden = false; use.hidden = false;
    } catch (e) {
      const limit = finish === "length"
        ? " — the reply hit the max_tokens limit before completing the JSON; try again or raise this key's token cap"
        : "";
      status.textContent = "Generation failed: " + (remoteActive() ? remoteLabel() + ": " : "") + (e.message || api.featureNotice(e)) + limit;
    } finally {
      go.disabled = false;
    }
  }
  go.addEventListener("click", run);
  again.addEventListener("click", run);
  use.addEventListener("click", () => {
    if (!last) return;
    close();
    bookEditor({
      id: store.uid(), ns: S.ns, name: last.name, scope: "world", characterId: null,
      entries: last.entries.map((e) => ({ id: store.uid(), ...e })),
      createdAt: Date.now(),
    });
  });
}

// ---------------------------------------------------------------- build scenario

// One-shot JSON generation against the active endpoint (local fork or BeaverNet).
// JSON-only passes need minimal deliberation, so local gens use effort "none"
// (Gemma-4 thought channel off; Muse aliases none->low, like the 7 working
// generators) plus a TIGHT thought budget that forces the answer early. Muse
// still INTERMITTENTLY EOSes mid-thought before opening the answer channel
// (content empty, finish=stop, stop_str=<|end_of_text|>) and the budget observer
// does not always fire — so retry with a fresh seed on empty content; one bad
// draw must not fail the whole build. bnetBody keeps the budget for detected
// forks and strips it for generic endpoints.
async function scenarioGen(messages, target = null, want = 12800) {
  const local = sbIsLocal(target);
  const base = {
    // Local key caps apply only to local generations; external builder
    // endpoints get the full wanted budget (they enforce their own limits).
    messages, max_tokens: local ? genMaxTokens(want) : want, temperature: 1.1, top_p: 0.95,
    frequency_penalty: 0.5, presence_penalty: 0.5,
    reasoning_effort: local ? "none" : "medium",
    reasoning_budget_tokens: 512,
  };
  if (local) base.response_format = { type: "json_object" };
  for (let attempt = 0; attempt < 3; attempt++) {
    const resp = await sbChatOnce({ ...base, seed: CG.randomSeedInt() }, target);
    const finish = resp.choices && resp.choices[0] && resp.choices[0].finish_reason;
    const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
    if (text && text.trim()) return { text, finish };
  }
  throw new Error("Empty reply returned.");
}

const SB_GENRES = [
  "Fantasy", "Dark fantasy", "Sci-fi", "Space opera", "Cyberpunk", "Steampunk",
  "Post-apocalyptic", "Urban fantasy", "Modern", "Historical", "Horror",
  "Mystery / noir", "Western", "Comedy",
];
const SB_TONES = [
  "Dark & gritty", "Hopeful & warm", "Lighthearted", "Tense / thriller",
  "Romantic", "Melancholic", "Epic & sweeping", "Satirical",
];
const SB_REL_USER = [
  "stranger", "ally", "friend", "rival", "enemy", "love interest",
  "family", "mentor", "protector", "subordinate", "mysterious",
];
const SB_REL_WORLD = [
  "local / native", "outsider / newcomer", "authority / establishment",
  "faction member", "rebel / outcast", "wanderer", "power player", "common folk",
];

async function scenarioDialog() {
  // Builder-only generation endpoint (persisted per namespace); never touches
  // the chat's active endpoint.
  const savedApi = (await store.getPref(S.ns, "sbApi", null)) || {};
  const apiCfg = {
    kind: savedApi.kind || "active",
    bnetModel: savedApi.bnetModel || (S.bnet && (S.bnet.custom || S.bnet.model)) || "beaverlite",
    bnetCustom: savedApi.bnetCustom || (S.bnet && S.bnet.custom) || "",
    bnetKey: savedApi.bnetKey || (S.bnet && S.bnet.key) || "",
    customUrl: savedApi.customUrl || (S.custom && S.custom.url) || "",
    customKey: savedApi.customKey || (S.custom && S.custom.key) || "",
    customModel: savedApi.customModel || (S.custom && (S.custom.custom || S.custom.model)) || "",
    customIsFork: savedApi.customIsFork !== undefined ? savedApi.customIsFork : !!(S.custom && S.custom.isFork),
  };
  const persOpts = S.personas.map((p) => `<option value="${p.id}">${h(p.name)}</option>`).join("");
  const genreOpts = SB_GENRES.map((g) => `<option value="${h(g)}">${h(g)}</option>`).join("");
  const toneOpts = SB_TONES.map((t) => `<option value="${h(t)}">${h(t)}</option>`).join("");
  const { root, close } = modal(
    `<h3>Build a scenario</h3>
     <div class="modal-body">
      <label>Your scenario idea</label>
      <textarea id="sb-prompt" rows="3" placeholder="e.g. a heist on a floating casino during a storm; a border outpost where the dead send letters"></textarea>
      <label>Generation API (builder only)</label>
      <select id="sb-api">
        <option value="active">Active chat endpoint</option>
        <option value="local">Local TabbyAPI server</option>
        <option value="bnet">BeaverNet</option>
        <option value="custom">Custom API</option>
      </select>
      <div id="sb-api-bnet" hidden>
        <label>BeaverNet key</label><input type="password" id="sb-api-bnet-key" value="${h(apiCfg.bnetKey)}" placeholder="bn-…">
        <label>Model / provider</label>
        <select id="sb-api-bnet-model"></select>
        <div class="row"><button class="secondary small" id="sb-api-bnet-refresh">Refresh models</button><span class="dim small" id="sb-api-bnet-status"></span></div>
        <label>Custom model or pool (optional)</label>
        <input id="sb-api-bnet-custom" value="${h(apiCfg.bnetCustom)}" placeholder="provider/model or @pool — overrides the dropdown">
      </div>
      <div id="sb-api-custom" hidden>
        <label>Base URL</label><input id="sb-api-custom-url" value="${h(apiCfg.customUrl)}" placeholder="https://…/v1">
        <div class="grid2">
          <div><label>API key</label><input type="password" id="sb-api-custom-key" value="${h(apiCfg.customKey)}"></div>
          <div><label>Model</label><input id="sb-api-custom-model" value="${h(apiCfg.customModel)}"></div>
        </div>
        <label class="check"><input type="checkbox" id="sb-api-custom-fork" ${apiCfg.customIsFork ? "checked" : ""}> Endpoint is an exllamav2 fork</label>
      </div>
      <p class="dim small">Used ONLY for this builder's generations — chat replies keep the active endpoint.</p>
      <div class="grid2">
        <div><label>Genre</label><select id="sb-genre"><option value="">— from the idea —</option>${genreOpts}<option value="__custom">Custom…</option></select></div>
        <div><label>Tone</label><select id="sb-tone"><option value="">— from the idea —</option>${toneOpts}</select></div>
      </div>
      <input id="sb-genre-custom" placeholder="Custom genre (e.g. gaslamp fantasy, dieselpunk war)" hidden>
      <label>World notes (optional)</label>
      <textarea id="sb-notes" rows="2" placeholder="Extra world requirements — era, tech level, magic rules, things to include or avoid…"></textarea>
      <label class="check"><input type="checkbox" id="sb-timeline" checked> Generate a world timeline (history leading to the opening)</label>
      <label class="check"><input type="checkbox" id="sb-factions" checked> Generate factions &amp; powers</label>
      <label class="check"><input type="checkbox" id="sb-cyoa"> Build a point-buy CYOA (origins, powers, perks, complications — spend a point budget)</label>
      <label class="check"><input type="checkbox" id="sb-gacha"> 🎰 Chaos Gacha — roll your setup (setting, power, trait, item, companion, curse) with rarity tiers and build the scenario from what you pull</label>
      <div id="sb-gacha-opts" hidden>
        <div class="row">
          <button class="secondary small" id="sb-gacha-pull">🎰 Pull</button>
          <label class="check"><input type="checkbox" id="sb-gacha-adv"> Advantage — boons roll twice keep the higher, curses keep the milder</label>
        </div>
        <div id="sb-gacha-status" class="dim small"></div>
        <div id="sb-gacha-cards" class="gacha-grid"></div>
        <p class="dim small">Rarity is rolled first (Common → Divine); the model writes each card at its tier's power level. Re-roll any card, or Pull again for a fresh set. The pull becomes the scenario's mandatory core — your idea (if any) is woven in. Composes with the point-buy CYOA: the sheet is built around your rolls.</p>
      </div>
      <label class="check"><input type="checkbox" id="sb-rpg"> Enable RPG mode (track stats, quests, inventory &amp; NPCs)</label>
      <label class="check"><input type="checkbox" id="sb-patron"> Higher power patron (ROB) issues quests as the story progresses</label>
      <div id="sb-patron-opts" hidden>
        <div class="grid2">
          <div><label>Patron name</label><input id="sb-patron-name" value="The ROB" maxlength="80"></div>
          <div><label>Nature</label><select id="sb-patron-nature">${CG.PATRON_NATURES.map((n) => `<option value="${n}" ${n === "capricious" ? "selected" : ""}>${n}</option>`).join("")}</select></div>
        </div>
        <label>Issue quests every N replies</label>
        <input type="number" id="sb-patron-every" min="1" max="20" value="3">
      </div>
      <label class="check"><input type="checkbox" id="sb-book" checked> Generate a detailed lorebook for this world</label>
      <label class="check"><input type="checkbox" id="sb-chars" checked> Generate characters</label>
      <label>Number of characters</label>
      <select id="sb-count" title="How many characters">
        <option value="1">1</option><option value="2" selected>2</option><option value="3">3</option>
        <option value="4">4</option><option value="5">5</option><option value="6">6</option>
      </select>
      <div id="sb-char-opts"></div>
      <label>Persona (you)</label><select id="sb-pers"><option value="">— none —</option>${persOpts}</select>
      <label class="check"><input type="checkbox" id="sb-narr" checked> Narrator mode</label>
      <p class="dim small">Builds a ready-to-play chat from your idea: a world with its history and factions, an opening scene, and (optionally) a detailed lorebook and a cast of characters — all grounded in the same scenario. The timeline and factions are injected into every prompt and editable later in Scene → World details. The optional point-buy CYOA generates a setup sheet (origins, difficulty budgets, powers, perks, complications) for you to pick your build from before creating the chat (editable later in Scene → CYOA). The optional Chaos Gacha rolls a random setup with rarity tiers instead — the pull is locked into the chat and viewable later in Scene → Chaos Gacha. Uses the active chat endpoint (local server or BeaverNet). Several generations run in sequence; this can take a little while.</p>
      <div id="sb-status" class="dim small"></div>
      <div id="sb-result" hidden>
        <div class="cg-preview"><strong id="sb-title"></strong><p id="sb-desc" class="dim small"></p></div>
      </div>
      <div id="sb-cyoa-picker" hidden></div>
     </div>
     <div class="modal-actions">
       <button class="secondary" data-close>Cancel</button>
       <span class="spacer"></span>
       <button class="secondary" id="sb-again" hidden>Regenerate</button>
       <button class="primary" id="sb-use" hidden>Create chat</button>
       <button class="primary" id="sb-go">Build</button>
     </div>`,
    { wide: true }
  );
  let last = null; // { scenario, book, chars, cyoaSheet }
  let cyoaPicks = null; // live pick set for the generated CYOA sheet
  const status = root.querySelector("#sb-status");
  const go = root.querySelector("#sb-go");
  const again = root.querySelector("#sb-again");
  const use = root.querySelector("#sb-use");
  const charsCb = root.querySelector("#sb-chars");
  const countSel = root.querySelector("#sb-count");
  // Per-slot relationship options; state survives count changes.
  const charOptsState = Array.from({ length: 6 }, () => ({ toUser: "", toWorld: "", hint: "" }));
  const charOptsBox = root.querySelector("#sb-char-opts");
  const renderCharOpts = () => {
    const n = charsCb.checked ? parseInt(countSel.value, 10) || 1 : 0;
    if (!n) { charOptsBox.innerHTML = ""; return; }
    charOptsBox.innerHTML = `<p class="dim small">Per-character options ("any" lets the model decide):</p>` +
      charOptsState.slice(0, n).map((o, i) => `
        <div class="grid2 sb-char-row">
          <label class="dim small">Character ${i + 1}${i === 0 ? " (primary)" : ""} — to you</label>
          <label class="dim small">…and to the world</label>
          <select data-co="${i}" data-f="toUser" title="Who they are to you">
            <option value="">— any —</option>
            ${SB_REL_USER.map((r) => `<option value="${h(r)}" ${o.toUser === r ? "selected" : ""}>${h(r)}</option>`).join("")}
          </select>
          <select data-co="${i}" data-f="toWorld" title="Who they are to the world">
            <option value="">— any —</option>
            ${SB_REL_WORLD.map((r) => `<option value="${h(r)}" ${o.toWorld === r ? "selected" : ""}>${h(r)}</option>`).join("")}
          </select>
          <input data-co="${i}" data-f="hint" value="${h(o.hint)}" placeholder="Optional hint (concept, vibe, role…)" style="grid-column:1/-1">
        </div>`).join("");
    charOptsBox.querySelectorAll("[data-co]").forEach((inp) => {
      const i = parseInt(inp.dataset.co, 10);
      const evt = inp.tagName === "SELECT" ? "change" : "input";
      inp.addEventListener(evt, () => { charOptsState[i][inp.dataset.f] = inp.value; });
    });
  };
  renderCharOpts();
  charsCb.addEventListener("change", () => { countSel.disabled = !charsCb.checked; renderCharOpts(); });
  countSel.addEventListener("change", renderCharOpts);
  const patronCb = root.querySelector("#sb-patron");
  const patronOpts = root.querySelector("#sb-patron-opts");
  patronCb.addEventListener("change", () => { patronOpts.hidden = !patronCb.checked; });
  const apiSel = root.querySelector("#sb-api");
  const apiBnet = root.querySelector("#sb-api-bnet");
  const apiCustom = root.querySelector("#sb-api-custom");
  const syncApiUi = () => { apiBnet.hidden = apiCfg.kind !== "bnet"; apiCustom.hidden = apiCfg.kind !== "custom"; };
  apiSel.value = apiCfg.kind;
  syncApiUi();
  const saveApiCfg = () => { store.setPref(S.ns, "sbApi", apiCfg).catch(() => {}); };
  apiSel.addEventListener("change", () => {
    apiCfg.kind = apiSel.value; syncApiUi(); saveApiCfg();
    if (apiCfg.kind === "bnet" && !sbModels.length) loadSbBnetModels();
  });
  const apiBind = (id, key, isCheck) => {
    const el = root.querySelector(id);
    el.addEventListener(isCheck ? "change" : "input", () => { apiCfg[key] = isCheck ? el.checked : el.value; saveApiCfg(); });
  };
  // BeaverNet model dropdown auto-populates like the Provider tab (fetched
  // with the BUILDER key, pools first, aliases hidden, limits shown).
  let sbModels = apiCfg.bnetKey === ((S.bnet && S.bnet.key) || "") ? (S.bnetModels || []) : [];
  let sbModelsStatus = "";
  const bnetModelSel = root.querySelector("#sb-api-bnet-model");
  const bnetStatusEl = root.querySelector("#sb-api-bnet-status");
  const renderBnetOptions = () => {
    const seen = new Set();
    const opts = [];
    for (const m of sbModels || []) {
      if (!m || !m.id || seen.has(m.id) || m.is_alias) continue;
      seen.add(m.id); opts.push(m);
    }
    opts.sort((a, z) =>
      (a.is_pool ? 0 : 1) - (z.is_pool ? 0 : 1) ||
      (a.unstable ? 1 : 0) - (z.unstable ? 1 : 0) ||
      String(a.id).localeCompare(String(z.id))
    );
    const cur = apiCfg.bnetModel || "beaverlite";
    let html = `<option value="beaverlite" ${cur === "beaverlite" ? "selected" : ""}>Automatic (beaverlite)</option>`;
    html += opts.map((m) => {
      const lim = m.limits || {};
      const info = [lim.context_length ? `ctx ${lim.context_length}` : "", lim.max_tokens ? `max ${lim.max_tokens}` : "", m.unstable ? "unstable" : ""].filter(Boolean).join(" · ");
      return `<option value="${h(m.id)}" ${cur === m.id ? "selected" : ""}>${h(m.id)}${m.is_pool ? " (my pool)" : ""}${info ? " — " + h(info) : ""}</option>`;
    }).join("");
    if (cur !== "beaverlite" && !seen.has(cur)) html += `<option value="${h(cur)}" selected>${h(cur)}</option>`;
    bnetModelSel.innerHTML = html;
    bnetStatusEl.textContent = sbModelsStatus;
  };
  const loadSbBnetModels = async () => {
    sbModelsStatus = "Loading models…";
    renderBnetOptions();
    try {
      sbModels = await api.bnetModels(apiCfg.bnetKey);
      sbModelsStatus = `${sbModels.length} models loaded`;
    } catch (e) {
      sbModelsStatus = "Model list failed: " + api.featureNotice(e);
    }
    renderBnetOptions();
  };
  renderBnetOptions();
  bnetModelSel.addEventListener("change", () => { apiCfg.bnetModel = bnetModelSel.value; saveApiCfg(); });
  root.querySelector("#sb-api-bnet-refresh").addEventListener("click", loadSbBnetModels);
  root.querySelector("#sb-api-bnet-key").addEventListener("change", () => {
    apiCfg.bnetKey = root.querySelector("#sb-api-bnet-key").value;
    saveApiCfg();
    loadSbBnetModels();
  });
  apiBind("#sb-api-bnet-custom", "bnetCustom");
  if (apiCfg.kind === "bnet") loadSbBnetModels();
  apiBind("#sb-api-custom-url", "customUrl");
  apiBind("#sb-api-custom-key", "customKey");
  apiBind("#sb-api-custom-model", "customModel");
  apiBind("#sb-api-custom-fork", "customIsFork", true);
  const genreSel = root.querySelector("#sb-genre");
  const genreCustom = root.querySelector("#sb-genre-custom");
  genreSel.addEventListener("change", () => { genreCustom.hidden = genreSel.value !== "__custom"; });

  // Builder endpoint target + validation, shared by Build and the gacha pulls.
  const sbTargetNow = () => apiCfg.kind === "active" ? null
    : apiCfg.kind === "bnet" ? { kind: "bnet", model: (apiCfg.bnetCustom || "").trim() || apiCfg.bnetModel || "beaverlite", key: apiCfg.bnetKey }
    : apiCfg.kind === "custom" ? { kind: "custom", url: apiCfg.customUrl, key: apiCfg.customKey, model: apiCfg.customModel, isFork: apiCfg.customIsFork }
    : { kind: "local" };
  const sbTargetError = (t) => {
    if (t && t.kind === "bnet" && !(t.key || "").trim()) return "Builder API: BeaverNet needs a key.";
    if (t && t.kind === "custom" && (!(t.url || "").trim() || !(t.model || "").trim())) return "Builder API: Custom API needs a URL and a model.";
    return "";
  };

  // Chaos Gacha: the client rolls the rarities (honest odds), one generation
  // writes the cards at those tiers; single-card rerolls keep the other cards
  // as context. The parsed pull seeds the scenario pass (mandatory core).
  const gachaCb = root.querySelector("#sb-gacha");
  const gachaOpts = root.querySelector("#sb-gacha-opts");
  const gachaAdv = root.querySelector("#sb-gacha-adv");
  const gachaStatus = root.querySelector("#sb-gacha-status");
  const gachaCardsBox = root.querySelector("#sb-gacha-cards");
  const gachaPullBtn = root.querySelector("#sb-gacha-pull");
  let gachaCards = null; // parsed cards of the current pull
  let gachaRolls = null; // client-rolled tiers behind the cards
  let gachaBusy = false;
  gachaCb.addEventListener("change", () => { gachaOpts.hidden = !gachaCb.checked; });
  const renderGachaCards = () => {
    gachaPullBtn.disabled = gachaBusy;
    if (!gachaCards) {
      gachaCardsBox.innerHTML = `<p class="dim small">No pull yet — hit 🎰 Pull to roll your setup.</p>`;
      return;
    }
    gachaCardsBox.innerHTML = gachaCards.map((c) => gachaCardHtml(c, !gachaBusy)).join("");
    gachaCardsBox.querySelectorAll(".gacha-reroll").forEach((b) =>
      b.addEventListener("click", () => rerollGacha(b.dataset.slot)));
  };
  async function pullGacha() {
    if (gachaBusy) return;
    const sbTarget = sbTargetNow();
    const err = sbTargetError(sbTarget);
    if (err) { gachaStatus.textContent = err; return; }
    gachaBusy = true; renderGachaCards();
    gachaStatus.textContent = "Rolling rarities…";
    const rolls = CG.rollGachaTiers({ advantage: gachaAdv.checked });
    try {
      gachaStatus.textContent = "The gacha reveals your cards…";
      const pers = S.personas.find((p) => p.id === root.querySelector("#sb-pers").value);
      const g = await scenarioGen(CG.buildGachaMessages(rolls, {
        idea: root.querySelector("#sb-prompt").value,
        genre: genreSel.value === "__custom" ? genreCustom.value.trim() : genreSel.value,
        tone: root.querySelector("#sb-tone").value,
        personaName: pers ? pers.name : "",
      }), sbTarget);
      const parsed = CG.parseGacha(g.text, rolls);
      gachaCards = parsed.cards; gachaRolls = rolls;
      gachaStatus.textContent = parsed.partial
        ? "A card was lost to the token limit — re-roll it or Pull again."
        : "Pull complete — re-roll any card, or Build with this set.";
    } catch (e) {
      gachaStatus.textContent = "Pull failed: " + (e.message || api.featureNotice(e));
    } finally {
      gachaBusy = false; renderGachaCards();
    }
  }
  async function rerollGacha(slotKey) {
    if (gachaBusy || !gachaCards) return;
    const sbTarget = sbTargetNow();
    const err = sbTargetError(sbTarget);
    if (err) { gachaStatus.textContent = err; return; }
    const slot = CG.GACHA_SLOTS.find((s) => s.key === slotKey);
    if (!slot) return;
    gachaBusy = true; renderGachaCards();
    const tier = CG.rollGachaTier(Math.random, gachaAdv.checked, slot.kind);
    const rolls = gachaRolls.map((r) => r.slot === slotKey ? { slot: slotKey, tier } : r);
    gachaStatus.textContent = `Re-rolling ${slot.label}…`;
    try {
      const g = await scenarioGen(CG.buildGachaRerollMessages(slotKey, rolls, gachaCards, {
        idea: root.querySelector("#sb-prompt").value,
      }), sbTarget);
      const card = CG.parseGachaCard(g.text, slotKey, tier);
      gachaCards = gachaCards.map((c) => c.slot === slotKey ? card : c);
      gachaRolls = rolls;
      gachaStatus.textContent = `${slot.label} re-rolled: ${card.name} (${CG.GACHA_TIERS[tier].name}).`;
    } catch (e) {
      gachaStatus.textContent = "Re-roll failed: " + (e.message || api.featureNotice(e));
    } finally {
      gachaBusy = false; renderGachaCards();
    }
  }
  gachaPullBtn.addEventListener("click", pullGacha);
  renderGachaCards();

  async function run() {
    const sbTarget = sbTargetNow();
    const targetErr = sbTargetError(sbTarget);
    if (targetErr) {
      status.textContent = targetErr;
      return;
    }
    const idea = root.querySelector("#sb-prompt").value;
    const wantBook = root.querySelector("#sb-book").checked;
    const charCount = charsCb.checked ? parseInt(countSel.value, 10) || 1 : 0;
    const charOpts = charOptsState.slice(0, charCount);
    const personaId = root.querySelector("#sb-pers").value || null;
    const pers = S.personas.find((p) => p.id === personaId) || null;
    const personaName = pers ? pers.name : "";
    const narrationMode = root.querySelector("#sb-narr").checked;
    const genre = genreSel.value === "__custom" ? genreCustom.value.trim() : genreSel.value;
    const tone = root.querySelector("#sb-tone").value;
    const worldNotes = root.querySelector("#sb-notes").value;
    const wantTimeline = root.querySelector("#sb-timeline").checked;
    const wantFactions = root.querySelector("#sb-factions").checked;
    const wantCyoa = root.querySelector("#sb-cyoa").checked;
    const wantGacha = gachaCb.checked;
    const patron = patronCb.checked ? {
      enabled: true,
      name: root.querySelector("#sb-patron-name").value.trim() || "The ROB",
      nature: root.querySelector("#sb-patron-nature").value,
      every: Math.max(1, Math.min(20, parseInt(root.querySelector("#sb-patron-every").value, 10) || 3)),
      quests: [],
    } : null;
    last = null;
    go.disabled = true; again.hidden = true; use.hidden = true;
    root.querySelector("#sb-result").hidden = true;
    const wantWorld = wantTimeline || wantFactions;
    const needPull = wantGacha && !gachaCards;
    const total = (needPull ? 1 : 0) + 1 + (wantWorld ? 1 : 0) + (wantCyoa ? 1 : 0) + (wantBook ? 1 : 0) + charCount;
    let step = 0;
    let finish = null;
    let worldPartial = false;
    let cyoaPartial = false;
    const setStatus = (msg) => { status.textContent = `Step ${step}/${total} — ${msg}`; };
    try {
      if (needPull) {
        step = 1; setStatus("rolling the chaos gacha…");
        await pullGacha();
        if (!gachaCards) throw new Error("the gacha pull failed — try 🎰 Pull again");
      }
      step++; setStatus("designing the scenario…");
      const sc = await scenarioGen(CG.buildScenarioMessages(
        idea, { charCount, wantBook, personaName, genre, tone, worldNotes, wantTimeline, wantFactions, charOpts, gacha: wantGacha ? gachaCards : null },
        cgLoadAvoid(), bgLoadAvoid()), sbTarget);
      finish = sc.finish;
      const scenario = CG.parseScenario(sc.text, charCount);
      if (genre) scenario.genre = genre; // the user's explicit choice wins over model drift
      if (tone) scenario.tone = tone;
      if (wantGacha && gachaCards) {
        // The rolled Setting supplies genre/tone unless the user chose explicitly.
        const st = gachaCards.find((c) => c.slot === "setting");
        if (st) {
          if (!genre && st.genre) scenario.genre = st.genre;
          if (!tone && st.tone) scenario.tone = st.tone;
        }
      }
      scenario.world = { genre: scenario.genre || "", tone: scenario.tone || "", timeline: [], factions: [] };

      if (wantWorld) {
        step++; setStatus("building the world's history & factions…");
        const wd = await scenarioGen(CG.buildScenarioWorldMessages(scenario, idea, { wantTimeline, wantFactions }, bgLoadAvoid()), sbTarget);
        finish = wd.finish;
        const world = CG.parseScenarioWorld(wd.text, { wantTimeline, wantFactions });
        scenario.world.timeline = world.timeline;
        scenario.world.factions = world.factions;
        worldPartial = world.partial;
      }

      let cyoaSheet = null;
      if (wantCyoa) {
        step++; setStatus("designing the point-buy CYOA sheet…");
        // The sheet is the largest build output (origins + tiers + powers +
        // perks + complications); a small budget once truncated it mid-JSON
        // and salvage lost the LAST field (complications → "None." in the
        // picker). All builder passes now use the 12800 default.
        const cy = await scenarioGen(CG.buildScenarioCyoaMessages(scenario, idea, { personaName, gacha: wantGacha ? gachaCards : null }), sbTarget);
        finish = cy.finish;
        cyoaSheet = CG.parseScenarioCyoa(cy.text);
        cyoaPartial = cyoaSheet.partial;
      }

      let book = null;
      if (wantBook) {
        step++; setStatus("writing the lorebook…");
        const bk = await scenarioGen(CG.buildScenarioBookMessages(scenario, idea, bgLoadAvoid()), sbTarget);
        finish = bk.finish;
        book = CG.parseGenBook(bk.text);
        bgPushAvoid(CG.bookFingerprint(book));
      }

      const chars = [];
      for (let i = 0; i < scenario.characters.length; i++) {
        step++; setStatus(`creating character ${i + 1} of ${scenario.characters.length} (${scenario.characters[i].name})…`);
        const brief = scenario.characters[i];
        const otherNames = scenario.characters.filter((_, j) => j !== i).map((c) => c.name);
        const ch = await scenarioGen(CG.buildScenarioCharMessages(brief, scenario, { personaName, primary: i === 0, otherNames }, cgLoadAvoid()), sbTarget);
        finish = ch.finish;
        const parsed = CG.parseGenCharacter(ch.text, brief.name); // the brief's name always wins (and is rewritten into the content)
        if (i > 0) parsed.firstMessage = ""; // only the primary character opens
        chars.push({
          id: store.uid(), ns: S.ns,
          name: parsed.name, description: parsed.description, backstory: parsed.backstory,
          personality: parsed.personality, speechStyle: parsed.speechStyle,
          innerPersonality: parsed.innerPersonality, relationships: parsed.relationships,
          personaBreakthrough: false,
          appearance: parsed.appearance, scenario: parsed.scenario, firstMessage: parsed.firstMessage,
          exampleDialogue: parsed.exampleDialogue, voice: "", voiceInstruct: "", color: "",
          outfitHomewear: parsed.outfitHomewear, outfitWorkwear: parsed.outfitWorkwear,
          outfitSleepwear: parsed.outfitSleepwear, outfitTops: parsed.outfitTops, outfitBottoms: parsed.outfitBottoms,
          accessories: parsed.accessories, favoriteFoods: parsed.favoriteFoods, dislikedFoods: parsed.dislikedFoods,
          tags: parsed.tags || [], avatar: null, lorebookId: null, createdAt: Date.now(),
        });
        cgPushAvoid(CG.fingerprint(parsed));
      }

      last = { scenario, book, chars, personaId, narrationMode, cyoaSheet, patron, gacha: wantGacha && gachaCards ? { cards: gachaCards, advantage: gachaAdv.checked, pulledAt: Date.now() } : null };
      root.querySelector("#sb-title").textContent = scenario.title;
      const bits = [scenario.universe.replace(/\s+/g, " ").slice(0, 200)];
      const meta = [scenario.genre, scenario.tone].filter(Boolean).join(" · ");
      if (meta) bits.unshift(meta);
      if (wantGacha && gachaCards) bits.push(`🎰 Gacha: ${gachaCards.map((c) => `${c.name} (${(CG.GACHA_TIERS[c.tier] || {}).name || "?"})`).join(", ").slice(0, 220)}`);
      if (scenario.world.timeline.length) bits.push(`🕰 ${scenario.world.timeline.length} timeline events`);
      if (scenario.world.factions.length) bits.push(`⚔ ${scenario.world.factions.map((f) => f.name).join(", ").slice(0, 160)}`);
      if (cyoaSheet) bits.push(`🎲 CYOA: ${cyoaSheet.origins.length} origins · ${cyoaSheet.powers.length} powers · ${cyoaSheet.perks.length} perks · ${cyoaSheet.complications.length} complications`);
      if (book) bits.push(`📖 ${book.name}: ${book.entries.length} entries (${book.entries.filter((e) => e.constant).length} constant)`);
      if (chars.length) bits.push(`🎭 ${chars.map((c) => c.name).join(", ")}`);
      root.querySelector("#sb-desc").textContent = bits.join(" · ");
      root.querySelector("#sb-result").hidden = false;
      const pickerBox = root.querySelector("#sb-cyoa-picker");
      if (cyoaSheet) {
        cyoaPicks = {
          origin: "", difficulty: (cyoaSheet.difficulties[0] || {}).name || "",
          powers: [], perks: [], complications: [],
        };
        pickerBox.hidden = false;
        cyoaPicker(pickerBox, cyoaSheet, cyoaPicks);
      } else {
        pickerBox.hidden = true;
        pickerBox.innerHTML = "";
        cyoaPicks = null;
      }
      const notes = [];
      if (scenario.partial || worldPartial || cyoaPartial || (book && book.partial)) notes.push("A reply hit the token limit — recovered what was complete; review before creating.");
      if (cyoaSheet) notes.push("Pick your CYOA build below (origin + difficulty required, stay within budget). The build locks at creation — you may leave points unspent and use them later in the story.");
      if (wantGacha && gachaCards) notes.push("The gacha pull locks into the chat — view it later in Scene → Chaos Gacha.");
      status.textContent = notes.join(" ");
      again.hidden = false; use.hidden = false;
    } catch (e) {
      const limit = finish === "length"
        ? " — a reply hit the max_tokens limit before completing the JSON; try again or raise this key's token cap"
        : "";
      status.textContent = "Build failed: " + (sbTarget && sbTarget.kind !== "active" ? sbLabel(sbTarget) + ": " : remoteActive() ? remoteLabel() + ": " : "") + (e.message || api.featureNotice(e)) + limit;
    } finally {
      go.disabled = false;
    }
  }

  go.addEventListener("click", run);
  again.addEventListener("click", run);
  use.addEventListener("click", async () => {
    if (!last) return;
    const { scenario, book, chars, personaId, narrationMode, cyoaSheet, patron, gacha } = last;
    if (cyoaSheet) {
      if (!cyoaPicks || !cyoaPicks.origin) { toast("Pick an origin for your CYOA build first.", "warn"); return; }
      const t = CG.cyoaTotals(cyoaSheet, cyoaPicks);
      if (t.left < 0) { toast(`CYOA build is over budget (${t.spent} spent / ${t.budget} points).`, "warn"); return; }
    }
    use.disabled = true;
    try {
      for (const c of chars) {
        await store.put("characters", c);
        S.characters.push(c);
      }
      if (book) {
        const rec = {
          id: store.uid(), ns: S.ns, name: book.name, scope: "world", characterId: null,
          entries: book.entries.map((e) => ({ id: store.uid(), ...e })),
          createdAt: Date.now(),
        };
        await store.put("books", rec);
        S.books.push(rec);
        book.id = rec.id;
      }
      const w = scenario.world;
      const chat = store.newChatRecord(S.ns, {
        title: scenario.title,
        characterIds: chars.map((c) => c.id),
        personaId,
        bookIds: book ? [book.id] : [],
        universe: scenario.universe,
        world: (w && (w.genre || w.tone || w.timeline.length || w.factions.length)) ? w : null,
        cyoa: cyoaSheet ? { sheet: cyoaSheet, picks: cyoaPicks } : null,
        gacha,
        rpg: root.querySelector("#sb-rpg").checked ? CG.defaultRpg(store.uid) : null,
        patron,
        narrationMode,
        settings: { maxTokens: maxTokensDefault() },
      });
      // RPG + CYOA: the chosen origin's victory condition starts as a quest.
      if (chat.rpg && cyoaSheet && cyoaPicks && cyoaPicks.origin) {
        const o = cyoaSheet.origins.find((x) => x.name === cyoaPicks.origin);
        if (o && o.victory) {
          chat.rpg.quests.push({ id: store.uid(), title: "Victory: " + o.name, status: "active", notes: [o.victory], createdAt: Date.now() });
        }
      }
      const pers = S.personas.find((p) => p.id === personaId) || null;
      const primary = chars[0] || null;
      const openingText = (primary && primary.firstMessage && primary.firstMessage.trim())
        ? primary.firstMessage : scenario.opening;
      if (openingText && openingText.trim()) {
        chat.messages.push({
          id: store.uid(), role: "assistant", kind: "normal", name: primary ? primary.name : "",
          content: P.macros(openingText, { persona: pers, characters: chars, now: Date.now() }, { dynamic: true }), ts: Date.now(),
        });
      }
      await store.put("chats", chat);
      S.chats.unshift(chat);
      for (const c of chars) queueAutoAvatar(c);
      close();
      await openChat(chat.id);
      toast(`Scenario "${scenario.title}" ready.`, "ok");
    } catch (e) {
      use.disabled = false;
      toast("Could not create the chat: " + (e.message || e), "bad", 6000);
    }
  });
}

// World-details editor (Scene tab): genre/tone + the scenario builder's
// timeline and factions, structured per-entry like the lorebook editor.
function worldEditor(chat) {
  const w = chat.world || { genre: "", tone: "", timeline: [], factions: [] };
  const { root, close } = modal(
    `<h3>World details</h3>
     <div class="modal-body">
      <div class="grid2">
        <div><label>Genre</label><input id="we-genre" maxlength="100" value="${h(w.genre || "")}" placeholder="e.g. dark fantasy"></div>
        <div><label>Tone</label><input id="we-tone" maxlength="200" value="${h(w.tone || "")}" placeholder="e.g. gritty, hopeful"></div>
      </div>
      <h4>🕰 Timeline (oldest → newest)</h4>
      <div id="we-timeline"></div>
      <button class="secondary small" id="we-tl-add">+ Add event</button>
      <h4>⚔ Factions</h4>
      <div id="we-factions"></div>
      <button class="secondary small" id="we-fc-add">+ Add faction</button>
      <p class="dim small">Both are injected into the system prompt after the universe — the timeline as history that shaped the present, factions as powers (each secret stays hidden until play surfaces it). Saving changes the stable prefix — the next generation re-prefills it once.</p>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="we-save">Save</button></div>`,
    { wide: true }
  );
  const timeline = JSON.parse(JSON.stringify(w.timeline || []));
  const factions = JSON.parse(JSON.stringify(w.factions || []));
  const bindList = (boxSel, items, fields, delClass, label) => {
    const box = root.querySelector(boxSel);
    box.innerHTML = items.map((it, i) => `
      <details class="entry" ${it._open ? "open" : ""}>
        <summary>${h(label(it, i))}</summary>
        ${fields.map(([f, label2, rows]) => rows
          ? `<label>${label2}</label><textarea data-i="${i}" data-f="${f}" rows="${rows}">${h(it[f] || "")}</textarea>`
          : `<label>${label2}</label><input data-i="${i}" data-f="${f}" value="${h(it[f] || "")}">`).join("")}
        <button class="secondary small ${delClass}" data-i="${i}">Delete</button>
      </details>`).join("");
    box.querySelectorAll("[data-i][data-f]").forEach((inp) => {
      const i = parseInt(inp.dataset.i, 10);
      inp.addEventListener("input", () => { items[i][inp.dataset.f] = inp.value; });
    });
    box.querySelectorAll("." + delClass).forEach((btn) => btn.addEventListener("click", () => {
      items.splice(parseInt(btn.dataset.i, 10), 1);
      renderLists();
    }));
  };
  const TL_FIELDS = [["when", "When (relative date)", 0], ["event", "Event", 2], ["impact", "Impact on the present", 0]];
  const FC_FIELDS = [["name", "Name", 0], ["kind", "Kind (guild, cult, corporation…)", 0], ["goal", "Goal", 2], ["methods", "Methods", 0], ["leader", "Leader (named person)", 0], ["relations", "Relations (other factions, the user)", 2], ["secret", "Secret (hidden truth)", 2]];
  const renderLists = () => {
    bindList("#we-timeline", timeline, TL_FIELDS, "we-tl-del",
      (t, i) => (t.when ? t.when + ": " : "") + ((t.event || "").replace(/\s+/g, " ").slice(0, 70) || "event " + (i + 1)));
    bindList("#we-factions", factions, FC_FIELDS, "we-fc-del",
      (f, i) => f.name || "faction " + (i + 1));
  };
  renderLists();
  root.querySelector("#we-tl-add").addEventListener("click", () => {
    timeline.push({ when: "", event: "", impact: "", _open: true });
    renderLists();
  });
  root.querySelector("#we-fc-add").addEventListener("click", () => {
    factions.push({ name: "", kind: "", goal: "", methods: "", leader: "", relations: "", secret: "", _open: true });
    renderLists();
  });
  root.querySelector("#we-save").addEventListener("click", async () => {
    const genre = root.querySelector("#we-genre").value.trim();
    const tone = root.querySelector("#we-tone").value.trim();
    const tl = timeline.map((t) => ({ when: (t.when || "").trim(), event: (t.event || "").trim(), impact: (t.impact || "").trim() })).filter((t) => t.event);
    const fc = factions.map((f) => ({
      name: (f.name || "").trim(), kind: (f.kind || "").trim(), goal: (f.goal || "").trim(),
      methods: (f.methods || "").trim(), leader: (f.leader || "").trim(),
      relations: (f.relations || "").trim(), secret: (f.secret || "").trim(),
    })).filter((f) => f.name);
    chat.world = (genre || tone || tl.length || fc.length) ? { genre, tone, timeline: tl, factions: fc } : null;
    await saveChat();
    close();
    renderPanel();
    updateCtxMeter();
    toast("World details saved.", "ok");
  });
}

// One chaos-gacha card's HTML — shared by the Build scenario dialog (with a
// re-roll button) and the Scene viewer (locked, no button). The rarity color
// rides the card border + tier badge.
function gachaCardHtml(c, withReroll) {
  const t = CG.GACHA_TIERS[c.tier] || CG.GACHA_TIERS[0];
  const slot = CG.GACHA_SLOTS.find((s) => s.key === c.slot) || { label: c.slot, icon: "🎴" };
  const meta = c.slot === "setting" && (c.genre || c.tone)
    ? `<div class="dim small">${h([c.genre, c.tone].filter(Boolean).join(" · "))}</div>` : "";
  return `<div class="gacha-card" style="border-left-color:${t.color}">
    <div class="gacha-head"><span class="gacha-slot">${slot.icon} ${h(slot.label)}</span>
      <span class="gacha-tier" style="color:${t.color};border-color:${t.color}">${c.slot === "curse" ? "Severity" : "Rarity"}: ${h(t.name)}</span></div>
    <strong>${h(c.name)}</strong>
    ${meta}
    <p class="dim small">${h(c.description)}</p>
    ${withReroll ? `<button class="secondary small gacha-reroll" data-slot="${c.slot}">↻ Re-roll</button>` : ""}
  </div>`;
}

// Point-buy CYOA picker — shared by the Build scenario dialog (interactive),
// the Scene viewer (locked) and the leftover-points spend modal (spendOnly).
// Mutates `picks` in place; re-renders on every change. Origin gates
// perk/complication availability (gated picks are pruned on origin switch);
// complication repeat counts clamp to their max; the meter shows the live
// budget. Over-budget is allowed in the UI but blocks Create/Save.
// opts: { locked (read-only view), spendOnly (only unpurchased powers/perks
// selectable — the build is locked at creation, leftover points stay usable) }
function cyoaPicker(container, sheet, picks, onChange, opts = {}) {
  const locked = !!opts.locked;
  const spendOnly = !!opts.spendOnly;
  const ro = locked || spendOnly;
  const find = (arr, name) => (arr || []).find((x) => x.name.toLowerCase() === String(name || "").toLowerCase());
  const render = () => {
    const t = CG.cyoaTotals(sheet, picks);
    const origin = picks.origin || "";
    const gateOk = (o) => !o || o.toLowerCase() === origin.toLowerCase();
    const rows = (arr, kind) => (arr || []).map((x) => {
      const gated = x.origin && !gateOk(x.origin);
      const comp = kind === "complications" ? (picks.complications || []).find((c) => c.name.toLowerCase() === x.name.toLowerCase()) : null;
      const checked = kind === "complications" ? !!comp : (picks[kind] || []).some((n) => n.toLowerCase() === x.name.toLowerCase());
      // Locked: nothing editable. SpendOnly: only NEW powers/perks — origin,
      // difficulty, complications and everything already bought stay fixed.
      const rowLocked = locked || (spendOnly && (kind === "complications" || checked));
      const badge = kind === "complications" ? `+${x.points}` : `−${x.cost}`;
      return `<details class="entry cyoa-opt${gated ? " gated" : ""}">
        <summary>
          <label class="check cyoa-check"><input type="checkbox" data-kind="${kind}" data-name="${h(x.name)}" ${checked ? "checked" : ""} ${gated || rowLocked ? "disabled" : ""}> ${h(x.name)}</label>
          <span class="cyoa-cost">${badge}</span>
          ${x.origin ? `<span class="dim small">(${h(x.origin)} only)</span>` : ""}
          ${kind === "complications" && x.max > 1 && comp ? `<input type="number" class="cyoa-times" data-name="${h(x.name)}" min="1" max="${x.max}" value="${comp.times || 1}" title="Times taken (max ${x.max})" ${ro ? "disabled" : ""}>` : ""}
        </summary>
        <p class="dim small">${h(x.description)}</p>
      </details>`;
    }).join("");
    const originDef = find(sheet.origins, origin);
    // A truncated sheet loses its LAST arrays to salvage — say so instead of
    // implying the model chose to generate nothing.
    const noneMsg = sheet.partial ? "Lost to the token limit — Regenerate to recover." : "None.";
    container.innerHTML = `
      ${sheet.premise ? `<p class="dim small">${h(sheet.premise)}</p>` : ""}
      <label>Origin (pick one)</label>
      <div class="cyoa-origins">${(sheet.origins || []).map((o) => `<button type="button" class="cyoa-origin${origin === o.name ? " active" : ""}" data-origin="${h(o.name)}" ${ro ? "disabled" : ""}>${h(o.name)}</button>`).join("")}</div>
      ${originDef ? `<p class="dim small">${h(originDef.description)}${originDef.victory ? ` <strong>Victory:</strong> ${h(originDef.victory)}` : ""}</p>` : ""}
      <div class="grid2">
        <div><label>Difficulty</label><select data-diff ${ro ? "disabled" : ""}><option value="">— pick —</option>${(sheet.difficulties || []).map((d) => `<option value="${h(d.name)}" ${picks.difficulty === d.name ? "selected" : ""}>${h(d.name)} — ${d.points} pts</option>`).join("")}</select></div>
        <div><label>Points</label><div class="cyoa-meter${t.left < 0 ? " over" : ""}">${t.spent} spent / ${t.budget} budget — <strong>${t.left} left</strong></div></div>
      </div>
      <label>Powers (spend points)</label>${rows(sheet.powers, "powers") || `<p class="dim small">${noneMsg}</p>`}
      <label>Perks (spend points)</label>${rows(sheet.perks, "perks") || `<p class="dim small">${noneMsg}</p>`}
      <label>Complications (grant points — plot hooks)</label>${rows(sheet.complications, "complications") || `<p class="dim small">${noneMsg}</p>`}
    `;
    container.querySelectorAll("[data-origin]").forEach((btn) => btn.addEventListener("click", () => {
      picks.origin = btn.dataset.origin;
      // Prune picks gated to a different origin.
      picks.perks = (picks.perks || []).filter((n) => { const p = find(sheet.perks, n); return !p || gateOk(p.origin); });
      picks.complications = (picks.complications || []).filter((c) => { const d = find(sheet.complications, c.name); return !d || gateOk(d.origin); });
      render();
    }));
    const diffSel = container.querySelector("[data-diff]");
    if (diffSel) diffSel.addEventListener("change", () => { picks.difficulty = diffSel.value; render(); });
    container.querySelectorAll("input[type=checkbox][data-kind]").forEach((cb) => {
      cb.closest("label").addEventListener("click", (e) => e.stopPropagation());
      cb.addEventListener("change", () => {
        const kind = cb.dataset.kind, name = cb.dataset.name;
        if (kind === "complications") {
          const i = (picks.complications || []).findIndex((c) => c.name.toLowerCase() === name.toLowerCase());
          if (cb.checked && i < 0) (picks.complications ||= []).push({ name, times: 1 });
          else if (!cb.checked && i >= 0) picks.complications.splice(i, 1);
        } else {
          const arr = (picks[kind] ||= []);
          const i = arr.findIndex((n) => n.toLowerCase() === name.toLowerCase());
          if (cb.checked && i < 0) arr.push(name);
          else if (!cb.checked && i >= 0) arr.splice(i, 1);
        }
        render();
      });
    });
    container.querySelectorAll(".cyoa-times").forEach((inp) => {
      inp.addEventListener("click", (e) => e.stopPropagation());
      inp.addEventListener("change", () => {
        const c = (picks.complications || []).find((x) => x.name.toLowerCase() === inp.dataset.name.toLowerCase());
        const def = find(sheet.complications, inp.dataset.name);
        if (c && def) c.times = Math.max(1, Math.min(def.max || 1, parseInt(inp.value, 10) || 1));
        render();
      });
    });
    if (onChange) onChange(t);
  };
  render();
}

// Chaos Gacha pull viewer (Scene tab): the pull is LOCKED once created —
// read-only cards, like the CYOA build viewer.
function gachaViewer(chat) {
  const g = chat.gacha;
  if (!g || !g.cards || !g.cards.length) { toast("No gacha pull on this chat — roll one with the Scenario Builder (🎬 Build scenario → Chaos Gacha).", "warn", 6000); return; }
  modal(
    `<h3>Chaos Gacha pull (locked)</h3>
     <div class="modal-body">
      <div class="gacha-grid">${g.cards.map((c) => gachaCardHtml(c, false)).join("")}</div>
      <p class="dim small">Your pull was fixed when the chat was created${g.advantage ? " (Advantage was on)" : ""}. It is injected into every prompt: the narrator honors your rolled power/trait/item, plays the companion as real, and runs the curse as an active threat.</p>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
}

// CYOA build viewer (Scene tab): the build is LOCKED once created — read-only.
// The only post-creation change allowed is spending leftover points (below).
function cyoaEditor(chat) {
  const c = chat.cyoa;
  if (!c || !c.sheet) { toast("No CYOA sheet on this chat — build one with the Scenario Builder (🎬 Build scenario).", "warn", 6000); return; }
  const { root, close } = modal(
    `<h3>CYOA build (locked)</h3>
     <div class="modal-body">
      <div id="cyoa-pick"></div>
      <p class="dim small">Your build was fixed when the chat was created and cannot be re-picked. It is injected into every prompt: the narrator honors your powers/perks and runs the complications as real threats. Leftover points stay available — spend them mid-story via "Spend leftover points".</p>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Close</button></div>`,
    { wide: true }
  );
  cyoaPicker(root.querySelector("#cyoa-pick"), c.sheet, c.picks, null, { locked: true });
}

// Spend leftover CYOA points mid-story: acquire ADDITIONAL powers/perks from
// the sheet within the remaining budget. Origin, difficulty, complications
// and everything already bought stay fixed (spendOnly picker).
function cyoaSpendEditor(chat) {
  const c = chat.cyoa;
  if (!c || !c.sheet || !c.picks || !c.picks.origin) { toast("No CYOA build on this chat.", "warn"); return; }
  const before = CG.cyoaTotals(c.sheet, c.picks);
  if (before.left <= 0) { toast("No leftover points to spend.", "warn"); return; }
  const picks = JSON.parse(JSON.stringify(c.picks));
  const { root, close } = modal(
    `<h3>Spend leftover points</h3>
     <div class="modal-body">
      <div id="cyoa-spend-pick"></div>
      <p class="dim small">Acquire additional powers or perks from your sheet within the remaining budget. The rest of your build stays locked. Confirming updates the build injected into every prompt — the next generation re-prefills it once.</p>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="cyoa-spend-save">Acquire</button></div>`,
    { wide: true }
  );
  cyoaPicker(root.querySelector("#cyoa-spend-pick"), c.sheet, picks, null, { spendOnly: true });
  root.querySelector("#cyoa-spend-save").addEventListener("click", async () => {
    const t = CG.cyoaTotals(c.sheet, picks);
    if (t.left < 0) { toast(`Over budget (${t.spent} spent / ${t.budget} points).`, "warn"); return; }
    const newPowers = (picks.powers || []).filter((n) => !(c.picks.powers || []).some((o) => o.toLowerCase() === n.toLowerCase()));
    const newPerks = (picks.perks || []).filter((n) => !(c.picks.perks || []).some((o) => o.toLowerCase() === n.toLowerCase()));
    if (!newPowers.length && !newPerks.length) { toast("Nothing new selected.", "warn"); return; }
    c.picks = picks;
    await saveChat();
    close();
    renderPanel();
    updateCtxMeter();
    toast(`Acquired: ${[...newPowers, ...newPerks].join(", ")}. ${t.left} points left.`, "ok", 7000);
  });
}

// RPG sheet editor: stats (pools with max, plain counters), quests, inventory,
// NPC roster. Same structured-list pattern as the world/CYOA editors.
function rpgEditor(chat) {
  const r = chat.rpg;
  const { root, close } = modal(
    `<h3>RPG sheet</h3>
     <div class="modal-body">
      <h4>Stats</h4>
      <div id="re-stats"></div>
      <button class="secondary small" id="re-stat-add">+ Add stat</button>
      <p class="dim small">Pools track current/max (Health, Mana, Stamina…); counters are plain numbers (Gold, XP, Reputation…). Rename the currency to fit the world. The engine only updates stats that exist here.</p>
      <h4>Quests</h4>
      <div id="re-quests"></div>
      <button class="secondary small" id="re-quest-add">+ Add quest</button>
      <h4>Inventory</h4>
      <div id="re-inv"></div>
      <button class="secondary small" id="re-inv-add">+ Add item</button>
      <h4>NPCs</h4>
      <div id="re-npcs"></div>
      <button class="secondary small" id="re-npc-add">+ Add NPC</button>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="re-save">Save</button></div>`,
    { wide: true }
  );
  const stats = JSON.parse(JSON.stringify(r.stats || []));
  const quests = JSON.parse(JSON.stringify(r.quests || []));
  const inv = JSON.parse(JSON.stringify(r.inventory || []));
  const npcs = JSON.parse(JSON.stringify(r.npcs || []));
  const bind = (boxSel, items, render, delClass) => {
    const box = root.querySelector(boxSel);
    box.innerHTML = items.map(render).join("");
    box.querySelectorAll("[data-i][data-f]").forEach((inp) => {
      const i = parseInt(inp.dataset.i, 10);
      const evt = inp.tagName === "SELECT" ? "change" : "input";
      inp.addEventListener(evt, () => {
        const f = inp.dataset.f;
        if (f === "cur" || f === "max" || f === "qty") items[i][f] = parseFloat(inp.value) || 0;
        else items[i][f] = inp.value;
      });
    });
    box.querySelectorAll("." + delClass).forEach((btn) => btn.addEventListener("click", () => {
      items.splice(parseInt(btn.dataset.i, 10), 1);
      renderAll();
    }));
  };
  const renderAll = () => {
    bind("#re-stats", stats, (s, i) => `
      <div class="grid2 re-row">
        <input data-i="${i}" data-f="name" value="${h(s.name)}" placeholder="Stat name">
        <div class="ce-avatar-btns">
          <select data-i="${i}" data-f="kind" style="flex:0 0 auto">
            <option value="pool" ${s.kind === "pool" ? "selected" : ""}>pool</option>
            <option value="counter" ${s.kind !== "pool" ? "selected" : ""}>counter</option>
          </select>
          <input type="number" data-i="${i}" data-f="cur" value="${s.cur}" title="Current" style="flex:1;min-width:0">
          <input type="number" data-i="${i}" data-f="max" value="${s.max || 0}" title="Max (pools)" style="flex:1;min-width:0" ${s.kind !== "pool" ? "disabled" : ""}>
          <button class="icon-btn re-stat-del" data-i="${i}" title="Delete stat">✕</button>
        </div>
        <textarea data-i="${i}" data-f="meaning" rows="2" placeholder="What this stat governs and how each level plays — bands, costs, thresholds (injected into every prompt)…" style="grid-column:1/-1">${h(s.meaning || "")}</textarea>
      </div>`, "re-stat-del");
    bind("#re-quests", quests, (q, i) => `
      <details class="entry" ${q._open ? "open" : ""}>
        <summary>${h(q.title || "quest " + (i + 1))} <span class="rpg-qstatus ${q.status}">${q.status}</span></summary>
        <label>Title</label><input data-i="${i}" data-f="title" value="${h(q.title || "")}">
        <label>Status</label>
        <select data-i="${i}" data-f="status">
          <option value="active" ${q.status === "active" ? "selected" : ""}>active</option>
          <option value="done" ${q.status === "done" ? "selected" : ""}>done</option>
          <option value="failed" ${q.status === "failed" ? "selected" : ""}>failed</option>
        </select>
        <button class="secondary small re-quest-del" data-i="${i}">Delete quest</button>
      </details>`, "re-quest-del");
    bind("#re-inv", inv, (it, i) => `
      <div class="grid2 re-row">
        <input data-i="${i}" data-f="name" value="${h(it.name)}" placeholder="Item name">
        <div class="ce-avatar-btns">
          <input type="number" data-i="${i}" data-f="qty" value="${it.qty}" title="Quantity" style="flex:1;min-width:0">
          <input data-i="${i}" data-f="note" value="${h(it.note || "")}" placeholder="Note" style="flex:2;min-width:0">
          <button class="icon-btn re-inv-del" data-i="${i}" title="Delete item">✕</button>
        </div>
      </div>`, "re-inv-del");
    bind("#re-npcs", npcs, (n, i) => `
      <div class="grid2 re-row">
        <input data-i="${i}" data-f="name" value="${h(n.name)}" placeholder="NPC name">
        <div class="ce-avatar-btns">
          <input data-i="${i}" data-f="disposition" value="${h(n.disposition || "")}" placeholder="disposition" style="flex:1;min-width:0">
          <input data-i="${i}" data-f="role" value="${h(n.role || "")}" placeholder="role" style="flex:2;min-width:0">
          <button class="icon-btn re-npc-del" data-i="${i}" title="Delete NPC">✕</button>
        </div>
      </div>`, "re-npc-del");
  };
  renderAll();
  root.querySelector("#re-stat-add").addEventListener("click", () => {
    stats.push({ id: store.uid(), name: "", kind: "pool", cur: 10, max: 10 });
    renderAll();
  });
  root.querySelector("#re-quest-add").addEventListener("click", () => {
    quests.push({ id: store.uid(), title: "", status: "active", notes: [], createdAt: Date.now(), _open: true });
    renderAll();
  });
  root.querySelector("#re-inv-add").addEventListener("click", () => {
    inv.push({ id: store.uid(), name: "", qty: 1, note: "" });
    renderAll();
  });
  root.querySelector("#re-npc-add").addEventListener("click", () => {
    npcs.push({ name: "", role: "", disposition: "neutral", note: "" });
    renderAll();
  });
  root.querySelector("#re-save").addEventListener("click", async () => {
    r.stats = stats.map((s) => ({ ...s, name: (s.name || "").trim(), meaning: (s.meaning || "").trim(), cur: Math.round(s.cur || 0), max: Math.round(s.max || 0) })).filter((s) => s.name);
    r.quests = quests.map(({ _open, ...q }) => ({ ...q, title: (q.title || "").trim() })).filter((q) => q.title);
    r.inventory = inv.map((it) => ({ ...it, name: (it.name || "").trim(), qty: Math.round(it.qty || 0) })).filter((it) => it.name && it.qty > 0);
    r.npcs = npcs.map((n) => ({ ...n, name: (n.name || "").trim() })).filter((n) => n.name);
    await saveChat();
    close();
    renderPanel();
    updateCtxMeter();
    toast("RPG sheet saved.", "ok");
  });
}

// ---------------------------------------------------------------- editors

function characterEditor(existing) {
  const c = existing || {
    id: store.uid(), ns: S.ns, name: "", description: "", backstory: "", personality: "",
    speechStyle: "", innerPersonality: "", relationships: "",
    personaBreakthrough: false,
    appearance: "", scenario: "", firstMessage: "", exampleDialogue: "", voice: "", color: "",
    outfitHomewear: "", outfitWorkwear: "", outfitSleepwear: "", outfitTops: "", outfitBottoms: "",
    accessories: "", favoriteFoods: "", dislikedFoods: "",
    tags: [], avatar: null, lorebookId: null, createdAt: Date.now(),
  };
  const voiceOpts = S.voices.map((v) => `<option value="${h(v.id)}" ${c.voice === v.id ? "selected" : ""}>${h(v.id)}</option>`).join("");
  const bookOpts = S.books.map((b) => `<option value="${b.id}" ${c.lorebookId === b.id ? "selected" : ""}>${h(b.name)}</option>`).join("");
  const { root, close } = modal(
    `<h3>${existing ? "Edit" : "New"} character</h3>
     <div class="char-editor">
      <div class="ce-left">
        <div id="ce-avatar">${avatarHtml(c, 96)}</div>
        <div class="ce-avatar-btns">
          <button class="secondary small" id="ce-avatar-btn">Upload avatar</button>
          <button class="secondary small" id="ce-avatar-gen" ${S.feat.comfyui ? "" : "disabled"} title="${S.feat.comfyui ? "Generate a portrait with ComfyUI (uses the fields on the right)" : "ComfyUI unavailable on this server / for your key"}">Generate avatar</button>
        </div>
        <label>Name</label><input id="ce-name" maxlength="80" value="${h(c.name)}">
        <label>Color</label><input id="ce-color" type="color" value="${validColor(c.color) || "#e8a33d"}">
        <h4>Voice (TTS)</h4>
        <label>Voice</label><select id="ce-voice"><option value="">narrator default</option>${voiceOpts}</select>
        <label>Tone / instruct (optional)</label><input id="ce-instruct" maxlength="200" value="${h(c.voiceInstruct || "")}" placeholder="e.g. calm and warm, slightly whispering">
        <label>Lorebook</label><select id="ce-book"><option value="">— none —</option>${bookOpts}</select>
        <label>Tags (comma-separated)</label>
        <div class="ce-avatar-btns">
          <input id="ce-tags" value="${h((c.tags || []).join(", "))}" placeholder="auto-generated if empty" style="flex:1;min-width:0">
          <button class="secondary small" id="ce-tags-auto" title="Regenerate tags from the profile">✨</button>
        </div>
      </div>
      <div class="ce-right">
        <div class="ce-group">
          <h4>Profile</h4>
          <label>Description</label><textarea id="ce-desc" rows="4">${h(c.description)}</textarea>
          <label>Backstory (formative history)</label><textarea id="ce-backstory" rows="3">${h(c.backstory || "")}</textarea>
          <label>Personality</label><textarea id="ce-pers" rows="3">${h(c.personality)}</textarea>
          <label>Speech style (voice, tics, signature lines)</label><textarea id="ce-speech" rows="2">${h(c.speechStyle || "")}</textarea>
          <label>Inner personality (hidden motives)</label><textarea id="ce-inner" rows="2">${h(c.innerPersonality)}</textarea>
          <label class="check"><input type="checkbox" id="ce-breakthrough" ${c.personaBreakthrough ? "checked" : ""}> Persona breakthrough — withhold the inner persona from the profile and let it surface from the breakthrough turn (Cast tab)</label>
          <label>Relationships (allies, rivals, debts, family)</label><textarea id="ce-rel" rows="2">${h(c.relationships || "")}</textarea>
        </div>
        <div class="ce-group">
          <h4>Scenario &amp; dialogue</h4>
          <label>Scenario</label><textarea id="ce-scen" rows="2">${h(c.scenario)}</textarea>
          <label>First message</label><textarea id="ce-first" rows="3">${h(c.firstMessage)}</textarea>
          <label>Example dialogue</label><textarea id="ce-ex" rows="3">${h(c.exampleDialogue)}</textarea>
        </div>
        <div class="ce-group">
          <h4>Appearance (image generation)</h4>
          <label>Appearance</label><textarea id="ce-appear" rows="2">${h(c.appearance)}</textarea>
          <label>Outfit — homewear</label><textarea id="ce-outfit-home" rows="1">${h(c.outfitHomewear || "")}</textarea>
          <label>Outfit — workwear</label><textarea id="ce-outfit-work" rows="1">${h(c.outfitWorkwear || "")}</textarea>
          <label>Outfit — sleepwear</label><textarea id="ce-outfit-sleep" rows="1">${h(c.outfitSleepwear || "")}</textarea>
          <label>Outfit — tops</label><textarea id="ce-outfit-tops" rows="1">${h(c.outfitTops || "")}</textarea>
          <label>Outfit — bottoms</label><textarea id="ce-outfit-bottoms" rows="1">${h(c.outfitBottoms || "")}</textarea>
          <label>Accessories</label><textarea id="ce-accessories" rows="2">${h(c.accessories || "")}</textarea>
        </div>
        <div class="ce-group">
          <h4>Tastes</h4>
          <label>Favorite food &amp; drinks</label><textarea id="ce-fav-food" rows="2">${h(c.favoriteFoods || "")}</textarea>
          <label>Disliked food &amp; drinks</label><textarea id="ce-dis-food" rows="2">${h(c.dislikedFoods || "")}</textarea>
        </div>
      </div>
     </div>
     <div class="modal-actions">
       <button class="secondary" id="ce-export-json">Export JSON</button>
       <button class="secondary" id="ce-export-png">Export PNG card</button>
       <span class="spacer"></span>
       <button class="secondary" data-close>Cancel</button>
       <button class="primary" id="ce-save">Save</button>
     </div>`,
    { wide: true }
  );
  let avatar = c.avatar;
  root.querySelector("#ce-avatar-btn").addEventListener("click", async () => {
    const f = await pickFile("image/*");
    if (!f) return;
    avatar = await M.downscaleImage(f, 512, 0.9);
    root.querySelector("#ce-avatar").innerHTML = `<img class="avatar" style="width:96px;height:96px" src="${h(avatar)}">`;
  });
  const ceGen = root.querySelector("#ce-avatar-gen");
  ceGen.addEventListener("click", () => {
    // Prompt from the CURRENT form values (unsaved edits included).
    const snap = {
      ...c,
      name: root.querySelector("#ce-name").value.trim() || c.name,
      description: root.querySelector("#ce-desc").value,
      appearance: root.querySelector("#ce-appear").value,
    };
    ceGen.disabled = true;
    ceGen.textContent = "Generating…";
    queueEditorAvatar(snap, false, (av) => {
      ceGen.disabled = !S.feat.comfyui;
      ceGen.textContent = "Generate avatar";
      if (!av) return;
      avatar = av;
      root.querySelector("#ce-avatar").innerHTML = `<img class="avatar" style="width:96px;height:96px" src="${h(avatar)}">`;
    });
  });
  root.querySelector("#ce-save").addEventListener("click", async () => {
    const name = root.querySelector("#ce-name").value.trim();
    if (!name) { toast("Name is required.", "warn"); return; }
    Object.assign(c, {
      name,
      description: root.querySelector("#ce-desc").value,
      backstory: root.querySelector("#ce-backstory").value,
      personality: root.querySelector("#ce-pers").value,
      speechStyle: root.querySelector("#ce-speech").value,
      innerPersonality: root.querySelector("#ce-inner").value,
      relationships: root.querySelector("#ce-rel").value,
      personaBreakthrough: root.querySelector("#ce-breakthrough").checked,
      appearance: root.querySelector("#ce-appear").value,
      outfitHomewear: root.querySelector("#ce-outfit-home").value,
      outfitWorkwear: root.querySelector("#ce-outfit-work").value,
      outfitSleepwear: root.querySelector("#ce-outfit-sleep").value,
      outfitTops: root.querySelector("#ce-outfit-tops").value,
      outfitBottoms: root.querySelector("#ce-outfit-bottoms").value,
      accessories: root.querySelector("#ce-accessories").value,
      favoriteFoods: root.querySelector("#ce-fav-food").value,
      dislikedFoods: root.querySelector("#ce-dis-food").value,
      scenario: root.querySelector("#ce-scen").value,
      firstMessage: root.querySelector("#ce-first").value,
      exampleDialogue: root.querySelector("#ce-ex").value,
      voice: root.querySelector("#ce-voice").value,
      voiceInstruct: root.querySelector("#ce-instruct").value.trim(),
      color: root.querySelector("#ce-color").value,
      lorebookId: root.querySelector("#ce-book").value || null,
      tags: parseTagsInput(root.querySelector("#ce-tags").value),
      avatar,
    });
    if (!c.tags.length) c.tags = TG.tagsForCharacter(c);
    await store.put("characters", c);
    const i = S.characters.findIndex((x) => x.id === c.id);
    if (i >= 0) S.characters[i] = c; else S.characters.push(c);
    close();
    renderAll();
    toast("Character saved.", "ok");
    if (i < 0 && !avatar) queueAutoAvatar(c);
  });
  root.querySelector("#ce-tags-auto").addEventListener("click", () => {
    const snap = {
      ...c,
      name: root.querySelector("#ce-name").value,
      description: root.querySelector("#ce-desc").value,
      personality: root.querySelector("#ce-pers").value,
      scenario: root.querySelector("#ce-scen").value,
      backstory: root.querySelector("#ce-backstory").value,
    };
    root.querySelector("#ce-tags").value = TG.tagsForCharacter(snap).join(", ");
  });
  root.querySelector("#ce-export-json").addEventListener("click", () => {
    download(`${c.name || "character"}.json`, new Blob([JSON.stringify(M.characterToCardV2(c), null, 2)], { type: "application/json" }));
  });
  root.querySelector("#ce-export-png").addEventListener("click", async () => {
    const blob = await M.exportCardPng(c, avatar);
    download(`${c.name || "character"}.png`, blob);
  });
}

function bookEditor(existing) {
  const b = existing || { id: store.uid(), ns: S.ns, name: "", scope: "world", characterId: null, entries: [], createdAt: Date.now() };
  const charOpts = S.characters.map((c) => `<option value="${c.id}" ${b.characterId === c.id ? "selected" : ""}>${h(c.name)}</option>`).join("");
  const { root, close } = modal(
    `<h3>${existing ? "Edit" : "New"} lorebook</h3>
     <div class="grid2">
       <div><label>Name</label><input id="be-name" maxlength="80" value="${h(b.name)}"></div>
       <div><label>Scope</label><select id="be-scope">
         <option value="world" ${b.scope === "world" ? "selected" : ""}>World (attach per chat)</option>
         <option value="character" ${b.scope === "character" ? "selected" : ""}>Character-bound</option>
       </select></div>
     </div>
     <div id="be-char-wrap" ${b.scope === "character" ? "" : "hidden"}>
       <label>Bound character</label><select id="be-char"><option value="">— pick —</option>${charOpts}</select>
     </div>
     <label>Tags (comma-separated)</label>
     <div class="ce-avatar-btns">
       <input id="be-tags" value="${h((b.tags || []).join(", "))}" placeholder="auto-generated if empty" style="flex:1;min-width:0">
       <button class="secondary small" id="be-tags-auto" title="Regenerate tags from the entries">✨</button>
     </div>
     <h4>Entries</h4>
     <div id="be-entries"></div>
     <button class="secondary small" id="be-add">+ Add entry</button>
     <div class="modal-actions">
       <button class="secondary" id="be-export-json">Export JSON</button>
       <button class="secondary" id="be-export-st">Export ST</button>
       <span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="be-save">Save</button>
     </div>`,
    { wide: true }
  );
  const entries = JSON.parse(JSON.stringify(b.entries || []));
  const renderEntries = () => {
    const box = root.querySelector("#be-entries");
    box.innerHTML = entries.map((e, i) => `
      <details class="entry" ${e._open ? "open" : ""}>
        <summary>${h(e.comment || e.keys?.[0] || "entry " + (i + 1))} ${e.constant ? '<span class="badge">constant</span>' : ""} ${e.enabled === false ? '<span class="badge off">disabled</span>' : ""}</summary>
        <label>Title / comment</label><input data-e="${i}" data-f="comment" value="${h(e.comment || "")}">
        <label>Keys (comma-separated)</label><input data-e="${i}" data-f="keys" value="${h((e.keys || []).join(", "))}">
        <label>Secondary keys (selective AND)</label><input data-e="${i}" data-f="secondaryKeys" value="${h((e.secondaryKeys || []).join(", "))}">
        <label>Content</label><textarea data-e="${i}" data-f="content" rows="5">${h(e.content || "")}</textarea>
        <div class="grid2">
          <div><label>Order</label><input type="number" data-e="${i}" data-f="order" value="${e.order ?? 100}"></div>
          <div><label>Probability (0-1)</label><input type="number" step="0.05" min="0" max="1" data-e="${i}" data-f="probability" value="${e.probability ?? 1}"></div>
        </div>
        <label class="check"><input type="checkbox" data-e="${i}" data-f="constant" ${e.constant ? "checked" : ""}> Constant (always in system prompt)</label>
        <label class="check"><input type="checkbox" data-e="${i}" data-f="selective" ${e.selective ? "checked" : ""}> Selective (require secondary key)</label>
        <label class="check"><input type="checkbox" data-e="${i}" data-f="enabled" ${e.enabled !== false ? "checked" : ""}> Enabled</label>
        <button class="secondary small entry-del" data-i="${i}">Delete entry</button>
      </details>`).join("");
    box.querySelectorAll("[data-e]").forEach((inp) => {
      const i = parseInt(inp.dataset.e, 10);
      const f = inp.dataset.f;
      const evt = inp.type === "checkbox" ? "change" : "input";
      inp.addEventListener(evt, () => {
        if (inp.type === "checkbox") entries[i][f] = inp.checked;
        else if (f === "keys" || f === "secondaryKeys") entries[i][f] = inp.value.split(",").map((s) => s.trim()).filter(Boolean);
        else if (f === "order" || f === "probability") entries[i][f] = parseFloat(inp.value) || 0;
        else entries[i][f] = inp.value;
      });
    });
    box.querySelectorAll(".entry-del").forEach((btn) => btn.addEventListener("click", () => {
      entries.splice(parseInt(btn.dataset.i, 10), 1);
      renderEntries();
    }));
  };
  renderEntries();
  root.querySelector("#be-scope").addEventListener("change", (e) => {
    root.querySelector("#be-char-wrap").hidden = e.target.value !== "character";
  });
  root.querySelector("#be-add").addEventListener("click", () => {
    entries.push({ id: store.uid(), keys: [], secondaryKeys: [], content: "", comment: "", constant: false, selective: false, probability: 1, order: 100, enabled: true, _open: true });
    renderEntries();
  });
  root.querySelector("#be-tags-auto").addEventListener("click", () => {
    const snap = { ...b, name: root.querySelector("#be-name").value, entries };
    root.querySelector("#be-tags").value = TG.tagsForBook(snap).join(", ");
  });
  const exportBook = () => ({
    ...b,
    name: root.querySelector("#be-name").value.trim() || b.name || "lorebook",
    scope: root.querySelector("#be-scope").value,
    characterId: root.querySelector("#be-scope").value === "character" ? root.querySelector("#be-char").value || null : null,
    entries: entries.map(({ _open, ...rest }) => rest),
  });
  root.querySelector("#be-export-json").addEventListener("click", () => {
    const bk = exportBook();
    const bundle = { rpchat: store.BUNDLE_VERSION, exportedAt: new Date().toISOString(), chats: [], characters: [], books: [bk], personas: [] };
    download(`${bk.name.replace(/[^\w-]+/g, "_").slice(0, 40) || "lorebook"}.json`, new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" }));
  });
  root.querySelector("#be-export-st").addEventListener("click", () => {
    const bk = exportBook();
    download(`${bk.name.replace(/[^\w-]+/g, "_").slice(0, 40) || "lorebook"}-sillytavern.json`, new Blob([JSON.stringify(M.bookToStWorldInfo(bk), null, 2)], { type: "application/json" }));
  });
  root.querySelector("#be-save").addEventListener("click", async () => {
    const name = root.querySelector("#be-name").value.trim();
    if (!name) { toast("Name is required.", "warn"); return; }
    b.name = name;
    b.scope = root.querySelector("#be-scope").value;
    b.characterId = b.scope === "character" ? root.querySelector("#be-char").value || null : null;
    b.entries = entries.map((e) => { const { _open, ...rest } = e; return rest; });
    b.tags = parseTagsInput(root.querySelector("#be-tags").value);
    if (!b.tags.length) b.tags = TG.tagsForBook(b);
    await store.put("books", b);
    const i = S.books.findIndex((x) => x.id === b.id);
    if (i >= 0) S.books[i] = b; else S.books.push(b);
    close();
    renderAll();
    toast("Lorebook saved.", "ok");
  });
}

function personaEditor(existing) {
  const p = existing || { id: store.uid(), ns: S.ns, name: "", description: "", avatar: null, createdAt: Date.now() };
  const { root, close } = modal(
    `<h3>${existing ? "Edit" : "New"} persona</h3>
     <div id="pe-avatar">${avatarHtml(p, 72)}</div>
     <div class="ce-avatar-btns">
       <button class="secondary small" id="pe-avatar-btn">Upload avatar</button>
       <button class="secondary small" id="pe-avatar-gen" ${S.feat.comfyui ? "" : "disabled"} title="${S.feat.comfyui ? "Generate a portrait with ComfyUI" : "ComfyUI unavailable on this server / for your key"}">Generate avatar</button>
     </div>
     <label>Name ({{user}})</label><input id="pe-name" maxlength="80" value="${h(p.name)}">
     <label>Description</label><textarea id="pe-desc" rows="5">${h(p.description)}</textarea>
     <label>Tags (comma-separated)</label>
     <div class="ce-avatar-btns">
       <input id="pe-tags" value="${h((p.tags || []).join(", "))}" placeholder="auto-generated if empty" style="flex:1;min-width:0">
       <button class="secondary small" id="pe-tags-auto" title="Regenerate tags from the description">✨</button>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="pe-save">Save</button></div>`
  );
  let avatar = p.avatar;
  root.querySelector("#pe-avatar-btn").addEventListener("click", async () => {
    const f = await pickFile("image/*");
    if (!f) return;
    avatar = await M.downscaleImage(f, 256, 0.9);
    root.querySelector("#pe-avatar").innerHTML = `<img class="avatar" style="width:72px;height:72px" src="${h(avatar)}">`;
  });
  const peGen = root.querySelector("#pe-avatar-gen");
  peGen.addEventListener("click", () => {
    const snap = {
      ...p,
      name: root.querySelector("#pe-name").value.trim() || p.name,
      description: root.querySelector("#pe-desc").value,
    };
    peGen.disabled = true;
    peGen.textContent = "Generating…";
    queueEditorAvatar(snap, true, (av) => {
      peGen.disabled = !S.feat.comfyui;
      peGen.textContent = "Generate avatar";
      if (!av) return;
      avatar = av;
      root.querySelector("#pe-avatar").innerHTML = `<img class="avatar" style="width:72px;height:72px" src="${h(avatar)}">`;
    });
  });
  root.querySelector("#pe-tags-auto").addEventListener("click", () => {
    const snap = { ...p, name: root.querySelector("#pe-name").value, description: root.querySelector("#pe-desc").value };
    root.querySelector("#pe-tags").value = TG.tagsForPersona(snap).join(", ");
  });
  root.querySelector("#pe-save").addEventListener("click", async () => {
    const name = root.querySelector("#pe-name").value.trim();
    if (!name) { toast("Name is required.", "warn"); return; }
    p.name = name;
    p.description = root.querySelector("#pe-desc").value;
    p.tags = parseTagsInput(root.querySelector("#pe-tags").value);
    if (!p.tags.length) p.tags = TG.tagsForPersona(p);
    p.avatar = avatar;
    await store.put("personas", p);
    const i = S.personas.findIndex((x) => x.id === p.id);
    if (i >= 0) S.personas[i] = p; else S.personas.push(p);
    close();
    renderAll();
    if (i < 0 && !avatar) queueAutoAvatar(p, true);
  });
}

function newChatDialog() {
  if (isAgentic()) {
    const { root, close } = modal(
      `<h3>New agent run</h3>
       <label>Title</label><input id="nc-title" maxlength="100" placeholder="e.g. Ship the parser refactor">
       <label>System prompt (optional)</label>
       <textarea id="nc-sys" rows="5" placeholder="Leave empty for the built-in agent prompt."></textarea>
       <p class="dim small">A tool-using agent run: MCP tools plus delegatable subagents. Set up endpoint, persona, tools and specialists in the Agent tab.</p>
       <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="nc-create">Create</button></div>`,
      { wide: true }
    );
    root.querySelector("#nc-create").addEventListener("click", async () => {
      const chat = store.newAgenticChatRecord(S.ns, {
        title: root.querySelector("#nc-title").value.trim() || "New agent run",
        systemPrompt: root.querySelector("#nc-sys").value,
        settings: { maxTokens: maxTokensDefault() },
      });
      chat.tags = TG.tagsForChat(chat, []);
      await store.put("chats", chat);
      S.chats.unshift(chat);
      close();
      await openChat(chat.id);
    });
    return;
  }
  if (isAgentMode()) {
    const { root, close } = modal(
      `<h3>New assistant chat</h3>
       <label>Title</label><input id="nc-title" maxlength="100" placeholder="e.g. Refactor the parser">
       <label>System prompt (optional)</label>
       <textarea id="nc-sys" rows="5" placeholder="Leave empty for the built-in assistant prompt."></textarea>
       <p class="dim small">General questions, code and agentic tasks. MCP tools are managed in ⚙ → Tools.</p>
       <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="nc-create">Create</button></div>`,
      { wide: true }
    );
    root.querySelector("#nc-create").addEventListener("click", async () => {
      const chat = store.newAssistantChatRecord(S.ns, {
        title: root.querySelector("#nc-title").value.trim() || "New assistant chat",
        systemPrompt: root.querySelector("#nc-sys").value,
        settings: { maxTokens: maxTokensDefault() },
      });
      chat.tags = TG.tagsForChat(chat, []);
      await store.put("chats", chat);
      S.chats.unshift(chat);
      close();
      await openChat(chat.id);
    });
    return;
  }
  const charChecks = S.characters.map((c) =>
    `<label class="check"><input type="checkbox" name="nc-char" value="${c.id}"> ${h(c.name)}</label>`
  ).join("");
  const persOpts = S.personas.map((p) => `<option value="${p.id}">${h(p.name)}</option>`).join("");
  const { root, close } = modal(
    `<h3>New chat</h3>
     <label>Title</label><input id="nc-title" maxlength="100" placeholder="e.g. The Ashen Court">
     <label>Characters</label>${charChecks || '<div class="dim small">No characters yet — create one first (sidebar).</div>'}
     <label>Persona (you)</label><select id="nc-pers"><option value="">— none —</option>${persOpts}</select>
     <label>Universe</label><textarea id="nc-uni" rows="4" placeholder="Describe the world the roleplay takes place in…"></textarea>
     <label>Seed</label><input id="nc-seed" type="number" step="1" placeholder="Random if blank">
     <p class="dim small">Sampling seed for this chat — every reply sends it to the server. Leave blank to draw a random one.</p>
     <label class="check"><input type="checkbox" id="nc-narr" checked> Narrator mode</label>
     <label class="check"><input type="checkbox" id="nc-isekai"> 🌀 Isekai mode — random world, hidden power, peril opening</label>
     <label class="check"><input type="checkbox" id="nc-gamer"> 🎮 Gamer mode — the System: levels, XP, stats, skills, quests</label>
     <label class="check"><input type="checkbox" id="nc-rep"> ⭐ Reputation tracker — fame, infamy &amp; faction standing</label>
     <div class="modal-actions"><span class="spacer"></span><button class="secondary" data-close>Cancel</button><button class="primary" id="nc-create">Create</button></div>`,
    { wide: true }
  );
  root.querySelector("#nc-create").addEventListener("click", async () => {
    const characterIds = [...root.querySelectorAll("[name=nc-char]:checked")].map((i) => i.value);
    const seedRaw = root.querySelector("#nc-seed").value.trim();
    let seed;
    if (seedRaw !== "") {
      seed = Number(seedRaw);
      if (!Number.isInteger(seed)) { toast("Seed must be a whole number.", "warn"); return; }
    }
    const wantIsekai = root.querySelector("#nc-isekai").checked;
    const wantGamer = root.querySelector("#nc-gamer").checked;
    const wantRep = root.querySelector("#nc-rep").checked;
    const chat = store.newChatRecord(S.ns, {
      title: root.querySelector("#nc-title").value.trim() || "New chat",
      characterIds,
      personaId: root.querySelector("#nc-pers").value || null,
      universe: root.querySelector("#nc-uni").value,
      narrationMode: root.querySelector("#nc-narr").checked,
      isekai: wantIsekai ? IK.defaultIsekai() : null,
      gamer: wantGamer ? GM.defaultGamer() : null,
      reputation: wantRep ? REP.defaultReputation(store.uid) : null,
      rpg: wantIsekai ? IK.defaultIsekaiRpg(store.uid) : wantGamer ? GM.defaultGamerRpg(store.uid) : null,
      settings: { maxTokens: maxTokensDefault(), ...(seed !== undefined ? { seed } : {}) },
    });
    // Isekai + Gamer together: the isekai sheet gains the Gamer stats.
    if (wantIsekai && wantGamer) GM.mergeGamerStats(chat.rpg, store.uid);
    const chars = characterIds.map((id) => S.characters.find((c) => c.id === id)).filter(Boolean);
    const pers = S.personas.find((p) => p.id === chat.personaId) || null;
    chat.tags = TG.tagsForChat(chat, chars);
    for (const c of chars) {
      if (c.firstMessage && c.firstMessage.trim()) {
        chat.messages.push({
          id: store.uid(), role: "assistant", kind: "normal", name: c.name,
          content: P.macros(c.firstMessage, { persona: pers, characters: chars, now: Date.now() }, { dynamic: true }), ts: Date.now(),
        });
      }
    }
    await store.put("chats", chat);
    S.chats.unshift(chat);
    close();
    if (wantIsekai) S.panelTab = "isekai";
    else if (wantGamer) S.panelTab = "gamer";
    else if (wantRep) S.panelTab = "reputation";
    await openChat(chat.id);
    if (wantIsekai) toast(`🌀 Isekai armed — ${chat.isekai.world}, hidden power rolled. Press ⚡ Begin in the Isekai tab.`, "ok", 8000);
    else if (wantGamer) toast("🎮 The System is online. Your status window awaits in the Gamer tab.", "ok", 8000);
    else if (wantRep) toast("⭐ Reputation tracker armed — fame, infamy and faction standing.", "ok", 8000);
  });
}

// ---------------------------------------------------------------- generate title

// Manual only: the topbar ✨ button opens this dialog and runs ONE title
// generation against the active endpoint. Nothing fires on chat creation or
// on replies, and the generated title is never applied without "Use title".
function generateTitleDialog() {
  const chat = S.chat;
  if (!chat) return;
  const { root, close } = modal(
    `<h3>Generate a title</h3>
     <div class="modal-body">
      <label>Title</label><input id="gt-title" maxlength="100" placeholder="Generating…">
      <p class="dim small">Reads this chat's transcript and asks the active endpoint (${remoteActive() ? h(remoteLabel()) : "Local"}) for a short title. Edit it before applying — the current title stays until you click <strong>Use title</strong>.</p>
      <div id="gt-status" class="dim small"></div>
     </div>
     <div class="modal-actions">
       <button class="secondary" data-close>Cancel</button>
       <span class="spacer"></span>
       <button class="secondary" id="gt-again" disabled>Regenerate</button>
       <button class="primary" id="gt-use" disabled>Use title</button>
     </div>`
  );
  const input = root.querySelector("#gt-title");
  const status = root.querySelector("#gt-status");
  const again = root.querySelector("#gt-again");
  const use = root.querySelector("#gt-use");
  let busy = false;
  async function run() {
    if (busy) return;
    busy = true;
    again.disabled = true; use.disabled = true;
    status.textContent = "Generating…";
    try {
      const resp = await chatOnceAuto({
        messages: CG.buildTitleMessages(chat),
        max_tokens: genMaxTokens(64),
        temperature: 0.7, top_p: 0.95,
        seed: CG.randomSeedInt(),
        reasoning_effort: genReasoningEffort(),
      });
      const text = resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
      const title = CG.cleanGenTitle(text);
      if (!title) throw new Error("Empty title returned.");
      input.value = title;
      status.textContent = "";
    } catch (e) {
      status.textContent = "Generation failed: " + (remoteActive() ? remoteLabel() + ": " : "") + (e.message || api.featureNotice(e));
    } finally {
      busy = false;
      again.disabled = false;
      use.disabled = !input.value.trim();
    }
  }
  input.addEventListener("input", () => { use.disabled = !input.value.trim(); });
  again.addEventListener("click", run);
  use.addEventListener("click", async () => {
    const title = input.value.trim();
    if (!title) { toast("Title is empty.", "warn"); return; }
    chat.title = title.slice(0, 100);
    await store.put("chats", chat);
    close();
    renderSidebar();
    renderChatHeader();
    toast("Title updated.", "ok");
  });
  run();
}

// ---------------------------------------------------------------- knowledge base

const KB_TEXT_CAP = 1000000; // per-file char cap on upload (keeps IndexedDB sane)

// Local upload only — read text files (images are skipped; knowledge is text).
async function readUploadFiles(fileList, { directory = false } = {}) {
  const out = [];
  for (const f of fileList) {
    if (A.isImagePath(f.name)) { toast(`Skipped image "${f.name}" — knowledge is text only.`, "warn"); continue; }
    let text = await f.text();
    if (text.length > KB_TEXT_CAP) { text = text.slice(0, KB_TEXT_CAP); toast(`"${f.name}" truncated to ${KB_TEXT_CAP.toLocaleString()} chars.`, "warn"); }
    out.push({ path: directory ? (f.webkitRelativePath || f.name) : f.name, text });
  }
  return out;
}

function pickDirectory() {
  return new Promise((resolve) => {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.webkitdirectory = true;
    inp.multiple = true;
    inp.addEventListener("change", () => resolve([...inp.files]));
    inp.click();
  });
}

function knowledgeEditor(doc) {
  const isNew = !doc;
  const d = doc || store.newKnowledgeRecord(S.ns, { mode: S.mode, name: "", kind: "file" });
  let kind = d.kind;
  let files = (d.files || []).map((f) => ({ ...f }));
  const { root, close } = modal(
    `<h3>${isNew ? "Add knowledge" : "Edit knowledge"} <span class="dim small">(${isAgentMode() ? "coding" : "roleplay"} library)</span></h3>
     <div class="modal-body">
      <label>Name</label><input id="kb-name" maxlength="120" value="${h(d.name)}" placeholder="e.g. World bible / API reference">
      <label>Type</label>
      <select id="kb-kind" ${isNew ? "" : "disabled"}>
        <option value="file" ${kind === "file" ? "selected" : ""}>Single file / text</option>
        <option value="directory" ${kind === "directory" ? "selected" : ""}>Directory (multiple files)</option>
      </select>
      <label class="check"><input type="checkbox" id="kb-full" ${d.fullContext ? "checked" : ""}> Full context — include the whole document in every prompt (otherwise semantic retrieval)</label>
      <div id="kb-file-area">
        <label>Content</label>
        <textarea id="kb-text" rows="10" placeholder="Paste text, or upload a file…">${h(d.text || "")}</textarea>
        <button class="secondary small" id="kb-upload">⬆ Upload file</button>
      </div>
      <div id="kb-dir-area" hidden>
        <label>Files</label>
        <div id="kb-files" class="kb-files"></div>
        <button class="secondary small" id="kb-upload-dir">⬆ Upload directory</button>
      </div>
      <p class="dim small">Local upload only. Full-context documents sit in the system prompt (editing re-prefills once); semantic documents are embedded and searched by meaning, adding only relevant excerpts to your message. Roleplay and coding libraries are separate.</p>
     </div>
     <div class="modal-actions">
       <button class="secondary" id="kb-view">👁 View</button>
       <span class="spacer"></span>
       <button class="secondary" data-close>Cancel</button>
       <button class="primary" id="kb-save">Save</button>
     </div>`,
    { wide: true }
  );
  const nameInp = root.querySelector("#kb-name");
  const kindSel = root.querySelector("#kb-kind");
  const fullCb = root.querySelector("#kb-full");
  const fileArea = root.querySelector("#kb-file-area");
  const dirArea = root.querySelector("#kb-dir-area");
  const textTa = root.querySelector("#kb-text");
  const filesDiv = root.querySelector("#kb-files");
  function renderFiles() {
    filesDiv.innerHTML = files.length
      ? files.map((f, i) => `<div class="kb-file-row"><span class="mono small">${h(f.path)}</span><span class="dim small">${A.fmtSize(f.text.length)}</span><button class="icon-btn kb-file-del" data-i="${i}" title="Remove">✕</button></div>`).join("")
      : '<div class="dim small">No files yet.</div>';
    filesDiv.querySelectorAll(".kb-file-del").forEach((b) =>
      b.addEventListener("click", () => { files.splice(parseInt(b.dataset.i, 10), 1); renderFiles(); }));
  }
  function syncKind() {
    kind = kindSel.value;
    fileArea.hidden = kind !== "file";
    dirArea.hidden = kind !== "directory";
    if (kind === "directory") renderFiles();
  }
  kindSel.addEventListener("change", syncKind);
  syncKind();
  root.querySelector("#kb-upload").addEventListener("click", async () => {
    const f = await pickFile("text/*,.md,.markdown,.json,.js,.mjs,.ts,.py,.c,.cpp,.h,.cs,.rs,.go,.java,.rb,.php,.sql,.sh,.yml,.yaml,.html,.css,.xml,.toml,.ini,.log,.csv");
    if (!f) return;
    const [r] = await readUploadFiles([f]);
    if (!r) return;
    textTa.value = r.text;
    if (!nameInp.value.trim()) nameInp.value = f.name;
  });
  root.querySelector("#kb-upload-dir").addEventListener("click", async () => {
    const fs = await pickDirectory();
    if (!fs.length) return;
    const rs = await readUploadFiles(fs, { directory: true });
    files.push(...rs);
    if (!nameInp.value.trim() && rs.length) nameInp.value = rs[0].path.split("/")[0] || "Directory";
    renderFiles();
  });
  function collect() {
    const name = nameInp.value.trim();
    if (!name) { toast("Name is required.", "warn"); return null; }
    if (kind === "file") {
      return { ...d, name, kind, fullContext: fullCb.checked, text: textTa.value, files: [], chunks: [], embedModel: "", updatedAt: Date.now() };
    }
    if (!files.length) { toast("Add at least one file.", "warn"); return null; }
    return { ...d, name, kind, fullContext: fullCb.checked, text: "", files: files.map((f) => ({ ...f })), chunks: [], embedModel: "", updatedAt: Date.now() };
  }
  root.querySelector("#kb-view").addEventListener("click", () => {
    const cur = collect();
    if (cur) knowledgeViewer(cur);
  });
  const saveBtn = root.querySelector("#kb-save");
  saveBtn.addEventListener("click", async () => {
    const rec = collect();
    if (!rec) return;
    // Embed eagerly at upload (default for semantic docs) so vectors are ready
    // before any chat. Full-context ("persistent") docs need no embedding.
    let embedded = false;
    if (!rec.fullContext && S.feat.embeddings && K.docText(rec).trim()) {
      saveBtn.disabled = true; saveBtn.textContent = "Embedding…";
      try { await K.embedDoc(rec, embedModelId()); embedded = true; }
      catch { /* embeddings failed → fall back to lazy embedding at first use */ }
      saveBtn.disabled = false; saveBtn.textContent = "Save";
    }
    await store.put("knowledge", rec);
    const i = S.knowledge.findIndex((x) => x.id === rec.id);
    if (i >= 0) S.knowledge[i] = rec; else S.knowledge.push(rec);
    close();
    renderAll();
    toast(`Saved "${rec.name}"${embedded ? " (embedded)" : rec.fullContext ? " (full context)" : ""}.`, "ok");
  });
}

// Read-only document viewer — reuses the Files viewer's syntax highlighting /
// markdown preview so knowledge docs render like any code file.
function knowledgeViewer(doc, focusPath = null) {
  const isDir = doc.kind === "directory";
  const files = isDir ? (doc.files || []) : [{ path: doc.name, text: doc.text || "" }];
  let sel = 0;
  if (focusPath) { const i = files.findIndex((f) => f.path === focusPath); if (i >= 0) sel = i; }
  let mdPreview = true;   // default: rendered Markdown, not plain text
  let editing = false;
  const { root } = modal(
    `<h3>${isDir ? "📁" : "📄"} ${h(doc.name)}</h3>
     <div class="modal-body">
      ${isDir ? `<label>File</label><select id="kbv-file">${files.map((f, i) => `<option value="${i}" ${i === sel ? "selected" : ""}>${h(f.path)}</option>`).join("")}</select>` : ""}
      <div class="row wrap">
        <button class="secondary small" id="kbv-md" hidden>Source</button>
        <button class="secondary small" id="kbv-edit">✎ Edit</button>
        <button class="secondary small" id="kbv-copy">⧉ Copy</button>
        <button class="secondary small" id="kbv-dl">⬇ Download</button>
        <button class="primary small" id="kbv-save" hidden>Save</button>
        <button class="secondary small" id="kbv-cancel" hidden>Cancel</button>
        <span class="dim small" id="kbv-meta"></span>
      </div>
      <div id="kbv-body" class="kbv-body"></div>
     </div>
     <div class="modal-actions"><span class="spacer"></span><button class="primary" data-close>Close</button></div>`,
    { wide: true }
  );
  const body = root.querySelector("#kbv-body");
  const meta = root.querySelector("#kbv-meta");
  const mdBtn = root.querySelector("#kbv-md");
  const editBtn = root.querySelector("#kbv-edit");
  const copyBtn = root.querySelector("#kbv-copy");
  const dlBtn = root.querySelector("#kbv-dl");
  const saveBtn = root.querySelector("#kbv-save");
  const cancelBtn = root.querySelector("#kbv-cancel");
  function render() {
    const f = files[sel] || { path: "", text: "" };
    const text = f.text || "";
    const lang = A.langForPath(f.path);
    // Rich Markdown rendering by default for ANY knowledge file (not just .md);
    // the Source toggle shows the raw syntax-highlighted text.
    mdBtn.hidden = editing;
    mdBtn.textContent = mdPreview ? "Source" : "Preview";
    editBtn.hidden = editing;
    copyBtn.hidden = editing;
    dlBtn.hidden = editing;
    saveBtn.hidden = !editing;
    cancelBtn.hidden = !editing;
    const lines = text.split("\n");
    if (lines.length > 1 && lines[lines.length - 1] === "") lines.pop();
    meta.textContent = `${lines.length.toLocaleString()} lines · ${A.fmtSize(text.length)}`;
    if (editing) {
      body.innerHTML = `<textarea id="kbv-edit-area" class="kbv-edit" spellcheck="false">${h(text)}</textarea>`;
      const ta = body.querySelector("#kbv-edit-area");
      ta.focus();
    } else if (mdPreview) {
      body.innerHTML = `<div class="md md-assistant kb-md">${mdAssistant(text)}</div>`;
    } else {
      const gutter = Array.from({ length: Math.max(1, lines.length) }, (_, i) => i + 1).join("\n");
      body.innerHTML = `<div class="file-code-wrap"><pre class="file-gutter">${gutter}</pre><pre class="file-code"><code>${highlight(text, lang)}</code></pre></div>`;
    }
  }
  async function saveEdit() {
    const ta = root.querySelector("#kbv-edit-area");
    if (!ta) return;
    const newText = ta.value;
    if (isDir) doc.files[sel].text = newText; else doc.text = newText;
    files[sel].text = newText;
    saveBtn.disabled = true; saveBtn.textContent = "Saving…";
    await saveKnowledgeDoc(doc);
    saveBtn.disabled = false; saveBtn.textContent = "Save";
    editing = false;
    render();
    toast("Saved.", "ok");
  }
  if (isDir) root.querySelector("#kbv-file").addEventListener("change", (e) => { sel = parseInt(e.target.value, 10) || 0; mdPreview = true; editing = false; render(); });
  mdBtn.addEventListener("click", () => { mdPreview = !mdPreview; render(); });
  editBtn.addEventListener("click", () => { editing = true; render(); });
  cancelBtn.addEventListener("click", () => { editing = false; render(); });
  saveBtn.addEventListener("click", saveEdit);
  copyBtn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText((files[sel] || {}).text || ""); toast("Copied.", "ok"); }
    catch { toast("Copy failed.", "warn"); }
  });
  dlBtn.addEventListener("click", () => {
    const f = files[sel] || { path: doc.name, text: "" };
    download((f.path || doc.name).split("/").pop() || doc.name, new Blob([f.text || ""], { type: "text/plain" }));
  });
  render();
}

// Small input prompt (rename). Resolves the trimmed value, or null on cancel.
function promptDlg(title, label, value = "") {
  return new Promise((resolve) => {
    const { root, close } = modal(
      `<h3>${h(title)}</h3><div class="modal-body"><label>${h(label)}</label><input id="pr-input" value="${h(value)}"></div>
       <div class="modal-actions"><button class="secondary" data-close>Cancel</button><button class="primary" id="pr-ok">Save</button></div>`
    );
    const inp = root.querySelector("#pr-input");
    inp.focus(); inp.select();
    const done = (v) => { close(); resolve(v); };
    root.querySelector("#pr-ok").addEventListener("click", () => done(inp.value.trim()));
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); done(inp.value.trim()); } });
    root.querySelector("[data-close]").addEventListener("click", () => done(null));
    root.addEventListener("click", (e) => { if (e.target === root) done(null); });
  });
}

// Persist a knowledge doc after a rename/delete edit. Content/paths changed →
// re-embed eagerly so vectors stay ready (lazy fallback if embeddings fail).
async function saveKnowledgeDoc(d) {
  d.updatedAt = Date.now();
  d.chunks = [];
  d.embedModel = "";
  if (!d.fullContext && S.feat.embeddings && K.docText(d).trim()) {
    try { await K.embedDoc(d, embedModelId()); } catch { /* lazy fallback */ }
  }
  await store.put("knowledge", d);
  const i = S.knowledge.findIndex((x) => x.id === d.id);
  if (i >= 0) S.knowledge[i] = d; else S.knowledge.push(d);
  renderAll();
}

async function deleteKnowledgeDoc(d) {
  if (!d) return;
  if (!(await confirmDlg("Delete knowledge", `<p>Delete <strong>${h(d.name)}</strong>? Chats keep their history but lose this reference.</p>`, "Delete"))) return;
  await store.del("knowledge", d.id);
  S.knowledge = S.knowledge.filter((x) => x.id !== d.id);
  for (const c of S.chats) {
    if ((c.knowledgeIds || []).includes(d.id)) {
      c.knowledgeIds = c.knowledgeIds.filter((id) => id !== d.id);
      await store.put("chats", c);
    }
  }
  if (S.kbCwd && S.kbCwd.docId === d.id) S.kbCwd = null;
  renderAll();
}

async function renameKnowledgeDoc(d) {
  if (!d) return;
  const name = await promptDlg("Rename", d.kind === "directory" ? "Folder name" : "Document name", d.name);
  if (!name || name === d.name) return;
  d.name = name;
  await saveKnowledgeDoc(d);
  toast("Renamed.", "ok");
}

async function renameKnowledgeNode(d, path, isDir) {
  if (!d) return;
  const oldName = path.split("/").pop();
  const name = await promptDlg(isDir ? "Rename folder" : "Rename file", "Name", oldName);
  if (!name || name === oldName || name.includes("/")) { if (name && name.includes("/")) toast("Name cannot contain “/”.", "warn"); return; }
  const parent = path.slice(0, path.length - oldName.length);
  d.files = K.renamePath(d.files, path, parent + name);
  await saveKnowledgeDoc(d);
  toast("Renamed.", "ok");
}

async function deleteKnowledgeNode(d, path, isDir) {
  if (!d) return;
  const name = path.split("/").pop();
  if (!(await confirmDlg(isDir ? "Delete folder" : "Delete file",
    `<p>Delete <strong>${h(name)}</strong>${isDir ? " and everything inside it" : ""} from “${h(d.name)}”?</p>`, "Delete"))) return;
  d.files = K.removePath(d.files, path);
  if (!d.files.length) { await deleteKnowledgeDoc(d); return; }
  await saveKnowledgeDoc(d);
  toast("Deleted.", "ok");
}

// Export the active library to a file the user saves in any folder they choose
// (File System Access API picker where available, else a normal download). The
// bundle carries original content AND cached embeddings.
async function exportKnowledgeLib() {
  const docs = knowledgeLibrary();
  if (!docs.length) { toast("Nothing to export — this library is empty.", "warn"); return; }
  const bundle = await store.exportKnowledge(S.ns, S.mode);
  const json = JSON.stringify(bundle);
  const fname = `rpchat-knowledge-${S.mode}-${new Date().toISOString().slice(0, 10)}.json`;
  const note = `Exported ${docs.length} document${docs.length === 1 ? "" : "s"} (content + embeddings).`;
  if (window.showSaveFilePicker) {
    try {
      const handle = await window.showSaveFilePicker({
        suggestedName: fname,
        types: [{ description: "Knowledge bundle", accept: { "application/json": [".json"] } }],
      });
      const w = await handle.createWritable();
      await w.write(json);
      await w.close();
      toast(note, "ok", 6000);
      return;
    } catch (e) {
      if (e && e.name === "AbortError") return; // user cancelled the picker
      // any other failure → fall back to a download
    }
  }
  download(fname, new Blob([json], { type: "application/json" }));
  toast(note, "ok", 6000);
}

// Import a knowledge bundle into the ACTIVE library (roleplay or coding).
// Vectors ride along, so a new browser on the same embedding model never
// re-processes the documents.
async function importKnowledgeLib() {
  let text = null;
  if (window.showOpenFilePicker) {
    try {
      const [handle] = await window.showOpenFilePicker({
        types: [{ description: "Knowledge bundle", accept: { "application/json": [".json"] } }],
        multiple: false,
      });
      text = await (await handle.getFile()).text();
    } catch (e) {
      if (e && e.name === "AbortError") return;
    }
  }
  if (text === null) {
    const f = await pickFile(".json,application/json");
    if (!f) return;
    text = await f.text();
  }
  try {
    const n = await store.importKnowledge(S.ns, text, S.mode);
    S.knowledge = await store.allByNs("knowledge", S.ns);
    renderAll();
    // Tell the user whether the imported vectors are reused as-is or will be
    // recomputed. Vectors ride along verbatim; retrieval skips re-embedding
    // whenever the document's embedModel matches the active embedding model.
    const cur = embedModelId();
    const sem = S.knowledge.filter((d) => !d.fullContext && (d.chunks || []).length);
    const reused = sem.filter((d) => d.embedModel === cur
      && (d.chunks || []).every((c) => Array.isArray(c.vector))).length;
    const reprocess = sem.length - reused;
    let msg = `Imported ${n} document${n === 1 ? "" : "s"} into the ${isAgentMode() ? "coding" : "roleplay"} library.`;
    if (sem.length) {
      if (reprocess === 0) msg += " Embeddings reused — no re-processing needed.";
      else msg += ` ${reused} reused; ${reprocess} will re-embed on next use (their embedding model differs from the active "${cur || "none"}").`;
    }
    toast(msg, "ok", 9000);
  } catch (e) {
    toast("Knowledge import failed: " + e.message, "bad", 7000);
  }
}

// ---------------------------------------------------------------- composer

function autoGrow() {
  const ta = $("input");
  ta.style.height = "auto";
  ta.style.height = Math.min(160, ta.scrollHeight) + "px";
}

function renderAttachments() {
  const row = $("attach-row");
  row.innerHTML = S.attachments.map((u, i) =>
    `<div class="attach"><img src="${h(u)}"><button class="icon-btn attach-del" data-i="${i}">✕</button></div>`
  ).join("");
  row.querySelectorAll(".attach-del").forEach((b) => b.addEventListener("click", () => {
    S.attachments.splice(parseInt(b.dataset.i, 10), 1);
    renderAttachments();
  }));
}

async function attachImage() {
  if (remoteOnly()) { toast("Image attachments need the built-in TabbyAPI server (remote endpoints are text-only).", "warn"); return; }
  if (!S.feat.vision) { toast("No vision model loaded on this server.", "warn"); return; }
  const f = await pickFile("image/*");
  if (!f) return;
  try {
    const url = await M.downscaleImage(f, 1024, 0.85);
    S.attachments.push(url);
    renderAttachments();
  } catch (e) {
    toast("Could not read image: " + e.message, "bad");
  }
}

function closeDrawersOnMobile() {
  if (window.matchMedia("(max-width: 900px)").matches) {
    $("sidebar").classList.remove("open");
    $("panel").classList.remove("open");
  }
}

// ---------------------------------------------------------------- model switch votes

let voteResultSeen = 0;
let voteModal = null; // { root, refresh } while the model-switch dialog is open

function fmtVoteCountdown(s) {
  s = Math.max(0, Math.floor(s));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

function voteResultText(r) {
  if (r.kind === "won") return `Vote passed — switched to ${r.target}.`;
  if (r.kind === "admin") return `Admin switched to ${r.target}.`;
  if (r.kind === "expired") return `Model vote for ${r.target} expired.`;
  if (r.kind === "rejected") return `Model vote for ${r.target} rejected.`;
  if (r.kind === "cancelled") return `Model vote cancelled by admin.`;
  if (r.kind === "failed") return `Switch to ${r.target} failed${r.rolled_back ? " — rolled back" : ""}: ${r.error || "error"}`;
  return `Model switch: ${r.kind} (${r.target}).`;
}

function renderVoteBanner() {
  const v = S.vote;
  const banner = $("vote-banner");
  banner.textContent = "";
  banner.hidden = true;
  if (!v) return;
  if (v.switching) {
    const s = v.switching;
    banner.hidden = false;
    const span = document.createElement("span");
    span.textContent = `⏳ Switching to ${s.target} — ${s.phase}${s.total ? ` (${s.loaded}/${s.total} modules)` : ""}…`;
    banner.appendChild(span);
  } else if (v.proposal) {
    const p = v.proposal;
    banner.hidden = false;
    const span = document.createElement("span");
    span.textContent = `🗳 Vote: switch to ${p.target}? ${p.yes}/${p.needed} yes · ${fmtVoteCountdown(p.expires_in)} left`;
    banner.appendChild(span);
    const you = v.you || {};
    if (S.key && you.eligible && !you.voted) {
      const yes = document.createElement("button");
      yes.className = "primary small";
      yes.textContent = "Yes";
      yes.addEventListener("click", () => castVoteBanner("yes"));
      const no = document.createElement("button");
      no.className = "small";
      no.textContent = "No";
      no.addEventListener("click", () => castVoteBanner("no"));
      banner.appendChild(yes);
      banner.appendChild(no);
    } else {
      const note = document.createElement("span");
      note.className = "dim small";
      note.textContent = you.voted ? "You voted."
        : (S.key ? "Only users active when the vote opened can vote." : "Log in to vote.");
      banner.appendChild(note);
    }
    const open = document.createElement("button");
    open.className = "secondary small";
    open.textContent = "Details";
    open.addEventListener("click", openVoteModal);
    banner.appendChild(open);
  }
}

async function castVoteBanner(vote) {
  try {
    S.vote = await api.castVote(vote);
    renderVoteBanner();
  } catch (e) {
    toast(e.message, "bad");
  }
}

async function pollVote() {
  try {
    const v = await api.getVote();
    S.vote = v;
    renderVoteBanner();
    if (voteModal) {
      if (voteModal.root.isConnected) voteModal.refresh(v);
      else voteModal = null;
    }
    if (v.last_result && v.last_result.at > voteResultSeen) {
      voteResultSeen = v.last_result.at;
      const k = v.last_result.kind;
      const kind = k === "failed" ? "bad" : (k === "won" || k === "admin") ? "ok" : "warn";
      toast(voteResultText(v.last_result), kind, 6000);
    }
  } catch (e) { /* keep last state */ }
}

function voteModalHtml(v) {
  const you = (v && v.you) || {};
  const cur = v && v.current_model ? v.current_model : "none";
  const models = (v && v.models) || [];
  let status = "";
  if (v && v.switching) {
    const s = v.switching;
    status = `<p class="msg ok">⏳ Switching to ${h(s.target)} — ${h(s.phase)}${s.total ? ` (${s.loaded}/${s.total} modules)` : ""}…</p>`;
  } else if (v && v.proposal) {
    const p = v.proposal;
    status = `<p class="msg">🗳 Vote open: <strong>${h(p.target)}</strong> — ${p.yes}/${p.needed} yes · ${fmtVoteCountdown(p.expires_in)} left · proposed by ${h(p.proposer)}.<br><span class="dim small">Voters: ${h((p.voters || []).join(", "))}</span></p>`;
    if (S.key && you.eligible && !you.voted) {
      status += `<div class="row"><button class="primary small" id="vt-yes">Vote yes</button><button class="small" id="vt-no">Vote no</button></div>`;
    } else if (you.voted) {
      status += `<p class="dim small">You voted.</p>`;
    }
  }
  const configured = new Set((v && v.configured) || []);
  const opts = models.map((m) => {
    const ready = configured.has(m);
    const dis = m === cur || !ready;
    const suffix = m === cur ? " (current)" : !ready ? " (not prepared)" : "";
    return `<option value="${h(m)}"${dis ? " disabled" : ""}>${h(m)}${suffix}</option>`;
  }).join("");
  const unprepared = models.some((m) => m !== cur && !configured.has(m));
  const cd = you.cooldown_remaining || 0;
  const busy = !!(v && (v.proposal || v.switching));
  const note = !S.key ? "Log in with an API key to propose or vote."
    : cd > 0 ? `Next proposal in ${fmtVoteCountdown(cd)}.`
    : busy ? "A vote/switch is already in progress."
    : "Once per hour. Alone → instant; else majority of active users within 5 min.";
  const disabled = !S.key || cd > 0 || busy ? " disabled" : "";
  return `
    <h3>Model switch</h3>
    <div class="modal-body">
      <p class="dim small">Now serving: <strong>${h(cur)}</strong>. Switches are on the fly — no server restart. A failed load rolls back.</p>
      ${status}
      <label>Switch to</label>
      <select id="vt-model">${opts}</select>
      ${unprepared ? `<p class="dim small">"Not prepared" models need an admin-prepared load config before the community can switch to them.</p>` : ""}
      <div class="msg" id="vt-msg"></div>
    </div>
    <div class="modal-actions">
      <span class="dim small">${h(note)}</span>
      <span class="spacer"></span>
      <button class="secondary" data-close>Close</button>
      <button class="primary" id="vt-propose"${disabled}>Propose switch</button>
    </div>`;
}

function openVoteModal() {
  const { root, close } = modal(voteModalHtml(S.vote));
  const bind = () => {
    root.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", close));
    const prop = root.querySelector("#vt-propose");
    if (prop) prop.addEventListener("click", async () => {
      const sel = root.querySelector("#vt-model");
      const model = sel && sel.value;
      if (!model) return;
      prop.disabled = true;
      try {
        refresh(await api.proposeVote(model));
        toast("Proposal submitted.", "ok");
      } catch (e) {
        const m = root.querySelector("#vt-msg");
        if (m) { m.textContent = e.message; m.className = "msg bad"; }
        prop.disabled = false;
      }
    });
    const yes = root.querySelector("#vt-yes");
    const no = root.querySelector("#vt-no");
    if (yes) yes.addEventListener("click", async () => {
      try { refresh(await api.castVote("yes")); } catch (e) { toast(e.message, "bad"); }
    });
    if (no) no.addEventListener("click", async () => {
      try { refresh(await api.castVote("no")); } catch (e) { toast(e.message, "bad"); }
    });
  };
  const refresh = (v) => {
    S.vote = v;
    renderVoteBanner();
    root.querySelector(".modal").innerHTML = voteModalHtml(v);
    bind();
  };
  voteModal = { root, refresh };
  bind();
  api.getVote().then(refresh).catch(() => {});
}

// ---------------------------------------------------------------- wiring

function wire() {
  initPanelControls();
  document.querySelectorAll("#mode-switch button").forEach((b) =>
    b.addEventListener("click", () => setMode(b.dataset.mode))
  );
  // Code-block copy buttons (assistant markdown) — delegated, survives re-renders.
  document.addEventListener("click", (e) => {
    const b = e.target.closest(".code-copy");
    if (!b) return;
    const code = b.closest(".code-block") && b.closest(".code-block").querySelector("code");
    if (code) navigator.clipboard.writeText(code.textContent).then(() => toast("Code copied"));
  });
  document.querySelectorAll("#side-tabs button").forEach((b) =>
    b.addEventListener("click", () => { S.sideTab = b.dataset.tab; renderSidebar(); })
  );
  $("side-tag-search").addEventListener("input", (e) => {
    S.tagQuery = e.target.value.trim().toLowerCase();
    S.tagFilter = null;
    renderSidebar();
  });
  $("side-new").addEventListener("click", () => {
    if (S.sideTab === "chats") newChatDialog();
    else if (S.sideTab === "characters") characterEditor(null);
    else if (S.sideTab === "books") bookEditor(null);
    else if (S.sideTab === "knowledge") knowledgeEditor(null);
    else personaEditor(null);
  });
  $("side-gen").addEventListener("click", () =>
    S.sideTab === "books" ? generateBookDialog()
      : S.sideTab === "personas" ? generatePersonaDialog() : generateCharacterDialog());
  $("side-scenario").addEventListener("click", scenarioDialog);
  $("kb-export").addEventListener("click", exportKnowledgeLib);
  $("kb-import").addEventListener("click", importKnowledgeLib);
  $("btn-send").addEventListener("click", () => {
    if (S.streaming) { if (S.abort) S.abort.abort(); }
    else send();
  });
  // Agentic quick-control strip.
  $("ab-tools").addEventListener("change", async (e) => {
    if (!S.chat) return;
    S.chat.settings.useTools = e.target.checked;
    await saveChat();
  });
  $("ab-rounds").addEventListener("change", async (e) => {
    if (!S.chat) return;
    S.chat.settings.toolRounds = Math.max(0, Math.min(A.MAX_TOOL_ROUNDS, parseInt(e.target.value, 10) || 0));
    await saveChat();
    renderAgenticBar();
  });
  $("ab-stop").addEventListener("click", () => { if (S.abort) S.abort.abort(); });
  $("ab-endpoint").addEventListener("click", () => { S.panelTab = "agent"; $("panel").classList.add("open"); renderPanel(); });
  $("ab-subs").addEventListener("click", () => { S.panelTab = "subagents"; $("panel").classList.add("open"); renderPanel(); });
  $("input").addEventListener("input", autoGrow);
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !window.matchMedia("(max-width: 900px)").matches) {
      e.preventDefault();
      if (!S.streaming) send();
    }
  });
  $("btn-attach").addEventListener("click", attachImage);
  $("btn-dice").addEventListener("click", toggleDiceTray);
  $("btn-macros").addEventListener("click", showMacroPicker);
  $("side-ask").addEventListener("click", () => askSideChat());
  $("side-close").addEventListener("click", closeSideChat);
  $("side-clear").addEventListener("click", () => { S.sideChat.messages = []; S.sideChat.error = ""; renderSideChat(); });
  $("side-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); askSideChat(); }
  });
  $("reply-as").addEventListener("change", async (e) => {
    if (!S.chat) return;
    S.chat.settings.replyAs = e.target.value;
    await saveChat();
  });
  $("think-cb").addEventListener("change", async (e) => {
    if (!S.chat) return;
    S.chat.settings.reasoningEffort = e.target.checked ? "medium" : "none";
    await saveChat();
    renderComposerOpts();
    if (S.panelTab === "advanced") renderPanel();
  });
  $("btn-sidebar").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  $("btn-panel").addEventListener("click", () => $("panel").classList.toggle("open"));
  $("btn-files").addEventListener("click", () => {
    S.panelTab = "files";
    $("panel").classList.add("open");
    renderPanel();
  });
  $("btn-gallery").addEventListener("click", gallery);
  $("btn-vote").addEventListener("click", openVoteModal);
  $("btn-gen-title").addEventListener("click", generateTitleDialog);
  $("btn-key").addEventListener("click", () => { S.panelTab = "advanced"; renderPanel(); $("panel").classList.add("open"); });
  $("btn-logout").addEventListener("click", confirmLogout);
  pollVote();
  setInterval(pollVote, 5000);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("sidebar").classList.remove("open");
      $("panel").classList.remove("open");
      S.diceTrayOpen = false;
      $("dice-tray").hidden = true;
    }
  });
  // Import character cards from the Characters tab via drag-drop / paste is
  // intentionally not wired; explicit import lives below.
  $("btn-import-card").addEventListener("click", async () => {
    const f = await pickFile(".json,.png,application/json,image/png");
    if (!f) return;
    try {
      let card;
      if (f.name.toLowerCase().endsWith(".png") || f.type === "image/png") {
        card = M.pngExtractText(new Uint8Array(await f.arrayBuffer()));
        if (!card) throw new Error("No character card found in this PNG.");
      } else {
        card = JSON.parse(await f.text());
      }
      const c = M.cardToCharacter(card, S.ns);
      await store.put("characters", c);
      S.characters.push(c);
      renderAll();
      toast(`Imported character "${c.name}".`, "ok");
      queueAutoAvatar(c);
    } catch (e) {
      toast("Card import failed: " + e.message, "bad", 6000);
    }
  });
  $("btn-import-book").addEventListener("click", async () => {
    const f = await pickFile(".json,application/json");
    if (!f) return;
    try {
      const books = M.lorebooksFromJson(JSON.parse(await f.text()), S.ns);
      for (const b of books) {
        await store.put("books", b);
        S.books.push(b);
      }
      renderAll();
      toast(`Imported ${books.length} lorebook${books.length === 1 ? "" : "s"} (${books.reduce((s, b) => s + b.entries.length, 0)} entries).`, "ok", 6000);
    } catch (e) {
      toast("Lorebook import failed: " + e.message, "bad", 6000);
    }
  });
}

wire();
boot();
