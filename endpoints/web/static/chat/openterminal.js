// Open-Terminal REST + WebSocket client logic for the chat.
//
// Open-Terminal is reached browser-direct over its REST API (one server,
// default :8000) — NOT through the MCP bridge. The assistant's tools, the
// Files panel and the Browser panel call the same OpenAPI operations the MCP
// wrapper used to expose (run_command, read_file, manage_browser, …); the
// Terminal panel attaches a real PTY over WebSocket (/api/terminals/{id}).
//
// Pure helpers (OpenAPI→tools, request building, parsers) are Node-testable;
// TerminalSocket takes an injectable WebSocket implementation so tests can
// drive it without a network. The actual fetch lives in api.js (otRequest).

// ---------------------------------------------------------------- REST base / URL

// Normalize a REST base URL: trim, drop trailing slashes, require http(s).
// Returns the base string or null when unusable.
export function normalizeRestBase(url) {
  const s = String(url == null ? "" : url).trim().replace(/\/+$/, "");
  if (!/^https?:\/\//i.test(s)) return null;
  try {
    const u = new URL(s);
    if (u.protocol !== "http:" && u.protocol !== "https:") return null;
    return s;
  } catch {
    return null;
  }
}

// Build a WebSocket URL from a REST base + path (http→ws, https→wss).
export function wsUrl(base, path) {
  const b = normalizeRestBase(base);
  if (!b) return null;
  const u = new URL(b);
  u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
  const p = String(path || "");
  return u.origin + (p.startsWith("/") ? p : "/" + p);
}

// Pull the bearer token out of a server's headers object (Authorization).
export function bearerFromHeaders(headers) {
  for (const [k, v] of Object.entries(headers || {})) {
    if (k.toLowerCase() === "authorization") {
      const m = /^\s*Bearer\s+(.+)$/i.exec(String(v || ""));
      if (m) return m[1].trim();
    }
  }
  return "";
}

// ---------------------------------------------------------------- OpenAPI → tools

function resolveRef(spec, schema) {
  let s = schema;
  const seen = new Set();
  while (s && typeof s === "object" && typeof s.$ref === "string") {
    if (seen.has(s.$ref)) break;
    seen.add(s.$ref);
    // Only local component refs ("#/components/schemas/Name").
    const parts = s.$ref.replace(/^#\//, "").split("/");
    let cur = spec;
    for (const p of parts) cur = cur && cur[p];
    s = cur;
  }
  return s && typeof s === "object" ? s : {};
}

const HTTP_METHODS = ["get", "post", "put", "patch", "delete"];

// Convert an OpenAPI spec into MCP-shaped tool definitions plus an operation
// map used to build REST requests. Tool name = operationId; the input schema
// flattens path/query parameters and the JSON request body into one object
// (matching how FastMCP.from_fastapi presented these same endpoints).
// Returns { tools: [{name, description, inputSchema}], ops: {name: op} }.
export function openApiToTools(spec) {
  const tools = [];
  const ops = {};
  const paths = spec && typeof spec === "object" ? spec.paths : null;
  if (!paths || typeof paths !== "object") return { tools, ops };
  for (const [path, item] of Object.entries(paths)) {
    if (!item || typeof item !== "object") continue;
    for (const method of HTTP_METHODS) {
      const op = item[method];
      if (!op || typeof op !== "object" || typeof op.operationId !== "string" || !op.operationId) continue;
      const name = op.operationId;
      if (ops[name]) continue;
      const properties = {};
      const required = [];
      const pathParams = [];
      const queryParams = [];
      const bodyProps = [];
      const params = Array.isArray(op.parameters) ? op.parameters : [];
      for (const p of params) {
        if (!p || typeof p.name !== "string") continue;
        if (p.in === "path") pathParams.push(p.name);
        else if (p.in === "query") queryParams.push(p.name);
        else continue; // header/cookie params are not tool arguments
        const sch = resolveRef(spec, p.schema || {});
        properties[p.name] = { ...sch };
        if (p.description && !properties[p.name].description) properties[p.name].description = p.description;
        if (p.required && !required.includes(p.name)) required.push(p.name);
      }
      const bodyContent = op.requestBody && op.requestBody.content;
      const jsonBody = bodyContent && (bodyContent["application/json"] || bodyContent["application/*+json"]);
      let bodyRequired = false;
      if (jsonBody && jsonBody.schema) {
        const bs = resolveRef(spec, jsonBody.schema);
        bodyRequired = !!(op.requestBody && op.requestBody.required);
        const bprops = bs.properties && typeof bs.properties === "object" ? bs.properties : {};
        for (const [k, v] of Object.entries(bprops)) {
          bodyProps.push(k);
          properties[k] = { ...resolveRef(spec, v) };
        }
        if (Array.isArray(bs.required)) {
          for (const r of bs.required) if (!required.includes(r)) required.push(r);
        }
      }
      const inputSchema = { type: "object", properties };
      if (required.length) inputSchema.required = required;
      const description = [op.summary, op.description].filter((x) => typeof x === "string" && x).join("\n\n");
      tools.push({ name, description, inputSchema });
      ops[name] = { method: method.toUpperCase(), path, pathParams, queryParams, bodyProps, bodyRequired };
    }
  }
  return { tools, ops };
}

// Build a REST request from an operation + tool arguments. Pure: returns
// { method, path, query, body } (body null when there is nothing to send).
export function buildRequest(op, args) {
  const a = args && typeof args === "object" ? args : {};
  let path = op.path;
  for (const name of op.pathParams || []) {
    const v = a[name];
    path = path.replace("{" + name + "}", encodeURIComponent(v == null ? "" : String(v)));
  }
  const query = {};
  for (const name of op.queryParams || []) {
    const v = a[name];
    if (v !== undefined && v !== null) query[name] = v;
  }
  let body = null;
  if ((op.bodyProps || []).length && op.method !== "GET" && op.method !== "DELETE") {
    body = {};
    for (const name of op.bodyProps) {
      if (a[name] !== undefined) body[name] = a[name];
    }
  }
  return { method: op.method, path, query, body };
}

// ---------------------------------------------------------------- terminal parsers

// POST /api/terminals → {id, created_at, pid}.
export function parseRestTerminalCreate(json) {
  const id = json && typeof json.id === "string" ? json.id : null;
  return id ? { session_id: id } : null;
}

// GET /api/terminals → [{id, created_at, pid}].
export function parseRestTerminalList(json) {
  if (!Array.isArray(json)) return [];
  return json
    .filter((t) => t && typeof t.id === "string")
    .map((t) => ({ session_id: t.id, pid: t.pid ?? null, created_at: t.created_at || null, command: null }));
}

// ---------------------------------------------------------------- WebSocket PTY

// Attaches to an Open-Terminal PTY session. Protocol (open_terminal/main.py
// ws_terminal): first text frame {"type":"auth","token":…}; then keystrokes as
// binary frames out, PTY output as binary frames in; resize/activity as text
// JSON. process_info:true makes the server report the foreground process.
// Several viewers may attach; detached shells keep running with bounded
// history, so a reconnect replays retained output from the start.
export class TerminalSocket {
  constructor(url, token, handlers = {}, WSImpl) {
    const WS = WSImpl || (typeof WebSocket !== "undefined" ? WebSocket : null);
    if (!WS) throw new Error("WebSocket is not available in this environment");
    this.h = handlers || {};
    this.token = token;
    this.authed = false;
    this.closed = false;
    const ws = (this.ws = new WS(url));
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      try {
        ws.send(JSON.stringify({ type: "auth", token: this.token, process_info: true }));
      } catch { /* socket died between open and send */ }
    };
    ws.onmessage = (ev) => {
      const d = ev && ev.data;
      if (typeof d === "string") {
        let m;
        try { m = JSON.parse(d); } catch { return; }
        if (!m || typeof m !== "object") return;
        if (m.type === "process") { this._ready(); if (this.h.onProcess) this.h.onProcess(m); }
        else if (m.type === "flow_control") { this._ready(); }
        // output/ack/chat frames are not used (no resume/flow_control requested).
      } else if (d) {
        this._ready();
        const bytes = d instanceof ArrayBuffer ? new Uint8Array(d)
          : (d && d.buffer ? new Uint8Array(d.buffer) : new Uint8Array(d));
        if (this.h.onData) this.h.onData(bytes);
      }
    };
    ws.onclose = (ev) => {
      this.closed = true;
      if (this.h.onClose) this.h.onClose(ev ? ev.code : 1006, ev ? ev.reason : "");
    };
    ws.onerror = () => { if (this.h.onError) this.h.onError(); };
  }

  _ready() {
    if (!this.authed) {
      this.authed = true;
      if (this.h.onReady) this.h.onReady();
    }
  }

  get ready() {
    return !!this.ws && this.ws.readyState === 1 && !this.closed;
  }

  // Keystrokes → binary UTF-8 frames (the shell echoes them back as output).
  sendInput(text) {
    if (this.ready && text) this.ws.send(new TextEncoder().encode(text));
  }

  resize(cols, rows) {
    if (this.ready) this.ws.send(JSON.stringify({ type: "resize", cols: Math.max(1, cols | 0), rows: Math.max(1, rows | 0) }));
  }

  activity(active) {
    if (this.ready) this.ws.send(JSON.stringify({ type: "activity", active: !!active }));
  }

  close() {
    this.closed = true;
    try { this.ws.close(); } catch { /* already closed */ }
  }
}
