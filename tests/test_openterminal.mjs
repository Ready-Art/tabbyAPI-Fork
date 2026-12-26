// Open-Terminal REST + WebSocket logic: OpenAPI→tools conversion, REST request
// building, terminal parsers, and the TerminalSocket protocol (stubbed WS).
// Run: node tests/test_openterminal.mjs

import * as OT from "../endpoints/web/static/chat/openterminal.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- REST base / URL

{
  ok(OT.normalizeRestBase("http://h:8000") === "http://h:8000", "base: plain");
  ok(OT.normalizeRestBase("  https://h:8000/  ") === "https://h:8000", "base: trim + strip slash");
  ok(OT.normalizeRestBase("http://h:8000///") === "http://h:8000", "base: strip many slashes");
  ok(OT.normalizeRestBase("ftp://h") === null, "base: non-http rejected");
  ok(OT.normalizeRestBase("not a url") === null, "base: garbage rejected");
  ok(OT.normalizeRestBase("") === null, "base: empty rejected");
  ok(OT.wsUrl("http://h:8000", "/api/terminals/abc") === "ws://h:8000/api/terminals/abc", "wsUrl: http→ws");
  ok(OT.wsUrl("https://h", "/api/terminals/x") === "wss://h/api/terminals/x", "wsUrl: https→wss");
  ok(OT.wsUrl("http://h:8000", "api/x") === "ws://h:8000/api/x", "wsUrl: leading slash added");
  ok(OT.wsUrl("bad", "/x") === null, "wsUrl: invalid base → null");
}

// ---------------------------------------------------------------- bearer token

{
  ok(OT.bearerFromHeaders({ Authorization: "Bearer abc" }) === "abc", "bearer: standard");
  ok(OT.bearerFromHeaders({ authorization: "bearer xyz" }) === "xyz", "bearer: case-insensitive");
  ok(OT.bearerFromHeaders({ Authorization: "Bearer  spaced  " }) === "spaced", "bearer: trimmed");
  ok(OT.bearerFromHeaders({ "X-Other": "1" }) === "", "bearer: missing → empty");
  ok(OT.bearerFromHeaders({ Authorization: "Basic abc" }) === "", "bearer: non-Bearer → empty");
  ok(OT.bearerFromHeaders(null) === "", "bearer: null headers");
}

// ---------------------------------------------------------------- OpenAPI → tools

const SPEC = {
  components: {
    schemas: {
      ExecRequest: {
        type: "object",
        properties: {
          command: { type: "string", description: "Command to run" },
          cwd: { type: "string" },
          background: { type: "boolean" },
        },
        required: ["command"],
      },
    },
  },
  paths: {
    "/files/list": {
      get: {
        operationId: "list_files",
        summary: "List directory contents",
        parameters: [{ name: "directory", in: "query", schema: { type: "string" }, description: "Dir" }],
      },
    },
    "/execute": {
      post: {
        operationId: "run_command",
        summary: "Execute a command",
        description: "Longer description.",
        parameters: [{ name: "wait", in: "query", schema: { type: "number" } }],
        requestBody: { required: true, content: { "application/json": { schema: { $ref: "#/components/schemas/ExecRequest" } } } },
      },
    },
    "/api/terminals/{session_id}": {
      delete: { operationId: "delete_terminal", parameters: [{ name: "session_id", in: "path", required: true, schema: { type: "string" } }] },
    },
    "/no-op-id": { get: { summary: "skipped — no operationId" } },
  },
};

{
  const { tools, ops } = OT.openApiToTools(SPEC);
  const names = tools.map((t) => t.name).sort();
  ok(names.join(",") === "delete_terminal,list_files,run_command", "openapi: operationIds collected, no-id skipped");
  const run = tools.find((t) => t.name === "run_command");
  ok(run.description.includes("Execute a command") && run.description.includes("Longer description."), "openapi: summary + description joined");
  ok(run.inputSchema.properties.command.type === "string", "openapi: $ref body resolved");
  ok(run.inputSchema.properties.wait.type === "number", "openapi: query param merged");
  ok(run.inputSchema.properties.cwd.type === "string", "openapi: body props flattened");
  ok(run.inputSchema.required.includes("command"), "openapi: body required merged");
  ok(ops.run_command.method === "POST" && ops.run_command.path === "/execute", "openapi: op method/path");
  ok(ops.run_command.bodyProps.includes("command") && ops.run_command.queryParams.includes("wait"), "openapi: body vs query split");
  ok(ops.list_files.queryParams.includes("directory"), "openapi: list query param");
  ok(ops.delete_terminal.pathParams.includes("session_id"), "openapi: path param");
  const empty = OT.openApiToTools({});
  ok(empty.tools.length === 0 && Object.keys(empty.ops).length === 0, "openapi: empty spec");
  ok(OT.openApiToTools(null).tools.length === 0, "openapi: null spec");
}

// ---------------------------------------------------------------- buildRequest

{
  const { ops } = OT.openApiToTools(SPEC);
  const r = OT.buildRequest(ops.run_command, { command: "ls -la", cwd: "/tmp", wait: 5, extra: "ignored" });
  ok(r.method === "POST" && r.path === "/execute", "build: method/path");
  ok(r.body.command === "ls -la" && r.body.cwd === "/tmp", "build: body fields");
  ok(!("extra" in r.body), "build: unknown args dropped");
  ok(r.query.wait === 5, "build: query param");
  const r2 = OT.buildRequest(ops.run_command, { command: "x" });
  ok(!("wait" in r2.query), "build: absent query omitted");
  ok(!("cwd" in r2.body), "build: absent body field omitted");
  const r3 = OT.buildRequest(ops.list_files, { directory: "a b" });
  ok(r3.method === "GET" && r3.body === null, "build: GET has no body");
  ok(r3.query.directory === "a b", "build: query value");
  const r4 = OT.buildRequest(ops.delete_terminal, { session_id: "a/b c" });
  ok(r4.path === "/api/terminals/a%2Fb%20c", "build: path param URL-encoded");
  ok(r4.body === null, "build: DELETE has no body");
}

// ---------------------------------------------------------------- terminal parsers

{
  ok(OT.parseRestTerminalCreate({ id: "abc123", pid: 7 }).session_id === "abc123", "create: id → session_id");
  ok(OT.parseRestTerminalCreate({}) === null, "create: missing id → null");
  ok(OT.parseRestTerminalCreate(null) === null, "create: null → null");
  const list = OT.parseRestTerminalList([{ id: "s1", pid: 1 }, { id: "s2", pid: 2 }, { nope: 1 }]);
  ok(list.length === 2 && list[0].session_id === "s1" && list[1].pid === 2, "list: mapped + filtered");
  ok(OT.parseRestTerminalList({}).length === 0, "list: non-array → []");
}

// ---------------------------------------------------------------- TerminalSocket

class StubWS {
  constructor(url) {
    this.url = url; this.readyState = 0; this.sent = []; this.binaryType = "";
    this.onopen = this.onmessage = this.onclose = this.onerror = null;
    StubWS.last = this;
  }
  send(data) { this.sent.push(data); }
  close() { this.readyState = 3; if (this.onclose) this.onclose({ code: 1000, reason: "bye" }); }
  _open() { this.readyState = 1; if (this.onopen) this.onopen(); }
  _msg(data) { if (this.onmessage) this.onmessage({ data }); }
}
const dec = (u8) => new TextDecoder().decode(u8);

{
  const events = { ready: 0, data: [], process: [], close: [], error: 0 };
  const sock = new OT.TerminalSocket("ws://h/api/terminals/s1", "KEY", {
    onReady: () => events.ready++,
    onData: (b) => events.data.push(b),
    onProcess: (m) => events.process.push(m),
    onClose: (c, r) => events.close.push([c, r]),
    onError: () => events.error++,
  }, StubWS);
  const ws = StubWS.last;
  ok(ws.url === "ws://h/api/terminals/s1" && ws.binaryType === "arraybuffer", "sock: url + binaryType");
  ok(sock.ready === false, "sock: not ready before open");
  sock.sendInput("ignored");
  ok(ws.sent.length === 0, "sock: input dropped before open");
  ws._open();
  ok(ws.sent.length === 1, "sock: auth frame sent on open");
  const auth = JSON.parse(ws.sent[0]);
  ok(auth.type === "auth" && auth.token === "KEY" && auth.process_info === true, "sock: auth payload");
  ok(sock.ready === true, "sock: ready after open");
  // binary output → onData + onReady (once)
  ws._msg(new Uint8Array([104, 105]).buffer);
  ok(events.ready === 1, "sock: onReady on first output");
  ok(events.data.length === 1 && dec(events.data[0]) === "hi", "sock: binary output decoded");
  ws._msg(new Uint8Array([33]).buffer);
  ok(events.ready === 1, "sock: onReady fires once");
  ok(events.data.length === 2, "sock: second output");
  // process info text frame
  ws._msg(JSON.stringify({ type: "process", pid: 9, name: "vim" }));
  ok(events.process.length === 1 && events.process[0].name === "vim", "sock: process frame");
  // input → binary UTF-8
  sock.sendInput("ls\r");
  const last = ws.sent[ws.sent.length - 1];
  ok(last instanceof Uint8Array && dec(last) === "ls\r", "sock: input is binary UTF-8");
  // resize / activity → text JSON
  sock.resize(120, 40);
  const rz = JSON.parse(ws.sent[ws.sent.length - 1]);
  ok(rz.type === "resize" && rz.cols === 120 && rz.rows === 40, "sock: resize frame");
  sock.activity(true);
  const ac = JSON.parse(ws.sent[ws.sent.length - 1]);
  ok(ac.type === "activity" && ac.active === true, "sock: activity frame");
  sock.resize(0, 0);
  const rz2 = JSON.parse(ws.sent[ws.sent.length - 1]);
  ok(rz2.cols === 1 && rz2.rows === 1, "sock: resize clamps to ≥1");
  // malformed text frame ignored
  ws._msg("not json");
  ok(events.data.length === 2, "sock: malformed text ignored");
  // close
  sock.close();
  ok(sock.ready === false && sock.closed === true, "sock: closed flag");
  ok(events.close.length === 1 && events.close[0][0] === 1000, "sock: onClose fired");
  const nBefore = ws.sent.length;
  sock.sendInput("after close");
  ok(ws.sent.length === nBefore, "sock: no input after close");
}

{
  // error handler + injectable missing WS
  let errored = 0;
  const sock = new OT.TerminalSocket("ws://h/x", "k", { onError: () => errored++ }, StubWS);
  StubWS.last.onerror();
  ok(errored === 1, "sock: onError forwarded");
  // null WSImpl falls back to the global WebSocket; with none present it throws.
  const savedWS = globalThis.WebSocket;
  let threw = false;
  try {
    delete globalThis.WebSocket;
    try { new OT.TerminalSocket("ws://h/x", "k", {}, null); } catch { threw = true; }
  } finally {
    if (savedWS !== undefined) globalThis.WebSocket = savedWS;
  }
  ok(threw, "sock: no WebSocket available → throws");
}

console.log(`\nOpen-Terminal REST/WS: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
