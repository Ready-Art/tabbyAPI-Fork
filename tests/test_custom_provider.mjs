// Custom API provider guards (Roleplay Chat /chat) — pure Node, no browser.
// normalizeBase, the shared text-only body strip, and the base-URL-parameterized
// external calls (request-level proof via a fetch mock). BeaverNet wrappers must
// still target BNET_BASE with the queue headers.
// Run: node tests/test_custom_provider.mjs

import * as api from "../endpoints/web/static/chat/api.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), label + ` (got ${JSON.stringify(a)})`); }

// ---------------------------------------------------------------- normalizeBase

eq(api.normalizeBase(""), "", "empty url → empty");
eq(api.normalizeBase("   "), "", "whitespace url → empty");
eq(api.normalizeBase("https://h/v1"), "https://h/v1", "base with /v1 unchanged");
eq(api.normalizeBase("https://h/v1/"), "https://h/v1", "trailing slash stripped");
eq(api.normalizeBase("https://h/v1///"), "https://h/v1", "multiple trailing slashes stripped");
eq(api.normalizeBase("https://h"), "https://h/v1", "bare origin → /v1 appended");
eq(api.normalizeBase("https://h/"), "https://h/v1", "bare origin slash → /v1 appended");
eq(api.normalizeBase("https://h/api/v1/"), "https://h/api/v1", "custom path preserved");
eq(api.normalizeBase("  https://h/v1  "), "https://h/v1", "surrounding whitespace trimmed");
eq(api.normalizeBase("http://10.0.0.5:8000/v1"), "http://10.0.0.5:8000/v1", "http + port preserved");

// ---------------------------------------------------------------- body strip

{
  const body = {
    messages: [{ role: "user", content: "hi" }], temperature: 0.8, top_p: 0.95,
    max_tokens: 4096, seed: 7, reasoning_effort: "none", stream: false,
    ban_regex: ["x"], ban_slop: ["delve"], response_prefix: "p", reasoning_budget_tokens: 10,
    min_tokens: 5, logprobs: true, top_logprobs: 3,
  };
  const out = api.bnetBody(body, "my-model");
  eq(out.model, "my-model", "model injected");
  ok(out.messages && out.temperature === 0.8 && out.max_tokens === 4096 && out.top_p === 0.95, "standard fields kept");
  ok(out.seed === 7 && out.reasoning_effort === "none", "seed + reasoning_effort kept");
  for (const k of ["ban_regex", "ban_slop", "response_prefix", "reasoning_budget_tokens", "min_tokens", "logprobs", "top_logprobs"]) {
    ok(!(k in out), `fork-only field stripped: ${k}`);
  }
  // keepFork: a detected TabbyAPI fork endpoint keeps its native fields.
  const kept = api.bnetBody(body, "my-model", true);
  eq(kept.model, "my-model", "keepFork model injected");
  for (const k of ["ban_regex", "ban_slop", "response_prefix", "reasoning_budget_tokens", "min_tokens", "logprobs", "top_logprobs"]) {
    ok(k in kept, `keepFork retains: ${k}`);
  }
  ok(kept.temperature === 0.8 && kept.seed === 7, "keepFork standard fields kept");
  const stripped = api.bnetBody(body, "my-model", false);
  ok(!("ban_regex" in stripped), "keepFork=false still strips");
}

// ---------------------------------------------------------------- fetch mock

const calls = [];
let nextResponse = null;
function mockFetch(url, opts = {}) {
  calls.push({ url, opts });
  const r = nextResponse || { status: 200, json: { ok: true } };
  const headers = { "Content-Type": "application/json", ...(r.headers || {}) };
  const bodyStr = r.sse != null ? r.sse : JSON.stringify(r.json);
  return Promise.resolve(new Response(bodyStr, { status: r.status, headers }));
}
const realFetch = globalThis.fetch;
globalThis.fetch = mockFetch;
const last = () => calls[calls.length - 1];
const bodyOf = (c) => JSON.parse(c.opts.body);

// extChatOnce against a custom base
{
  calls.length = 0;
  nextResponse = { status: 200, json: { choices: [{ message: { content: "hello" } }] } };
  const resp = await api.extChatOnce("https://my.host/v1", api.bnetBody({ messages: [], max_tokens: 100, ban_regex: ["x"] }, "m1"), "sk-test");
  const c = last();
  eq(c.url, "https://my.host/v1/chat/completions", "extChatOnce URL = base + /chat/completions");
  eq(c.opts.method, "POST", "extChatOnce POST");
  eq(c.opts.headers["Authorization"], "Bearer sk-test", "extChatOnce bearer key");
  eq(c.opts.headers["Content-Type"], "application/json", "extChatOnce content-type");
  eq(bodyOf(c).stream, false, "extChatOnce non-streaming");
  eq(bodyOf(c).model, "m1", "extChatOnce model");
  ok(!("ban_regex" in bodyOf(c)), "extChatOnce strips fork fields");
  ok(!("X-BeaverNet-Stream-Info" in c.opts.headers), "custom call has no BeaverNet headers");
  eq(resp.choices[0].message.content, "hello", "extChatOnce returns parsed json");
}

// extChatOnce error → ApiError with status
{
  calls.length = 0;
  nextResponse = { status: 401, json: { error: { message: "bad key" } } };
  let err = null;
  try { await api.extChatOnce("https://my.host/v1", { model: "m" }, "bad"); } catch (e) { err = e; }
  ok(err && err.status === 401, "extChatOnce 401 → ApiError.status 401");
}

// extModels with and without key
{
  calls.length = 0;
  nextResponse = { status: 200, json: { data: [{ id: "a" }, { id: "b" }] } };
  const list = await api.extModels("https://my.host/v1", "sk-test");
  eq(last().url, "https://my.host/v1/models", "extModels URL = base + /models");
  eq(last().opts.headers["Authorization"], "Bearer sk-test", "extModels sends key when present");
  eq(list.map((m) => m.id), ["a", "b"], "extModels returns data.data");
  calls.length = 0;
  await api.extModels("https://my.host/v1", "");
  ok(!("Authorization" in last().opts.headers), "extModels omits Authorization when keyless");
}

// extChatOnce with keepFork — fork fields reach the wire
{
  calls.length = 0;
  nextResponse = { status: 200, json: { choices: [{ message: { content: "ok" } }] } };
  await api.extChatOnce("https://my.host/v1", api.bnetBody({ messages: [], ban_regex: ["x"], reasoning_budget_tokens: 5, response_prefix: "p" }, "m1", true), "sk-test");
  const b = bodyOf(last());
  ok(Array.isArray(b.ban_regex) && b.reasoning_budget_tokens === 5 && b.response_prefix === "p", "extChatOnce keepFork sends fork fields");
}

// extWebInfo + isForkInfo — fork detection on a custom endpoint
{
  calls.length = 0;
  nextResponse = { status: 200, json: { page: { title: "x" }, model: { loaded: true }, api: { mcp: false } } };
  const info = await api.extWebInfo("https://my.host/v1");
  eq(last().url, "https://my.host/v1/web/info", "extWebInfo URL = base + /web/info");
  ok(api.isForkInfo(info), "fork shape detected (page+model+api)");
  ok(!api.isForkInfo(null), "null is not fork info");
  ok(!api.isForkInfo({}), "empty object is not fork info");
  ok(!api.isForkInfo({ page: {}, model: {} }), "missing api block is not fork info");
  ok(!api.isForkInfo({ data: [] }), "OAI-style body is not fork info");
  ok(!api.isForkInfo("nope"), "string is not fork info");
  calls.length = 0;
  nextResponse = { status: 404, json: { detail: "Not Found" } };
  let err = null;
  try { await api.extWebInfo("https://generic.host/v1"); } catch (e) { err = e; }
  ok(err && err.status === 404, "extWebInfo 404 → ApiError (generic server)");
}

// extChatStream custom (beaver=false) — no queue headers, parses SSE
{
  calls.length = 0;
  nextResponse = {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
    sse: 'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: {"choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":5}}\n\ndata: [DONE]\n\n',
  };
  let content = "";
  const cb = { onContent: (t) => { content += t; }, onQueue: () => { throw new Error("onQueue must not fire for custom"); } };
  const res = await api.extChatStream("https://my.host/v1", api.bnetBody({ messages: [] }, "m1"), "sk-test", cb, undefined, null, false);
  const c = last();
  eq(c.url, "https://my.host/v1/chat/completions", "extChatStream URL");
  eq(bodyOf(c).stream, true, "extChatStream streaming");
  ok(!("X-BeaverNet-Stream-Info" in c.opts.headers), "custom stream has no BeaverNet queue header");
  eq(content, "Hi", "custom stream parses content");
  eq(res.finishReason, "stop", "custom stream finish reason");
}

// BeaverNet wrappers still target BNET_BASE + queue headers
{
  calls.length = 0;
  nextResponse = { status: 200, json: { choices: [{ message: { content: "x" } }] } };
  await api.bnetChatOnce(api.bnetBody({ messages: [] }, "beaverlite"), "bn-key");
  eq(last().url, api.BNET_BASE + "/chat/completions", "bnetChatOnce targets BNET_BASE");
  calls.length = 0;
  nextResponse = { status: 200, headers: { "Content-Type": "text/event-stream" }, sse: "data: [DONE]\n\n" };
  await api.bnetChatStream(api.bnetBody({ messages: [] }, "beaverlite"), "bn-key", { onContent: () => {} }, undefined, "@pool");
  eq(last().url, api.BNET_BASE + "/chat/completions", "bnetChatStream targets BNET_BASE");
  eq(last().opts.headers["X-BeaverNet-Stream-Info"], "on", "bnet stream queue-info header");
  eq(last().opts.headers["X-BeaverNet-Prefer"], "@pool", "bnet stream prefer header");
  calls.length = 0;
  nextResponse = { status: 200, json: { data: [] } };
  await api.bnetModels("bn-key");
  eq(last().url, api.BNET_BASE + "/models", "bnetModels targets BNET_BASE");
}

globalThis.fetch = realFetch;
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
