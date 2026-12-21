// Custom-API-only login guards (Roleplay Chat /chat) — pure Node with a
// minimal storage shim, exercising the REAL store.js session + remembered-
// server vault: custom session round-trip, namespace separation from local
// keys and BeaverNet sessions, remember/forget, guarded writes.
// Run: node tests/test_custom_login.mjs

class MemStorage {
  constructor() { this.m = new Map(); }
  getItem(k) { return this.m.has(k) ? this.m.get(k) : null; }
  setItem(k, v) { this.m.set(k, String(v)); }
  removeItem(k) { this.m.delete(k); }
}
globalThis.localStorage = new MemStorage();
globalThis.sessionStorage = new MemStorage();

const store = await import("../endpoints/web/static/chat/store.js");

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), label + ` (got ${JSON.stringify(a)})`); }

// ---------------------------------------------------------------- session

store.setSessionCustom("https://h/v1", "sk-1", "model-a", "nsC");
{
  const s = store.sessionKey();
  ok(s && s.customOnly === true, "custom session flagged customOnly");
  eq(s.cuUrl, "https://h/v1", "session stores normalized url");
  eq(s.cuKey, "sk-1", "session stores key");
  eq(s.cuModel, "model-a", "session stores model");
  eq(s.ns, "nsC", "session stores namespace");
  ok(!s.key && !s.bnetOnly, "custom session has no local key / bnet flag");
}

// empty key/model tolerated (keyless servers)
store.setSessionCustom("https://h/v1", "", "", "nsC2");
{
  const s = store.sessionKey();
  eq(s.cuKey, "", "empty key stored as empty string");
  eq(s.cuModel, "", "empty model stored as empty string");
}

// custom session replaces a local-key session (single slot)
store.setSessionKey("label", "sk-local", "nsL");
ok(store.sessionKey().key === "sk-local", "local session set");
store.setSessionCustom("https://h/v1", "sk-1", "m", "nsC");
ok(store.sessionKey().customOnly === true && !store.sessionKey().key, "custom session replaces local session");

// bnet session replaces custom (mutual exclusion at the session layer)
store.setSessionBnet("bn-x", "nsB");
ok(store.sessionKey().bnetOnly === true && !store.sessionKey().customOnly, "bnet session replaces custom session");

store.clearSessionKey();
eq(store.sessionKey(), null, "clearSessionKey clears custom session");

// ---------------------------------------------------------------- remembered servers

eq(store.rememberedCustoms(), [], "no remembered servers initially");
store.rememberCustom("My fork", "https://h/v1", "sk-1", "model-a", "nsC");
store.rememberCustom("Other", "https://o/v1", "sk-2", "", "nsO");
{
  const list = store.rememberedCustoms();
  eq(list.length, 2, "two remembered servers");
  eq(list[0].label, "My fork", "label stored");
  eq(list[0].url, "https://h/v1", "url stored");
  eq(list[0].key, "sk-1", "key stored");
  eq(list[0].model, "model-a", "model stored");
}

// same ns replaces (no duplicates)
store.rememberCustom("Renamed", "https://h/v1", "sk-1b", "model-b", "nsC");
{
  const list = store.rememberedCustoms();
  eq(list.length, 2, "same-ns remember replaces, not appends");
  const c = list.find((x) => x.ns === "nsC");
  eq(c.label, "Renamed", "replaced label");
  eq(c.key, "sk-1b", "replaced key");
}

// label defaults to url
store.rememberCustom("", "https://d/v1", "k", "", "nsD");
eq(store.rememberedCustoms().find((x) => x.ns === "nsD").label, "https://d/v1", "empty label defaults to url");

store.forgetCustom("nsC");
{
  const list = store.rememberedCustoms();
  ok(!list.some((x) => x.ns === "nsC"), "forgetCustom removes the server");
  eq(list.length, 2, "other servers survive forget");
}

// separate from the local-key vault
store.rememberKey("local", "sk-local", "nsL");
eq(store.rememberedKeys().length, 1, "local vault unaffected by custom remembers");
ok(store.rememberedCustoms().every((c) => c.url), "custom vault entries all carry urls");
store.forgetKey("nsL");
eq(store.rememberedKeys(), [], "local forget works");
ok(store.rememberedCustoms().length === 2, "custom vault unaffected by local forget");

// ---------------------------------------------------------------- guarded writes

const throwing = { getItem() { throw new DOMException("blocked"); }, setItem() { throw new DOMException("blocked"); }, removeItem() { throw new DOMException("blocked"); } };
globalThis.localStorage = throwing;
globalThis.sessionStorage = throwing;
eq(store.rememberedCustoms(), [], "blocked localStorage → empty list, no throw");
store.rememberCustom("x", "https://h/v1", "k", "", "nsX"); // must not throw
store.forgetCustom("nsX"); // must not throw
store.setSessionCustom("https://h/v1", "k", "", "nsX"); // must not throw
eq(store.sessionKey(), null, "blocked sessionStorage → null session, no throw");
store.clearSessionKey(); // must not throw
ok(true, "guarded writes survive strict-privacy storage");

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);