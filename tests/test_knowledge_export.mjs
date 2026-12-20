// Knowledge export/import guards — IndexedDB shim exercising the REAL store.js
// exportKnowledge/importKnowledge. Proves: per-mode export, original content +
// embedded vectors both carried, import into the active library (mode forced,
// ids remapped), and that imported vectors skip re-embedding on the same model.
// Run: node tests/test_knowledge_export.mjs

// ---------------------------------------------------------------- IndexedDB shim
class FakeReq { constructor() { this.result = null; this.onsuccess = null; this.onerror = null; } }
const clone = (x) => (x === undefined ? undefined : structuredClone(x));
class FakeIndex {
  constructor(store) { this.store = store; }
  getAll(ns) { const r = new FakeReq(); r.result = [...this.store.records.values()].filter((x) => x.ns === ns).map(clone); queueMicrotask(() => r.onsuccess && r.onsuccess()); return r; }
  getAllKeys(ns) { const r = new FakeReq(); r.result = [...this.store.records.values()].filter((x) => x.ns === ns).map((x) => x.id); queueMicrotask(() => r.onsuccess && r.onsuccess()); return r; }
}
class FakeStore {
  constructor() { this.records = new Map(); }
  put(obj) { this.records.set(obj.id, clone(obj)); const r = new FakeReq(); r.result = obj.id; queueMicrotask(() => r.onsuccess && r.onsuccess()); return r; }
  get(id) { const r = new FakeReq(); r.result = clone(this.records.get(id)); queueMicrotask(() => r.onsuccess && r.onsuccess()); return r; }
  delete(id) { this.records.delete(id); const r = new FakeReq(); queueMicrotask(() => r.onsuccess && r.onsuccess()); return r; }
  index() { return new FakeIndex(this); }
}
class FakeTx {
  constructor(db, name) { this.db = db; this.name = name; this.oncomplete = null; this.onerror = null; this.onabort = null; queueMicrotask(() => this.oncomplete && this.oncomplete()); }
  objectStore(name) { return this.db.stores.get(name); }
}
class FakeDB {
  constructor() { this.stores = new Map(); this.objectStoreNames = { contains: (n) => this.stores.has(n) }; }
  createObjectStore(name) { const s = new FakeStore(); this.stores.set(name, s); return { createIndex() {} }; }
  transaction(name) { return new FakeTx(this, name); }
}
globalThis.indexedDB = {
  open() {
    const r = new FakeReq(); const db = new FakeDB(); r.result = db;
    queueMicrotask(() => {
      for (const n of ["chats", "characters", "books", "personas", "assets", "kv", "knowledge"]) if (!db.stores.has(n)) db.createObjectStore(n);
      r.onupgradeneeded && r.onupgradeneeded();
      r.onsuccess && r.onsuccess();
    });
    return r;
  },
};

const store = await import("../endpoints/web/static/chat/store.js");
const K = await import("../endpoints/web/static/chat/knowledge.js");

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const NS = "nsX";
const vec = [0.6, 0.8, 0.0];
const rpDoc = {
  id: "rp1", ns: NS, mode: "roleplay", name: "World Bible", kind: "file", fullContext: false,
  text: "alpha magic is forbidden. beta runes are permitted.", files: [],
  chunks: [{ path: "World Bible", text: "alpha magic is forbidden. beta runes are permitted.", vector: vec }],
  embedModel: "embed-A", createdAt: 1, updatedAt: 1,
};
const rpDir = {
  id: "rp2", ns: NS, mode: "roleplay", name: "Lore Dir", kind: "directory", fullContext: true,
  text: "", files: [{ path: "a.md", text: "gamma lore" }], chunks: [], embedModel: "", createdAt: 1, updatedAt: 1,
};
const codeDoc = {
  id: "cd1", ns: NS, mode: "assistant", name: "API Ref", kind: "file", fullContext: false,
  text: "alpha endpoint returns JSON.", files: [],
  chunks: [{ path: "API Ref", text: "alpha endpoint returns JSON.", vector: vec }],
  embedModel: "embed-A", createdAt: 1, updatedAt: 1,
};
await store.put("knowledge", rpDoc);
await store.put("knowledge", rpDir);
await store.put("knowledge", codeDoc);

// ---------------------------------------------------------------- export is per-mode + carries both versions
{
  const bundle = await store.exportKnowledge(NS, "roleplay");
  ok(bundle.rpchatKnowledge === 1 && bundle.mode === "roleplay", "export tags format + mode");
  ok(bundle.docs.length === 2, "roleplay export excludes the coding doc");
  const bible = bundle.docs.find((d) => d.name === "World Bible");
  ok(bible.text.includes("alpha magic"), "export carries ORIGINAL content");
  ok(Array.isArray(bible.chunks) && bible.chunks[0].vector[0] === 0.6, "export carries EMBEDDED vectors");
  ok(bible.embedModel === "embed-A", "export carries the embedding model id");
  const dir = bundle.docs.find((d) => d.name === "Lore Dir");
  ok(dir.kind === "directory" && dir.files[0].text === "gamma lore", "directory original files exported");
  const codeBundle = await store.exportKnowledge(NS, "assistant");
  ok(codeBundle.docs.length === 1 && codeBundle.docs[0].name === "API Ref", "coding export is separate");
}

// ---------------------------------------------------------------- import round-trip into a fresh namespace
{
  const bundle = await store.exportKnowledge(NS, "roleplay");
  const json = JSON.stringify(bundle);
  const NS2 = "nsY";
  const n = await store.importKnowledge(NS2, json, "roleplay");
  ok(n === 2, "import returns the document count");
  const rows = await store.allByNs("knowledge", NS2);
  ok(rows.length === 2, "imported docs land in the new namespace");
  ok(rows.every((r) => r.ns === NS2), "ns rewritten on import");
  ok(rows.every((r) => r.id !== "rp1" && r.id !== "rp2"), "ids remapped (merge alongside existing)");
  const bible = rows.find((r) => r.name === "World Bible");
  ok(bible.text.includes("alpha magic") && bible.chunks[0].vector[1] === 0.8, "import preserves content AND vectors");
  ok(bible.embedModel === "embed-A", "import preserves embed model");
}

// ---------------------------------------------------------------- import forces the active library mode
{
  const bundle = await store.exportKnowledge(NS, "roleplay");
  const n = await store.importKnowledge("nsZ", bundle, "assistant");
  const rows = await store.allByNs("knowledge", "nsZ");
  ok(n === 2 && rows.every((r) => r.mode === "assistant"), "import targets the active (coding) library, never leaks roleplay mode");
}

// ---------------------------------------------------------------- imported vectors skip re-embedding
{
  const bundle = await store.exportKnowledge(NS, "roleplay");
  await store.importKnowledge("nsW", bundle, "roleplay");
  const rows = await store.allByNs("knowledge", "nsW");
  const calls = { n: 0 };
  const embeddings = async (texts) => { calls.n += texts.length; return texts.map(() => vec); };
  const deps = { embeddings, put: async () => {} };
  const chat = { settings: { ...store.defaultChatSettings() } };
  const hits = await K.retrieveKB(chat, rows, "alpha magic", "embed-A", deps);
  ok(hits.length >= 1, "imported doc retrieves without re-embedding");
  ok(calls.n === 1, "only the QUERY is embedded — imported chunk vectors reused (no re-processing)");
  // a different embedding model DOES re-embed (correct invalidation)
  const calls2 = { n: 0 };
  const deps2 = { embeddings: async (t) => { calls2.n += t.length; return t.map(() => vec); }, put: async () => {} };
  await K.retrieveKB(chat, rows, "alpha magic", "embed-B", deps2);
  ok(calls2.n > 1, "different embedding model re-embeds chunks");
}

// ---------------------------------------------------------------- guards
{
  let threw = false;
  try { await store.importKnowledge("nsG", { rpchatKnowledge: 99, docs: [] }, "roleplay"); } catch { threw = true; }
  ok(threw, "wrong format version rejected");
  threw = false;
  try { await store.importKnowledge("nsG", "not json", "roleplay"); } catch { threw = true; }
  ok(threw, "invalid JSON rejected");
  // prototype-pollution sanitize
  const evil = JSON.parse('{"rpchatKnowledge":1,"docs":[{"name":"x","mode":"roleplay","kind":"file","text":"t","__proto__":{"polluted":true},"chunks":[]}]}');
  await store.importKnowledge("nsG", evil, "roleplay");
  ok({}.polluted === undefined, "prototype-pollution keys stripped");
  const rows = await store.allByNs("knowledge", "nsG");
  ok(rows.length === 1 && rows[0].name === "x", "sanitized doc still imports");
}

console.log(`test_knowledge_export: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);