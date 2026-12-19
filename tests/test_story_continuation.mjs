// Story continuation + opt-in compaction guards (Roleplay Chat /chat) — pure
// Node with a minimal IndexedDB shim, exercising the REAL store.js:
// compactEnabled defaults OFF for roleplay only (assistant untouched),
// newChatRecord parentId (sub-chat link), export/import round-trip of the
// continuation link (remapped ids, orphan fallback).
// Run: node tests/test_story_continuation.mjs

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
      for (const n of ["chats", "characters", "books", "personas", "assets", "kv"]) if (!db.stores.has(n)) db.createObjectStore(n);
      r.onupgradeneeded && r.onupgradeneeded();
      r.onsuccess && r.onsuccess();
    });
    return r;
  },
};

const store = await import("../endpoints/web/static/chat/store.js");

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- defaults

ok(store.defaultChatSettings().compactEnabled === false, "roleplay compaction defaults OFF (user-enabled)");
ok(!("compactEnabled" in store.defaultAssistantSettings()), "assistant settings untouched (no compactEnabled gate)");
ok(store.defaultChatSettings().compactKeep === 8, "keep-last-N default stays 8 (continuation carries the last 8)");

// ---------------------------------------------------------------- record shape

{
  const c = store.newChatRecord("ns", { title: "Top" });
  ok(c.parentId === null, "new chat parentId defaults null (top-level)");
  ok(c.settings.compactEnabled === false, "new chat compaction disabled by default");
  const sub = store.newChatRecord("ns", { title: "Top — continued", parentId: c.id });
  ok(sub.parentId === c.id, "sub-chat records the parent chat id");
  ok(sub.mode === "roleplay", "sub-chat stays roleplay mode");
  const on = store.newChatRecord("ns", { settings: { compactEnabled: true } });
  ok(on.settings.compactEnabled === true, "explicit compactEnabled=true survives the merge");
}

// ---------------------------------------------------------------- export/import round-trip

const NS = "nsX";
const parent = store.newChatRecord(NS, { title: "The Hangar", settings: { compactEnabled: false, seed: 777 } });
parent.messages = [
  { id: "m1", role: "user", kind: "normal", content: "hello" },
  { id: "m2", role: "assistant", kind: "normal", content: "hi" },
];
await store.put("chats", parent);
const child = store.newChatRecord(NS, { title: "The Hangar — continued", parentId: parent.id, settings: { seed: 777 } });
child.messages = [
  { id: "m3", role: "user", kind: "summary", content: "[Story summary so far]\nOnce upon a time…" },
  { id: "m4", role: "assistant", kind: "normal", content: "hi" },
];
await store.put("chats", child);

{
  const bundle = await store.exportBundle(NS, {});
  ok(bundle.chats.length === 2, "export carries both chats");
  const counts = await store.importBundle("nsY", bundle, {});
  ok(counts.chats === 2, "import restores both chats");
  const imported = await store.allByNs("chats", "nsY");
  const p2 = imported.find((c) => c.title === "The Hangar");
  const c2 = imported.find((c) => c.title === "The Hangar — continued");
  ok(p2 && c2, "both chats present after import");
  ok(p2.id !== parent.id && c2.id !== child.id, "ids remapped on import");
  ok(c2.parentId === p2.id, "parentId remapped to the imported parent's new id");
  ok(c2.messages[0].kind === "summary" && c2.messages[0].content.includes("[Story summary so far]"), "summary message survives the round-trip");
  ok(c2.settings.seed === 777, "continuation keeps the parent's seed");
  ok(p2.settings.compactEnabled === false, "compactEnabled flag survives the round-trip");
}

// Orphan link: a bundle with ONLY the sub-chat (single-chat export) — the
// parentId remaps to an id that is not among the imported chats, so the UI
// falls back to top-level rendering instead of losing the chat.
{
  const bundle = await store.exportBundle(NS, { chatId: child.id });
  ok(bundle.chats.length === 1, "single-chat export carries only the sub-chat");
  await store.importBundle("nsZ", bundle, {});
  const imported = await store.allByNs("chats", "nsZ");
  ok(imported.length === 1, "orphan sub-chat imported");
  ok(typeof imported[0].parentId === "string" && !imported.some((c) => c.id === imported[0].parentId),
    "orphan parentId points at no imported chat (top-level fallback)");
}

console.log(`test_story_continuation: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);