// Global backup/restore guards (Roleplay Chat /chat) — pure Node with a minimal
// IndexedDB shim, exercising the REAL store.js exportBundle/importBundle:
// full-state round-trip (chats/characters/books/personas/assets/prefs), every
// cross-reference remap (characterIds, personaId, bookIds, lorebookId,
// backgroundAsset, activated lore uids, charJoinReply, message ids, asset
// chatId/characterId, activeChat pref), merge vs replace, version guard,
// prototype-pollution sanitize. Run: node tests/test_global_backup.mjs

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
globalThis.FileReader = class {
  readAsDataURL(blob) {
    blob.arrayBuffer().then((buf) => {
      this.result = `data:${blob.type || "application/octet-stream"};base64,${Buffer.from(buf).toString("base64")}`;
      this.onload && this.onload();
    });
  }
};

const store = await import("../endpoints/web/static/chat/store.js");

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

const NS_A = "nsA", NS_B = "nsB";
const png = "data:image/png;base64," + Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]).toString("base64");

async function seed(ns) {
  await store.put("books", { id: "b1", ns, name: "World", scope: "world", characterId: null, entries: [{ id: "e1", keys: ["gold"], content: "The gold is safe." }] });
  await store.put("books", { id: "b2", ns, name: "C1 book", scope: "character", characterId: "c1", entries: [] });
  await store.put("characters", { id: "c1", ns, name: "Melody", description: "d", lorebookId: "b1", avatar: png, tags: [] });
  await store.put("personas", { id: "p1", ns, name: "Adama", description: "d" });
  await store.put("chats", {
    id: "ch1", ns, title: "The Hangar", characterIds: ["c1"], personaId: "p1", bookIds: ["b1"],
    charJoinReply: { c1: 0 }, backgroundAsset: "a1", activated: ["b1:e1"],
    messages: [{ id: "m1", role: "user", content: "hi" }, { id: "m2", role: "assistant", content: "hello" }],
    cast: { plan: { Melody: { enter: 0, exit: null } }, states: { Melody: "present" } },
    settings: { sceneCast: { enabled: true, autoTrack: true } }, emotions: {},
  });
  await store.put("assets", { id: "a1", ns, kind: "background", chatId: "ch1", characterId: null, blob: new Blob([Uint8Array.from([1, 2, 3])], { type: "image/png" }), createdAt: 1 });
  await store.put("assets", { id: "a2", ns, kind: "portrait", chatId: null, characterId: "c1", emotion: null, blob: new Blob([Uint8Array.from([4, 5, 6])], { type: "image/png" }), createdAt: 2 });
  await store.setPref(ns, "samplerPresets", { calm: { temperature: 0.5 } });
  await store.setPref(ns, "bnet", { enabled: true, key: "bn-test", model: "beaverlite", custom: "" });
  await store.setPref(ns, "activeChat", "ch1");
}

await seed(NS_A);

// ---------------------------------------------------------------- export full state
const bundle = await store.exportBundle(NS_A, { includeAssets: true, includePrefs: true });
ok(bundle.rpchat === store.BUNDLE_VERSION, "bundle version stamp");
ok(bundle.chats.length === 1 && bundle.characters.length === 1 && bundle.books.length === 2 && bundle.personas.length === 1, "export counts");
ok(bundle.assets.length === 2 && bundle.assets.every((a) => a.dataUrl && !a.blob), "assets exported as dataUrls, blobs stripped");
ok(bundle.prefs.length === 3, "prefs exported (samplerPresets, bnet, activeChat)");
ok(bundle.prefs.find((p) => p.name === "bnet").value.key === "bn-test", "bnet pref value preserved");
ok(!JSON.stringify(bundle).includes(NS_A) || bundle.chats[0].ns === NS_A, "export carries source ns (remapped on import)");

// ---------------------------------------------------------------- import into a fresh namespace (merge into empty)
const counts = await store.importBundle(NS_B, bundle);
ok(counts.chats === 1 && counts.characters === 1 && counts.books === 2 && counts.personas === 1 && counts.assets === 2 && counts.prefs === 3, "import counts incl prefs");

const chats = await store.allByNs("chats", NS_B);
const chars = await store.allByNs("characters", NS_B);
const books = await store.allByNs("books", NS_B);
const personas = await store.allByNs("personas", NS_B);
const assets = await store.allByNs("assets", NS_B);
const ch = chats[0], c = chars[0], p = personas[0];
const worldBook = books.find((b) => b.name === "World");
const charBook = books.find((b) => b.name === "C1 book");
const bg = assets.find((a) => a.kind === "background");
const portrait = assets.find((a) => a.kind === "portrait");

ok(ch.id !== "ch1" && c.id !== "c1" && p.id !== "p1", "ids remapped to fresh values");
ok(ch.ns === NS_B && c.ns === NS_B && bg.ns === NS_B, "records land in target namespace");
ok(ch.characterIds.length === 1 && ch.characterIds[0] === c.id, "chat.characterIds remapped to new character id");
ok(ch.personaId === p.id, "chat.personaId remapped");
ok(ch.bookIds.length === 1 && ch.bookIds[0] === worldBook.id, "chat.bookIds remapped");
ok(c.lorebookId === worldBook.id, "character.lorebookId remapped (was missing)");
ok(charBook.characterId === c.id, "book.characterId remapped");
ok(ch.backgroundAsset === bg.id, "chat.backgroundAsset remapped (was missing)");
ok(bg.chatId === ch.id, "asset.chatId remapped");
ok(portrait.characterId === c.id, "asset.characterId remapped");
ok(ch.activated.length === 1 && ch.activated[0] === worldBook.id + ":e1", "activated lore uid book-prefix remapped, entry id kept");
ok(Object.keys(ch.charJoinReply)[0] === c.id, "charJoinReply key remapped");
ok(ch.messages[0].id !== "m1" && ch.messages.length === 2, "message ids remapped, content kept");
ok(c.avatar === png, "inline character avatar dataUrl preserved");
ok(ch.cast.states.Melody === "present" && ch.settings.sceneCast.autoTrack === true, "cast runtime state + settings preserved");
ok(bg.blob instanceof Blob && new Uint8Array(await bg.blob.arrayBuffer()).join(",") === "1,2,3", "asset blob bytes round-trip");
ok((await store.getPref(NS_B, "activeChat")) === ch.id, "activeChat pref remapped to new chat id");
ok((await store.getPref(NS_B, "samplerPresets")).calm.temperature === 0.5, "samplerPresets pref restored");
ok((await store.getPref(NS_B, "bnet")).key === "bn-test", "bnet pref restored");

// ---------------------------------------------------------------- merge adds alongside (no overwrite)
const before = (await store.allByNs("chats", NS_A)).length;
await store.importBundle(NS_A, bundle); // merge into the SOURCE ns
ok((await store.allByNs("chats", NS_A)).length === before + 1, "merge adds a copy, original intact");
ok((await store.get("chats", "ch1")).title === "The Hangar", "original record untouched by merge");

// ---------------------------------------------------------------- replace erases then restores
await store.put("chats", { id: "extra", ns: NS_B, title: "Should be erased", messages: [] });
await store.put("characters", { id: "extra-c", ns: NS_B, name: "Extra" });
const rc = await store.importBundle(NS_B, bundle, { replace: true });
ok(rc.chats === 1 && rc.characters === 1, "replace restores bundle counts");
const bChats = await store.allByNs("chats", NS_B);
ok(bChats.length === 1 && bChats[0].title === "The Hangar", "replace erased pre-existing chat");
ok(!(await store.get("characters", "extra-c")), "replace erased pre-existing character");
ok((await store.allByNs("assets", NS_B)).length === 2, "replace restored assets");

// ---------------------------------------------------------------- guards
let threw = false;
try { await store.importBundle(NS_B, { rpchat: 999 }); } catch { threw = true; }
ok(threw, "version mismatch rejected");
threw = false;
try { await store.importBundle(NS_B, "not json"); } catch { threw = true; }
ok(threw, "invalid JSON rejected");
// prototype pollution stripped
const evil = JSON.parse('{"rpchat":1,"characters":[{"id":"x","name":"Evil","__proto__":{"polluted":true},"constructor":{"prototype":{"polluted":true}}}]}');
await store.importBundle("nsEvil", evil);
ok(({}).polluted === undefined, "sanitize blocks __proto__/constructor pollution");

console.log(`\nGlobal backup/restore: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
