// Roleplay Chat — browser-local storage.
// Everything lives in IndexedDB, namespaced by SHA-256(api key). The server
// never stores chat content; a different key sees a different namespace.

const DB_NAME = "rpchat";
const DB_VERSION = 1;
const STORES = ["chats", "characters", "books", "personas", "assets", "kv"];

let dbPromise = null;

export function openDB() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      for (const name of STORES) {
        if (!db.objectStoreNames.contains(name)) {
          const s = db.createObjectStore(name, { keyPath: "id" });
          s.createIndex("ns", "ns", { unique: false });
        }
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}

function tx(store, mode, fn) {
  return openDB().then(
    (db) =>
      new Promise((resolve, reject) => {
        const t = db.transaction(store, mode);
        const req = fn(t.objectStore(store));
        t.oncomplete = () => resolve(req ? req.result : undefined);
        t.onerror = () => reject(t.error);
        t.onabort = () => reject(t.error || new Error("transaction aborted"));
      })
  );
}

export const put = (store, obj) => tx(store, "readwrite", (s) => s.put(obj));
export const get = (store, id) => tx(store, "readonly", (s) => s.get(id));
export const del = (store, id) => tx(store, "readwrite", (s) => s.delete(id));

export function allByNs(store, ns) {
  return openDB().then(
    (db) =>
      new Promise((resolve, reject) => {
        const t = db.transaction(store, "readonly");
        const req = t.objectStore(store).index("ns").getAll(ns);
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      })
  );
}

export async function sha256hex(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export const uid = () =>
  (crypto.randomUUID ? crypto.randomUUID() : "id-" + Date.now() + "-" + Math.random().toString(36).slice(2, 10));

// ---------------------------------------------------------------- key vault
// Session keys: sessionStorage (gone when the tab closes). Remembered keys:
// localStorage, explicit opt-in. Keys never leave this origin.

const LS_KEYS = "rpchat.keys.v1";
const SS_KEY = "rpchat.session.v1";

export function rememberedKeys() {
  try {
    return JSON.parse(localStorage.getItem(LS_KEYS) || "[]");
  } catch {
    return [];
  }
}

export function rememberKey(label, key, ns) {
  const list = rememberedKeys().filter((k) => k.ns !== ns);
  list.push({ label: label || "key", key, ns });
  localStorage.setItem(LS_KEYS, JSON.stringify(list));
}

export function forgetKey(ns) {
  localStorage.setItem(LS_KEYS, JSON.stringify(rememberedKeys().filter((k) => k.ns !== ns)));
}

export function setSessionKey(label, key, ns) {
  sessionStorage.setItem(SS_KEY, JSON.stringify({ label, key, ns }));
}

// Public BeaverNet-only session (no TabbyAPI key). bnKey may be empty (anonymous).
export function setSessionBnet(bnKey, ns) {
  sessionStorage.setItem(SS_KEY, JSON.stringify({ bnetOnly: true, bnKey: bnKey || "", ns, label: "BeaverNet" }));
}

export function sessionKey() {
  try {
    return JSON.parse(sessionStorage.getItem(SS_KEY) || "null");
  } catch {
    return null;
  }
}

export function clearSessionKey() {
  sessionStorage.removeItem(SS_KEY);
}

// ---------------------------------------------------------------- kv prefs

export async function getPref(ns, name, fallback) {
  const rec = await get("kv", ns + ":" + name);
  return rec ? rec.value : fallback;
}

export async function setPref(ns, name, value) {
  await put("kv", { id: ns + ":" + name, ns, value });
}

// ---------------------------------------------------------------- assets

export async function putAsset(ns, asset) {
  await put("assets", { ...asset, ns });
}

export async function assetsFor(ns, filter) {
  const all = await allByNs("assets", ns);
  return all.filter((a) => Object.entries(filter).every(([k, v]) => a[k] === v));
}

export async function pruneAssets(ns, keepBytes) {
  // Quota relief: drop oldest generated images first.
  const all = (await allByNs("assets", ns)).sort((a, b) => a.createdAt - b.createdAt);
  let total = all.reduce((s, a) => s + (a.blob ? a.blob.size : 0), 0);
  const dropped = [];
  for (const a of all) {
    if (total <= keepBytes) break;
    total -= a.blob ? a.blob.size : 0;
    await del("assets", a.id);
    dropped.push(a.id);
  }
  return dropped;
}

// ---------------------------------------------------------------- export/import

export const BUNDLE_VERSION = 1;

export async function exportBundle(ns, { includeAssets = false, chatId = null } = {}) {
  const grab = async (store) => {
    const rows = await allByNs(store, ns);
    return chatId && store === "chats" ? rows.filter((c) => c.id === chatId) : rows;
  };
  const bundle = {
    rpchat: BUNDLE_VERSION,
    exportedAt: new Date().toISOString(),
    chats: await grab("chats"),
    characters: await grab("characters"),
    books: await grab("books"),
    personas: await grab("personas"),
  };
  if (includeAssets) {
    const assets = await allByNs("assets", ns);
    bundle.assets = [];
    for (const a of assets) {
      if (!a.blob) continue;
      bundle.assets.push({ ...a, blob: undefined, dataUrl: await blobToDataUrl(a.blob) });
    }
  }
  return bundle;
}

export function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(blob);
  });
}

export function dataUrlToBlob(dataUrl) {
  const [head, b64] = dataUrl.split(",", 2);
  const mime = (head.match(/data:([^;]+)/) || [])[1] || "application/octet-stream";
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

const DANGEROUS_KEYS = new Set(["__proto__", "constructor", "prototype"]);

function sanitize(value) {
  if (Array.isArray(value)) return value.map(sanitize);
  if (value && typeof value === "object") {
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      if (DANGEROUS_KEYS.has(k)) continue;
      out[k] = sanitize(v);
    }
    return out;
  }
  return value;
}

export async function importBundle(ns, raw) {
  if (typeof raw === "string") {
    if (raw.length > 200 * 1024 * 1024) throw new Error("Bundle too large (200 MB cap).");
    raw = JSON.parse(raw);
  }
  raw = sanitize(raw);
  if (!raw || raw.rpchat !== BUNDLE_VERSION) throw new Error("Not a Roleplay Chat bundle (version mismatch).");
  const counts = { chats: 0, characters: 0, books: 0, personas: 0, assets: 0 };
  const idMap = new Map();
  const remap = (id) => {
    if (typeof id !== "string" || !id) return id;
    if (!idMap.has(id)) idMap.set(id, uid());
    return idMap.get(id);
  };
  for (const store of ["characters", "books", "personas", "chats"]) {
    for (const rec of raw[store] || []) {
      if (!rec || typeof rec !== "object") continue;
      const copy = { ...rec, id: remap(rec.id), ns };
      if (store === "chats") {
        copy.characterIds = (copy.characterIds || []).map(remap);
        if (copy.charJoinReply && typeof copy.charJoinReply === "object") {
          copy.charJoinReply = Object.fromEntries(
            Object.entries(copy.charJoinReply).map(([id, n]) => [remap(id), n]));
        }
        copy.personaId = copy.personaId ? remap(copy.personaId) : null;
        copy.bookIds = (copy.bookIds || []).map(remap);
        for (const m of copy.messages || []) {
          if (m && m.id) m.id = remap(m.id);
        }
      }
      if (store === "books" && rec.characterId) copy.characterId = remap(rec.characterId);
      await put(store, copy);
      counts[store]++;
    }
  }
  for (const a of raw.assets || []) {
    if (!a || !a.dataUrl) continue;
    try {
      const blob = dataUrlToBlob(a.dataUrl);
      await put("assets", {
        ...a, id: remap(a.id), ns, blob, dataUrl: undefined,
        chatId: a.chatId ? remap(a.chatId) : null,
        characterId: a.characterId ? remap(a.characterId) : null,
      });
      counts.assets++;
    } catch { /* skip corrupt asset */ }
  }
  return counts;
}

// ---------------------------------------------------------------- defaults

export function defaultSamplers() {
  // New-chat defaults; cleared fields fall back to the server's defaults.
  return { temperature: 0.8, top_p: 0.95 };
}

export function defaultChatSettings() {
  return {
    samplers: defaultSamplers(),
    maxTokens: 0, // 0 = server default; app.js sets 4096 at creation when the key supports it
    stop: [],
    banRegex: [],
    displayRules: [],
    reasoningEffort: "medium",
    reasoningBudget: 0,
    logprobs: false,
    topLogprobs: 3,
    emotions: true,
    replyAs: "auto",
    loreScanDepth: 4,
    loreSemantic: false,
    loreRerank: false,
    loreThreshold: 0.6,
    loreBudget: 1500,
    compactThreshold: 0.85,
    compactKeep: 8,
    ttsEnabled: false,
    ttsAuto: false,
    ttsNarratorVoice: "",
    ttsSpeed: 1.0,
    imgModel: "",
    imgSteps: 8,
    imgAutoScene: false,
    imgAutoSceneEvery: 10,
    sceneCast: null, // null = defaults (OFF); cast.js defaultSceneCast()
    personaBreakthroughTurn: 2, // assistant reply the inner persona surfaces from (persona.js)
  };
}

export function newChatRecord(ns, fields) {
  const now = Date.now();
  return {
    id: uid(),
    ns,
    title: fields.title || "New chat",
    createdAt: now,
    updatedAt: now,
    characterIds: fields.characterIds || [],
    // Assistant-reply count at the moment each character entered THIS chat
    // (0 for the initial cast). Persona breakthrough counts a character's OWN
    // replies (global reply − join reply), so a character added late starts
    // outward-only until they reach the breakthrough turn themselves.
    charJoinReply: Object.fromEntries((fields.characterIds || []).map((id) => [id, 0])),
    personaId: fields.personaId || null,
    bookIds: fields.bookIds || [],
    universe: fields.universe || "",
    narrationMode: fields.narrationMode !== false,
    narrationPrompt: fields.narrationPrompt || "",
    systemOverride: "",
    settings: { ...defaultChatSettings(), ...(fields.settings || {}) },
    messages: [],
    activated: [],
    emotions: {},
    cast: null, // Scene Cast runtime state (plan/states/events), cast.js
    backgroundAsset: null,
    calib: 0,
    lastCompactTs: 0,
    lastCompactTokens: 0,
    turnsSinceCompact: 0,
  };
}
