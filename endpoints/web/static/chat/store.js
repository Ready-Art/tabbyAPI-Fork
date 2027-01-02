// Roleplay Chat — browser-local storage.
// Everything lives in IndexedDB, namespaced by SHA-256(api key). The server
// never stores chat content; a different key sees a different namespace.

import { randomSeedInt } from "./chargen.js?v=20270102b";

const DB_NAME = "rpchat";
const DB_VERSION = 2;
const STORES = ["chats", "characters", "books", "personas", "assets", "kv", "knowledge"];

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

// Pure-JS SHA-256 fallback. crypto.subtle is only available in secure contexts
// and can be restricted by strict privacy modes (Firefox RFP / private browsing);
// without a fallback, namespacing throws and the whole app fails to initialize.
const SHA256_K = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
function sha256HexPure(bytes) {
  const rotr = (x, n) => (x >>> n) | (x << (32 - n));
  let H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
  const l = bytes.length;
  const padded = Math.ceil((l + 9) / 64) * 64;
  const msg = new Uint8Array(padded);
  msg.set(bytes);
  msg[l] = 0x80;
  const bitLen = l * 8;
  const hi = Math.floor(bitLen / 0x100000000);
  const lo = bitLen >>> 0;
  msg[padded - 8] = (hi >>> 24) & 0xff; msg[padded - 7] = (hi >>> 16) & 0xff;
  msg[padded - 6] = (hi >>> 8) & 0xff; msg[padded - 5] = hi & 0xff;
  msg[padded - 4] = (lo >>> 24) & 0xff; msg[padded - 3] = (lo >>> 16) & 0xff;
  msg[padded - 2] = (lo >>> 8) & 0xff; msg[padded - 1] = lo & 0xff;
  const w = new Uint32Array(64);
  for (let off = 0; off < padded; off += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = ((msg[off + i * 4] << 24) | (msg[off + i * 4 + 1] << 16) | (msg[off + i * 4 + 2] << 8) | msg[off + i * 4 + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    H = [(H[0] + a) >>> 0, (H[1] + b) >>> 0, (H[2] + c) >>> 0, (H[3] + d) >>> 0,
         (H[4] + e) >>> 0, (H[5] + f) >>> 0, (H[6] + g) >>> 0, (H[7] + h) >>> 0];
  }
  return H.map((x) => x.toString(16).padStart(8, "0")).join("");
}

export async function sha256hex(text) {
  const bytes = new TextEncoder().encode(text);
  try {
    if (typeof crypto !== "undefined" && crypto.subtle && crypto.subtle.digest) {
      const buf = await crypto.subtle.digest("SHA-256", bytes);
      return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, "0")).join("");
    }
  } catch { /* restricted (insecure origin / strict privacy) — use pure-JS */ }
  return sha256HexPure(bytes);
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

// Storage writes are guarded: strict privacy modes (Firefox private browsing /
// resistFingerprinting / blocked storage) can throw a DOMException on access.
// Persistence is best-effort — the app must still work in-memory without it.
export function rememberKey(label, key, ns) {
  try {
    const list = rememberedKeys().filter((k) => k.ns !== ns);
    list.push({ label: label || "key", key, ns });
    localStorage.setItem(LS_KEYS, JSON.stringify(list));
  } catch { /* storage blocked */ }
}

export function forgetKey(ns) {
  try { localStorage.setItem(LS_KEYS, JSON.stringify(rememberedKeys().filter((k) => k.ns !== ns))); }
  catch { /* storage blocked */ }
}

export function setSessionKey(label, key, ns) {
  try { sessionStorage.setItem(SS_KEY, JSON.stringify({ label, key, ns })); }
  catch { /* storage blocked */ }
}

// Public BeaverNet-only session (no TabbyAPI key). bnKey may be empty (anonymous).
export function setSessionBnet(bnKey, ns) {
  try { sessionStorage.setItem(SS_KEY, JSON.stringify({ bnetOnly: true, bnKey: bnKey || "", ns, label: "BeaverNet" })); }
  catch { /* storage blocked */ }
}

// Custom-API-only session: browser-direct login to a user-supplied server
// (URL + key). No same-origin TabbyAPI key exists in this mode.
export function setSessionCustom(url, key, model, ns) {
  try { sessionStorage.setItem(SS_KEY, JSON.stringify({ customOnly: true, cuUrl: url, cuKey: key || "", cuModel: model || "", ns, label: "Custom API" })); }
  catch { /* storage blocked */ }
}

// Encrypted-sync session FLAG (no passphrase — it is re-entered each session).
// syncUrl "" = same-origin (built-in); else the remote TabbyAPI URL. The API
// key rides along exactly as in the local/custom session modes.
export function setSessionSync(url, key, ns, label, model) {
  try { sessionStorage.setItem(SS_KEY, JSON.stringify({ syncActive: true, syncUrl: url || "", key: key || "", ns, label: label || "Encrypted sync", model: model || "" })); }
  catch { /* storage blocked */ }
}

// Remembered custom servers (localStorage, explicit opt-in) — separate from
// the local-key vault because they carry a URL + model alongside the key.
const LS_CUSTOMS = "rpchat.customs.v1";

export function rememberedCustoms() {
  try { return JSON.parse(localStorage.getItem(LS_CUSTOMS) || "[]"); }
  catch { return []; }
}

export function rememberCustom(label, url, key, model, ns) {
  try {
    const list = rememberedCustoms().filter((c) => c.ns !== ns);
    list.push({ label: label || url, url, key, model: model || "", ns });
    localStorage.setItem(LS_CUSTOMS, JSON.stringify(list));
  } catch { /* storage blocked */ }
}

export function forgetCustom(ns) {
  try { localStorage.setItem(LS_CUSTOMS, JSON.stringify(rememberedCustoms().filter((c) => c.ns !== ns))); }
  catch { /* storage blocked */ }
}

export function sessionKey() {
  try {
    return JSON.parse(sessionStorage.getItem(SS_KEY) || "null");
  } catch {
    return null;
  }
}

export function clearSessionKey() {
  try { sessionStorage.removeItem(SS_KEY); }
  catch { /* storage blocked */ }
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

export async function exportBundle(ns, { includeAssets = false, chatId = null, includePrefs = false } = {}) {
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
    knowledge: await grab("knowledge"),
  };
  if (includeAssets) {
    const assets = await allByNs("assets", ns);
    bundle.assets = [];
    for (const a of assets) {
      if (!a.blob) continue;
      bundle.assets.push({ ...a, blob: undefined, dataUrl: await blobToDataUrl(a.blob) });
    }
  }
  // Global full-state backup: per-user prefs (sampler presets, BeaverNet config,
  // active chat). Stored as {name, value} so they restore into any namespace.
  // The server API key vault is NEVER exported (keys stay on this origin).
  if (includePrefs && !chatId) {
    bundle.prefs = (await allByNs("kv", ns)).map((r) => ({ name: r.id.slice(ns.length + 1), value: r.value }));
  }
  return bundle;
}

// Erase every record in this namespace across all content stores (used by a
// full-state REPLACE restore). The key vault (localStorage/session) is untouched.
export async function clearNs(ns) {
  const db = await openDB();
  for (const store of STORES) {
    await new Promise((resolve, reject) => {
      const t = db.transaction(store, "readwrite");
      const idx = t.objectStore(store).index("ns");
      const req = idx.getAllKeys(ns);
      req.onsuccess = () => { for (const k of req.result || []) t.objectStore(store).delete(k); };
      t.oncomplete = () => resolve();
      t.onerror = () => reject(t.error);
      t.onabort = () => reject(t.error || new Error("transaction aborted"));
    });
  }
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

export async function importBundle(ns, raw, { replace = false } = {}) {
  if (typeof raw === "string") {
    if (raw.length > 200 * 1024 * 1024) throw new Error("Bundle too large (200 MB cap).");
    raw = JSON.parse(raw);
  }
  raw = sanitize(raw);
  if (!raw || raw.rpchat !== BUNDLE_VERSION) throw new Error("Not a Roleplay Chat bundle (version mismatch).");
  // A full-state REPLACE restore erases the current namespace first (the caller
  // confirms this explicitly). Merge (default) adds alongside existing data.
  if (replace) await clearNs(ns);
  const counts = { chats: 0, characters: 0, books: 0, personas: 0, knowledge: 0, assets: 0, prefs: 0 };
  const idMap = new Map();
  const remap = (id) => {
    if (typeof id !== "string" || !id) return id;
    if (!idMap.has(id)) idMap.set(id, uid());
    return idMap.get(id);
  };
  for (const store of ["characters", "books", "personas", "knowledge", "chats"]) {
    for (const rec of raw[store] || []) {
      if (!rec || typeof rec !== "object") continue;
      const copy = { ...rec, id: remap(rec.id), ns };
      if (store === "characters" && rec.lorebookId) copy.lorebookId = remap(rec.lorebookId);
      if (store === "chats") {
        copy.characterIds = (copy.characterIds || []).map(remap);
        if (copy.charJoinReply && typeof copy.charJoinReply === "object") {
          copy.charJoinReply = Object.fromEntries(
            Object.entries(copy.charJoinReply).map(([id, n]) => [remap(id), n]));
        }
        copy.personaId = copy.personaId ? remap(copy.personaId) : null;
        copy.bookIds = (copy.bookIds || []).map(remap);
        copy.knowledgeIds = (copy.knowledgeIds || []).map(remap);
        if (copy.parentId) copy.parentId = remap(copy.parentId);
        if (copy.backgroundAsset) copy.backgroundAsset = remap(copy.backgroundAsset);
        // Lore activation uids are "bookId:entryId" — remap the book prefix so
        // already-activated entries stay activated (entry ids are kept as-is).
        copy.activated = (copy.activated || []).map((u) => {
          const i = String(u).indexOf(":");
          return i > 0 ? remap(String(u).slice(0, i)) + String(u).slice(i) : u;
        });
        for (const m of copy.messages || []) {
          if (m && m.id) m.id = remap(m.id);
          if (m && m.sceneImage) m.sceneImage = remap(m.sceneImage);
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
  for (const p of raw.prefs || []) {
    if (!p || typeof p.name !== "string" || !p.name) continue;
    let value = p.value;
    if ((p.name === "activeChat" || p.name === "activeChatAssistant") && value) value = remap(value);
    await put("kv", { id: ns + ":" + p.name, ns, value });
    counts.prefs++;
  }
  return counts;
}

// ---------------------------------------------------------------- knowledge export/import

// Portable knowledge library: ONE self-contained JSON file carrying both the
// ORIGINAL content (text / files) and the EMBEDDED version (chunks + vectors +
// embedModel), so importing on another browser never re-embeds when the same
// embedding model is loaded. Export is per-mode (roleplay and coding libraries
// stay separate); import targets the active library.
export async function exportKnowledge(ns, mode) {
  const docs = (await allByNs("knowledge", ns)).filter((d) => (d.mode || "roleplay") === mode);
  return { rpchatKnowledge: 1, mode, exportedAt: new Date().toISOString(), docs };
}

export async function importKnowledge(ns, raw, mode) {
  if (typeof raw === "string") {
    if (raw.length > 200 * 1024 * 1024) throw new Error("Knowledge bundle too large (200 MB cap).");
    raw = JSON.parse(raw);
  }
  raw = sanitize(raw);
  if (!raw || raw.rpchatKnowledge !== 1 || !Array.isArray(raw.docs)) {
    throw new Error("Not a Roleplay Chat knowledge bundle.");
  }
  const targetMode = mode === "assistant" ? "assistant" : "roleplay";
  let count = 0;
  for (const rec of raw.docs) {
    if (!rec || typeof rec !== "object") continue;
    // Fresh id (merge alongside existing docs); keep original content AND the
    // cached vectors verbatim so retrieval skips re-embedding.
    const copy = {
      ...rec,
      id: uid(),
      ns,
      mode: targetMode,
      chunks: Array.isArray(rec.chunks) ? rec.chunks : [],
      embedModel: typeof rec.embedModel === "string" ? rec.embedModel : "",
      createdAt: rec.createdAt || Date.now(),
      updatedAt: Date.now(),
    };
    await put("knowledge", copy);
    count++;
  }
  return count;
}

// ---------------------------------------------------------------- defaults

export function defaultSamplers() {
  // New-chat defaults; cleared fields fall back to the server's defaults.
  return {
    temperature: 1.0,
    top_k: 64,
    top_p: 0.95,
    min_p: 0.05,
    frequency_penalty: 0,
    presence_penalty: 0,
    // DRY anti-repetition ON by default (user 2026-12-30): Muse/Amuse recycle
    // static-scene phrases at temp 1.0 (late-onset verbatim repetition). DRY
    // penalizes extending an already-seen n-gram; full MTP speed since exl2
    // dc5e96e. Set dry_multiplier 0 to disable.
    dry_multiplier: 0.8,
    dry_base: 1.75,
    dry_allowed_length: 2,
    dry_range: 2048,
  };
}

export function defaultChatSettings() {
  return {
    samplers: defaultSamplers(),
    seed: null, // null = none provided; newChatRecord draws a random seed at creation
    maxTokens: 0, // 0 = server default; app.js sets 12800 at creation when the key supports it
    stop: [],
    banRegex: [],
    banPresets: [], // opt-in preset rule ids (presets.js); OFF by default
    slopList: [], // slop words/phrases (one per line) sent as ban_slop; OFF when empty
    slopPreset: false, // opt-in: merge the curated common-slop list (presets.js)
    displayRules: [],
    plainAsterisks: false, // opt-in, DISPLAY-ONLY: render *narration* as plain text (Rules tab)
    reasoningEffort: "medium",
    enableThinking: true, // off sends chat_template_kwargs.enable_thinking=false (stops the
                          // server force-opening the thought channel; Muse aliases effort none->low)
    reasoningBudget: 0,
    logprobs: false,
    topLogprobs: 3,
    // OFF by default (user 2026-12-26): dynamic emotion tags were observed to
    // invalidate the KV/prompt cache. Opt-in via the Cast tab.
    emotions: false,
    replyAs: "auto",
    loreScanDepth: 4,
    loreSemantic: false,
    loreRerank: false,
    loreThreshold: 0.6,
    loreBudget: 25000,
    kbSemantic: true,     // knowledge base: semantic retrieval for non-fullContext docs
    kbRerank: false,
    kbThreshold: 0.5,
    kbTopK: 4,
    kbBudget: 2000,
    compactEnabled: false, // user-enabled opt-in (roleplay only); OFF = story continuation offered instead
    compactThreshold: 0.85,
    compactKeep: 8,
    choicesEnabled: false, // opt-in: offer 4 clickable next-action choices after each roleplay reply
    ttsEnabled: false,
    ttsAuto: false,
    ttsNarratorVoice: "",
    ttsSpeed: 1.0,
    imgModel: "",
    imgSteps: 8,
    imgStyle: "lineart", // line art (default) | illustration (color)
    imgAutoScene: false,
    imgAutoSceneEvery: 10,
    imgReplyScene: false, // scene image on every reply, started before the reply text
    sceneCast: null, // null = defaults (OFF); cast.js defaultSceneCast()
    personaBreakthroughTurn: 2, // assistant reply the inner persona surfaces from (persona.js)
    dice: null, // null = defaults (d20, DC 15, auto-roll OFF); dice.js diceSettings()
  };
}

export function defaultAssistantSettings() {
  return {
    samplers: defaultSamplers(),
    maxTokens: 0, // 0 = server default; app.js sets 12800 when the key supports it
    stop: [],
    banRegex: [],
    banPresets: [],
    slopList: [],
    slopPreset: false,
    displayRules: [],
    plainAsterisks: false, // opt-in, DISPLAY-ONLY: render *narration* as plain text (Rules tab)
    reasoningEffort: "medium",
    enableThinking: true, // off sends chat_template_kwargs.enable_thinking=false (stops the
                          // server force-opening the thought channel; Muse aliases effort none->low)
    reasoningBudget: 0,
    logprobs: false,
    topLogprobs: 3,
    useTools: true,
    toolRounds: 8,
    toolImagesToModel: false, // opt-in: tool-result images enter the prompt (vision)
    macrosEnabled: false, // opt-in: expand {{…}} template macros in assistant messages/system
    kbSemantic: true,     // knowledge base (coding library): semantic retrieval
    kbRerank: false,
    kbThreshold: 0.5,
    kbTopK: 4,
    kbBudget: 2000,
    compactThreshold: 0.85,
    compactKeep: 8,
  };
}

// Assistant-mode chat (general questions + agentic tool use). Lives in the
// same "chats" store; mode separates the two sidebar lists. No characters /
// books / personas / cast — just a system prompt, settings and messages.
export function newAssistantChatRecord(ns, fields) {
  const now = Date.now();
  return {
    id: uid(),
    ns,
    mode: "assistant",
    title: fields.title || "New assistant chat",
    createdAt: now,
    updatedAt: now,
    systemPrompt: fields.systemPrompt || "",
    tags: Array.isArray(fields.tags) ? fields.tags : [],
    settings: { ...defaultAssistantSettings(), ...(fields.settings || {}) },
    knowledgeIds: fields.knowledgeIds || [],
    messages: [],
    calib: 0,
    lastCompactTs: 0,
    lastCompactTokens: 0,
    turnsSinceCompact: 0,
  };
}

// Agentic-mode defaults: the assistant agentic settings plus subagent control.
// useSubagents gates the delegate tools injected by enabled subagents.
export function defaultAgenticSettings() {
  return { ...defaultAssistantSettings(), useSubagents: true, subagentRounds: 6 };
}

// Agentic-mode chat — a dedicated workspace for tool-using agent runs with
// delegatable subagents. Same "chats" store; mode "agentic" separates its
// sidebar list from roleplay and assistant.
export function newAgenticChatRecord(ns, fields) {
  const now = Date.now();
  return {
    id: uid(),
    ns,
    mode: "agentic",
    title: fields.title || "New agent run",
    createdAt: now,
    updatedAt: now,
    systemPrompt: fields.systemPrompt || "",
    tags: Array.isArray(fields.tags) ? fields.tags : [],
    settings: { ...defaultAgenticSettings(), ...(fields.settings || {}) },
    knowledgeIds: fields.knowledgeIds || [],
    messages: [],
    calib: 0,
    lastCompactTs: 0,
    lastCompactTokens: 0,
    turnsSinceCompact: 0,
  };
}

// User-defined quick macro (per-user browser kv pref "macros"). Invoked as
// /name in the composer; its body is expanded through the template engine and
// sent as the user message. name is a command-style identifier (no slash).
export function newMacroRecord(fields) {
  return {
    id: uid(),
    name: String(fields.name || "").trim().replace(/^\/+/, ""),
    body: String(fields.body || ""),
    createdAt: Date.now(),
  };
}

export function newChatRecord(ns, fields) {
  const now = Date.now();
  const settings = { ...defaultChatSettings(), ...(fields.settings || {}) };
  // A new chat starts with a seed: the one provided at creation, else a fresh
  // random draw. Every roleplay reply in the chat sends it (buildRequest).
  if (settings.seed === null || settings.seed === undefined || settings.seed === "") {
    settings.seed = randomSeedInt();
  }
  return {
    id: uid(),
    ns,
    mode: "roleplay",
    title: fields.title || "New chat",
    // Story-continuation sub-chat: the chat this one continues (sidebar
    // indents it under the parent). null = top-level chat.
    parentId: fields.parentId || null,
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
    knowledgeIds: fields.knowledgeIds || [],
    universe: fields.universe || "",
    // Scenario-builder world details: { genre, tone, timeline:[{when,event,impact}],
    // factions:[{name,kind,goal,methods,leader,relations,secret}] }. null = none.
    world: fields.world || null,
    // Optional point-buy CYOA: { sheet:{premise,origins,difficulties,powers,
    // perks,complications}, picks:{origin,difficulty,powers,perks,complications} }. null = none.
    cyoa: fields.cyoa || null,
    // Optional Chaos Gacha pull: { cards:[{slot,name,tier,description,genre?,tone?}],
    // advantage, pulledAt }. Locked at creation. null = none.
    gacha: fields.gacha || null,
    // Optional RPG sheet: { enabled, stats, quests, inventory, npcs, log }. null = off.
    rpg: fields.rpg || null,
    // Optional higher-power patron: { enabled, name, nature, every, quests }.
    // Issued quests live on the RPG sheet (source:"patron") when RPG is on. null = off.
    patron: fields.patron || null,
    // Optional Isekai mode: { enabled, world, power, powerRevealed, revealMoment,
    // amnesia, chaosChance, identity, goal }. null = off. Health/inventory
    // bookkeeping composes with the RPG sheet (isekai.js defaultIsekaiRpg).
    isekai: fields.isekai || null,
    // Optional Gamer/System mode: { enabled, systemName, tone, privateHud,
    // skills, level, pendingAnnounce, log }. null = off. Progression composes
    // with the RPG sheet (gamer.js defaultGamerRpg / mergeGamerStats).
    gamer: fields.gamer || null,
    // Optional reputation tracker: { enabled, tracks:[{id,name,kind,score,note}],
    // log }. null = off. Standalone — composes with every other layer; changes
    // ride the shared bookkeeping pass (reputation.js).
    reputation: fields.reputation || null,
    narrationMode: fields.narrationMode !== false,
    narrationPrompt: fields.narrationPrompt || "",
    systemOverride: "",
    topSystem: fields.topSystem || "",
    tags: Array.isArray(fields.tags) ? fields.tags : [],
    settings,
    messages: [],
    activated: [],
    emotions: {},
    cast: null, // Scene Cast runtime state (plan/states/events), cast.js
    castDismissed: [], // names removed from the cast while auto-tracking is on (blocked from re-detection)
    backgroundAsset: null,
    calib: 0,
    lastCompactTs: 0,
    lastCompactTokens: 0,
    turnsSinceCompact: 0,
  };
}

// Knowledge-base document (both modes). mode separates the roleplay and
// coding/assistant libraries — a document belongs to exactly one. kind "file"
// carries text; kind "directory" carries files:[{path,text}]. fullContext=true
// injects the whole document into the system prompt every turn; false uses
// semantic retrieval (chunks + cached vectors, knowledge.js). Local upload only.
export function newKnowledgeRecord(ns, fields) {
  const now = Date.now();
  const kind = fields.kind === "directory" ? "directory" : "file";
  const files = kind === "directory"
    ? (fields.files || []).map((f) => ({ path: String(f.path || ""), text: String(f.text || "") }))
    : [];
  const text = kind === "file" ? String(fields.text || "") : "";
  return {
    id: uid(),
    ns,
    mode: fields.mode === "assistant" ? "assistant" : "roleplay",
    name: fields.name || (kind === "directory" ? "New directory" : "New document"),
    kind,
    fullContext: !!fields.fullContext,
    text,
    files,
    chunks: [],       // [{path, text, vector}] — embedded lazily, cached here
    embedModel: "",   // embedding model id that produced the vectors
    createdAt: now,
    updatedAt: now,
  };
}
