// Optional E2EE server sync engine (post-quantum hybrid). A random DEK encrypts
// the full library + images (AES-256-GCM); the DEK is hybrid-wrapped under an
// Argon2id passphrase KEK and ML-KEM-1024 (crypto.js). A passphrase is mandatory.
// Auto-syncs to the tabby server's /v1/web/sync/* endpoints; the passphrase/keys
// live only in memory for the session and the server stores opaque ciphertext.
// Last-write-wins per record by updatedAt; deletes are tombstones. Pure helpers
// (resolveSync/redactPrefs/recordToken) are Node-tested in tests/test_sync.mjs.

import * as store from "./store.js?v=20270102b";
import * as C from "./crypto.js?v=20270102b";
import { syncApi } from "./api.js?v=20270102b";

export const SYNC_STORES = ["chats", "characters", "books", "personas", "knowledge", "assets"];
const PREFS_KEY = "prefs:prefs";

// Session-only runtime state (never persisted: the passphrase is re-entered
// each login). `state` survives in sessionStorage as a FLAG only (no secrets).
let key = null;            // CryptoKey
let ns = null;             // browser namespace (sha256(key)[:32])
let api = null;            // syncApi bound to the server base + API key
let timer = null;
let running = false;
let paused = false;
let busy = false;
let lastSync = 0;
let lastError = "";
let quotaFull = false;
let statusCb = null;
// Persisted sync bookkeeping (kv pref): baseline manifest + local tombstones +
// server manifest version + prefs content hash. No secrets.
let baseline = {};         // key -> {store,id,updatedAt,deleted}
let tombstones = {};       // key -> deletedAt (ms)
let serverVersion = 0;
let prefsHash = "";

export function recordToken(storeName, id) {
  // sha256(store:id)[:32] — opaque server filename (no content/structure leak).
  return store.sha256hex(storeName + ":" + id).then((h) => h.slice(0, 32));
}

export function recordVersion(rec) {
  return Number(rec.updatedAt || rec.createdAt || 0);
}

// Prefs to NEVER sync (carry credentials/keys or server-specific config).
const PREFS_DENY = new Set(["bnet", "custom", "mcpServers"]);
const PREFS_DENY_RE = /key|token|secret|password|credential/i;

export function redactPrefs(kvRows) {
  const out = [];
  for (const r of kvRows || []) {
    const name = String(r.id || r.name || "").split(":").pop();
    if (!name) continue;
    if (PREFS_DENY.has(name) || PREFS_DENY_RE.test(name)) continue;
    out.push({ name, value: r.value });
  }
  return out;
}

// Pure last-write-wins merge. baseline = last-synced manifest; serverRecs =
// decrypted server manifest; localRecs = current local record metadata
// (deleted:false); tombstones = key -> deletedAt for locally-deleted records.
// Returns the merged manifest + the actions to reconcile each side.
export function resolveSync(baseline, serverRecs, localRecs, tombstones) {
  const keys = new Set([
    ...Object.keys(baseline || {}),
    ...Object.keys(serverRecs || {}),
    ...Object.keys(localRecs || {}),
    ...Object.keys(tombstones || {}),
  ]);
  const merged = {}, pull = [], push = [], delRemote = [], delLocal = [];
  for (const k of keys) {
    const b = (baseline || {})[k] || null;
    const s = (serverRecs || {})[k] || null;
    let l = (localRecs || {})[k] ? { ...localRecs[k], deleted: false } : null;
    if (!l && (tombstones || {})[k] != null) {
      const ref = b || s;
      if (!ref) continue;
      l = { store: ref.store, id: ref.id, updatedAt: tombstones[k], deleted: true };
    }
    const cand = [];
    if (s) cand.push(s);
    if (l) cand.push(l);
    if (!cand.length) continue;
    // Highest updatedAt wins; a tie goes to local (push local edits).
    let winner = cand[0];
    for (const c of cand) {
      if (c.updatedAt > winner.updatedAt || (c.updatedAt === winner.updatedAt && c === l)) winner = c;
    }
    merged[k] = { store: winner.store, id: winner.id, updatedAt: winner.updatedAt, deleted: !!winner.deleted };
    const serverDiff = !s || s.updatedAt !== winner.updatedAt || !!s.deleted !== !!winner.deleted;
    const localDiff = !l || l.updatedAt !== winner.updatedAt || !!l.deleted !== !!winner.deleted;
    if (winner === l && serverDiff) {
      (winner.deleted ? delRemote : push).push(k);
    } else if (winner === s && localDiff) {
      (winner.deleted ? delLocal : pull).push(k);
    }
  }
  return { merged, pull, push, delRemote, delLocal };
}

// ---------------------------------------------------------------- local scan

async function localManifest() {
  const recs = {};
  for (const st of SYNC_STORES) {
    const rows = await store.allByNs(st, ns);
    for (const r of rows) {
      recs[st + ":" + r.id] = { store: st, id: r.id, updatedAt: recordVersion(r) };
    }
  }
  // Redacted prefs pseudo-record; version bumps only when content changes.
  const prefs = redactPrefs(await store.allByNs("kv", ns));
  const ph = await store.sha256hex(JSON.stringify(prefs));
  const base = baseline[PREFS_KEY];
  const changed = ph !== prefsHash;
  recs[PREFS_KEY] = {
    store: "prefs", id: "prefs",
    updatedAt: changed ? Date.now() : (base ? base.updatedAt : 0),
  };
  return { recs, prefs, ph };
}

async function readRecord(meta) {
  if (meta.store === "prefs") {
    const prefs = redactPrefs(await store.allByNs("kv", ns));
    return { prefs };
  }
  const rec = await store.get(meta.store, meta.id);
  if (!rec) return null;
  if (meta.store === "assets" && rec.blob) {
    return { ...rec, blob: undefined, dataUrl: await store.blobToDataUrl(rec.blob) };
  }
  return rec;
}

async function writeRecord(meta, obj) {
  if (meta.store === "prefs") {
    for (const p of obj.prefs || []) {
      if (!p || typeof p.name !== "string" || !p.name) continue;
      if (PREFS_DENY.has(p.name) || PREFS_DENY_RE.test(p.name)) continue;
      await store.put("kv", { id: ns + ":" + p.name, ns, value: p.value });
    }
    return;
  }
  if (meta.store === "assets") {
    if (!obj || !obj.dataUrl) return;
    const blob = store.dataUrlToBlob(obj.dataUrl);
    await store.put("assets", { ...obj, id: meta.id, ns, blob, dataUrl: undefined });
    return;
  }
  await store.put(meta.store, { ...obj, id: meta.id, ns });
}

// ---------------------------------------------------------------- sync cycle

async function loadState() {
  const s = (await store.getPref(ns, "syncState", null)) || {};
  baseline = s.baseline || {};
  tombstones = s.tombstones || {};
  serverVersion = s.serverVersion || 0;
  prefsHash = s.prefsHash || "";
}

async function saveState() {
  await store.setPref(ns, "syncState", { baseline, tombstones, serverVersion, prefsHash });
}

async function fetchServerManifest() {
  try {
    const m = await api.getManifest();
    const obj = await C.decryptObj(key, C.b64ToBytes(m.data));
    return { recs: obj.records || {}, version: m.version };
  } catch (e) {
    if (e.status === 404) return { recs: {}, version: 0 };
    throw e;
  }
}

async function cycle() {
  if (busy || paused || !key) return;
  busy = true;
  try {
    const server = await fetchServerManifest();
    const { recs: localRecs, prefs, ph } = await localManifest();
    // Detect local deletes (baseline records gone locally) -> tombstones.
    for (const k of Object.keys(baseline)) {
      if (!localRecs[k] && tombstones[k] == null && !baseline[k].deleted) {
        tombstones[k] = Date.now();
      }
    }
    const plan = resolveSync(baseline, server.recs, localRecs, tombstones);

    // Per-record fault tolerance: one bad record (a corrupt blob, a transient
    // IndexedDB/write error) must NOT abort the whole cycle. An all-or-nothing
    // loop that throws before the manifest/baseline publish leaves the baseline
    // stuck, so every later cycle re-hits the same record and aborts again —
    // records ordered after it (e.g. images) then never sync while earlier ones
    // (chats) already landed. Skip + log the bad record, sync the rest, and
    // advance the baseline for everything that succeeded; the skipped record is
    // retried next cycle.
    const failed = new Set();
    const noteFail = (k, e) => { failed.add(k); lastError = `Sync skipped a record (${k}): ${(e && e.message) || e}`; };

    // Pull server winners.
    for (const k of plan.pull) {
      const meta = plan.merged[k];
      try {
        const token = await recordToken(meta.store, meta.id);
        const blob = await api.getRec(token);
        const obj = await C.decryptObj(key, new Uint8Array(blob));
        await writeRecord(meta, obj);
      } catch (e) { noteFail(k, e); }
    }
    for (const k of plan.delLocal) {
      const meta = plan.merged[k];
      if (meta.store === "prefs") continue;
      try {
        await store.del(meta.store, meta.id);
        delete tombstones[k];
      } catch (e) { noteFail(k, e); }
    }

    // Push local winners (unless quota-full).
    if (!quotaFull) {
      for (const k of plan.push) {
        const meta = plan.merged[k];
        try {
          const obj = await readRecord(meta);
          if (!obj) continue;
          const token = await recordToken(meta.store, meta.id);
          const blob = await C.encryptObj(key, obj);
          await api.putRec(token, blob);
        } catch (e) {
          if (e.status === 507) { quotaFull = true; lastError = "Sync storage full — pushing paused."; break; }
          noteFail(k, e);
        }
      }
      for (const k of plan.delRemote) {
        const meta = plan.merged[k];
        try {
          const token = await recordToken(meta.store, meta.id);
          await api.deleteRec(token);
        } catch (e) { noteFail(k, e); }
      }
    }

    // Publish the merged manifest with optimistic concurrency. Records that
    // failed this cycle are held back (kept at their prior baseline state, or
    // omitted if new) so they are retried next cycle instead of being marked
    // synced or tombstoned away.
    const merged = {};
    for (const k of Object.keys(plan.merged)) {
      if (failed.has(k)) {
        if (baseline[k]) merged[k] = baseline[k];
        continue;
      }
      merged[k] = plan.merged[k];
    }
    const manifest = { v: 1, records: merged };
    const data = C.bytesToB64(await C.encryptObj(key, manifest));
    let res;
    try {
      res = await api.putManifest(data, server.version);
    } catch (e) {
      if (e.status === 409) { lastError = ""; return; } // another device wrote; retry next cycle
      throw e;
    }
    baseline = merged;
    serverVersion = res.version;
    // Clear tombstones the server now reflects as deleted.
    for (const k of Object.keys(tombstones)) {
      if (baseline[k] && baseline[k].deleted) delete tombstones[k];
    }
    prefsHash = ph;
    await saveState();
    lastSync = Date.now();
    lastError = quotaFull ? "Sync storage full — pushing paused." : "";
    if (statusCb) statusCb();
  } catch (e) {
    lastError = (e && e.message) || String(e);
    if (statusCb) statusCb();
  } finally {
    busy = false;
  }
}

// ---------------------------------------------------------------- public API

export function isActive() { return !!key; }
export function isPaused() { return paused; }
export function status() {
  return { active: !!key, paused, busy, lastSync, lastError, quotaFull, records: Object.keys(baseline).length };
}
export function onStatus(cb) { statusCb = cb; }

// Start sync after a successful encrypted-login. `apiClient` is a syncApi
// bound to the server + key; `namespace` is the browser ns.
export async function start(apiClient, namespace) {
  api = apiClient;
  ns = namespace;
  await loadState();
  paused = false;
  quotaFull = false;
  await cycle();
  if (timer) clearInterval(timer);
  timer = setInterval(cycle, 5000);
  running = true;
}

export async function syncNow() { await cycle(); }
export function pause() { paused = true; if (statusCb) statusCb(); }
export function resume() { paused = false; quotaFull = false; if (statusCb) statusCb(); cycle(); }

export function stop() {
  if (timer) clearInterval(timer);
  timer = null;
  running = false;
  key = null;
  api = null;
  paused = false;
  busy = false;
  baseline = {};
  tombstones = {};
  serverVersion = 0;
  prefsHash = "";
  lastError = "";
  quotaFull = false;
}

// Mandatory-passphrase hybrid unlock (post-quantum). Derives the Argon2id
// passphrase KEK, fetches/creates the public salt + the encrypted keyring, and
// recovers the random DEK that encrypts all records. A passphrase is REQUIRED —
// there is no passphrase-less mode, and everything but the public salt hits the
// server as ciphertext. Wrong passphrase -> GCM auth failure, no local data
// touched. First login creates the DEK + ML-KEM-1024 keypair + hybrid wraps.
export async function unlock(passphrase, apiClient) {
  if (!passphrase || !String(passphrase).trim()) {
    throw new Error("A passphrase is required for encrypted sync.");
  }
  if (!C.cryptoAvailable()) throw new Error("Encrypted sync needs a secure context (HTTPS or localhost).");
  const saltRes = await apiClient.getSalt();
  let salt;
  if (saltRes.salt) {
    salt = C.b64ToBytes(saltRes.salt);
  } else {
    salt = C.randomSalt();
    await apiClient.putSalt(C.bytesToB64(salt));
  }
  const kekPass = await C.deriveKey(passphrase, salt);
  const krRes = await apiClient.getKeyring();
  let dek;
  if (krRes.keyring) {
    // Existing keyring: decrypt under the passphrase KEK (GCM authenticates the
    // passphrase), then unwrap the DEK.
    let keyring;
    try {
      keyring = await C.decryptObj(kekPass, C.b64ToBytes(krRes.keyring));
    } catch (e) {
      if (e.status) throw e;
      throw new Error("Wrong passphrase (could not decrypt your sync keyring).");
    }
    try {
      dek = await C.unwrapKey(kekPass, C.b64ToBytes(keyring.wrap_pass));
    } catch (e) {
      if (e.status) throw e;
      throw new Error("Wrong passphrase (could not unwrap your sync key).");
    }
  } else {
    // First login: random DEK + ML-KEM-1024 keypair + hybrid wraps. The keyring
    // is encrypted under the passphrase KEK (its wrap_sk/wrap_kem are themselves
    // ciphertext); only public keys + wrapped blobs are inside.
    dek = C.generateDek();
    const kp = C.kemKeygen();
    const enc = C.kemEncaps(kp.publicKey);
    const kekKem = await C.importAesKey(await C.hkdfSha256(enc.sharedSecret, "readyart-sync-kem-kek"));
    const keyring = {
      v: 1,
      kdf: "argon2id", kdfParams: C.ARGON2,
      kem: C.KEM_NAME,
      kem_pk: C.bytesToB64(kp.publicKey),
      kem_ct: C.bytesToB64(enc.cipherText),
      wrap_pass: C.bytesToB64(await C.wrapKey(kekPass, dek)),
      wrap_kem: C.bytesToB64(await C.wrapKey(kekKem, dek)),
      wrap_sk: C.bytesToB64(await C.wrapKey(kekPass, kp.secretKey)),
    };
    await apiClient.putKeyring(C.bytesToB64(await C.encryptObj(kekPass, keyring)));
  }
  key = await C.importAesKey(dek);
  return key;
}

// Flush pending changes when the tab hides/closes (best-effort).
export function attachFlushHooks() {
  const flush = () => { if (key && !paused) cycle(); };
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") flush(); });
  window.addEventListener("beforeunload", flush);
}
