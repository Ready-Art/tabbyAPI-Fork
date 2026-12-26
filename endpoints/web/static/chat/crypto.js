// E2EE crypto for the optional server sync (sync.js). WebCrypto only:
// PBKDF2-SHA256 (600k iterations) derives an AES-256-GCM key from the user's
// passphrase; every record + the manifest is encrypted client-side. The
// passphrase and derived key NEVER leave the browser — the server stores only
// a public salt and opaque ciphertext. Requires a secure context (HTTPS or
// localhost) for crypto.subtle; there is no pure-JS AES-GCM fallback.

const PBKDF2_ITERATIONS = 600000;
const SALT_BYTES = 16;
const IV_BYTES = 12;

export function cryptoAvailable() {
  return typeof crypto !== "undefined" && !!crypto.subtle && !!crypto.subtle.importKey;
}

export function randomSalt() {
  const b = new Uint8Array(SALT_BYTES);
  crypto.getRandomValues(b);
  return b;
}

// passphrase (string) + salt (Uint8Array) -> AES-256-GCM CryptoKey.
export async function deriveKey(passphrase, salt) {
  if (!cryptoAvailable()) {
    throw new Error("Encrypted sync needs a secure context (HTTPS or localhost).");
  }
  const baseKey = await crypto.subtle.importKey(
    "raw", new TextEncoder().encode(passphrase), "PBKDF2", false, ["deriveKey"]
  );
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", salt, iterations: PBKDF2_ITERATIONS, hash: "SHA-256" },
    baseKey,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"]
  );
}

// bytes -> iv(12) || ciphertext+tag (Uint8Array). Fresh random IV per call.
export async function encryptBytes(key, bytes) {
  const iv = new Uint8Array(IV_BYTES);
  crypto.getRandomValues(iv);
  const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, bytes));
  const out = new Uint8Array(iv.length + ct.length);
  out.set(iv, 0);
  out.set(ct, iv.length);
  return out;
}

// iv||ciphertext -> plaintext bytes. Throws on a wrong key / tampered data
// (GCM auth-tag failure) — callers treat that as "wrong passphrase".
export async function decryptBytes(key, blob) {
  const iv = blob.slice(0, IV_BYTES);
  const ct = blob.slice(IV_BYTES);
  return new Uint8Array(await crypto.subtle.decrypt({ name: "AES-GCM", iv }, key, ct));
}

export async function encryptObj(key, obj) {
  return encryptBytes(key, new TextEncoder().encode(JSON.stringify(obj)));
}

export async function decryptObj(key, blob) {
  return JSON.parse(new TextDecoder().decode(await decryptBytes(key, blob)));
}

export function bytesToB64(bytes) {
  let bin = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  return btoa(bin);
}

export function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
