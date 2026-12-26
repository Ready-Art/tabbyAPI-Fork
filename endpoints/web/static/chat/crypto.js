// E2EE crypto for the optional server sync (sync.js). Post-quantum hybrid:
//   - Data cipher: AES-256-GCM (Grover-resistant at ~128-bit; PQ-safe symmetric).
//   - KDF: Argon2id (RFC 9106, memory-hard) derives a passphrase KEK.
//   - KEM: ML-KEM-1024 (FIPS 203, NIST level 5) encapsulates the random data key.
// A random 256-bit DEK encrypts the records/manifest; it is hybrid-wrapped under
// BOTH the Argon2id passphrase KEK and an ML-KEM shared secret. The passphrase
// and all secret keys NEVER leave the browser — the server stores only a public
// salt + a public keyring (public keys + wrapped ciphertext). Requires a secure
// context (HTTPS/localhost) for crypto.subtle. Argon2id + ML-KEM are vendored
// pure-JS noble bundles (vendor/argon2.js, vendor/mlkem.js).

import { argon2idAsync } from "./vendor/argon2.js";
import { ml_kem1024 } from "./vendor/mlkem.js";

// OWASP-recommended Argon2id baseline: 64 MiB memory, 3 passes, 1 lane.
export const ARGON2 = { t: 3, m: 65536, p: 1, dkLen: 32 };
export const KEM_NAME = "ml-kem-1024";
const SALT_BYTES = 16;
const IV_BYTES = 12;
const DEK_BYTES = 32;

export function cryptoAvailable() {
  return typeof crypto !== "undefined" && !!crypto.subtle && !!crypto.subtle.importKey;
}

export function randomBytes(n) {
  const b = new Uint8Array(n);
  crypto.getRandomValues(b);
  return b;
}

export function randomSalt() {
  return randomBytes(SALT_BYTES);
}

// Import raw 32 bytes as an AES-256-GCM CryptoKey.
export async function importAesKey(bytes) {
  return crypto.subtle.importKey("raw", bytes, { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]);
}

// Random data-encryption key (the key that actually encrypts the records).
export function generateDek() {
  return randomBytes(DEK_BYTES);
}

// passphrase + salt -> Argon2id KEK (AES-256-GCM CryptoKey). Async (non-blocking).
export async function deriveKey(passphrase, salt) {
  if (!cryptoAvailable()) {
    throw new Error("Encrypted sync needs a secure context (HTTPS or localhost).");
  }
  const dk = await argon2idAsync(passphrase, salt, { t: ARGON2.t, m: ARGON2.m, p: ARGON2.p, dkLen: ARGON2.dkLen });
  return importAesKey(dk);
}

// HKDF-SHA256 over the ML-KEM shared secret -> a KEK (proper KDF over the KEM output).
export async function hkdfSha256(ikm, info, len = 32) {
  const key = await crypto.subtle.importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    { name: "HKDF", hash: "SHA-256", salt: new Uint8Array(0), info: new TextEncoder().encode(info) },
    key, len * 8
  );
  return new Uint8Array(bits);
}

// ML-KEM-1024 (FIPS 203). keygen -> {publicKey, secretKey}; encapsulate(pk) ->
// {cipherText, sharedSecret}; decapsulate(ct, sk) -> sharedSecret.
export function kemKeygen() {
  return ml_kem1024.keygen();
}
export function kemEncaps(publicKey) {
  return ml_kem1024.encapsulate(publicKey);
}
export function kemDecaps(cipherText, secretKey) {
  return ml_kem1024.decapsulate(cipherText, secretKey);
}

// bytes -> iv(12) || ciphertext+tag (Uint8Array). Fresh random IV per call.
export async function encryptBytes(key, bytes) {
  const iv = randomBytes(IV_BYTES);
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

// Wrap/unwrap the DEK (or any small secret) under a KEK.
export async function wrapKey(kek, secretBytes) {
  return encryptBytes(kek, secretBytes);
}
export async function unwrapKey(kek, blob) {
  return decryptBytes(kek, blob);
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

// Rough passphrase-entropy heuristic for UI guidance (not a precise estimate).
// Post-quantum offline brute force (Grover-accelerated) favors high entropy;
// "strong" (>=100 bits) is recommended. Does not block login — only advises.
export function passphraseStrength(pass) {
  const p = String(pass || "");
  if (!p) return { bits: 0, label: "empty", ok: false };
  let pool = 0;
  if (/[a-z]/.test(p)) pool += 26;
  if (/[A-Z]/.test(p)) pool += 26;
  if (/[0-9]/.test(p)) pool += 10;
  if (/[^a-zA-Z0-9]/.test(p)) pool += 33;
  const bits = Math.round(p.length * Math.log2(Math.max(pool, 2)));
  const label = bits >= 100 ? "strong" : bits >= 70 ? "good" : bits >= 45 ? "fair" : "weak";
  return { bits, label, ok: bits >= 70 };
}
