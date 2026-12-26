// CPU tests for the optional E2EE server sync: crypto roundtrip (Node
// webcrypto), the pure last-write-wins merge (resolveSync), prefs redaction,
// and record tokens. No GPU / no server. Run: node tests/test_sync.mjs

import * as C from "../endpoints/web/static/chat/crypto.js";
import { resolveSync, redactPrefs, recordToken, recordVersion } from "../endpoints/web/static/chat/sync.js";

let pass = 0, fail = 0;
function ok(cond, label) {
  if (cond) { pass++; }
  else { fail++; console.error("FAIL:", label); }
}

// ---------------------------------------------------------------- crypto

{
  ok(C.cryptoAvailable(), "crypto: webcrypto available (Node)");
  const salt = C.randomSalt();
  ok(salt.length === 16, "crypto: salt is 16 bytes");
  const key = await C.deriveKey("correct horse battery staple", salt);
  const obj = { hello: "world", n: 42, arr: [1, 2, 3], nested: { x: "y" } };
  const blob = await C.encryptObj(key, obj);
  ok(blob.length > 12, "crypto: ciphertext has iv + payload");
  const back = await C.decryptObj(key, blob);
  ok(JSON.stringify(back) === JSON.stringify(obj), "crypto: encrypt/decrypt roundtrip");

  // Same passphrase + salt derives the same key (decrypts across "devices").
  const key2 = await C.deriveKey("correct horse battery staple", salt);
  ok(JSON.stringify(await C.decryptObj(key2, blob)) === JSON.stringify(obj), "crypto: same passphrase+salt decrypts");

  // Wrong passphrase -> GCM auth failure.
  const wrong = await C.deriveKey("wrong passphrase", salt);
  let threw = false;
  try { await C.decryptObj(wrong, blob); } catch { threw = true; }
  ok(threw, "crypto: wrong passphrase fails to decrypt");

  // Different salt -> different key.
  const key3 = await C.deriveKey("correct horse battery staple", C.randomSalt());
  threw = false;
  try { await C.decryptObj(key3, blob); } catch { threw = true; }
  ok(threw, "crypto: different salt fails to decrypt");

  // Fresh IV per encrypt (two blobs differ).
  const blob2 = await C.encryptObj(key, obj);
  ok(C.bytesToB64(blob) !== C.bytesToB64(blob2), "crypto: fresh IV per encryption");

  // base64 roundtrip incl. binary.
  const bytes = new Uint8Array([0, 1, 2, 250, 255, 128, 7]);
  ok(JSON.stringify([...C.b64ToBytes(C.bytesToB64(bytes))]) === JSON.stringify([...bytes]), "crypto: base64 roundtrip");

  // Tampered ciphertext fails (auth tag).
  const tampered = blob.slice(); tampered[tampered.length - 1] ^= 0xff;
  threw = false;
  try { await C.decryptObj(key, tampered); } catch { threw = true; }
  ok(threw, "crypto: tampered ciphertext rejected");
}

// ---------------------------------------------------------------- record helpers

{
  ok(recordVersion({ updatedAt: 100, createdAt: 50 }) === 100, "version: updatedAt wins");
  ok(recordVersion({ createdAt: 50 }) === 50, "version: createdAt fallback (assets)");
  ok(recordVersion({}) === 0, "version: default 0");
  const t = await recordToken("chats", "abc");
  ok(/^[0-9a-f]{32}$/.test(t), "token: 32-hex");
  ok(t === await recordToken("chats", "abc"), "token: deterministic");
  ok(t !== await recordToken("chats", "abd"), "token: distinct per id");
  ok(t !== await recordToken("books", "abc"), "token: distinct per store");
}

// ---------------------------------------------------------------- redactPrefs

{
  const rows = [
    { id: "ns:bnet", value: { key: "bn-secret" } },
    { id: "ns:custom", value: { key: "cu-secret" } },
    { id: "ns:mcpServers", value: [{ headers: { Authorization: "x" } }] },
    { id: "ns:apiKey", value: "secret" },
    { id: "ns:myToken", value: "secret" },
    { id: "ns:samplerPresets", value: { a: 1 } },
    { id: "ns:autoAvatar", value: true },
    { id: "ns:activeChat", value: "chat-1" },
    { id: "ns:topSystem", value: "hi" },
  ];
  const out = redactPrefs(rows);
  const names = out.map((r) => r.name);
  ok(!names.includes("bnet"), "redact: drops bnet");
  ok(!names.includes("custom"), "redact: drops custom");
  ok(!names.includes("mcpServers"), "redact: drops mcpServers");
  ok(!names.includes("apiKey"), "redact: drops key-bearing name");
  ok(!names.includes("myToken"), "redact: drops token-bearing name");
  ok(names.includes("samplerPresets"), "redact: keeps samplerPresets");
  ok(names.includes("autoAvatar"), "redact: keeps autoAvatar");
  ok(names.includes("activeChat"), "redact: keeps activeChat");
  ok(names.includes("topSystem"), "redact: keeps topSystem");
  ok(out.find((r) => r.name === "samplerPresets").value.a === 1, "redact: preserves value");
}

// ---------------------------------------------------------------- resolveSync (LWW)

const meta = (store, id, updatedAt, deleted = false) => ({ store, id, updatedAt, deleted });

{
  // New local record (absent on server) -> push.
  const r = resolveSync({}, {}, { "chats:a": meta("chats", "a", 10) }, {});
  ok(r.push.includes("chats:a") && !r.pull.length, "LWW: new local -> push");
  ok(r.merged["chats:a"].updatedAt === 10, "LWW: merged carries local meta");

  // New server record (absent locally) -> pull.
  const r2 = resolveSync({}, { "chats:b": meta("chats", "b", 20) }, {}, {});
  ok(r2.pull.includes("chats:b") && !r2.push.length, "LWW: new server -> pull");

  // Local newer than server -> push.
  const r3 = resolveSync(
    { "chats:c": meta("chats", "c", 5) },
    { "chats:c": meta("chats", "c", 5) },
    { "chats:c": meta("chats", "c", 9) }, {});
  ok(r3.push.includes("chats:c") && !r3.pull.length, "LWW: local newer -> push");

  // Server newer than local -> pull.
  const r4 = resolveSync(
    { "chats:d": meta("chats", "d", 5) },
    { "chats:d": meta("chats", "d", 9) },
    { "chats:d": meta("chats", "d", 5) }, {});
  ok(r4.pull.includes("chats:d") && !r4.push.length, "LWW: server newer -> pull");

  // Tie on updatedAt but differing state (server tombstone vs local edit) ->
  // local wins -> push (resurrect).
  const r5 = resolveSync(
    { "chats:e": meta("chats", "e", 5) },
    { "chats:e": meta("chats", "e", 7, true) },
    { "chats:e": meta("chats", "e", 7, false) }, {});
  ok(r5.push.includes("chats:e") && r5.merged["chats:e"].deleted === false, "LWW: tie goes to local");

  // Identical metadata everywhere -> nothing to do (no detectable change).
  const r5b = resolveSync(
    { "chats:e2": meta("chats", "e2", 7) },
    { "chats:e2": meta("chats", "e2", 7) },
    { "chats:e2": meta("chats", "e2", 7) }, {});
  ok(!r5b.push.length && !r5b.pull.length, "LWW: identical metadata -> no actions");

  // No change anywhere -> no actions.
  const r6 = resolveSync(
    { "chats:f": meta("chats", "f", 7) },
    { "chats:f": meta("chats", "f", 7) },
    { "chats:f": meta("chats", "f", 7) }, {});
  ok(!r6.push.length && !r6.pull.length && !r6.delRemote.length && !r6.delLocal.length, "LWW: unchanged -> no actions");

  // Local delete (baseline present, local absent, tombstone) -> delRemote.
  const r7 = resolveSync(
    { "chats:g": meta("chats", "g", 5) },
    { "chats:g": meta("chats", "g", 5) },
    {}, { "chats:g": 100 });
  ok(r7.delRemote.includes("chats:g"), "LWW: local delete -> delRemote");
  ok(r7.merged["chats:g"].deleted === true, "LWW: merged tombstone");

  // Server tombstone newer than local -> delLocal.
  const r8 = resolveSync(
    { "chats:h": meta("chats", "h", 5) },
    { "chats:h": meta("chats", "h", 9, true) },
    { "chats:h": meta("chats", "h", 5) }, {});
  ok(r8.delLocal.includes("chats:h"), "LWW: server tombstone -> delLocal");

  // Local edit newer than server tombstone -> push (resurrect).
  const r9 = resolveSync(
    { "chats:i": meta("chats", "i", 5) },
    { "chats:i": meta("chats", "i", 7, true) },
    { "chats:i": meta("chats", "i", 9) }, {});
  ok(r9.push.includes("chats:i") && r9.merged["chats:i"].deleted === false, "LWW: local edit resurrects over server tombstone");

  // Conflict: both changed since baseline, server newer -> pull.
  const r10 = resolveSync(
    { "chats:j": meta("chats", "j", 1) },
    { "chats:j": meta("chats", "j", 8) },
    { "chats:j": meta("chats", "j", 6) }, {});
  ok(r10.pull.includes("chats:j") && !r10.push.length, "LWW: conflict server newer -> pull");
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
