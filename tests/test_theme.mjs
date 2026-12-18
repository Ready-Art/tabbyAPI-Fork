// Web theme picker guards (theme.js, shared by landing / admin / chat) — pure
// Node with a minimal DOM shim, no browser. Themes: winter (default), light,
// dark; device-wide localStorage persistence; pre-paint application; graceful
// fallback when storage is blocked (Firefox strict privacy).
//
// Run: node tests/test_theme.mjs

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const SRC = readFileSync(join(dirname(fileURLToPath(import.meta.url)),
  "../endpoints/web/static/theme.js"), "utf8");

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

class CustomEventShim {
  constructor(type, opts = {}) { this.type = type; this.detail = opts.detail; this.bubbles = !!opts.bubbles; }
}

function makeSelect() {
  const listeners = {};
  return {
    dataset: {}, innerHTML: "", value: "",
    addEventListener: (t, fn) => { (listeners[t] ||= []).push(fn); },
    fire: (t) => (listeners[t] || []).forEach((fn) => fn({ type: t })),
  };
}

// storage: {get/set throw} simulates blocked localStorage (private mode).
function makeEnv({ stored = null, blocked = false, readyState = "loading", preSelects = 0 } = {}) {
  const map = new Map();
  if (stored !== null) map.set("readyart.theme", stored);
  const docListeners = {}, winListeners = {};
  const selects = [];
  const events = [];
  const document = {
    documentElement: { dataset: {} },
    readyState,
    addEventListener: (t, fn) => { (docListeners[t] ||= []).push(fn); },
    dispatchEvent: (ev) => { events.push(ev); (docListeners[ev.type] || []).forEach((fn) => fn(ev)); return true; },
    querySelectorAll: (sel) => (sel === "select[data-theme-select]" ? selects : []),
  };
  const window = { addEventListener: (t, fn) => { (winListeners[t] ||= []).push(fn); } };
  const localStorage = {
    getItem: (k) => { if (blocked) throw new Error("blocked"); return map.has(k) ? map.get(k) : null; },
    setItem: (k, v) => { if (blocked) throw new Error("blocked"); map.set(k, v); },
  };
  const addSelect = () => { const s = makeSelect(); selects.push(s); return s; };
  for (let i = 0; i < preSelects; i++) addSelect();
  new Function("window", "document", "localStorage", "CustomEvent", SRC)(window, document, localStorage, CustomEventShim);
  return {
    document, window, map, selects, events, addSelect,
    domReady: () => (docListeners.DOMContentLoaded || []).forEach((fn) => fn()),
    storageEvent: (key) => (winListeners.storage || []).forEach((fn) => fn({ key })),
    theme: () => document.documentElement.dataset.theme,
  };
}

// ---------------------------------------------------------------- default + pre-paint

{
  const env = makeEnv();
  eq(env.theme(), "winter", "no saved choice → winter applied at load (pre-paint)");
  eq(env.window.Theme.get(), "winter", "Theme.get() = winter");
  eq(env.window.Theme.default, "winter", "default is winter");
  eq(env.window.Theme.themes.map((t) => t.id), ["winter", "light", "dark"], "three themes, winter first");
}
{
  const env = makeEnv({ stored: "light" });
  eq(env.theme(), "light", "saved light honored at load");
}
{
  const env = makeEnv({ stored: "neon" });
  eq(env.theme(), "winter", "invalid saved value → winter");
}

// ---------------------------------------------------------------- select binding

{
  const env = makeEnv();
  const sel = env.addSelect();
  env.domReady();
  ok(sel.innerHTML.includes('value="winter"') && sel.innerHTML.includes('value="light"') && sel.innerHTML.includes('value="dark"'), "select populated with all themes");
  eq(sel.value, "winter", "select shows current theme");
  sel.value = "light";
  sel.fire("change");
  eq(env.theme(), "light", "select change applies theme");
  eq(env.map.get("readyart.theme"), "light", "choice persisted");
  const ev = env.events.find((e) => e.type === "themechange");
  ok(ev && ev.detail.theme === "light", "themechange event dispatched");
}
{
  const env = makeEnv({ readyState: "complete", preSelects: 1 });
  eq(env.selects[0].value, "winter", "late load (readyState complete) binds immediately");
}
{
  const env = makeEnv();
  const sel = env.addSelect();
  env.domReady();
  const before = sel.innerHTML;
  env.window.Theme.bindSelect(sel);
  eq(sel.innerHTML, before, "bindSelect is idempotent (no double binding)");
}

// ---------------------------------------------------------------- set() + sync

{
  const env = makeEnv();
  const a = env.addSelect(), b = env.addSelect();
  env.domReady();
  env.window.Theme.set("dark");
  eq(env.theme(), "dark", "set() applies");
  eq(a.value, "dark", "select A synced");
  eq(b.value, "dark", "select B synced");
  env.window.Theme.set("bogus");
  eq(env.theme(), "winter", "invalid set() falls back to winter");
}

// ---------------------------------------------------------------- blocked storage

{
  const env = makeEnv({ blocked: true });
  eq(env.theme(), "winter", "blocked storage → winter default, no crash");
  env.window.Theme.set("dark");
  eq(env.theme(), "dark", "blocked storage → session-only choice still works");
  eq(env.window.Theme.get(), "dark", "in-memory state is source of truth");
}

// ---------------------------------------------------------------- cross-tab sync

{
  const env = makeEnv();
  const sel = env.addSelect();
  env.domReady();
  env.map.set("readyart.theme", "light"); // another tab wrote it
  env.storageEvent("readyart.theme");
  eq(env.theme(), "light", "storage event re-applies theme");
  eq(sel.value, "light", "storage event syncs selects");
  ok(env.events.some((e) => e.type === "themechange" && e.detail.theme === "light"), "storage event emits themechange");
  env.storageEvent("other.key");
  eq(env.events.filter((e) => e.type === "themechange").length, 1, "unrelated storage keys ignored");
}

console.log(`\ntheme: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);