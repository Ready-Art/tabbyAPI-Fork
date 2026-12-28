// Slop word/phrase list (Roleplay Chat) — pure Node, no browser.
// The curated SLOP_PRESET + the chat's own slopList merge into ban_slop at
// request build (engine-side Aho-Corasick proactive ban). Opt-in per chat.
//
// Run: node tests/test_slop_list.mjs

import * as PR from "../endpoints/web/static/chat/presets.js";
import { defaultChatSettings, defaultAssistantSettings } from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

// ---------------------------------------------------------------- catalog

ok(Array.isArray(PR.SLOP_PRESET) && PR.SLOP_PRESET.length > 0, "SLOP_PRESET non-empty");
ok(PR.SLOP_PRESET.every((p) => typeof p === "string" && p.trim().length > 0), "all entries non-empty strings");
eq(new Set(PR.SLOP_PRESET).size, PR.SLOP_PRESET.length, "preset entries unique");
ok(PR.SLOP_PRESET.includes("delve"), "preset includes 'delve'");

// ---------------------------------------------------------------- merge

eq(PR.mergedSlopList({}), [], "empty settings → empty");
eq(PR.mergedSlopList(undefined), [], "undefined → empty");
eq(PR.mergedSlopList({ slopList: ["delve", "tapestry"] }), ["delve", "tapestry"], "custom list only");
eq(PR.mergedSlopList({ slopPreset: true }), PR.SLOP_PRESET, "preset only");
eq(PR.mergedSlopList({ slopPreset: false, slopList: ["x"] }), ["x"], "preset off → custom only");

// preset first, custom after, exact duplicates removed
{
  const got = PR.mergedSlopList({ slopPreset: true, slopList: ["delve", "my custom phrase"] });
  eq(got.slice(0, PR.SLOP_PRESET.length), PR.SLOP_PRESET, "preset first");
  eq(got[got.length - 1], "my custom phrase", "custom appended");
  ok(!got.slice(PR.SLOP_PRESET.length).includes("delve"), "duplicate 'delve' removed");
}

// trim + drop empties
eq(PR.mergedSlopList({ slopList: ["  delve  ", "", "   ", "tapestry"] }), ["delve", "tapestry"], "trim + drop blank lines");
// custom-only duplicates removed
eq(PR.mergedSlopList({ slopList: ["delve", "delve", "x"] }), ["delve", "x"], "custom duplicates removed");
// non-string entries ignored
eq(PR.mergedSlopList({ slopList: ["ok", null, 42, "fine"] }), ["ok", "fine"], "non-strings ignored");

// ---------------------------------------------------------------- defaults

eq(defaultChatSettings().slopList, [], "new roleplay chats: slopList empty (OFF)");
eq(defaultChatSettings().slopPreset, false, "new roleplay chats: slopPreset OFF");
eq(defaultAssistantSettings().slopList, [], "new assistant chats: slopList empty (OFF)");
eq(defaultAssistantSettings().slopPreset, false, "new assistant chats: slopPreset OFF");

console.log(`\nslop list: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
