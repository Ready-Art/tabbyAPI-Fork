// Preset ban-regex rules (Roleplay Chat) — pure Node, no browser.
// The eight presets mirror the operator's regex.yml banlist ("not X but Y"
// antislop family + minimizers + comma-splice body-language beats). Opt-in per
// chat; merged with custom patterns into ban_regex at request build.
//
// Run: node tests/test_ban_presets.mjs

import * as PR from "../endpoints/web/static/chat/presets.js";
import { defaultChatSettings } from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }
function eq(a, b, label) { ok(JSON.stringify(a) === JSON.stringify(b), `${label} (got ${JSON.stringify(a)}, want ${JSON.stringify(b)})`); }

// ---------------------------------------------------------------- catalog

eq(PR.BAN_PRESETS.length, 8, "eight presets");
eq(new Set(PR.BAN_PRESETS.map((p) => p.id)).size, 8, "unique ids");
ok(PR.BAN_PRESETS.every((p) => p.label && p.desc && p.pattern), "every preset has label/desc/pattern");
for (const p of PR.BAN_PRESETS) {
  let re = null;
  try { re = new RegExp(p.pattern, "i"); } catch (e) { /* compiled below */ }
  ok(re instanceof RegExp, `pattern compiles: ${p.id}`);
}

// ---------------------------------------------------------------- behavior (JS RegExp sanity)

const byId = Object.fromEntries(PR.BAN_PRESETS.map((p) => [p.id, new RegExp(p.pattern, "i")]));
const matches = (id, text) => byId[id].test(text);

ok(matches("not-x-but-y", "It was not just a warning but a promise."), "not-x-but-y catches slop");
ok(matches("not-x-but-y", "not merely tired but exhausted"), "not-x-but-y catches bare form");
ok(!matches("not-x-but-y", "She did not run. But he did."), "not-x-but-y respects sentence boundary");
ok(!matches("not-x-but-y", "The butler was not there."), "not-x-but-y clean prose passes");

ok(matches("not-only-but-also", "not only brave but also kind"), "not-only-but-also catches slop");
ok(!matches("not-only-but-also", "not only brave, he was kind"), "not-only-but-also needs but also");

ok(matches("its-not-x-its-y", "it's not just a bug — it's a feature"), "its-not-x-its-y catches em-dash");
ok(matches("its-not-x-its-y", "It's not only about speed, it's about control"), "its-not-x-its-y catches comma form");
ok(!matches("its-not-x-its-y", "it's not fair. it's raining."), "its-not-x-its-y respects sentence boundary");

ok(matches("more-than-just", "It was more than just a warning."), "more-than-just catches slop");
ok(matches("more-than-just", "more than just the beginning"), "more-than-just catches bare form");
ok(!matches("more-than-just", "more than enough"), "more-than-just needs 'just'");

ok(matches("less-about-more-about", "It's less about speed and more about control."), "less-about catches slop");
ok(matches("less-about-more-about", "less about winning and so much more about trying"), "less-about catches so-much-more");
ok(!matches("less-about-more-about", "less about speed"), "less-about needs the pivot");

ok(matches("contraction-comma-splice", "He isn't tired — he is exhausted."), "contraction-splice catches em-dash");
ok(matches("contraction-comma-splice", "He isn't tired; he is exhausted."), "contraction-splice catches semicolon");
ok(!matches("contraction-comma-splice", "He isn't tired."), "contraction-splice clean prose passes");

ok(matches("body-language-comma-splice", "She smiled, her eyes flashing."), "body-language-splice catches slop");
ok(!matches("body-language-comma-splice", "She said, hello."), "body-language-splice respects speech verb");

ok(matches("x-is-not-about-y", "This is not about money — it's about trust"), "x-is-not-about-y catches slop");
ok(matches("x-is-not-about-y", "Life is not just about winning, it's about trying"), "x-is-not-about-y catches just/about variant");
ok(!matches("x-is-not-about-y", "This is not what I meant."), "x-is-not-about-y clean prose passes");

// ---------------------------------------------------------------- selection + merge

eq(PR.presetPatterns([]), [], "no ids → no patterns");
eq(PR.presetPatterns(undefined), [], "undefined → no patterns");
eq(PR.presetPatterns(["not-x-but-y"]), [PR.BAN_PRESETS[0].pattern], "single id → its pattern");
eq(PR.presetPatterns(["bogus", "not-only-but-also"]), [PR.BAN_PRESETS[1].pattern], "unknown ids ignored");
eq(PR.presetPatterns(["its-not-x-its-y", "not-x-but-y"]),
  [PR.BAN_PRESETS[0].pattern, PR.BAN_PRESETS[2].pattern], "catalog order preserved (not input order)");

eq(PR.mergedBanRegex({}), [], "empty settings → empty");
eq(PR.mergedBanRegex({ banPresets: ["not-x-but-y"], banRegex: ["custom"] }),
  [PR.BAN_PRESETS[0].pattern, "custom"], "presets first, custom after");
eq(PR.mergedBanRegex({ banPresets: ["not-x-but-y"], banRegex: [PR.BAN_PRESETS[0].pattern, "custom"] }),
  [PR.BAN_PRESETS[0].pattern, "custom"], "exact duplicates removed");
eq(PR.mergedBanRegex({ banRegex: ["", "custom"] }), ["custom"], "empty custom patterns dropped");

// ---------------------------------------------------------------- defaults

eq(defaultChatSettings().banPresets, [], "new chats: presets OFF by default");

console.log(`\nban presets: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);