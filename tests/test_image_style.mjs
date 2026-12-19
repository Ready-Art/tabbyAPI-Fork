// Image generation style modes (Roleplay Chat /chat) — pure Node.
// Line art is the default; the directive appends to every prompt, and
// illustration mode leaves prompts untouched. Run: node tests/test_image_style.mjs

import * as M from "../endpoints/web/static/chat/media.js";
import { defaultChatSettings } from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

{
  ok(defaultChatSettings().imgStyle === "lineart", "line art is the default style");
  ok(typeof M.IMAGE_STYLES.lineart === "string" && M.IMAGE_STYLES.lineart.length > 0, "lineart directive exists");
  ok(M.IMAGE_STYLES.illustration === "", "illustration adds no directive");

  const p = "Scene illustration of a foggy ferry crossing.";
  const la = M.applyImageStyle(p, "lineart");
  ok(la.startsWith(p), "lineart keeps the original prompt");
  ok(la.includes("black-and-white line art") && la.includes("no color"), "lineart directive appended");
  ok(la.length > p.length, "lineart prompt longer");

  ok(M.applyImageStyle(p, "illustration") === p, "illustration unchanged");
  ok(M.applyImageStyle(p, undefined) === p, "unknown style → unchanged (safe fallback)");
  ok(M.applyImageStyle(p, "nonsense") === p, "garbage style → unchanged");
  ok(M.applyImageStyle("", "lineart").includes("line art"), "empty base prompt still styled");
}

console.log(`\nImage style modes: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);