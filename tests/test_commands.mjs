// Slash-command / quick-macro layer: parsing, resolution, roll-arg parsing,
// name validation. Run: node tests/test_commands.mjs

import { parseCommand, resolveCommand, parseRollArg, validMacroName, BUILTIN_COMMANDS } from "../endpoints/web/static/chat/commands.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---- parseCommand ----
ok(parseCommand("hello") === null, "not a command");
ok(parseCommand("") === null, "empty");
ok(parseCommand("/roll 1d20").name === "roll", "parse name");
ok(parseCommand("/roll 1d20+5 dc 15").arg === "1d20+5 dc 15", "parse arg");
ok(parseCommand("/SYS do things").name === "sys", "name lowercased");
ok(parseCommand("/continue").arg === "", "no arg");
ok(parseCommand("  /help  ").name === "help", "trimmed");
ok(parseCommand("/") === null, "bare slash not a command");

// ---- resolveCommand ----
const macros = [{ id: "1", name: "greet", body: "Hi {{char}}" }, { id: "2", name: "Bow", body: "*bows*" }];
ok(resolveCommand("hello", macros) === null, "resolve non-command → null");
ok(resolveCommand("/roll 2d6", macros).type === "builtin", "builtin resolved");
ok(resolveCommand("/roll 2d6", macros).name === "roll", "builtin name");
ok(resolveCommand("/greet", macros).type === "macro", "user macro resolved");
ok(resolveCommand("/greet", macros).macro.body === "Hi {{char}}", "macro body");
ok(resolveCommand("/BOW", macros).type === "macro", "macro case-insensitive");
ok(resolveCommand("/nope", macros).type === "unknown", "unknown command");
ok(resolveCommand("/help", []).type === "builtin", "help builtin");
ok(BUILTIN_COMMANDS.some((c) => c.name === "roll") && BUILTIN_COMMANDS.some((c) => c.name === "sys"), "builtins include roll/sys");
ok(resolveCommand("/btw why?", macros).type === "builtin" && resolveCommand("/btw why?", macros).name === "btw", "btw builtin");
ok(resolveCommand("/btw why?", macros).arg === "why?", "btw arg");

// ---- parseRollArg ----
ok(parseRollArg("1d20+5 dc 15").notation === "1d20+5", "roll arg notation");
ok(parseRollArg("1d20+5 dc 15").dc === 15, "roll arg dc");
ok(parseRollArg("2d6").notation === "2d6", "roll arg no dc");
ok(parseRollArg("2d6").dc === null, "roll arg dc null");
ok(parseRollArg("1d20 DC 10").dc === 10, "roll arg DC uppercase");
ok(parseRollArg("").notation === "", "roll arg empty");

// ---- validMacroName ----
ok(validMacroName("greet") === true, "valid name");
ok(validMacroName("my_macro-2") === true, "valid name with _/-");
ok(validMacroName("/greet") === false, "leading slash invalid");
ok(validMacroName("2greet") === false, "leading digit invalid");
ok(validMacroName("has space") === false, "space invalid");
ok(validMacroName("") === false, "empty invalid");
ok(validMacroName("a".repeat(41)) === false, "too long invalid");

console.log(`\nCommands: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
