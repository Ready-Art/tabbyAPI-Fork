// Subagents pure logic (Agentic mode): records, delegate-tool injection,
// prompt assembly, labels. Run: node tests/test_subagents.mjs

import * as SUB from "../endpoints/web/static/chat/subagents.js";
import * as store from "../endpoints/web/static/chat/store.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- agentic record

{
  const rec = store.newAgenticChatRecord("ns-test", { title: "Run" });
  ok(rec.mode === "agentic", "agentic record has mode=agentic");
  ok(rec.title === "Run" && rec.ns === "ns-test", "record fields");
  ok(rec.settings.useTools === true, "tools ON by default");
  ok(rec.settings.useSubagents === true, "subagents ON by default");
  ok(rec.settings.toolRounds === 8, "inherits assistant tool rounds");
  ok(Array.isArray(rec.messages) && rec.messages.length === 0, "empty messages");
  const merged = store.newAgenticChatRecord("ns", { settings: { useSubagents: false } });
  ok(merged.settings.useSubagents === false && merged.settings.useTools === true, "settings merge keeps defaults");
}

// ---------------------------------------------------------------- subagent record

{
  const s = SUB.newSubagentRecord({ name: "Researcher" });
  ok(s.name === "Researcher", "name kept");
  ok(s.mode === "single", "default mode single-shot");
  ok(s.endpoint === "bnet", "default endpoint BeaverNet");
  ok(s.enabled === true, "enabled by default");
  ok(s.rounds === SUB.DEFAULT_SUBAGENT_ROUNDS, "default rounds");
  ok(typeof s.id === "string" && s.id.length > 0, "has id");
  const a = SUB.newSubagentRecord({ mode: "agentic", endpoint: "custom", rounds: 999 });
  ok(a.mode === "agentic" && a.endpoint === "custom", "agentic/custom respected");
  ok(a.rounds === SUB.MAX_SUBAGENT_ROUNDS, "rounds clamped to max");
  ok(SUB.MAX_SUBAGENT_ROUNDS >= 200, "subagent round ceiling is high (>=200)");
  const b = SUB.newSubagentRecord({ mode: "bogus", endpoint: "bogus", rounds: -5 });
  ok(b.mode === "single" && b.endpoint === "bnet", "invalid mode/endpoint fall back");
  ok(b.rounds === 0, "negative rounds clamp to 0");
}

// ---------------------------------------------------------------- tool injection

{
  const subs = [
    SUB.newSubagentRecord({ name: "Researcher", description: "Searches the web" }),
    SUB.newSubagentRecord({ name: "Coder", description: "Writes code" }),
    SUB.newSubagentRecord({ name: "Disabled", enabled: false }),
  ];
  const { tools, map } = SUB.subagentToolDefs(subs);
  ok(tools.length === 2, "disabled subagent injects no tool");
  ok(tools.every((t) => t.type === "function" && t.function.name.startsWith("subagent__")), "tools are subagent__ functions");
  ok(tools[0].function.description === "Searches the web", "description = subagent specialty");
  const params = tools[0].function.parameters;
  ok(params.type === "object" && params.properties.task && params.required.includes("task"), "task arg required");
  ok(params.properties.context, "optional context arg present");
  const name0 = tools[0].function.name;
  ok(map[name0] && map[name0].subagentId === subs[0].id, "map resolves tool → subagent id");
  ok(!Object.values(map).some((m) => m.subagentId === subs[2].id), "disabled subagent absent from map");
  // Empty description → generated default mentioning the name.
  const { tools: t2 } = SUB.subagentToolDefs([SUB.newSubagentRecord({ name: "Helper" })]);
  ok(t2[0].function.description.includes("Helper"), "blank description generates a default");
  // Name collisions get distinct slugs.
  const { tools: t3 } = SUB.subagentToolDefs([
    SUB.newSubagentRecord({ name: "Same Name" }),
    SUB.newSubagentRecord({ name: "Same Name" }),
  ]);
  ok(t3.length === 2 && t3[0].function.name !== t3[1].function.name, "colliding names get distinct slugs");
  // Over-long names are slug-truncated (24 chars) so the tool name stays ≤64.
  const { tools: t4 } = SUB.subagentToolDefs([SUB.newSubagentRecord({ name: "x".repeat(80) })]);
  ok(t4.length === 1 && t4[0].function.name.length <= 64, "long name truncated to a valid tool name");
  ok(SUB.subagentToolDefs([]).tools.length === 0, "no subagents → no tools");
}

// ---------------------------------------------------------------- helpers

{
  ok(SUB.isSubagentTool("subagent__researcher"), "isSubagentTool true");
  ok(!SUB.isSubagentTool("open-terminal__run_command"), "isSubagentTool false for MCP");
  ok(SUB.subagentTaskText({ task: "Do X" }) === "Do X", "task only");
  ok(SUB.subagentTaskText({ task: "Do X", context: "C" }) === "Do X\n\nContext:\nC", "task + context");
  ok(SUB.subagentTaskText({}) === "", "empty args → empty task");
  const msgs = SUB.buildSubagentMessages({ systemPrompt: "Be terse." }, { task: "Hi" });
  ok(msgs[0].role === "system" && msgs[0].content === "Be terse.", "custom subagent system");
  ok(msgs[1].role === "user" && msgs[1].content === "Hi", "task as user message");
  const def = SUB.buildSubagentMessages({}, { task: "Hi" });
  ok(def[0].content === SUB.DEFAULT_SUBAGENT_SYSTEM, "blank system → built-in specialist prompt");
  const subs = [SUB.newSubagentRecord({ name: "A" })];
  ok(SUB.subagentById(subs, subs[0].id).name === "A", "subagentById finds");
  ok(SUB.subagentById(subs, "nope") === null, "subagentById missing → null");
  const lbl = SUB.subagentLabel("subagent__code_reviewer");
  ok(lbl.label.includes("Delegate") && lbl.icon === "🤖", "delegation card label");
}

// ---------------------------------------------------------------- coding example

{
  const f = SUB.codingExampleFields();
  ok(f.mode === "agentic", "coding example is agentic");
  ok(f.endpoint === "bnet", "coding example defaults to BeaverNet");
  ok(f.systemPrompt === SUB.CODING_SUBAGENT_SYSTEM, "coding example uses the coding system prompt");
  ok(/verify/i.test(SUB.CODING_SUBAGENT_SYSTEM) && /run_command/.test(SUB.CODING_SUBAGENT_SYSTEM), "coding prompt covers verify + tools");
  const rec = SUB.newSubagentRecord(f);
  ok(rec.name === "Coding specialist" && rec.enabled === true, "coding example record ready to use");
  const { tools } = SUB.subagentToolDefs([rec]);
  ok(tools.length === 1 && tools[0].function.name === "subagent__coding-specialist", "coding example injects a delegate tool");
}

console.log(`\nSubagents: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
