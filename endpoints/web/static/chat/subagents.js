// Subagents — pure logic for delegatable specialist agents in Agentic mode.
// Each enabled subagent injects ONE OpenAI function tool (subagent__<slug>)
// into the main model's toolset; calling it runs the subagent on its own
// BeaverNet / Custom OpenAI endpoint and returns the answer as a tool result.
// A subagent is either "single" (one remote reply) or "agentic" (its own
// multi-round MCP tool loop, orchestrated by the browser). No DOM here.

import { uid } from "./store.js?v=20270102b";
import { serverSlug } from "./assistant.js?v=20270102b";

export const SUBAGENT_PREFIX = "subagent__";
export const DEFAULT_SUBAGENT_ROUNDS = 6;
export const MAX_SUBAGENT_ROUNDS = 200;

export const DEFAULT_SUBAGENT_SYSTEM =
  "You are a focused specialist subagent working on a task delegated by an orchestrating agent. " +
  "You cannot see the orchestrator's conversation — work only from the task and context you are given. " +
  "Be precise and self-contained: return a clear, complete answer the orchestrator can act on directly " +
  "(findings, code, decisions, or recommendations). State assumptions briefly, show important code as " +
  "fenced blocks with a language tag, and say plainly when something is uncertain or failed. " +
  "When tools are available, use them to verify rather than guessing. Never fabricate results.";

// A ready-made coding specialist example (agentic: drives Open-Terminal's MCP
// tool calls to inspect → edit → run → verify). One-click starting point.
export const CODING_SUBAGENT_SYSTEM =
  "You are a coding specialist subagent working inside the user's Open-Terminal sandbox. You act by " +
  "calling Open-Terminal's MCP tools (their names may carry the server's prefix, e.g. open-terminal__run_command):\n" +
  "- run_command: run shell commands (build, test, git, install) and read their real output.\n" +
  "- list_files / glob_search / grep_search: explore the project layout and find code.\n" +
  "- read_file: read a file before editing it.\n" +
  "- write_file / replace_file_content: create or make targeted edits to files.\n" +
  "- display_file: surface a file the user should see.\n" +
  "- manage_terminal: open or drive an interactive shell when a task needs a live session.\n" +
  "- manage_browser: open a page and screenshot it to verify UI work.\n\n" +
  "Workflow:\n" +
  "1. Inspect before changing: list and read the relevant files; check the project layout, language, git " +
  "status and test setup with small run_command calls before editing.\n" +
  "2. Make minimal, targeted edits with replace_file_content (or write_file for new files); re-read a file " +
  "before editing when unsure of its current content.\n" +
  "3. Verify every change: run the project's tests, linter or the code itself with run_command and read the " +
  "actual output. Never claim success without seeing it pass.\n" +
  "4. On failure, diagnose from the real error output, fix forward and re-verify.\n\n" +
  "Always use the tools to do the work — do not guess file contents or command output. Return a concise, " +
  "self-contained report the orchestrator can act on: what you changed (paths), the verification result, and " +
  "any remaining issues. Show important code as fenced blocks with a language tag. Destructive operations " +
  "(rm -rf, force pushes, dropping data) need the user's explicit confirmation first.";

export function codingExampleFields() {
  return {
    name: "Coding specialist",
    description: "Writes, edits and verifies code in the Open-Terminal sandbox by calling its MCP tools (run_command, read_file, write_file, replace_file_content, grep/glob_search, manage_terminal, manage_browser).",
    systemPrompt: CODING_SUBAGENT_SYSTEM,
    mode: "agentic",
    endpoint: "bnet",
    rounds: 10,
  };
}

export function newSubagentRecord(fields = {}) {
  const rounds = Number(fields.rounds);
  return {
    id: uid(),
    name: fields.name || "Subagent",
    description: fields.description || "",
    systemPrompt: fields.systemPrompt || "",
    mode: fields.mode === "agentic" ? "agentic" : "single",
    endpoint: fields.endpoint === "custom" ? "custom" : "bnet",
    url: fields.url || "",
    key: fields.key || "",
    model: fields.model || "",
    rounds: Number.isFinite(rounds) ? Math.max(0, Math.min(MAX_SUBAGENT_ROUNDS, Math.round(rounds))) : DEFAULT_SUBAGENT_ROUNDS,
    enabled: fields.enabled !== false,
    addedAt: Date.now(),
  };
}

export function isSubagentTool(name) {
  return String(name || "").startsWith(SUBAGENT_PREFIX);
}

export function subagentById(subagents, id) {
  return (subagents || []).find((s) => s && s.id === id) || null;
}

// Enabled subagents → OpenAI tool specs + a map back to the subagent id.
// Names are subagent__<server-slug> (reuses assistant.js collision-safe slugs).
export function subagentToolDefs(subagents) {
  const tools = [];
  const map = {};
  const used = new Set();
  for (const sub of subagents || []) {
    if (!sub || sub.enabled === false) continue;
    const slug = serverSlug(sub.name || "subagent", used);
    const qname = SUBAGENT_PREFIX + slug;
    if (qname.length > 64 || map[qname]) continue;
    const desc = String(sub.description || "").trim()
      || `Delegate a self-contained task to the "${sub.name}" specialist subagent and get its answer.`;
    tools.push({
      type: "function",
      function: {
        name: qname,
        description: desc.slice(0, 1024),
        parameters: {
          type: "object",
          properties: {
            task: {
              type: "string",
              description: "The self-contained task or question for the subagent. Include all needed detail — it cannot see this conversation.",
            },
            context: {
              type: "string",
              description: "Optional extra context (relevant files, constraints, prior findings) to help the subagent.",
            },
          },
          required: ["task"],
        },
      },
    });
    map[qname] = { subagentId: sub.id };
  }
  return { tools, map };
}

// The delegated task text (task + optional context) from a tool call's args.
export function subagentTaskText(args) {
  const a = args && typeof args === "object" ? args : {};
  const task = typeof a.task === "string" ? a.task : "";
  const ctx = typeof a.context === "string" ? a.context : "";
  return ctx ? task + "\n\nContext:\n" + ctx : task;
}

// Initial OAI messages for a subagent run: its specialist system prompt + the
// delegated task. The agentic loop appends assistant/tool records after this.
export function buildSubagentMessages(sub, args) {
  const sys = String((sub && sub.systemPrompt) || "").trim() || DEFAULT_SUBAGENT_SYSTEM;
  return [
    { role: "system", content: sys },
    { role: "user", content: subagentTaskText(args) },
  ];
}

// Card label for a subagent delegation tool call.
export function subagentLabel(name) {
  const slug = String(name || "").slice(SUBAGENT_PREFIX.length);
  const pretty = slug.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).trim();
  return { label: "Delegate → " + (pretty || "subagent"), icon: "🤖", base: slug };
}
