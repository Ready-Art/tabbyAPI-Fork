# Endpoints, chat rendering, reasoning/tool parsing

## Contents
- [Endpoint map](#endpoint-map)
- [Chat completion flow](#chat-completion-flow)
- [Muse / NemoChonk channel protocol](#muse--nemochonk)
- [Tool-call formats](#tool-call-formats)
- [Invariants / classic bugs](#invariants)

## Endpoint map

| Path | Responsibility |
|------|----------------|
| `endpoints/OAI/router.py` | OpenAI-compatible routes (chat/completions, models, embeddings, rerank). |
| `endpoints/OAI/utils/chat_completion.py` | THE chat path: template render, continuation handling, reasoning parsing/effort, streaming assembly, tool-call extraction. |
| `endpoints/OAI/utils/completion.py` | Text completions (legacy). |
| `endpoints/OAI/utils/tools.py` | Tool-choice / schema plumbing. |
| `endpoints/OAI/utils/toolcall_formats/` | Per-family parsers: `muse.py`, `gemma4.py`, `mistral.py`, `mistral_old.py`, `glm4_5.py`, `minimax_m2.py`, `qwen3_coder.py`, `common.py`. |
| `endpoints/OAI/utils/embeddings.py` / `rerank.py` | Embedding/rerank endpoints (own limiters). |
| `endpoints/OAI/types/*` | Pydantic request/response models (chat_completion, completion, tools, embedding, rerank, common). |
| `endpoints/Kobold/*` | Kobold-compatible routes (generation utils reuse the chat path). |
| `endpoints/core/*` | Admin: auth, model load/unload, LoRA, download, health. |
| `endpoints/web/router.py` | `/chat` frontend + static mirror, service worker, MCP bridge (`mcp.py`), image sync (`sync.py`) — see [config-and-web](config-and-web.md). |
| `endpoints/server.py` | App assembly / route registration. |

## Chat completion flow

1. **Render** messages via the model's jinja template (`common/templating.py`);
   `chat_template_kwargs` (enable_thinking etc.) honored.
2. **Continuation**: a request ending with a final ASSISTANT message is a
   PREFILL of that message (all BeaverNet forms — plain, `continue_final_message`,
   etc.): force `agp=False`, strip the per-family turn closer, skip the thought
   opener. A final assistant message renders as a CLOSED turn + fresh header
   otherwise → "starts a new reply instead of continuing" class.
3. **Reasoning**: `reasoning` / `reasoning_effort` map to template guards and
   the engine budget; effort aliases per family (Muse high→xhigh; NemoChonk
   xhigh→max / medium→high / none|minimal→low).
4. **Generate** via `ExLlamaV2ForkGeneratorAsync` (streaming or sync).
5. **Parse** the token stream into content / reasoning_content / tool_calls
   per family; assemble finish chunks, logprobs, usage metrics.

## Muse / NemoChonk

Muse-style recipient protocol: `<|start|>assistant to=self<|message|>` …
`<|eom|>` (thought channel) vs `to=user` (answer). `is_muse` detection covers
Muse/Amuse AND NemoChonk (folded in — same to=self parser, reasoning tags,
continuation closers, thought-guard arming).

- The channel parser routes by recipient header; **header-less prose is
  dropped** — a forced notice must land INSIDE the open channel (notice +
  closer + answer opener), never bare after `<|eom|>` (off-distribution →
  model ends the turn; "thought stops, no reply" class).
- `reasoning_answer_tag` = the family's answer opener for forced transitions.
- Thought-stripping history: answer-only history is what the model handles;
  injecting EMPTY thought blocks taught empty thinking (removed).
- Gemma-4 uses `[THINK]`-style / `<|channel>thought` blocks per template
  variant; `force_thought_block` appends the opener when the template doesn't
  prefill it (stock Gemma-4 canonical template has no else-branch).

## Tool-call formats

`toolcall_formats/<family>.py` parse the model's native tool syntax into OAI
`tool_calls`; `tool_format` config selects the family (gemma4, muse, mistral,
…). Grammar/JSON-schema mode constrains emission; inner-quote repair handles
malformed JSON strings. Keep parsers bounded-tail (no O(n²) rescans of the
whole stream per token — the "parser freeze" class was actually offload pack
latency, but bounded tails are still the rule).

## Invariants

- Render/parse must agree with the TEMPLATE actually shipped by the model dir
  (chat_template.jinja) — verify by rendering real prompts, not by assumption.
- Streaming emission: UTF-8 boundary safe (U+FFFD rstrip before prefix checks).
- Stop strings / bans / DRY stay out of open thought channels (engine gates).
- Continuation = prefill; never start a fresh generation header for it.
- Reasoning budget force path: notice streams as reasoning_content; the answer
  opener starts the reply (see exl2 generator-and-sampling.md).
- Metrics bookkeeping: aux passes (`aux_pass`) don't count as user reprocess.

## Tasks touching these files

| Task | Start at |
|------|----------|
| "Continues with a new reply" | chat_completion continuation branch + template closers |
| Reasoning not parsed / effort errors | is_muse detection + effort aliases + template guards |
| Tool calls malformed | toolcall_formats/<family>.py + grammar mode |
| Thought visible but no answer | force path (notice+closer+opener) + parser routing |
| Stream freezes mid-text | UTF-8 emit checks + scheduler stalls (not the parser) |
| New model family parsing | new toolcall_formats module + is_* detection + effort map |
