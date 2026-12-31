# Reasoning & Tool Calling

Thinking-channel parsing, per-model reasoning controls, the reasoning budget with its thought-loop guard, native tool-call formats and structured output — all working on the MP + MTP speculative path, with **no modified Jinja templates required**.

## Reasoning (`reasoning_content`)

Set `model.reasoning: true` to split the response message into `reasoning_content` (the thought channel) and `content` (the answer). The parser is delimited by `reasoning_start_token` / `reasoning_end_token` (defaults ` assistant` / ` assistant`); `reasoning_suppress_header` strips a fixed header from the start of each reasoning block. Most tool-calling models are also reasoning models — enable both.

**Gemma-4 auto-configuration:** when a Gemma-4 model is detected, TabbyAPI defaults `tool_format` to `gemma4` and swaps the reasoning tags to the thought channel: opener `<|channel>`, closer `<channel|>`, with `reasoning_suppress_header: "thought\n"`. (The full opener `<|channel>thought\n` spans multiple tokens and the stream collector matches tags per chunk — the single-token opener plus header suppression is equivalent and robust.) Generation stops on the end-of-turn token `<turn|>` and on a new turn opener `<|turn>`; the thought-channel close tag is deliberately **not** a stop condition so the parser can see it. Gemma-4's channel is only emitted when `<|think|>` appears in the system turn — the bundled template injects it for `enable_thinking`.

```yml
model:
  reasoning: true
  # Auto-detected for Gemma-4; shown for clarity:
  reasoning_start_token: "<|channel>"
  reasoning_end_token: "<channel|>"
  reasoning_suppress_header: "thought\n"
  tool_format: gemma4
  force_enable_thinking: true   # for clients that never send enable_thinking (e.g. OpenCode)
```

- **`force_enable_thinking: true`** injects `enable_thinking: true` into the template args server-side. It does not force reasoning or change parsing — some clients simply never send the flag. With it off, clients enable thinking per request via `chat_template_kwargs: {"enable_thinking": true}`; when disabled, Gemma-4's template appends an empty closed thought channel so the model answers directly.
- **`force_thought_block: true`** prefills the reasoning opener (+ suppress_header) into the prompt when reasoning is enabled and the template did not already open the channel — many finetunes do not spontaneously emit the opener. Requires `reasoning: true`; skipped when thinking is disabled or the opener is present.

**Muse-Glimmer protocol:** reasoning is a `to=self` recipient channel — tags ` to=self<|message|>` / `<|eom|>` (auto-set), answers go `to=user`, tool calls are `to=<tool>` channels. The generation prompt ends at `<|start|>assistant`; the model continues ` to=self<|message|>`. Final assistant messages close with `<|eot|>` (user, end_turn) or `<|eom|>` (self/commentary) — stripped for `continue_final_message`. NemoChonk shares the Mistral `[THINK]`/`[/THINK]` template family instead (not the recipient channels).

## Reasoning effort

Chat completions accept the OAI `reasoning_effort` parameter (`none`, `minimal`, `low`, `medium`, `high`), passed to the chat template. For templates gated on `enable_thinking` (Gemma-4) it maps to the thinking switch: `none`/`minimal` disable, `low`/`medium`/`high` enable — Gemma-4 has no graded budget, so the three positive levels are equivalent. An explicit request-level effort overrides the server-side `force_enable_thinking` default.

Templates that accept only specific tiers get **per-model aliases** (the template would raise on anything else):

| Model family | Accepted tiers | Aliases applied |
|---|---|---|
| Gemma-4 | `enable_thinking` boolean | none/minimal → off; low/medium/high → on |
| Qwen3.5 / Qwen3.8 | xhigh / medium / low | high → xhigh |
| Muse-Glimmer | low / medium / high / xhigh (no "off") | high → xhigh; none/minimal → low (brief thought stays in `reasoning_content`, so JSON-only calls stay clean) |
| Mistral Medium 3.5 | none / high | minimal/low → none; medium/high/xhigh → high |
| NemoChonk | low / high / max | xhigh → max; medium → high; none/minimal → low |

```json
{"messages": [...], "reasoning_effort": "high"}
```

## Reasoning budget

Cap the tokens the model spends thinking, then make it answer. Opt-in, default off.

| `model:` key | Default | Meaning |
|---|---|---|
| `reasoning_budget_tokens` | 0 | Reasoning-token cap; 0 = unlimited (off) |
| `reasoning_budget_message` | `""` | Text forced at the end of the thought block (before the closer) when the cap is hit |

Both can be overridden **per request** with the same field names (`null`/absent = model config). Requires `reasoning: true` and a `reasoning_end_token`; the model's configured tags are used automatically.

```yaml
model:
  reasoning: true
  reasoning_budget_tokens: 512
  reasoning_budget_message: "\n\nI have reached my reasoning limit. Final answer:"
```

**How it works:** counting starts when the thought channel opens — or immediately when the prompt already opened it (`force_thought_block` / a template prefill). At the cap the message, the closer tag and the answer-channel opener are **forced into the stream token-by-token**, then normal sampling resumes on the answer. Forcing happens at the fork's token-accept point, so the KV advances normally: **no re-prefill, no second request**, and the forced text is part of the sequence the model continues from. If the model closes the channel itself before the cap, nothing is forced. With the budget off there is no tracking and no behavior change.

**The forced sequence is `message` → `closer` → `answer opener`.** The message goes *before* the closer so it lands **inside the thought block** and streams as `reasoning_content` — the reader sees that thinking was cut short and why. (Text after the closer is outside the thought channel: Muse's channel parser drops header-less prose there, and on Gemma it would leak into the reply.) The answer opener then places the model in the reply channel — on Muse that is `<|start|>assistant to=user<|message|>`, the template's own final-answer header; without it an abrupt `<|eom|>` leaves the model off-distribution and it frequently ends the turn instead of answering. Templates whose answer follows the closer directly (Gemma-4, `[THINK]`-style) force no opener.

**MTP cost is confined to the forcing window.** While the budget is merely *counting* it never alters a token, so MTP probabilistic speculative acceptance stays enabled — full speed for all reasoning tokens and the whole answer. Only the handful of injected closer/message tokens override the sampled token; each override triggers the fork's rewind-and-recommit resync. The budget costs a few resyncs, **not a slower request**.

**Limitation:** built-in MTP (Qwen3.5/3.8) is greedy-only and cannot rewind its GDN state across a forced deviation, so the budget is skipped there with a logged notice.

### Thought-loop guard (default on)

A model stuck "correcting" itself repeats a thought block near-verbatim. The guard cuts that thought short instead of burning the whole cap. Model-agnostic (Gemma, Muse, Amuse alike), lives in the same hook — active whenever the budget is.

| `gen_settings` key | Default | Meaning |
|---|---|---|
| `reasoning_loop_guard` | `true` | `false` opts out |
| `reasoning_loop_min_tokens` | 256 | Thought tokens before the first check |
| `reasoning_loop_match` | 0.9 | Token equality required between adjacent blocks |
| `reasoning_loop_repeat` | 3 | Consecutive matching periods required |
| `reasoning_guard_message` | built-in notice | Text forced into the thought block when the guard fires |

The period is estimated from the most recent prior occurrence of a short trailing anchor, so **any** period ≥16 tokens is caught. The repeat must be **sustained**: `reasoning_loop_repeat` consecutive near-verbatim blocks, not just two — reasoning legitimately restates a rule, re-quotes a passage or retries a sentence once, and a single restatement is not a loop. When it fires, the guard forces its own notice into the thought block (distinct from the cap's message — it reports repeating reasoning, not an exhausted budget), then the closer and the answer opener, so **the reply continues with the reasoning the model already has**. The guard never ends the turn by itself.

## Tool calling

Tool calling is enabled by selecting a `tool_format` in the model config (or per model via `tabby_config.yml`). The revamped parser **no longer relies on modified Jinja templates** — native model syntax is parsed directly. Recognized formats:

| `tool_format` | Aliases | Model types |
|---|---|---|
| `gemma4` | | Gemma-4-it (auto-detected) |
| `muse` | | Muse-Glimmer (auto-detected; `to=<tool>` channels with `<atem:function_calls>` XML) |
| `qwen3_coder` | `qwen3_5`, `step3_5`, `step3_7` | Qwen3-Coder, Qwen3-Next, Qwen3.5/3.6/3.8, Step-3.5/3.7 (auto-detected for Qwen3.5/3.8) |
| `minimax_m2` | `minimax_m2_1`, `minimax_m2_5` | Minimax-M2 / M2.1 / M2.5 |
| `glm4_5` | `glm4_6`, `glm4_7` | GLM-4.5 / 4.6 / 4.7 |
| `mistral` | | Codestral 2508+, Devstral-Small 2507+, Magistral 2506+, Ministral-3 2512+, Mistral-Medium-3.1 2508+, Mistral-Small-3.2 2506+, Mistral Medium 3.5 (auto-detected) |
| `mistral_old` | | older Mistral-family models |

Older Mistral models tend to have unreliable tool calling; even newer ones are often released without official chat templates or with templates that omit tool formatting, and tokenization changes frequently between releases. YMMV.

**Client notes:**

- TabbyAPI supports any software using the OAI tool-calling API, but the standard is evolving and models are trained with different assumptions.
- **OpenCode** forces categorical sampling by default (top_p 1.0), which confuses some models — if you see occasional random gibberish, configure sampling in OpenCode (`"agent": {"build": {"top_p": 0.8}, "plan": {"top_p": 0.8}}`). OpenCode also never enables reasoning explicitly; for Gemma-4 set `force_enable_thinking: true`.
- The `/chat` assistant mode runs an agentic tool loop over MCP servers with live tool-call progress streaming (`delta.tool_text`) — [Web Frontend](web-frontend.md) and [Auxiliary Services — MCP](auxiliary-services.md#mcp-bridge).

## Structured output

**JSON schema, regex and EBNF grammar filters work on the MP + MTP speculative path** (they previously fell back to plain decoding on MP): the mask is applied to the target's verified logits, with the recommit / completed-state / mask-perf paths audited for batch. Banned strings likewise; proactive `ban_regex`/`ban_slop` masks ride the speculative accept walk directly ([Sampling](sampling.md)). Requests with filters run solo on the batch scheduler (not MTP-eligible) but keep the mask semantics.

## Related

[Usage](usage.md) · [Model Support](model-support.md) · [Sampling](sampling.md) · [Speculative Decoding](drafting.md) · [Server Options](server-options.md)
