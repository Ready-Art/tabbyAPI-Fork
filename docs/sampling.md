# Sampling & Sampler Overrides

Clients can send sampler parameters you are unaware of — or none at all. Sampler overrides are TabbyAPI's flexible proxy for adding or forcing sampler values before generation; the fork adds proactive ban filters that ride the speculative path.

## Sampler overrides

All supported samplers are listed in [`sampler_overrides/sample_preset.yml`](../sampler_overrides/sample_preset.yml). Setup:

1. Create a new YML in `sampler_overrides/` (or duplicate `sample_preset.yml`).
2. Adjust the samplers you want to override.
3. Save and name the file.
4. Set `sampling.override_preset` in config.yml to the preset name.

Overrides can also be switched at runtime via the `/v1/sampling/override` endpoint set ([API docs](https://theroyallab.github.io/tabbyAPI/#operation/list_sampler_overrides_v1_sampling_override_list_get)).

Each entry takes `override` (the value), `force` (always wins over the client) and, for list-valued samplers, `additive` (append to what the client sends):

```yml
# Client sends no top_p → fall back to 0.7 instead of the neutral 1.0:
top_p:
  override: 0.7
  force: False

# Client forces top_k 30 and you don't want that → force 0 no matter what:
top_k:
  override: 0
  force: True

# Client sends stop strings → append yours:
stop:
  override: ["a"]
  force: False
  additive: True
```

> **`safe_defaults`:** config_sample.yml ships this preset because many frontends send no sampler settings. If you are testing metrics or experimenting, remove `safe_defaults` from `sampling.override_preset`.

### The sampler list

Grouped as in `sample_preset.yml` (the authoritative list, with defaults):

- **Misc generation:** `max_tokens`, `min_tokens`, `stop`, `banned_strings`, `token_healing`, `speculative_ngram`, `generate_window`.
- **Temperature:** `temperature`, `temperature_last`, `min_temp`, `max_temp`, `temp_exponent`, `smoothing_factor`.
- **Alphabet soup:** `top_k`, `top_p`, `top_a`, `min_p`, `tfs`, `typical`, `skew`, `xtc_probability`, `xtc_threshold`.
- **Penalties:** `frequency_penalty`, `presence_penalty`, `repetition_penalty`, `repetition_decay`, `penalty_range`.
- **DRY:** `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_range` (alias `dry_penalty_last_n`; 0 = unlimited on exl2), `dry_sequence_breakers`.
- **Mirostat:** `mirostat_mode`, `mirostat_tau`, `mirostat_eta`.
- **Token options:** `add_bos_token`, `ban_eos_token`, `logit_bias`, `banned_tokens`, `allowed_tokens`.
- **CFG:** `cfg_scale`, `negative_prompt`.
- **Adaptive-P:** `adaptive_target`, `adaptive_decay`.
- **Loop detection:** `loop_detect_window`.

DRY penalizes repeated sequences beyond `dry_allowed_length` with a geometric penalty (`dry_base`), scoped to `dry_range` tokens and reset at `dry_sequence_breakers`. The engine keeps DRY out of open thought channels (it applies to the answer), so legitimate reasoning repetition is not punished. For *thought-channel* looping specifically, the fork's mechanism is the **thought-loop guard** — it detects sustained near-verbatim thought periods and forces the answer channel, independent of sampler settings ([Reasoning & Tool Calling](reasoning-and-tools.md#thought-loop-guard-default-on)).

**Sampling seed:** requests accept an integer `seed` — reproducible sampling on the MP + MTP path (per-job RNG scalar; per-row RNG offset by row in batch, so concurrent rows with the same seed draw distinct streams). `null` = global RNG. [Usage](usage.md#other-request-fields).

## `ban_regex` — proactive regex masking (opt-in, default off)

Hard-ban regex patterns from the **generated** text (antislop-style banlists, e.g. the "not X but Y" constructions). Unlike `banned_strings` (detect-and-rewind, solo jobs only) and validate-and-backtrack designs, this is **proactive logit masking**: at every sampling position the fork computes exactly which tokens would complete a banned pattern against the generated tail and masks them before sampling. Nothing is ever rewound or regenerated.

- **Works with MP + MTP + multi-batch.** The mask applies to the target's verify logits per position (per batch row), so a banned draft token is simply rejected by the normal speculative-acceptance math. Ban-carrying rows keep the parallel acceptance-precompute fast path (the mask at position k is a pure function of the tail + the first k drafts). Also works on scalar SP/MTP and plain decode, and composes with grammar filters.
- **Config:** `sampling.ban_regex` (list of pattern strings); per-request override via the `ban_regex` body field (OAI + Kobold). A preset's `ban_regex` takes precedence over the config list. `sampling.ban_regex_file` merges an operator file at config parse. Requires the `regex` Python module (declared dependency).
- **Semantics:** patterns compile with `IGNORECASE | MULTILINE | DOTALL`; typographic apostrophes fold to `'`. Enforcement window: the last **512 characters** of generated text (patterns with unbounded repetition can only match within it). Bans apply to generated text only, not the prompt.
- **Performance:** unarmed steps are cheap (incremental partial-match tracking + literal-presence gates). When a banned construction is pending, candidate tokens come from precomputed literal indexes (e.g. only the tokens containing "but") plus signature prefilters; whole token classes are banned vectorized via a first-character index.

```yaml
sampling:
  ban_regex:
    - "\\bnot\\s+(?:just|only|merely)?\\s*(?:(?!but\\b|[.?!]).){1,50}?[,;:—–-]?\\s*but\\s+(?:also\\s+)?"
    - "\\bit'?s\\s+not\\s+(?:just|only|merely)?\\s*(?:(?!it'?s\\b|[.?!]).){1,50}?[,;:—–-]\\s*it'?s\\s+"
```

## `ban_slop` — word/phrase lists (opt-in, default off)

The word-list counterpart: hard-ban an exact list of **words/phrases** (slop lists — "delve", "a testament to", "ever-evolving landscape") from the **generated** text. Same proactive logit-mask design, same MP + MTP + multi-batch compatibility (it implements the same ban-filter protocol).

- **Config:** `sampling.ban_slop` (list of phrases); per-request override via the `ban_slop` body field. `sampling.ban_slop_file` merges an operator list at config parse (bare list, `ban_slop`/`phrases` mapping, or antislop-style `[[phrase, score], ...]`). No extra dependency.
- **Semantics (mirrors the antislop-vllm `SlopPhraseValidator`):** exact phrase matching, case-insensitive; typographic apostrophes/quotes fold to ASCII. **Word-boundary aware** — a banned word does not fire inside a longer word ("cat" does not ban "cation"; "delve" still allows "delved"). A match left provisional at the text end (word-char right edge) is finalized only by a non-word char, so the filter bans the finalizing tokens rather than over-banning legitimate longer words. Generated text only.
- **Performance (the point — large lists stay cheap):** an **Aho-Corasick automaton** over the whole list scans text in O(chars) **independent of the number of phrases**. Continuation completions reduce to "token starts with the phrase's remaining suffix", cached per suffix engine-wide; internal-match ban sets apply as precomputed index tensors (vectorized). Per-position cost is flat in list size.

```yaml
sampling:
  ban_slop:
    - "delve"
    - "a testament to"
    - "ever-evolving landscape"
```

**Chat UI:** the `/chat` Rules tab exposes a one-per-line slop textarea plus an opt-in curated "common AI-slop words" preset, and opt-in antislop regex presets mirroring the operator's "not X but Y" family — merged and sent as `ban_slop`/`ban_regex` (empty = off, per chat). Both are stripped under BeaverNet/Custom text-only endpoints. Landing-page visitors see owner-written `web.regex_descriptions` instead of raw patterns.

## Related

[Server Options — sampling block](server-options.md#sampling-sampling) · [Reasoning & Tool Calling](reasoning-and-tools.md) · [Speculative Decoding](drafting.md) · [Web Frontend](web-frontend.md)
