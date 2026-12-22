import copy
import json
import os
import traceback
import typing
from functools import lru_cache
from typing import List, Optional

import torch
from exllamav2 import ExLlamaV2, ExLlamaV2Tokenizer
from exllamav2.generator.filters import ExLlamaV2Filter
from formatron.extractor import NonterminalExtractor
from formatron.formatter import FormatterBuilder
from formatron.integrations.exllamav2 import FormatterFilter, create_engine_vocabulary
from formatron.schemas import json_schema
from common.errors import GrammarTooComplexError
from common.logger import xlogger


class MuseToolEotGate(ExLlamaV2Filter):
    """Hold end-of-turn while a Muse atem tool call is still open.

    Muse emits tool calls as ` to=<tool><|message|><atem:invoke ...> ...
    </atem:invoke><|eom|>` and ends the turn with `<|eot|>`. On long writes the
    model sometimes emits `<|eot|>` BEFORE closing the invoke, truncating the
    call (the content parameter never closes -> a required-field 422 and a futile
    retry loop). This ban-style filter masks the end-of-turn tokens while an
    `<atem:invoke>` is open, so the turn cannot end mid-call; the model keeps
    generating until it closes the invoke (max_new_tokens still bounds runaway).
    Rides the batch ban precompute (is_ban_filter + state_clone).
    """

    is_ban_filter = True

    _OPEN = "<atem:invoke"
    _CLOSE = "</atem:invoke>"
    _KEEP = 64  # tail kept to catch tags split across tokens

    def __init__(self, model, tokenizer, eot_ids):
        super().__init__(model, tokenizer)
        self.eot_ids = [int(i) for i in eot_ids if i is not None and int(i) >= 0]
        self._texts = {}
        self.buf = ""
        self.pos = 0
        self.depth = 0

    def _text(self, tid):
        t = self._texts.get(tid)
        if t is None:
            t = self.tokenizer.decode(torch.tensor([tid]), decode_special_tokens=True)
            self._texts[tid] = t
        return t

    def begin(self, prefix_str):
        self.buf = ""
        self.pos = 0
        self.depth = 0

    def reset(self):
        self.buf = ""
        self.pos = 0
        self.depth = 0

    def feed(self, token):
        self.buf += self._text(int(token))
        # Walk complete invoke tags from the scan frontier, each counted once.
        # A trailing partial tag (no '>' yet, or a split close) is left for the
        # next feed by parking pos at the last '<'.
        pos = self.pos
        while True:
            oi = self.buf.find(self._OPEN, pos)
            ci = self.buf.find(self._CLOSE, pos)
            if oi < 0 and ci < 0:
                lt = self.buf.rfind("<", pos)
                pos = lt if lt >= 0 else len(self.buf)
                break
            if oi >= 0 and (ci < 0 or oi < ci):
                gt = self.buf.find(">", oi)
                if gt < 0:
                    pos = oi          # opening tag not finished yet
                    break
                self.depth += 1
                pos = gt + 1
            else:
                self.depth = max(0, self.depth - 1)
                pos = ci + len(self._CLOSE)
        self.pos = pos
        if self.pos > 4096:
            self.buf = self.buf[self.pos:]
            self.pos = 0

    def _banned(self):
        return self.eot_ids if self.depth > 0 else ()

    def apply_ban(self, lg):
        for i in self._banned():
            if i < lg.shape[-1]:
                lg[i] = -1e30
        return lg

    def allow_mask(self, vocab):
        banned = self._banned()
        if not banned:
            return None
        m = torch.ones(vocab, dtype=torch.bool)
        for i in banned:
            if i < vocab:
                m[i] = False
        return m

    # -- ExLlamaV2Filter standard protocol -----------------------------------
    # The MTP drivers ride the ban precompute (state_clone + apply_ban /
    # allow_mask) and never call these, but the PLAIN decode path hands the
    # job's whole filter list to ExLlamaV2Sampler.sample, which either takes
    # the precomputed-logit-mask route (can_mask_logits + mask_logits) or
    # falls back to next()'s allowed-token enumeration. Without them the base
    # class raised NotImplementedError on the first decode token of every
    # Muse tool-format job whose drafter was disabled (2026-12-21 crash).
    # Same full-protocol pattern as exllamav2's RegexBanFilter.

    def can_mask_logits(self):
        return True

    def use_background_worker(self):
        return False

    def prepare_logit_mask(self):
        return True

    def mask_logits(self, logits):
        return self.apply_ban(logits)

    def next(self):
        # Enumeration fallback (used when the can_mask_logits path is not taken)
        banned = self._banned()
        if not banned:
            return None, None
        banned = set(banned)
        vocab = self.tokenizer.get_vocab_size()
        return [i for i in range(vocab) if i not in banned], None

    def state_clone(self):
        c = MuseToolEotGate.__new__(MuseToolEotGate)
        c.model = self.model
        c.tokenizer = self.tokenizer
        c.sequence_str = self.sequence_str
        c.background_result = None
        c.eot_ids = self.eot_ids
        c._texts = self._texts
        c.buf = self.buf
        c.pos = self.pos
        c.depth = self.depth
        return c


def unwrap_oai_json_schema(schema) -> Optional[dict]:
    """
    Normalize the many shapes a JSON schema can arrive in and return the bare
    schema document (the part formatron understands).

    Clients send at least four different things:

    1. A bare JSON Schema:            {"type": "object", "properties": {...}}
    2. The OAI named-schema wrapper:  {"name": "x", "strict": true,
                                       "schema": {"type": "object", ...}}
       (this is what `response_format: {type: "json_schema", json_schema: {...}}`
       carries, and it is also what most SDKs put in `json_schema`)
    3. The wrapper with an extra nesting level from some SDKs:
                                      {"json_schema": {"name": ..., "schema": ...}}
    4. A JSON-encoded string of any of the above.

    Returns None when the value cannot be interpreted as a schema.
    """

    # 4. JSON string
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except (json.JSONDecodeError, ValueError):
            xlogger.error(
                "Skipping because the JSON schema is a string that could not be parsed.",
                {"schema": schema},
            )
            return None

    if not isinstance(schema, dict):
        return None

    # 3. `{"json_schema": {...}}` (some SDKs wrap the wrapper)
    inner = schema.get("json_schema")
    if isinstance(inner, dict) and ("schema" in inner or "name" in inner):
        schema = inner
    elif isinstance(inner, str):
        try:
            schema = json.loads(inner)
        except (json.JSONDecodeError, ValueError):
            return None

    # 2. OAI named-schema wrapper: `{"name": ..., "strict": ..., "schema": {...}}`
    #    Only unwrap when `schema` really is a nested schema document, so a
    #    legitimate schema that happens to have a `schema` property is untouched.
    if isinstance(schema, dict) and "name" in schema and isinstance(schema.get("schema"), dict):
        schema = schema["schema"]

    if not isinstance(schema, dict):
        return None

    # Copy so we never mutate the request object that the caller still owns.
    schema = dict(schema)

    # Formatron compatibility: it cannot handle a union `type` list, and it
    # rejects a schema with no `type` at all. Both are common in real payloads
    # (nullable objects from pydantic/zod, and shorthand object schemas).
    t = schema.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        if len(non_null) == 1:
            schema["type"] = non_null[0]
    elif t is None and any(
        k in schema for k in ("properties", "required", "additionalProperties", "patternProperties")
    ):
        schema["type"] = "object"

    return schema


class LeadingCharacterFilter(ExLlamaV2Filter):
    """
    Force the first sampled character of a generation to be `char`.

    A JSON-schema formatter accepts arbitrary leading whitespace before the value
    and does not require the value to be an object/array, so under sampling the
    model can open with newlines/indentation and then hit max_tokens inside that
    whitespace -- the client receives a blank/whitespace "string" where it
    expected an object. Pinning the first character removes that failure mode.

    This filter constrains exactly one token and then goes completely inert. It
    stays on the fast precomputed logit-mask path so it does not degrade the
    schema filter's performance.
    """

    def __init__(self, model: ExLlamaV2, tokenizer: ExLlamaV2Tokenizer, char: str):
        super().__init__(model, tokenizer)
        self.char = char
        self._done = False
        self._mask: Optional[torch.Tensor] = None

    def clone(self, c=None):
        if c is None:
            c = LeadingCharacterFilter.__new__(LeadingCharacterFilter)
        c.model = self.model
        c.tokenizer = self.tokenizer
        c.sequence_str = self.sequence_str
        c.char = self.char
        c._done = self._done
        c._mask = self._mask
        return c

    def _allowed_mask(self) -> torch.Tensor:
        """Boolean mask (size = vocab) of tokens whose piece starts with `char`."""

        if self._mask is None:
            pieces = self.tokenizer.get_id_to_piece_list()
            self._mask = torch.tensor(
                [bool(p) and p[0] == self.char for p in pieces], dtype=torch.bool
            )
        return self._mask

    def begin(self, prefix_str: str) -> None:
        self._done = False

    def reset(self) -> None:
        self._done = False

    def feed(self, token: int):
        # One token is all we constrain; afterwards this filter is inert.
        self._done = True

    # Fast path: precomputed logit mask.

    def can_mask_logits(self) -> bool:
        return True

    def use_background_worker(self) -> bool:
        return False

    def prepare_logit_mask(self) -> bool:
        return True

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self._done:
            return logits
        mask = self._allowed_mask()
        if mask.numel() != logits.numel():
            return logits
        out = logits.clone()
        out[~mask.to(logits.device)] = float("-inf")
        return out

    def get_next(self, mask: bool = False):
        if mask:
            # The sampler asserts this is True when using the logit-mask path.
            return True
        if self._done:
            return None, None
        return self._allowed_mask().nonzero().flatten().tolist(), set()

    def is_completed(self) -> bool:
        # This filter pins one character then goes INERT (allows everything); it
        # never reaches the formatter's "document complete -> EOS-only" state.
        # Returning False keeps the batch mask builder on the get_next() path,
        # which yields no constraint once _done. True would force EOS-only and
        # truncate the generation after its first character.
        return False


def _leading_character(schema: dict) -> Optional[str]:
    """Return the character a valid instance of `schema` must start with, if known."""

    t = schema.get("type")

    # `type` may legitimately be a list of alternatives, e.g. ["object", "null"]
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        t = non_null[0] if len(non_null) == 1 else None

    if t == "array":
        return "["
    if t == "object":
        return "{"

    # Untyped but structurally object-ish: still must be a JSON object.
    if t is None and any(
        k in schema for k in ("properties", "required", "additionalProperties", "patternProperties")
    ):
        return "{"

    return None


# formatron's JSON-schema engine only accepts a root of type object or array:
#
#     ValueError: Root schema type must be 'object' or 'array'
#
# A root scalar is legal JSON Schema (and clients do send it -- a bare
# {"type": "string"} for a classification reply, a nullable {"type": ["string",
# "null"]}, and so on). Rather than drop the constraint entirely and let the
# model emit prose, fall back to an equivalent regex constraint for the root
# scalar. Returns (pattern, leading_character) or None when the schema is not a
# plain scalar we can express.
_SCALAR_PATTERNS = {
    "string": r'"[^"\\]*(\\.[^"\\]*)*"',
    "integer": r"-?(0|[1-9][0-9]*)",
    "number": r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?",
    "boolean": r"true|false",
    "null": r"null",
}

_SCALAR_LEADING = {
    "string": '"',
    "integer": "-",
    "number": "-",
    "boolean": None,   # 't' or 'f'
    "null": "n",
}


def _scalar_root_pattern(schema: dict) -> Optional[tuple]:
    """Regex + leading character for a scalar-root schema, else None."""

    t = schema.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        if len(non_null) != 1:
            return None
        t = non_null[0]
    if t not in _SCALAR_PATTERNS:
        return None
    # An enum/const root is expressible exactly; prefer that over the broad type.
    values = schema.get("enum")
    if isinstance(values, list) and values:
        import json as _json
        alts = []
        for v in values:
            try:
                alts.append(_json.dumps(v, ensure_ascii=False))
            except Exception:
                return None
        return ("|".join(alts), alts[0][:1] if alts else None)
    if "const" in schema:
        import json as _json
        try:
            lit = _json.dumps(schema["const"], ensure_ascii=False)
        except Exception:
            return None
        return (lit, lit[:1])
    return (_SCALAR_PATTERNS[t], _SCALAR_LEADING.get(t))


# ---------------------------------------------------------------------------
# Schema complexity guard (structured-output freeze, BUG 123)
# ---------------------------------------------------------------------------
# formatron compiles a JSON schema into a KBNF pushdown automaton inside
# ``kbnf.InternalEngine.__init__`` (reached from ``FormatterBuilder.build``).
# That compiler is exponential in the number of *optional* properties per
# object -- every subset and ordering of absent keys is a distinct production --
# and in the width of array cardinality ranges.
#
# For a perfectly legal schema it does not merely get slow: it spins at 100%
# CPU for minutes to forever. Run synchronously on the asyncio event-loop
# thread (as it was inside ``assign_gen_params``), that wedges the WHOLE
# server: no new request is accepted, every GPU sits at 0%, and only a process
# restart recovers it. (Reproduced with ``{"type": "object", "properties":
# {30 x {"type": "string"}}, "additionalProperties": true}``.)
#
# Defence is two-layered:
#   1. This structural guard rejects known-pathological shapes up front
#      (cheap single tree walk, no formatron/kbnf work).
#   2. The actual build runs OFF the event loop with a timeout (see
#      ``generate_gen`` in backends/exllamav2/model.py). kbnf's compiler
#      RELEASES the GIL (measured), so a slow build in a worker thread cannot
#      wedge the loop; on timeout the request fails with a 400 while the
#      server keeps serving. The guard alone is NOT sufficient: measured
#      compile times show guard-passing schemas (12 optional props, 8 optional
#      + additionalProperties:false, string maxLength 1000) still exceeding
#      25 s, which is why the off-loop build is the hard guarantee.
# Limits are tunable (or the guard disabled) via the environment.

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


_MAX_SCHEMA_NODES = _env_int("TABBY_GRAMMAR_MAX_NODES", 4000)
_MAX_OPTIONAL_PROPS_PER_OBJECT = _env_int("TABBY_GRAMMAR_MAX_OPTIONAL_PROPS", 12)
_MAX_OPTIONAL_PROPS_TOTAL = _env_int("TABBY_GRAMMAR_MAX_OPTIONAL_TOTAL", 32)
_MAX_ARRAY_SPAN = _env_int("TABBY_GRAMMAR_MAX_ARRAY_SPAN", 64)
# Nesting MULTIPLIES the optional-property cost (each level's absent-key
# combinations combine with the next), so a per-object cap alone is not enough:
# four nested objects with 12 optional properties each is 2^48 productions.
# This score sums 2**optional over every object, which grows multiplicatively
# with depth while staying additive across siblings.
_MAX_SCHEMA_SCORE = _env_int("TABBY_GRAMMAR_MAX_SCORE", 8192)
# kbnf expands counted character repetition like array cardinality: a string
# with maxLength 1000 compiles for >25 s (measured), so the length SPAN needs
# the same structural cap as minItems/maxItems.
_MAX_STRING_SPAN = _env_int("TABBY_GRAMMAR_MAX_STRING_SPAN", 64)
_GRAMMAR_GUARD_OFF = os.environ.get("TABBY_GRAMMAR_GUARD", "on").lower() in (
    "0", "off", "false", "no"
)


def _resolve_local_ref(root, ref):
    """Resolve a local ``#/...`` JSON pointer, or None when external/invalid."""

    if ref == "#":
        return root
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    node = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            if part not in node:
                return None
            node = node[part]
        elif isinstance(node, list):
            try:
                node = node[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return node


def _schema_complexity(schema: dict) -> dict:
    """Walk a schema and report the metrics that drive KBNF compile blow-up."""

    stats = {
        "nodes": 0,
        "optional_total": 0,
        "worst_object": 0,
        "worst_object_path": "",
        "worst_array_span": 0,
        "worst_array_path": "",
        "worst_string_span": 0,
        "worst_string_path": "",
        "score": 0,
        "score_path": "",
    }
    # Local $ref targets already expanded, so a recursive schema is followed once
    # per definition instead of infinitely.
    seen_refs = set()

    def walk(node, path, depth, mult=1):
        if depth > 96:
            return
        stats["nodes"] += 1

        if isinstance(node, list):
            for i, sub in enumerate(node):
                walk(sub, "%s[%d]" % (path, i), depth + 1, mult)
            return
        if not isinstance(node, dict):
            return

        ref = node.get("$ref")
        if isinstance(ref, str) and ref not in seen_refs:
            seen_refs.add(ref)
            target = _resolve_local_ref(schema, ref)
            if target is not None:
                walk(target, "%s->%s" % (path, ref), depth + 1, mult)

        props = node.get("properties")
        if isinstance(props, dict):
            required = node.get("required")
            req = set(required) if isinstance(required, list) else set()
            n_opt = sum(1 for k in props if k not in req)
            if n_opt > stats["worst_object"]:
                stats["worst_object"] = n_opt
                stats["worst_object_path"] = path
            stats["optional_total"] += n_opt
            # 2**n_opt productions for this object, MULTIPLIED down the nesting
            # chain: an absent-key combination at one level combines with every
            # combination below it. Capped so a deep chain cannot overflow.
            mult = mult * (1 << min(n_opt, 24))
            if mult > stats["score"]:
                stats["score"] = mult
                stats["score_path"] = path
            for k, sub in props.items():
                walk(sub, "%s.%s" % (path, k), depth + 1, mult)

        for key in (
            "items", "additionalProperties", "patternProperties", "prefixItems",
            "allOf", "anyOf", "oneOf", "not", "if", "then", "else", "contains",
            "propertyNames", "dependentSchemas", "$defs", "definitions",
        ):
            sub = node.get(key)
            if isinstance(sub, dict):
                if key in ("additionalProperties", "items", "not", "if", "then", "else"):
                    walk(sub, "%s.%s" % (path, key), depth + 1, mult)
                else:
                    for k, v in sub.items():
                        walk(v, "%s.%s.%s" % (path, key, k), depth + 1, mult)
            elif isinstance(sub, list):
                for i, v in enumerate(sub):
                    walk(v, "%s.%s[%d]" % (path, key, i), depth + 1, mult)

        mn, mx = node.get("minItems"), node.get("maxItems")
        if isinstance(mn, int) and isinstance(mx, int) and mx >= mn:
            span = mx - mn
            if span > stats["worst_array_span"]:
                stats["worst_array_span"] = span
                stats["worst_array_path"] = path

        # Counted character repetition: maxLength expands per-length in the
        # compiler. Unbounded strings (no maxLength) are a Kleene star and
        # cheap; only a finite span costs productions.
        smx = node.get("maxLength")
        if isinstance(smx, int) and smx >= 0:
            smn = node.get("minLength")
            span = smx - (smn if isinstance(smn, int) and smn >= 0 else 0)
            if span > stats["worst_string_span"]:
                stats["worst_string_span"] = span
                stats["worst_string_path"] = path

    walk(schema, "$", 0)
    return stats


_RELAX_STRINGS_OFF = os.environ.get("TABBY_GRAMMAR_RELAX_STRINGS", "on").lower() in (
    "0", "off", "false", "no"
)


def _relax_oversized_string_bounds(schema: dict) -> list:
    """Drop string length bounds that kbnf cannot compile without blowing up.

    kbnf expands a counted character repetition ``{m,M}`` per-length (O(M^2)
    grammar): a maxLength of a few thousand wedges the compiler for minutes,
    which is why the structural guard rejects it. Engines like vLLM's xgrammar /
    llguidance compile bounded repetition as a counter automaton and do not have
    this cliff; kbnf (a compiled Rust lib) does, and we cannot change its
    expansion. An UNBOUNDED string is a Kleene star kbnf compiles as a cheap loop
    -- the common, fast path every schema without maxLength already takes.

    So for a free-text string whose finite length span exceeds the compile-safe
    cap, relax the oversized bound(s) to unbounded rather than reject the whole
    schema. The exact upper character cap on a free-text field is rarely essential
    (max_tokens already bounds the output); the string type, structure, pattern
    and every other constraint are preserved. Pattern / substring_of strings are
    left alone (formatron already ignores their length and compiles via regex).
    Returns the list of relaxed paths for a transparent warning. No-op for schemas
    whose bounds are already within the cap, so working schemas are unchanged.
    """

    if _RELAX_STRINGS_OFF:
        return []
    relaxed = []

    def walk(node, path):
        if isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, "%s[%d]" % (path, i))
            return
        if not isinstance(node, dict):
            return
        if "pattern" not in node and "substring_of" not in node:
            mx = node.get("maxLength")
            if isinstance(mx, int) and mx > _MAX_STRING_SPAN:
                del node["maxLength"]
                relaxed.append("%s.maxLength=%d" % (path, mx))
            mn = node.get("minLength")
            if isinstance(mn, int) and mn > _MAX_STRING_SPAN:
                del node["minLength"]
                relaxed.append("%s.minLength=%d" % (path, mn))
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                walk(v, "%s.%s" % (path, k))

    walk(schema, "$")
    return relaxed


def _fix_exact_length_arrays(schema: dict) -> list:
    """Give EXACT-length arrays (minItems == maxItems) an explicit prefixItems.

    formatron's sequence_metadata miscompiles min == max WITHOUT prefixItems:
    the rule-emitting loop `range(1, max_items + 1 - common)` runs zero times,
    so the array nonterminal itself is never defined -> "KBNF semantics error:
    the nonterminal `__json_0_N` is not defined" -> request abort (observed
    live 2026-12-09 on zod `.length(5)` / `.length(3)` schemas). Adding
    prefixItems of N item copies WHILE KEEPING minItems/maxItems takes the
    prefix branch, which emits exactly the full-length production (verified:
    ']' disallowed until all N items are present). prefixItems ALONE would
    allow any length 1..N, so the bounds must stay. Returns the rewritten
    paths for a transparent log line. No-op otherwise."""
    fixed = []

    def walk(node, path):
        if isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, "%s[%d]" % (path, i))
            return
        if not isinstance(node, dict):
            return
        mn, mx = node.get("minItems"), node.get("maxItems")
        if (isinstance(mn, int) and isinstance(mx, int) and mn == mx
                and mn >= 0 and "prefixItems" not in node):
            item = node.get("items")
            if isinstance(item, dict) or item is None or item is True:
                base = item if isinstance(item, dict) else {}
                node["prefixItems"] = [copy.deepcopy(base) for _ in range(mn)]
                fixed.append("%s.length=%d" % (path, mn))
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                walk(v, "%s.%s" % (path, k))

    walk(schema, "$")
    return fixed


def guard_schema_complexity(schema: dict) -> None:
    """Raise GrammarTooComplexError when the schema would wedge the compiler.

    Runs before any formatron/kbnf work. Cheap (a single tree walk) and purely
    structural, so it never changes the generated grammar for schemas that pass.
    """

    if _GRAMMAR_GUARD_OFF:
        return

    stats = _schema_complexity(schema)
    problems = []
    if stats["nodes"] > _MAX_SCHEMA_NODES:
        problems.append(
            "%d schema nodes (limit %d)" % (stats["nodes"], _MAX_SCHEMA_NODES)
        )
    if stats["worst_object"] > _MAX_OPTIONAL_PROPS_PER_OBJECT:
        problems.append(
            "%d optional properties in one object at %s (limit %d)"
            % (stats["worst_object"], stats["worst_object_path"],
               _MAX_OPTIONAL_PROPS_PER_OBJECT)
        )
    if stats["optional_total"] > _MAX_OPTIONAL_PROPS_TOTAL:
        problems.append(
            "%d optional properties in total (limit %d)"
            % (stats["optional_total"], _MAX_OPTIONAL_PROPS_TOTAL)
        )
    if stats["score"] > _MAX_SCHEMA_SCORE:
        problems.append(
            "grammar complexity score %d at %s (limit %d; driven by nested "
            "optional properties)"
            % (stats["score"], stats["score_path"], _MAX_SCHEMA_SCORE)
        )
    if stats["worst_array_span"] > _MAX_ARRAY_SPAN:
        problems.append(
            "array cardinality span %d at %s (limit %d)"
            % (stats["worst_array_span"], stats["worst_array_path"],
               _MAX_ARRAY_SPAN)
        )
    if stats["worst_string_span"] > _MAX_STRING_SPAN:
        problems.append(
            "string length span %d at %s (limit %d)"
            % (stats["worst_string_span"], stats["worst_string_path"],
               _MAX_STRING_SPAN)
        )
    if not problems:
        return

    raise GrammarTooComplexError(
        "This JSON schema is too complex to compile into a grammar constraint "
        "and would hang the server: "
        + "; ".join(problems)
        + ". Mark the fields you need in `required` (optional properties are "
        "exponential for the grammar compiler), narrow `minItems`/`maxItems` "
        "and `minLength`/`maxLength`, "
        "or split the schema into smaller objects. Limits are tunable via "
        "TABBY_GRAMMAR_MAX_OPTIONAL_PROPS / _MAX_OPTIONAL_TOTAL / _MAX_NODES / "
        "_MAX_ARRAY_SPAN / _MAX_STRING_SPAN; TABBY_GRAMMAR_GUARD=off disables "
        "the check (the off-loop build timeout still applies)."
    )


class ThoughtGateSpec:
    """Immutable per-job thought-phase gate config: channel tag token ids plus
    the initial gate state derived from the rendered prompt tail.

    muse_channel: Muse-Glimmer emits EVERY phase as a recipient channel
    " to=<recipient><|message|>": to=self is reasoning, to=user/commentary is the
    answer, to=<tool> is a tool call. The gate must treat a non-self recipient
    header as the start of the ANSWER (activate the grammar AFTER "<|message|>",
    never feeding the header tokens to it) rather than "model skipped thinking"
    -- feeding " to=commentary..." to a JSON grammar rejects the header and used
    to crash the whole scheduler (kbnf try_accept_new_token ValueError)."""

    __slots__ = ("start_ids", "end_ids", "initial", "muse_channel",
                 "to_prefix", "message_tag", "self_body")

    def __init__(self, start_ids, end_ids, initial, muse_channel=False):
        self.start_ids = tuple(int(t) for t in start_ids)
        self.end_ids = tuple(int(t) for t in end_ids)
        self.initial = initial
        self.muse_channel = muse_channel
        # Opener layout " to" + "=self" + "<|message|>" -> prefix / delimiter /
        # self-recipient body. A recipient body != self_body marks an answer/tool
        # channel whose content begins right after the "<|message|>" delimiter.
        self.to_prefix = self.start_ids[:1]
        self.message_tag = self.start_ids[-1:]
        self.self_body = self.start_ids[1:-1]


def make_thought_gate(prompt, tokenizer, start_token, end_token,
                      suppress_header=None, muse_channel=False):
    """Build the thought-phase gate for a structured-output job, or None when
    the model has no reasoning channel configured.

    Initial state from the prompt tail (mirrors the reasoning-budget
    start_open detection):
      * ends with the closer tag  -> "active"  (thinking-off templates prefill
        a closed empty thought block; generation starts in the answer phase)
      * ends with the opener tag  -> "thought" (force_thought_block / template
        prefill left the channel open)
      * otherwise                 -> "armed"   (the model may open the channel
        itself, or skip thinking; the first generated tokens decide)
    """
    if not start_token or not end_token:
        return None
    try:
        # encode() returns a (1, L) batch tensor -- flatten before tolist(),
        # exactly like hooks._prepare_force (a nested list breaks int()).
        s_enc = tokenizer.encode(start_token, encode_special_tokens=True)
        e_enc = tokenizer.encode(end_token, encode_special_tokens=True)
        start_ids = s_enc.view(-1).tolist() if hasattr(s_enc, "view") else list(s_enc)
        end_ids = e_enc.view(-1).tolist() if hasattr(e_enc, "view") else list(e_enc)
    except Exception:
        return None
    if not start_ids or not end_ids:
        return None
    tail = (prompt or "").rstrip()
    opener_full = (start_token + (suppress_header or "")).rstrip()
    if tail.endswith(end_token):
        initial = "active"
    elif tail.endswith(opener_full) or tail.endswith(start_token):
        initial = "thought"
    else:
        initial = "armed"
    return ThoughtGateSpec(start_ids, end_ids, initial, muse_channel=muse_channel)


class ThoughtPhaseFilter(ExLlamaV2Filter):
    """Thought-phase gate around a grammar/structured-output filter.

    Structured output must constrain the ANSWER, not the reasoning channel.
    With thinking enabled the model opens its thought channel right after the
    generation prompt; a JSON grammar masking those first tokens forbids the
    opener and forces JSON while the model is still in its thinking phase --
    observed as an immediate repetition-attractor collapse ("own own own" for
    thousands of tokens, 2026-12-09). The gate keeps the wrapped filter inert
    until the thought channel closes (or the model skips thinking / emits a
    stray closer), then activates it fresh on the first answer token. This
    mirrors the OAI collector's reasoning/content phase tracking, so the
    grammar and the parser agree on where the answer starts.

    States: "active" (delegate everything), "armed" (buffer the first tokens
    waiting for a channel tag), "thought" (inert until the closer tag).
    """

    def __init__(self, inner, spec):
        super().__init__(inner.model, inner.tokenizer)
        self.inner = inner
        self.spec = spec
        self.state = spec.initial
        self.pending = []

    def _activate(self, feed_pending):
        self.state = "active"
        if feed_pending:
            self.inner.begin("")
            for t in self.pending:
                try:
                    self.inner.feed(int(t))
                except Exception:
                    # The buffered tokens were generated while the gate was inert
                    # (unmasked), so they need not fit the grammar -- e.g. a Muse
                    # recipient header or a stray thought token. A rejection here
                    # must NOT propagate (it used to terminate every job): reset
                    # the engine and constrain from the next live token instead.
                    self.inner.begin("")
                    break
        self.pending = []

    def feed(self, token):
        t = int(token)
        if self.state == "active":
            self.inner.feed(t)
            return
        self.pending.append(t)
        if self.state == "armed":
            p = tuple(self.pending)
            if p == self.spec.start_ids:
                self.state = "thought"
                self.pending = []
            elif p == self.spec.end_ids:
                self._activate(False)
            elif (self.spec.start_ids[:len(p)] == p
                  or self.spec.end_ids[:len(p)] == p):
                pass                      # still a possible tag prefix
            elif self.spec.muse_channel and p[:1] == self.spec.to_prefix:
                # A non-self Muse recipient header (" to=commentary/user/<tool>
                # <|message|>") -- the ANSWER/tool phase, not "skipped thinking".
                # Skip the header and activate on the content after "<|message|>".
                self.state = "header"
            else:
                self._activate(True)      # model skipped thinking
        elif self.state == "header":
            # Accumulate the recipient header through its "<|message|>" delimiter,
            # then activate the grammar on the answer content (header not fed).
            p = tuple(self.pending)
            if len(p) >= 2 and p[-1:] == self.spec.message_tag:
                self._activate(False)
            elif len(p) > 16:
                self._activate(True)      # no delimiter -- treat as prose answer
        else:                             # "thought": watch for the closer
            n = len(self.spec.end_ids)
            if len(self.pending) >= n and tuple(self.pending[-n:]) == self.spec.end_ids:
                if self.spec.muse_channel:
                    # Muse closes thought with "<|eom|>" then opens the answer
                    # channel " to=commentary<|message|>"; skip that header too.
                    self.state = "header"
                    self.pending = []
                else:
                    self._activate(False)
            elif len(self.pending) >= n:
                self.pending = self.pending[-(n - 1):] if n > 1 else []

    def begin(self, prefix_str):
        self.state = self.spec.initial
        self.pending = []
        self.inner.begin(prefix_str)

    def reset(self):
        # The driver's external-trim resync resets then re-feeds the emission
        # history; restoring the prompt-derived initial state replays the
        # channel transitions correctly.
        self.state = self.spec.initial
        self.pending = []
        if hasattr(self.inner, "reset"):
            self.inner.reset()
        else:
            self.inner.begin("")

    def clone(self, c=None):
        if c is None:
            c = ThoughtPhaseFilter.__new__(ThoughtPhaseFilter)
        c.model = self.model
        c.tokenizer = self.tokenizer
        c.sequence_str = self.sequence_str
        c.background_result = None
        c.inner = self.inner.clone()
        c.spec = self.spec
        c.state = self.state
        c.pending = list(self.pending)
        return c

    # -- filter protocol: inert while gated, transparent when active --

    def is_completed(self):
        # Not every inner filter implements is_completed (LeadingCharacterFilter
        # does not). The batch driver's mask builder calls this on every active
        # step; an unguarded inner call raised AttributeError and dropped the
        # constraint for the whole generation. Treat a missing method as "not
        # completed" -- the inner's get_next() path still constrains correctly.
        return (self.state == "active"
                and callable(getattr(self.inner, "is_completed", None))
                and self.inner.is_completed())

    @property
    def _formatter(self):
        # The batch driver's fast path reads f._formatter._engine directly;
        # expose it only when active so a gated filter stays unconstrained.
        return self.inner._formatter if self.state == "active" else None

    def next(self):
        if self.state != "active":
            return None, None
        return self.inner.next()

    def next_set(self):
        if self.state != "active":
            return None, None
        return self.inner.next_set()

    def get_next(self, mask: bool = False):
        # The batch driver's mask builder calls get_next() directly; without
        # this override __getattr__ delegates to the inner filter even while
        # gated, and the not-yet-begun kbnf engine raises (swallowed as
        # "constraint dropped for this step" warnings on every Muse thought/
        # header step). An inert gate means NO constraint — say so explicitly.
        if self.state != "active":
            return None, None
        return self.inner.get_next(mask)

    def use_background_worker(self):
        return self.inner.use_background_worker()

    def can_mask_logits(self):
        return self.inner.can_mask_logits()

    def prepare_logit_mask(self):
        if self.state != "active":
            return True
        return self.inner.prepare_logit_mask()

    def mask_logits(self, logits):
        if self.state != "active":
            return logits
        return self.inner.mask_logits(logits)

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


class ExLlamaV2Grammar:
    """ExLlamaV2 class for various grammar filters/parsers."""

    filters: List[ExLlamaV2Filter]

    def __init__(self):
        self.filters = []

    def add_json_schema_filter(
        self,
        schema: dict,
        model: ExLlamaV2,
        tokenizer: ExLlamaV2Tokenizer,
        thought_gate: "ThoughtGateSpec | None" = None,
    ):
        """Adds an ExllamaV2 filter based on a JSON schema."""

        # Create the parser
        try:
            # Normalize OAI wrapper / JSON-string shapes down to a bare schema.
            schema = unwrap_oai_json_schema(schema)
            if schema is None:
                xlogger.error(
                    "Skipping because the JSON schema couldn't be interpreted.",
                    {"schema": schema},
                )
                return

            # Relax oversized free-text string length bounds to unbounded before
            # the guard: kbnf expands counted repetition per-length and would wedge
            # on a maxLength of a few thousand (the guard would otherwise reject the
            # whole schema). Unbounded strings compile as a cheap Kleene star.
            relaxed = _relax_oversized_string_bounds(schema)
            if relaxed:
                xlogger.warning(
                    "Relaxed oversized string length bound(s) to unbounded so the "
                    "grammar compiles (kbnf expands counted repetition per-length; "
                    "the exact character cap is dropped, max_tokens still bounds "
                    "output). Set TABBY_GRAMMAR_RELAX_STRINGS=off to reject instead.",
                    {"relaxed": relaxed},
                )

            # Exact-length arrays (minItems == maxItems, e.g. zod .length(N))
            # miscompile in kbnf (undefined nonterminal -> request abort);
            # adding prefixItems while keeping the bounds takes the compiling
            # prefix branch and preserves the exact cardinality.
            fixed_arrays = _fix_exact_length_arrays(schema)
            if fixed_arrays:
                xlogger.info(
                    "Added prefixItems to exact-length array(s) so the grammar "
                    "compiles; cardinality and item types are preserved.",
                    {"fixed": fixed_arrays},
                )

            # Refuse known-pathological schemas up front (structured-output
            # freeze, BUG 123). The off-loop build timeout in generate_gen is
            # the hard guarantee; this guard fails fast without burning a
            # worker thread on a schema that can never compile.
            guard_schema_complexity(schema)

            leading_character = _leading_character(schema)

            # formatron rejects a scalar root. Express it as a regex instead of
            # silently dropping the constraint (which let the model answer in
            # prose for a schema that asked for a bare string/number).
            scalar = None
            root_type = schema.get("type")
            if isinstance(root_type, list):
                non_null = [x for x in root_type if x != "null"]
                root_type = non_null[0] if len(non_null) == 1 else root_type
            if root_type not in ("object", "array") and root_type is not None:
                scalar = _scalar_root_pattern(schema)

            if scalar is not None:
                pattern, leading_character = scalar
                f = FormatterBuilder()
                f.append_line(f"{f.regex(pattern)}")
            else:
                # Add fields required by formatron if not present
                if "$id" not in schema:
                    schema["$id"] = "https://example.com/example.json"
                if "$schema" not in schema:
                    schema["$schema"] = "http://json-schema.org/draft-07/schema#"

                # Validate schema and create formatter
                schema = json_schema.create_schema(schema)
                f = FormatterBuilder()
                f.append_line(f"{f.json(schema)}")
        except GrammarTooComplexError:
            # Surface to the client as a 400 (see generate_gen / endpoints).
            # Silently dropping the constraint here would hand back unconstrained
            # prose for a request that demanded structured output.
            raise
        except Exception:
            traceback.print_exc()
            xlogger.error(
                "Skipping because the JSON schema couldn't be parsed. "
                "Please read the above error for more information.",
                {"schema": schema, "exception": traceback.format_exc()},
            )

            return

        lmfilter = _create_formatter_filter(model, tokenizer, f)
        if thought_gate is not None:
            lmfilter = ThoughtPhaseFilter(lmfilter, thought_gate)

        # Append the filters
        self.filters.append(lmfilter)

        # A JSON schema formatter accepts any amount of leading whitespace before
        # the value, and it does not force the value to be an object/array. Under
        # sampling the model can therefore open with newlines/indentation and then
        # run out of max_tokens inside that whitespace, returning an empty-looking
        # response (and a client-side "expected object, received string" error).
        # Pin the first character so the value always starts as JSON.
        if leading_character is not None:
            try:
                lead = LeadingCharacterFilter(model, tokenizer, leading_character)
                if thought_gate is not None:
                    lead = ThoughtPhaseFilter(lead, thought_gate)
                self.filters.append(lead)
            except Exception:
                xlogger.error(
                    "Could not build the JSON leading-character guard filter; "
                    "continuing with the schema filter only.",
                    {"exception": traceback.format_exc()},
                )

    def add_regex_filter(
        self,
        pattern: str,
        model: ExLlamaV2,
        tokenizer: ExLlamaV2Tokenizer,
        thought_gate: "ThoughtGateSpec | None" = None,
    ):
        """Adds an ExllamaV2 filter based on regular expressions."""

        # Create the parser
        try:
            # Validate regex and create formatter
            f = FormatterBuilder()
            f.append_line(f"{f.regex(pattern)}")
        except Exception:
            traceback.print_exc()
            xlogger.error(
                "Skipping because the regex pattern couldn't be parsed. "
                "Please read the above error for more information.",
                {"pattern": pattern, "exception": traceback.format_exc()},
            )

            return

        lmfilter = _create_formatter_filter(model, tokenizer, f)
        if thought_gate is not None:
            lmfilter = ThoughtPhaseFilter(lmfilter, thought_gate)

        # Append the filters
        self.filters.append(lmfilter)

    def add_kbnf_filter(
        self,
        kbnf_string: str,
        model: ExLlamaV2,
        tokenizer: ExLlamaV2Tokenizer,
        thought_gate: "ThoughtGateSpec | None" = None,
    ):
        """Adds an ExllamaV2 filter based on KBNF grammar."""

        # Create the parser
        try:
            # Validate KBNF and create formatter
            f = FormatterBuilder()
            f.append_line(
                f"""{f.extractor(lambda nonterminal: CFGExtractor(nonterminal, kbnf_string))}"""
            )
        except Exception:
            xlogger.error(
                "Skipping because the KBNF string couldn't be parsed. "
                "Please read the above error for more information.",
                {"kbnf_string": kbnf_string, "exception": traceback.format_exc()},
            )

            return

        lmfilter = _create_formatter_filter(model, tokenizer, f)
        if thought_gate is not None:
            lmfilter = ThoughtPhaseFilter(lmfilter, thought_gate)

        # Append the filters
        self.filters.append(lmfilter)


class CFGExtractor(NonterminalExtractor):
    """Extractor class for KBNF context-free grammar"""

    def __init__(self, nonterminal: str, kbnf_string: str):
        super().__init__(nonterminal)
        self.kbnf_string = kbnf_string

    # Return the entire input string as the extracted string
    def extract(self, input_str: str) -> typing.Optional[tuple[str, typing.Any]]:
        return "", input_str

    @property
    def kbnf_definition(self) -> str:
        return self.kbnf_string.replace("start", self.nonterminal)


@lru_cache(1)
def _create_cached_engine_vocabulary(tokenizer: ExLlamaV2Tokenizer):
    """Build and cache engine vocabulary on first grammar run"""

    return create_engine_vocabulary(tokenizer)


def _create_formatter_filter(
    model: ExLlamaV2, tokenizer: ExLlamaV2Tokenizer, formatter_builder: FormatterBuilder
) -> ExLlamaV2Filter:
    """
    Create a formatter filter for the ExLlamaV2 engine.
    Minimalist clone of formatron.integrations.exllamav2.create_formatter_filter
    with lru_cache enabled for engine vocabulary
    """

    vocab = _create_cached_engine_vocabulary(tokenizer)
    f = formatter_builder.build(vocab, lambda tokens: tokenizer.decode(torch.tensor(tokens)))
    filt = FormatterFilter(model, tokenizer, f)
    # Force the CPU logit-mask path. formatron picks kbnf's TRITON kernel whenever
    # triton is importable (get_fastest_compatible_logits_mask_fn), and that kernel
    # launches CUDA work from whichever thread applies the mask. The batch scheduler
    # applies masks from its own worker thread, which does not own the device
    # context -- the launch hangs there while the other TP ranks block in the next
    # NCCL collective, and after the 120 s watchdog the job dies with
    # "Fatal Python error: Aborted". The pure-CPU mask is O(vocab) and negligible
    # next to a decode round, so always prefer it.
    try:
        from formatron.integrations.utils import default_mask_logits_fn
        filt._mask_logits_fn = default_mask_logits_fn
    except Exception:
        pass
    return filt


def clear_grammar_func_cache():
    """Flush tokenizer_data cache to avoid holding references to
    tokenizers after unloading a model"""

    _create_cached_engine_vocabulary.cache_clear()
