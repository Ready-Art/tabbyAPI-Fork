import json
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
from common.logger import xlogger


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
        except Exception:
            traceback.print_exc()
            xlogger.error(
                "Skipping because the JSON schema couldn't be parsed. "
                "Please read the above error for more information.",
                {"schema": schema, "exception": traceback.format_exc()},
            )

            return

        lmfilter = _create_formatter_filter(model, tokenizer, f)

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
                self.filters.append(
                    LeadingCharacterFilter(model, tokenizer, leading_character)
                )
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

        # Append the filters
        self.filters.append(lmfilter)

    def add_kbnf_filter(
        self,
        kbnf_string: str,
        model: ExLlamaV2,
        tokenizer: ExLlamaV2Tokenizer,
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
