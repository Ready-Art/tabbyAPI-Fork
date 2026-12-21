"""CPU-only tests for Muse-Glimmer thinking/tool parsing (no GPU / no model load).

Covers:
  * muse.parse_toolcalls (atem XML -> ToolCall)
  * MuseChannelParser full-stream routing (self -> reasoning, user/commentary ->
    content, tool -> tool), including headers/closers split across streaming chunks
  * force_thought_block start_in_reasoning (stream begins with reasoning body)

Run: python tests/test_muse_thinking.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from endpoints.OAI.utils.toolcall_formats.muse import (
    MuseChannelParser,
    parse_toolcalls,
)

ATEM = (
    '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    '<atem:parameter name="days">3</atem:parameter>\n'
    '</atem:invoke>\n</atem:function_calls>'
)


def _check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name


def test_parse_toolcalls():
    print("parse_toolcalls:")
    import json
    calls = parse_toolcalls(ATEM)
    _check("one call", len(calls) == 1)
    _check("name", calls[0].function.name == "get_weather")
    args = json.loads(calls[0].function.arguments)
    _check("city str", args["city"] == "Paris")
    _check("days coerced int", args["days"] == 3)
    two = ATEM + "\n" + ATEM.replace("get_weather", "get_time")
    _check("two calls", len(parse_toolcalls(two)) == 2)
    _check("no calls on plain text", parse_toolcalls("hello world") == [])


def _run(text, chunk_size=0, start_in_reasoning=False):
    p = MuseChannelParser(start_in_reasoning=start_in_reasoning)
    r = c = t = ""
    chunks = [text] if chunk_size <= 0 else [
        text[i:i + chunk_size] for i in range(0, len(text), chunk_size)
    ]
    for ch in chunks:
        a, b, d = p.feed(ch)
        r += a
        c += b
        t += d
    a, b, d = p.flush()
    r += a
    c += b
    t += d
    return r, c, t


def test_channels():
    print("MuseChannelParser channels:")
    # reasoning + answer
    r, c, t = _run(
        " to=self<|message|>THINKING<|eom|>"
        "<|start|>assistant to=user<|message|>ANSWER<|eot|>"
    )
    _check("reasoning", r == "THINKING")
    _check("content", c == "ANSWER")
    _check("no tool", t == "")
    # direct answer (no reasoning, first channel omits <|start|>assistant)
    r, c, t = _run(" to=user<|message|>DIRECT<|eot|>")
    _check("direct no reasoning", r == "")
    _check("direct content", c == "DIRECT")
    # commentary + user
    r, c, t = _run(
        "<|start|>assistant to=commentary<|message|>SIDE<|eom|>"
        "<|start|>assistant to=user<|message|>FINAL<|eot|>"
    )
    _check("commentary+user", c == "SIDEFINAL" and r == "")
    # reasoning + tool
    r, c, t = _run(
        " to=self<|message|>THINK<|eom|>"
        f"<|start|>assistant to=get_weather<|message|>{ATEM}<|eom|>"
    )
    _check("reasoning+tool reasoning", r == "THINK")
    _check("reasoning+tool content empty", c == "")
    _check("reasoning+tool parses", len(parse_toolcalls(t)) == 1)
    # mixed reasoning + commentary + tool + user
    r, c, t = _run(
        " to=self<|message|>R<|eom|>"
        "<|start|>assistant to=commentary<|message|>SIDE<|eom|>"
        f"<|start|>assistant to=get_weather<|message|>{ATEM}<|eom|>"
        "<|start|>assistant to=user<|message|>FINAL<|eot|>"
    )
    _check("mixed reasoning", r == "R")
    _check("mixed content", c == "SIDEFINAL")
    _check("mixed tool", len(parse_toolcalls(t)) == 1)


def test_chunked():
    print("MuseChannelParser chunked streaming:")
    seq = (
        " to=self<|message|>THINKING<|eom|>"
        "<|start|>assistant to=commentary<|message|>SIDE<|eom|>"
        f"<|start|>assistant to=get_weather<|message|>{ATEM}<|eom|>"
        "<|start|>assistant to=user<|message|>FINAL ANSWER<|eot|>"
    )
    br, bc, bt = _run(seq, 0)
    for cs in (1, 2, 3, 5, 7, 13, 31):
        r, c, t = _run(seq, cs)
        _check(f"chunk={cs} reasoning stable", r == br)
        _check(f"chunk={cs} content stable", c == bc)
        _check(f"chunk={cs} tool stable", t == bt)


def test_start_in_reasoning():
    print("force_thought_block start_in_reasoning:")
    # prompt prefilled " to=self<|message|>"; stream begins with reasoning body
    r, c, t = _run(
        "THINKING<|eom|><|start|>assistant to=user<|message|>ANSWER<|eot|>",
        start_in_reasoning=True,
    )
    _check("prefilled reasoning", r == "THINKING")
    _check("prefilled content", c == "ANSWER")
    for cs in (1, 3, 5):
        r, c, t = _run(
            "THINKING<|eom|><|start|>assistant to=user<|message|>ANSWER<|eot|>",
            cs, start_in_reasoning=True,
        )
        _check(f"prefilled chunk={cs} reasoning", r == "THINKING")
        _check(f"prefilled chunk={cs} content", c == "ANSWER")


# Mirrors the container's is_muse block (backends/exllamav2/model.py). The Muse
# template accepts ONLY low/medium/high/xhigh and RAISES on anything else, so
# the /chat generators' reasoning_effort "none" must alias to the smallest
# supported tier instead of 400ing every generator call.
MUSE_ALIASES = {"high": "xhigh", "none": "low", "minimal": "low"}


def test_effort_aliases():
    print("Muse reasoning_effort aliases (generator tools fix):")
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import patch
    try:
        from endpoints.OAI.utils import chat_completion as cc
        from endpoints.OAI.types.chat_completion import (
            ChatCompletionMessage, ChatCompletionRequest,
        )
    except ModuleNotFoundError as e:
        # The request path pulls the full backend stack (torch); on GPU-free
        # dev boxes this runs on the rig instead.
        print(f"  SKIP  alias rendering ({e}); parser tests still ran")
        return

    async def render(effort):
        captured = {}

        async def fake_format(messages, template_vars):
            captured.update(template_vars)
            return "prompt", None, template_vars

        container = SimpleNamespace(
            force_enable_thinking=False, force_thought_block=False,
            reasoning_effort_aliases=MUSE_ALIASES,
        )
        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], reasoning_effort=effort
        )
        with (
            patch.object(cc.model, "container", container),
            patch.object(cc, "format_messages_with_template", fake_format),
        ):
            await cc.apply_chat_template(req)
        return captured

    for effort, want in (("none", "low"), ("minimal", "low"), ("high", "xhigh"),
                         ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")):
        vars_ = asyncio.run(render(effort))
        _check(f"{effort} -> {want}", vars_["reasoning_effort"] == want)
        _check(f"{effort} thinking on", vars_["enable_thinking"] is True)


def test_detection():
    print("Muse detection predicate:")
    from common.transformers_utils import HuggingFaceConfig

    def is_muse(cfg):
        return (cfg.model_type or "").startswith("muse_glimmer") or any(
            "museglimmer" in arch.lower() for arch in (cfg.architectures or [])
        )

    m = HuggingFaceConfig.model_validate(
        {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer"}
    )
    other = HuggingFaceConfig.model_validate(
        {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
    )
    _check("muse detected", is_muse(m))
    _check("llama not muse", not is_muse(other))


if __name__ == "__main__":
    test_parse_toolcalls()
    test_channels()
    test_chunked()
    test_start_in_reasoning()
    test_effort_aliases()
    test_detection()
    print("\nALL MUSE THINKING TESTS PASS")