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


if __name__ == "__main__":
    test_parse_toolcalls()
    test_channels()
    test_chunked()
    test_start_in_reasoning()
    print("\nALL MUSE THINKING TESTS PASS")