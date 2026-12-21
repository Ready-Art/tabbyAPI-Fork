"""CPU-only tests for live tool-call progress streaming (no GPU / no model load).

Covers the /chat "stall on large writes" fix in _chat_stream_collector:
  * delta.tool_text streams WHILE a tool call generates (not only at finish)
  * a truncated tool body keeps its length finish (no fake "tool_calls")
  * a complete tool body still finishes as "tool_calls" (stream + non-stream)
  * content-only replies emit no tool_text
  * the SSE serializer emits delta.tool_text and no longer suppresses
    tool-progress-only chunks as empty

Run: python tests/test_tool_stream_progress.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ATEM_FULL = (
    '<atem:function_calls>\n<atem:invoke name="write_file">\n'
    '<atem:parameter name="path">index.html</atem:parameter>\n'
    '<atem:parameter name="content"><!DOCTYPE html><html><body>BIG FILE'
    '</body></html></atem:parameter>\n'
    '</atem:invoke>\n</atem:function_calls>'
)
# Truncated mid-content: no parameter/invoke closers (hit max_tokens).
ATEM_TRUNC = (
    '<atem:function_calls>\n<atem:invoke name="write_file">\n'
    '<atem:parameter name="path">index.html</atem:parameter>\n'
    '<atem:parameter name="content"><!DOCTYPE html><html><body>BIG FILE'
)


def _check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name


def _container(chunks):
    """Stub model.container yielding the given (text, finish) chunks."""
    from types import SimpleNamespace

    async def stream_generate(*args, **kwargs):
        for text, finish in chunks:
            yield {"text": text, "finish_reason": finish}

    return SimpleNamespace(
        tool_format="muse",
        is_muse=True,
        reasoning=True,
        reasoning_start_token=" to=self<|message|>",
        reasoning_end_token="<|eom|>",
        reasoning_suppress_header=None,
        stream_generate=stream_generate,
        generator=None,
    )


def _channel(body, closer="<|eom|>"):
    return f" to=write_file<|message|>{body}{closer}"


def _chunked(text, size, finish):
    return [(text[i:i + size], None) for i in range(0, len(text), size)] + [("", finish)]


async def _collect(cc, req, chunks, streaming=True):
    import asyncio
    from unittest.mock import patch

    q = asyncio.Queue()
    with patch.object(cc.model, "container", _container(chunks)):
        result = await cc._chat_stream_collector(
            0, q, "test-req", "<|start|>assistant", req, False,
            streaming_mode=streaming,
        )
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out, result


def _request(cc):
    from endpoints.OAI.types.chat_completion import (
        ChatCompletionMessage, ChatCompletionRequest,
    )
    return ChatCompletionRequest(
        messages=[ChatCompletionMessage(role="user", content="write a big html file")],
        tool_choice="auto",
    )


def test_stream_progress(cc):
    import asyncio
    print("streaming tool_text progress:")
    req = _request(cc)

    # Complete call, split across many chunks: progress must arrive BEFORE finish.
    chunks = _chunked(_channel(ATEM_FULL), 7, "stop")
    out, _ = asyncio.run(_collect(cc, req, chunks))
    mid = [g for g in out[:-1] if g.get("delta_tool_text")]
    _check("tool_text streamed mid-call", len(mid) > 0)
    final = out[-1]
    _check("final finish tool_calls", final.get("finish_reason") == "tool_calls")
    calls = final.get("delta_tool_calls") or []
    _check("one parsed call", len(calls) == 1)
    _check("call name", calls[0]["function"]["name"] == "write_file")
    joined = "".join(g.get("delta_tool_text", "") for g in out)
    _check("tool_text reassembles atem body", joined == ATEM_FULL)

    # Truncated call: progress streams, finish stays "length", zero calls.
    chunks = _chunked(_channel(ATEM_TRUNC, closer=""), 7, "length")
    out, _ = asyncio.run(_collect(cc, req, chunks))
    mid = [g for g in out[:-1] if g.get("delta_tool_text")]
    _check("truncated: tool_text streamed", len(mid) > 0)
    final = out[-1]
    _check("truncated: finish stays length", final.get("finish_reason") == "length")
    _check("truncated: no parsed calls", not (final.get("delta_tool_calls") or []))

    # Content-only reply: no tool_text anywhere, finish untouched.
    chunks = _chunked(" to=user<|message|>Hello there<|eot|>", 5, "stop")
    out, _ = asyncio.run(_collect(cc, req, chunks))
    _check("content-only: no tool_text", not any(g.get("delta_tool_text") for g in out))
    _check("content-only: finish stop", out[-1].get("finish_reason") == "stop")


def test_non_stream(cc):
    import asyncio
    print("non-streaming finish semantics:")
    req = _request(cc)

    _, gen = asyncio.run(_collect(cc, req, _chunked(_channel(ATEM_FULL), 7, "stop"), streaming=False))
    _check("complete: one call", len(gen.get("tool_calls") or []) == 1)
    _check("complete: finish tool_calls", gen.get("finish_reason") == "tool_calls")

    _, gen = asyncio.run(_collect(cc, req, _chunked(_channel(ATEM_TRUNC, closer=""), 7, "length"), streaming=False))
    _check("truncated: no calls", not (gen.get("tool_calls") or []))
    _check("truncated: finish stays length", gen.get("finish_reason") == "length")


def test_serializer(cc):
    import json
    print("SSE serializer tool_text field:")
    gen = {"index": 0, "delta_tool_text": "<atem:invoke name=\"write_file\">", "delta_content": "", "delta_reasoning_content": ""}
    s, data, finish, is_empty = cc._compose_serialize_stream_chunk("r", gen)
    _check("tool-progress chunk not suppressed", not is_empty)
    _check("delta.tool_text emitted", json.loads(s)["choices"][0]["delta"]["tool_text"] == gen["delta_tool_text"])
    gen2 = {"index": 0, "delta_content": "", "delta_reasoning_content": "", "delta_tool_text": ""}
    _, _, _, empty2 = cc._compose_serialize_stream_chunk("r", gen2)
    _check("empty chunk still suppressed", empty2)


if __name__ == "__main__":
    try:
        from endpoints.OAI.utils import chat_completion as cc
    except ModuleNotFoundError as e:
        # The request path pulls the full backend stack (torch); on GPU-free
        # dev boxes this runs on the rig instead.
        print(f"SKIP tool-stream progress tests ({e}) — run on the rig")
        sys.exit(0)
    test_stream_progress(cc)
    test_non_stream(cc)
    test_serializer(cc)
    print("\nALL TOOL-STREAM PROGRESS TESTS PASS")
