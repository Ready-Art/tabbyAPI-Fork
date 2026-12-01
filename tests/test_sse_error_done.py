"""SSE stream termination unit test (no GPU / no server).

Every OAI SSE stream must be 'data: {json}' chunks terminated by 'data: [DONE]'
-- including the error paths (mid-stream exception, context overflow). Exercises
stream_generate_chat_completion / stream_generate_completion with a mocked
container whose stream_generate raises or yields a normal generation.

Usage: cd tabbyAPI-Fork && python tests/test_sse_error_done.py
"""

import asyncio
import json
import pathlib
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import model as model_module
from common.errors import ContextLengthExceededError
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils import completion as cp


class FakeDisconnectHandler:
    async def cleanup(self):
        pass


def fake_container(exc=None, generations=None):
    class FakeContainer:
        reasoning = False
        reasoning_start_token = ""
        reasoning_end_token = ""
        reasoning_suppress_header = ""
        tool_format = None
        generator = None

        async def stream_generate(self, *a, **k):
            if exc is not None:
                raise exc
            for g in generations or []:
                yield g

    return FakeContainer()


def chat_request():
    return cc.ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], stream=True, max_tokens=16)


def completion_request():
    return cp.CompletionRequest(prompt="hi", stream=True, max_tokens=16)


REQUEST = types.SimpleNamespace(state=types.SimpleNamespace(id="unittestid"))
MODEL_PATH = pathlib.Path("/tmp/fake-model")


async def collect(agen):
    return [chunk async for chunk in agen]


class TestSSEDone(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_chat_error_terminated(self):
        fake = fake_container(exc=RuntimeError("boom"))
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cc.stream_generate_chat_completion(
                "hi", None, chat_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        err = json.loads(out[-2])
        self.assertIn("error", err)

    def test_chat_context_error_terminated(self):
        fake = fake_container(exc=ContextLengthExceededError("too long"))
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cc.stream_generate_chat_completion(
                "hi", None, chat_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        err = json.loads(out[-2])
        self.assertEqual(err["error"]["code"], "context_length_exceeded")

    def test_completion_error_terminated(self):
        fake = fake_container(exc=RuntimeError("boom"))
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cp.stream_generate_completion(
                "hi", completion_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        err = json.loads(out[-2])
        self.assertIn("error", err)

    def test_chat_normal_terminated(self):
        gens = [
            {"text": "hello"},
            {"finish_reason": "stop", "gen_tokens": 1, "prompt_tokens": 2,
             "gen_time": 0.1, "prompt_time": 0.1, "total_time": 0.2,
             "queue_time": 0.0},
        ]
        fake = fake_container(generations=gens)
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cc.stream_generate_chat_completion(
                "hi", None, chat_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        for chunk in out[:-1]:
            json.loads(chunk)
        last = json.loads(out[-2])
        self.assertEqual(last["choices"][0]["finish_reason"], "stop")

    def test_completion_normal_terminated(self):
        gens = [
            {"text": "hello"},
            {"finish_reason": "stop", "gen_tokens": 1, "prompt_tokens": 2,
             "gen_time": 0.1, "prompt_time": 0.1, "total_time": 0.2,
             "queue_time": 0.0},
        ]
        fake = fake_container(generations=gens)
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cp.stream_generate_completion(
                "hi", completion_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        for chunk in out[:-1]:
            json.loads(chunk)


if __name__ == "__main__":
    unittest.main(verbosity=2)
